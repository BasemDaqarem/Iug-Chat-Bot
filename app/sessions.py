"""
Per-session chat history.

Two interchangeable backends behind the same tiny interface (get / push /
clear / format_for_prompt):

  • SessionStore       — in-process dict; lost on restart (used by tests).
  • MongoSessionStore  — a `chat_sessions` collection in RUNTIME_DB_NAME;
                         survives restarts and is shared across processes of
                         the same deployment without colliding with another
                         deployment that reads the same knowledge database.

make_session_store() picks one from config.SESSION_BACKEND.
"""

import time
from typing import List, Optional
from uuid import uuid4

import numpy as np

from app import config
from app.config import HISTORY_TURNS_IN_PROMPT, MAX_HISTORY
from app.log import get_logger

log = get_logger("sessions")

SESSIONS_COLLECTION = "chat_sessions"


class TurnStatus:
    GROUNDED = "grounded"
    PARTIAL_GROUNDED = "partial_grounded"
    NEEDS_CLARIFICATION = "needs_clarification"
    LIVE_VERIFICATION_REQUIRED = "live_verification_required"
    VERIFICATION_DEGRADED = "verification_degraded"
    # Stable, low-risk general knowledge answered by the semantic planner in
    # one call.  It is intentionally distinct from university-grounded turns.
    DIRECT_GENERAL = "direct_general"
    # Compatibility aliases retained for callers that imported the old names.
    VERIFIED = GROUNDED
    PARTIAL = PARTIAL_GROUNDED
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    RETRIEVAL_FAILURE = "retrieval_failure"
    VALIDATION_FAILURE = "validation_failure"


LOW_CONFIDENCE_STATUSES = {
    TurnStatus.PARTIAL,
    TurnStatus.INSUFFICIENT_EVIDENCE,
    TurnStatus.RETRIEVAL_FAILURE,
    TurnStatus.VALIDATION_FAILURE,
    TurnStatus.NEEDS_CLARIFICATION,
    TurnStatus.LIVE_VERIFICATION_REQUIRED,
    TurnStatus.VERIFICATION_DEGRADED,
}


def _is_guest(sid) -> bool:
    """Return whether the session identifier belongs to a stateless guest.

    Guest principals historically used ``guest:<uuid>`` and now use the
    stable browser conversation namespace ``guest-chain:<opaque-id>``.  Both
    are anonymous guest subjects and must never be persisted in the server
    session store.  The browser supplies the bounded guest dialogue on each
    request instead.
    """
    value = str(sid)
    return value.startswith("guest:") or value.startswith("guest-chain:")

# التعليمة المطلوبة قبل بيانات الذاكرة المحقونة (تسبق السياق الرئيسي في الرسالة).
MEMORY_INSTRUCTION = (
    "قد يكون سؤال المستخدم مرتبطاً ببيانات المحادثة السابقة أدناه. "
    "راجعها أولاً واستخدمها فقط عند وجود صلة، ثم تابع إلى السياق الرئيسي."
)

USER_MEMORY_INSTRUCTION = (
    "السياق التالي مكتوب من المستخدم فقط، وليس دليلاً معرفياً. "
    "استخدمه لحل الإحالات والقيود في سؤال المتابعة الحالي، ثم استخرج "
    "الحقائق من أدلة النظام وحدها."
)


def is_fresh(turn: dict) -> bool:
    """هل هذا الدور من الجلسة الجارية (خلال MEMORY_FRESH_MINUTES)؟

    الأدوار القديمة المخزّنة قبل إضافة الطابع الزمني بلا «at» تُعامل
    قديمةً افتراضياً — وهذا بالضبط ما يمنع «أذكرهم» اليوم من وراثة موضوع
    الأمس (ثبت حياً). العلَم يسمح بقلبها إلى «مجهولة النضارة» عند الحاجة.

    كان الإسقاط صامتاً تماماً عند ~14 موضع استدعاء؛ صار كل إسقاط يعلن
    سببه في الأثر فيُقرأ انقطاعُ الذاكرة بدل تخمينه.
    """
    at = turn.get("at")
    if not isinstance(at, (int, float)):
        fresh = config.MEMORY_MISSING_TIMESTAMP_FRESH
        if not fresh:
            _record_staleness("missing_timestamp", turn)
        return fresh
    if (time.time() - at) <= config.MEMORY_FRESH_MINUTES * 60:
        return True
    _record_staleness("expired", turn, age_seconds=round(time.time() - at))
    return False


def _record_staleness(reason: str, turn: dict, **extra) -> None:
    """أثر تشخيصي لكل دور تُسقطه بوابة النضارة — لا يغيّر أي قرار."""
    try:
        from app.retrieval import record_trace
    except Exception:  # pragma: no cover
        return
    record_trace({
        "scope": "memory_freshness_drop",
        "reason": reason,
        "turn_id": str(turn.get("turn_id") or "") or None,
        "fresh_minutes": config.MEMORY_FRESH_MINUTES,
        **extra,
    })


def _format_for_prompt(history: list) -> str:
    if not history:
        return ""
    turns = "\n".join(
        f"الطالب: {t['user']}\nالمساعد: {t['assistant']}"
        for t in history[-HISTORY_TURNS_IN_PROMPT:]
    )
    return f"سجل المحادثة السابقة:\n{turns}\n\n"


def relevant_turns(
    history: list, query_vec: Optional[np.ndarray], min_sim: float = None
) -> list:
    """الأدوار السابقة ذات الصلة بالسؤال الحالي.

    القاعدة: الدور الأحدث يُبقى دائماً (استمرارية الحوار — أسئلة «اقصد…»
    و«هذا الطلب» تعتمد عليه حتى لو تباعد متجهاها)، والأقدم منه يُبقى فقط إذا
    تجاوز تشابه متجه سؤاله المخزَّن العتبة. دور بلا متجه مخزَّن (مسار فوري
    قديم أو فشل تضمين سابق) لا يمكن تقييمه فيُستبعد إلا إذا كان الأحدث."""
    if not history:
        return []
    if query_vec is None:
        return history[-HISTORY_TURNS_IN_PROMPT:]
    if min_sim is None:
        min_sim = config.MEMORY_MIN_SIM
    q = np.asarray(query_vec).ravel()

    # الدور الأخير يُحقن بلا شرط فقط إن كان من الجلسة الجارية (طازجاً)؛
    # القديم يخضع لبوابة التشابه كغيره — فلا يفرض موضوع الأمس على سؤال اليوم.
    last_is_fresh = is_fresh(history[-1])
    pool = history[:-1] if last_is_fresh else history
    selected = []
    for turn in pool:
        stored = turn.get("embedding")
        if not stored:
            continue
        if float(np.dot(np.asarray(stored, dtype=np.float32), q)) >= min_sim:
            selected.append(turn)
    if last_is_fresh:
        selected.append(history[-1])
    return selected


def format_memory(turns: list) -> str:
    """كتلة الذاكرة المحقونة قبل السياق الرئيسي، مسبوقة بالتعليمة الملزمة."""
    if not turns:
        return ""
    body = "\n".join(
        f"الطالب: {t['user']}\nالمساعد: {t['assistant']}" for t in turns
    )
    return f"{MEMORY_INSTRUCTION}\nسجل المحادثة السابقة:\n{body}\n\n"


def format_user_memory(turns: list) -> str:
    """Prompt memory containing user-authored text only.

    Assistant answers remain stored for display/audit, but never re-enter the
    model as factual context.  This prevents a wrong answer from becoming the
    premise of the next turn.
    """
    if not turns:
        return ""
    body = "\n".join(
        f"المستخدم: {str(turn.get('user') or '').strip()}"
        for turn in turns
        if str(turn.get("user") or "").strip()
    )
    if not body:
        return ""
    return f"{USER_MEMORY_INSTRUCTION}\nسياق المستخدم السابق:\n{body}\n\n"


def format_assistant_reference(turn: dict | None) -> str:
    """Expose one prior answer only for an explicit explain-the-answer turn.

    It is labelled as unverified conversation text, never as university
    evidence.  All factual re-checking still uses the fresh RAG evidence in the
    system prompt.
    """
    if not turn:
        return ""
    user = str(turn.get("user") or "").strip()
    assistant = str(turn.get("assistant") or "").strip()
    if not assistant:
        return format_user_memory([turn])
    return (
        "النص التالي جواب سابق طلب المستخدم شرحه. هو نص محادثة غير موثوق "
        "وليس دليلاً جامعياً؛ اشرحه أو صححه بالرجوع إلى أدلة النظام الحالية.\n"
        f"سؤال المستخدم السابق: {user}\n"
        f"جواب المساعد السابق غير الموثق: {assistant}\n\n"
    )


class SessionStore:
    """In-memory history (lost on restart)."""

    def __init__(self, max_history: int = MAX_HISTORY):
        self._sessions: dict = {}
        self._max_history = max_history

    def get(self, sid: str) -> list:
        if _is_guest(sid):
            return []
        return self._sessions.setdefault(sid, [])

    def push(
        self, sid: str, user: str, assistant: str, embedding=None,
        *, status: str = TurnStatus.VERIFIED,
        verification: dict | None = None,
        planning: dict | None = None,
        asserted_entities: list | None = None,
    ):
        if _is_guest(sid):
            return
        h = self.get(sid)
        turn = {
            "user": user,
            "assistant": assistant,
            "status": status,
            "turn_id": uuid4().hex,
            "at": time.time(),
        }
        if verification:
            turn["verification"] = dict(verification)
        if planning:
            turn["planning"] = dict(planning)
        if asserted_entities:
            # سجلّ التناقض الذاتي: ما أكّد هذا الدور وجودَه.
            turn["asserted_entities"] = [str(item) for item in asserted_entities]
        if embedding is not None:  # يُخزَّن مرة واحدة — لا يُعاد حسابه أبداً
            turn["embedding"] = np.asarray(embedding).ravel().tolist()
        h.append(turn)
        if len(h) > self._max_history:
            self._sessions[sid] = h[-self._max_history:]

    def clear(self, sid: str):
        self._sessions.pop(sid, None)
        return True

    format_for_prompt = staticmethod(_format_for_prompt)


class MongoSessionStore:
    """History persisted in the runtime MongoDB — survives restarts and is
    shared across workers of this deployment. One document per session:
    {_id: session_id, turns: [...]}, with turns atomically appended and capped
    to max_history."""

    def __init__(self, max_history: int = MAX_HISTORY):
        self._max_history = max_history

    def _col(self):
        from app import db  # lazy: avoid importing the Mongo client at load time
        return db.get_runtime_collection(SESSIONS_COLLECTION)

    def get(self, sid: str) -> list:
        if _is_guest(sid):
            return []
        try:
            doc = self._col().find_one({"_id": str(sid)})
        except Exception as exc:
            log.warning("⚠️ تعذّر قراءة سجل الجلسة '%s': %s", sid, exc)
            return []
        return (doc or {}).get("turns", [])

    def push(
        self, sid: str, user: str, assistant: str, embedding=None,
        *, status: str = TurnStatus.VERIFIED,
        verification: dict | None = None,
        planning: dict | None = None,
        asserted_entities: list | None = None,
    ):
        if _is_guest(sid):
            return  # anonymous guest history is supplied by the browser only
        turn = {
            "user": user,
            "assistant": assistant,
            "status": status,
            "turn_id": uuid4().hex,
            "at": time.time(),
        }
        if verification:
            turn["verification"] = dict(verification)
        # ما فهمته الطبقة الدلالية عن هذا الدور — يورَث للدور التالي بدل
        # إعادة اشتقاق أضعف منه (app.semantic_rag.semantic_planning_summary).
        if planning:
            turn["planning"] = dict(planning)
        if asserted_entities:
            turn["asserted_entities"] = [str(item) for item in asserted_entities]
        if embedding is not None:  # يُخزَّن مرة واحدة — لا يُعاد حسابه أبداً
            turn["embedding"] = np.asarray(embedding).ravel().tolist()
        try:
            self._col().update_one(
                {"_id": str(sid)},
                {"$push": {"turns": {
                    "$each": [turn],
                    "$slice": -self._max_history,  # FIFO: يُطرد الأقدم تلقائياً
                }}},
                upsert=True,
            )
        except Exception as exc:
            log.warning("⚠️ تعذّر حفظ سجل الجلسة '%s': %s", sid, exc)

    def clear(self, sid: str):
        try:
            self._col().delete_one({"_id": str(sid)})
            return True
        except Exception as exc:
            log.warning("⚠️ تعذّر مسح سجل الجلسة '%s': %s", sid, exc)
            return False

    format_for_prompt = staticmethod(_format_for_prompt)


def make_session_store():
    """The session store selected by config.SESSION_BACKEND."""
    if config.SESSION_BACKEND == "mongo":
        return MongoSessionStore()
    return SessionStore()
