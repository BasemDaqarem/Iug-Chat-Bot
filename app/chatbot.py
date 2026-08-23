"""
IUGChatbot — thin facade that composes the feature services and keeps the
exact public API the rest of the system (console harness, future REST
layer) already relies on. All heavy lifting lives in the feature modules;
this class only orchestrates.
"""

import hashlib
import json
import queue
import re
import sys
import threading
import time
from contextvars import ContextVar
from datetime import date
from typing import Callable, List
from uuid import uuid4

import numpy as np

from app import (
    answer_check,
    auth,
    config,
    embeddings,
    file_catalog,
    privacy,
    query_rewrite,
    retrieval,
)
from app.conversation_frame import (
    ClaimRequirement,
    ConceptResolution,
    CONTEXT_ASSISTANT_REFERENCE,
    CONTEXT_AMBIGUOUS,
    CONTEXT_CORRECTION,
    CONTEXT_FOLLOWUP,
    build_query_plan,
)
from app.evidence_contract import (
    build_evidence_map,
)
from app.cache import TTLCache
from app.chunking import SENSITIVE_MARKER
from app.errors import ChatbotError, ServiceNotReadyError
from app.knowledge_base import KnowledgeBase
from app.llm import StreamTruncatedError, chat_completion, stream_completion
from app.log import get_logger
from app.prompts import (
    PromptContext,
    PromptRoute,
    build_system_prompt,
)
from app import sessions as sessions_mod
from app.sessions import SessionStore, make_session_store
from app.text_norm import normalize_arabic
from app.uploaded_files import UploadedFilesStore
from app.vector_store import get_vector_store
from app.context_builder import build_private_context
from app.rbac import Principal, Role, prompt_for
from app.rag_architecture import (
    DEFAULT_RAG_ARCHITECTURE,
    RAGArchitecture,
)
from app.semantic_rag import (
    direct_answer_decision as _direct_answer_decision_base,
    out_of_scope_boundary_requested,
    ground_semantic_entities,
    merge_planning_summary as _merge_planning_summary_base,
    planner_execution_policy,
    run_semantic_planner as _run_semantic_planner_base,
    semantic_entity_is_grounded,
    semantic_planning_summary as _semantic_planning_summary_base,
)

log = get_logger("chatbot")

# هل بُترت آخر إجابة توليد (finish_reason=length بعد نفاد المحاولات)؟
# كانت تُسلَّم بلا أي علامة تصل إلى الميتاداتا أو حالة الدور.
_ANSWER_TRUNCATED: ContextVar[bool] = ContextVar(
    "answer_generation_truncated", default=False
)


def last_generation_truncated() -> bool:
    return bool(_ANSWER_TRUNCATED.get())


# A streaming HTTP response can be disconnected while its blocking provider
# thread is still finishing.  Keep a second worker-owned gate so disconnects
# cannot release HTTP admission and accumulate unbounded orphan LLM workers.
_STREAM_WORK_SLOTS = threading.BoundedSemaphore(config.RAG_MAX_INFLIGHT)


def run_semantic_planner(*args, **kwargs):
    """Public semantic entry point backed by the explicit composition root."""
    return DEFAULT_RAG_ARCHITECTURE.semantic.run(
        _run_semantic_planner_base, *args, **kwargs
    )


def semantic_planning_summary(semantic):
    return DEFAULT_RAG_ARCHITECTURE.semantic.summarize(
        _semantic_planning_summary_base, semantic
    )


def merge_planning_summary(deterministic, semantic):
    return DEFAULT_RAG_ARCHITECTURE.semantic.merge_summary(
        _merge_planning_summary_base, deterministic, semantic
    )


def direct_answer_decision(*args, **kwargs):
    from app.semantic_runtime_contract import guarded_direct_answer_decision

    return guarded_direct_answer_decision(
        _direct_answer_decision_base, *args, **kwargs
    )


direct_answer_decision._explicit_runtime_guard = True


def _clarification_lacks_anchor(plan) -> bool:
    """هل طلبُ التوضيح بلا غموض ملموس؟

    الغموض الملموس = جملة/مرجع غير محلول في الخطة. إن لم توجد مثل هذه
    الجمل وكانت كل الادعاءات قابلة للبحث (لكل ادعاء كيانٌ أو استعلام
    استرجاع)، فلا ما يُستوضح عنه: يُكفّ الطلب ويمضي الدور إلى الاسترجاع.
    نقيةٌ عمداً لتُختبر وحدةً دون أي بنية شبكية.
    """
    if getattr(plan, "unresolved_clauses", None) or []:
        return False
    claims = getattr(plan, "claims", None) or []
    return bool(claims) and all(
        str(getattr(claim, "entity", "") or "").strip()
        or str(getattr(claim, "retrieval_query", "") or "").strip()
        for claim in claims
    )




















class IUGChatbot:

    SENSITIVE_MARKER = SENSITIVE_MARKER
    _rag_architecture = DEFAULT_RAG_ARCHITECTURE

    def __init__(
        self,
        sessions=None,
        *,
        architecture: RAGArchitecture | None = None,
    ):
        self._rag_architecture = architecture or DEFAULT_RAG_ARCHITECTURE
        self._kb = KnowledgeBase()
        self._uploaded = UploadedFilesStore()
        # persistent (Mongo) by default; tests inject an in-memory store
        self._sessions = sessions if sessions is not None else make_session_store()
        # Kept only for the existing cache-stats API. Product policy disables
        # all writes/reads of final answers; this cache therefore remains empty.
        self._answer_cache = TTLCache(
            "public_answers", config.CACHE_ANSWER_MAXSIZE, config.CACHE_ANSWER_TTL
        )
        self._readiness_state = "new"
        self._initialization_error: str | None = None
        self._initialization_started_at: float | None = None
        self._ready_at: float | None = None

    def cache_stats(self) -> dict:
        return {
            "public_answers": self._answer_cache.stats(),
            "query_embeddings": embeddings.query_cache_stats(),
        }

    def clear_caches(self) -> None:
        self._answer_cache.clear()
        embeddings.reset_query_cache()

    def initialize(self):
        """Build and validate every retrieval index before serving chat."""
        self._readiness_state = "starting"
        self._initialization_started_at = (
            self._initialization_started_at or time.time()
        )
        self._initialization_error = None
        try:
            self._kb.load()
            self._uploaded.load_all()
            # Load the last trusted policy immediately, then refresh Mongo
            # in the background. Chat/startup never wait for this database.
            file_catalog.load_persisted_runtime_governance()
            file_catalog.schedule_runtime_governance_refresh()
            if not self._kb.index_ready or not self._uploaded.index_ready:
                failed = ", ".join(self._uploaded.failed_sources) or "unknown"
                raise RuntimeError(
                    "index readiness verification failed; sources=" + failed
                )
            vector_store = get_vector_store()
            if vector_store.primary:
                try:
                    # A model/dimension schema is published only after every
                    # namespace has been staged and verified successfully.
                    vector_store.activate_alias()
                except Exception as exc:
                    vector_store.note_failure(exc)
                    if not vector_store.fail_open:
                        raise RuntimeError(
                            "Qdrant schema alias publication failed"
                        ) from exc
                    log.warning(
                        "⚠️ تعذر نشر Qdrant alias؛ يبقى legacy fallback "
                        "فعالاً (%s).",
                        type(exc).__name__,
                    )
        except Exception as exc:
            self._readiness_state = "failed"
            self._initialization_error = type(exc).__name__
            raise
        self._readiness_state = "ready"
        self._ready_at = time.time()

    def begin_initialization(self) -> None:
        """Close the tiny scheduling race before background initialization."""
        self._readiness_state = "starting"
        self._initialization_started_at = time.time()
        self._initialization_error = None

    @property
    def index_version(self) -> str:
        raw = "\x00".join((
            config.RAG_PIPELINE_VERSION,
            self._kb.index_version,
            self._uploaded.index_version,
        ))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _embedding_space_degraded() -> bool:
        """هل سقط المزود إلى بادئات Query:/Document: بعد بناء الفهرس؟

        السقوط ينتج فضاء متجهات مختلفاً عن الفهرس المحفوظ بلا أي خطأ
        ظاهر — الاسترجاع يتحول ضجيجاً صامتاً. نجعله مرئياً في /health
        وقاطعاً للجاهزية بدل خدمة استعلامات من فضاء غير مطابق.
        """
        return bool(
            config.EMBED_PREFIX_FALLBACK_FATAL
            and embeddings.task_parameter_mode() == "prefix"
        )

    def readiness(self) -> dict:
        embedding_degraded = self._embedding_space_degraded()
        index_ready = bool(
            self._readiness_state == "ready"
            and self._kb.index_ready
            and self._uploaded.index_ready
            and not embedding_degraded
        )
        mongo_governance = file_catalog.runtime_governance_snapshot(
            schedule_refresh=False
        )["diagnostics"]
        vector_store = get_vector_store()
        return {
            "status": "ready" if index_ready else (
                "failed" if self._readiness_state == "failed" else "starting"
            ),
            "index_ready": index_ready,
            "document_count": self._kb.document_count,
            "chunk_count": len(self._kb.chunks or []),
            "uploaded_chunk_count": sum(
                item["chunks_count"] for item in self._uploaded.list_files()
            ),
            "index_version": self.index_version,
            "embedding_passage_profile": config.embedding_profile(query=False),
            "embedding_query_profile": config.embedding_profile(query=True),
            "embedding_task_mode": embeddings.task_parameter_mode(),
            "embedding_vector_space_degraded": embedding_degraded,
            "index_backend": config.INDEX_BACKEND,
            "vector_backend": config.VECTOR_BACKEND,
            "qdrant": vector_store.diagnostics(),
            "dense_index": self._uploaded.dense_index_report,
            "failed_sources": self._uploaded.failed_sources,
            "failed_refresh_sources": self._uploaded.failed_refresh_sources,
            "initialization_error": self._initialization_error,
            "initialization_started_at": self._initialization_started_at,
            "ready_at": self._ready_at,
            "mongo_governance": mongo_governance,
        }

    def ensure_ready(self) -> None:
        """Reject cold-start/failed requests before retrieval or LLM use.

        A freshly constructed test/local facade (state ``new``) remains usable
        for injected in-memory corpora.  Once production initialization starts,
        readiness is enforced strictly.
        """
        if self._embedding_space_degraded():
            # يسبق فحص الحالة «new»: فضاء متجهات مختلف عن الفهرس يعني
            # استرجاعاً عشوائياً، وهذا أسوأ من رفض واضح.
            raise ServiceNotReadyError(
                "تعطّل فضاء متجهات التضمين: المزوّد رفض حقل task فسقط "
                "النظام إلى بادئات مختلفة عن الفهرس المحفوظ. أعد بناء "
                "الفهرس أو أصلح المزوّد "
                "(EMBED_PREFIX_FALLBACK_FATAL=false لتجاوز الفحص).",
                details={"embedding_task_mode": embeddings.task_parameter_mode()},
            )
        if self._readiness_state == "new":
            return
        if (
            self._readiness_state != "ready"
            or not self._kb.index_ready
            or not self._uploaded.index_ready
        ):
            raise ServiceNotReadyError(
                "فهرس المعرفة ما زال قيد التجهيز؛ أعد المحاولة بعد ظهور "
                "index_ready=true في /health.",
                details={"status": self._readiness_state},
            )

    # ═════════════════════════════════════════════════════════════════════
    #  PUBLIC PROPERTIES
    # ═════════════════════════════════════════════════════════════════════

    @property
    def data(self) -> dict:
        """{collection_name: [raw documents]} — fully dynamic, mirrors MongoDB."""
        return self._kb.data

    @property
    def chunks(self) -> List[str]:
        return self._kb.chunks

    @property
    def index(self) -> np.ndarray:
        return self._kb.index

    # ═════════════════════════════════════════════════════════════════════
    #  SEARCH
    # ═════════════════════════════════════════════════════════════════════

    def semantic_search(
        self,
        question: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIM_THRESHOLD,
    ) -> List[str]:
        return self._kb.semantic_search(question, top_k, threshold)

    # ═════════════════════════════════════════════════════════════════════
    #  SESSION HISTORY
    # ═════════════════════════════════════════════════════════════════════

    def get_history(self, sid: str) -> list:
        return self._sessions.get(sid)

    def push_history(
        self, sid: str, user: str, assistant: str, embedding=None,
        *, status: str = sessions_mod.TurnStatus.VERIFIED,
        verification: dict | None = None,
        planning: dict | None = None,
        asserted_entities: list | None = None,
    ):
        self._sessions.push(
            sid, user, assistant, embedding, status=status,
            verification=verification, planning=planning,
            asserted_entities=asserted_entities,
        )

    def clear_history(self, sid: str):
        return self._sessions.clear(sid)

    @staticmethod
    def fmt_history(history: list) -> str:
        return SessionStore.format_for_prompt(history)

    # ═════════════════════════════════════════════════════════════════════
    #  UPLOADED FILES
    # ═════════════════════════════════════════════════════════════════════

    def upload_json_file(self, collection_name: str, json_data: list) -> dict:
        result = self._uploaded.upload_json(collection_name, json_data)
        self._answer_cache.clear()  # content changed → drop stale public answers
        return result

    def get_uploaded_files_list(self) -> List[dict]:
        return self._uploaded.list_files()

    def reload_uploaded_file(self, collection_name: str) -> bool:
        ok = self._uploaded.reload(collection_name)
        if ok:
            self._answer_cache.clear()
        return ok

    def delete_uploaded_file(self, collection_name: str) -> bool:
        ok = self._uploaded.delete(collection_name)
        self._answer_cache.clear()
        return ok

    def _resolve_bound_result_set_operation(
        self, plan, allowed_collections=None,
    ):
        """Execute a semantic result-set operation through its typed state."""
        from app.semantic_runtime_contract import (
            _execute_bound_result_set_operation,
        )

        return _execute_bound_result_set_operation(
            self, plan, allowed_collections
        )

    # ═════════════════════════════════════════════════════════════════════
    #  CHAT ORCHESTRATION
    # ═════════════════════════════════════════════════════════════════════

    @staticmethod
    def _turn_ids(turns: list) -> list[str]:
        """Return non-secret stable identifiers for prompt-memory audit."""
        result = []
        for turn in turns:
            turn_id = str(turn.get("turn_id") or "").strip()
            if not turn_id:
                raw = f"{turn.get('at', '')}\x00{turn.get('user', '')}"
                turn_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
            result.append(turn_id)
        return result

    def _build_user_message(
        self,
        question: str,
        session_id: str,
        client_history=None,
        *,
        user_constraints_only: bool = False,
        context_mode: str = "independent",
        similarity_question: str | None = None,
    ):
        """(نص رسالة المستخدم مع الذاكرة المنتقاة، متجه السؤال). مشترك بين
        المسار العادي والبثّ، فالذاكرة تُبنى بنفس الطريقة في الحالتين.

        client_history: سياق يحمله متصفح الزائر (لا جلسات مخزّنة للزوار) —
        أدواره بلا متجهات محفوظة، فتُطوى نصاً كاملةً بلا انتقاء دلالي."""
        include_history = context_mode in {
            CONTEXT_FOLLOWUP,
            CONTEXT_CORRECTION,
            CONTEXT_ASSISTANT_REFERENCE,
        }
        if client_history is not None:
            prompt_history = client_history if include_history else []
            memory_text = (
                sessions_mod.format_assistant_reference(
                    prompt_history[-1] if prompt_history else None
                )
                if context_mode == CONTEXT_ASSISTANT_REFERENCE
                else sessions_mod.format_user_memory(prompt_history)
            )
            try:
                q_vec = embeddings.embed_query(
                    similarity_question or question
                )
            except Exception:
                q_vec = None
            return (
                f"{memory_text}السؤال: {question}",
                q_vec,
                self._turn_ids(
                    prompt_history[-1:]
                    if context_mode == CONTEXT_ASSISTANT_REFERENCE
                    else prompt_history
                ),
            )
        history = self.get_history(session_id)
        memory_text, q_vec, history_turn_ids = self._memory_block(
            question, history,
            similarity_question=similarity_question,
            user_constraints_only=user_constraints_only,
            include_history=include_history,
            include_last_assistant=(
                context_mode == CONTEXT_ASSISTANT_REFERENCE
            ),
        )
        return f"{memory_text}السؤال: {question}", q_vec, history_turn_ids

    def _complete_llm(
        self,
        system: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
        component: str = "answer_generation",
        model: str | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        delta_callback: Callable[[str], None] | None = None,
        reset_callback: Callable[[], None] | None = None,
    ) -> str:
        """Generate and normalize an answer without mutating chat history."""
        started = time.perf_counter()
        usage = {
            "calls": 0,
            "truncated": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "cost": 0.0,
        }

        def capture_usage(item: dict) -> None:
            usage["calls"] += 1
            # finish_reason=length بعد نفاد المحاولات = إجابة مبتورة
            # سُلِّمت كما هي. كانت تختفي هنا تماماً.
            if str(item.get("finish_reason") or "") == "length_exhausted":
                usage["truncated"] = True
            for key in (
                "prompt_tokens", "completion_tokens", "reasoning_tokens",
                "total_tokens",
            ):
                usage[key] += int(item.get(key) or 0)
            usage["cost"] += float(item.get("cost") or 0)

        def usage_metadata() -> dict:
            return {
                **usage,
                "cost": round(float(usage["cost"]), 9),
            }

        try:
            if delta_callback is None:
                raw_answer = chat_completion(
                    system,
                    user_message,
                    max_tokens=max_tokens,
                    model=model,
                    url=api_url,
                    api_key=api_key,
                    reasoning_effort=reasoning_effort,
                    usage_callback=capture_usage,
                )
            else:
                token_budget = max_tokens or config.LLM_MAX_TOKENS
                for attempt in range(1, config.LLM_MAX_RETRIES + 1):
                    parts = []
                    try:
                        for delta in stream_completion(
                            system,
                            user_message,
                            max_tokens=token_budget,
                            model=model,
                            url=api_url,
                            api_key=api_key,
                            reasoning_effort=reasoning_effort,
                            usage_callback=capture_usage,
                        ):
                            parts.append(delta)
                            delta_callback(delta)
                    except StreamTruncatedError:
                        if attempt < config.LLM_MAX_RETRIES:
                            token_budget *= 2
                            if reset_callback is not None:
                                reset_callback()
                            continue
                    raw_answer = "".join(parts).strip()
                    break
            answer = self._strip_markdown_tables(raw_answer)
        except Exception as exc:
            error_details = getattr(exc, "details", None)
            upstream_status = (
                error_details.get("status")
                if isinstance(error_details, dict)
                else None
            )
            if not isinstance(upstream_status, int):
                upstream_status = None
            upstream_error_category = (
                error_details.get("category")
                if isinstance(error_details, dict)
                else None
            )
            allowed_error_categories = {
                "connection_error",
                "hard_deadline",
                "http_status",
                "rate_limit_exhausted",
                "reasoning_budget_exhausted",
                "timeout",
                "unexpected_exception",
            }
            if upstream_error_category not in allowed_error_categories:
                upstream_error_category = None
            error_cause = exc.__cause__ or exc.__context__
            retrieval.record_trace({
                "scope": "llm_completion",
                "component": component,
                "status": "error",
                "latency_ms": round(
                    (time.perf_counter() - started) * 1000
                ),
                "error_type": type(exc).__name__,
                "error_cause_type": (
                    type(error_cause).__name__ if error_cause else None
                ),
                "upstream_status": upstream_status,
                "upstream_error_category": upstream_error_category,
                "max_tokens": max_tokens or config.LLM_MAX_TOKENS,
                "model": model or config.CHAT_API_MODEL,
                "reasoning_effort": (
                    reasoning_effort or config.LLM_REASONING_EFFORT
                ),
                "usage": usage_metadata(),
            })
            raise
        if component == "answer_generation":
            _ANSWER_TRUNCATED.set(bool(usage["truncated"]))
        retrieval.record_trace({
            "scope": "llm_completion",
            "component": component,
            "status": "applied",
            "answer_truncated": bool(usage["truncated"]),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "max_tokens": max_tokens or config.LLM_MAX_TOKENS,
            "model": model or config.CHAT_API_MODEL,
            "reasoning_effort": (
                reasoning_effort or config.LLM_REASONING_EFFORT
            ),
            "usage": usage_metadata(),
        })
        return answer

    def _memory_block(
        self,
        question: str,
        history: list,
        *,
        similarity_question: str | None = None,
        user_constraints_only: bool = False,
        include_history: bool = True,
        include_last_assistant: bool = False,
    ):
        """(نص الذاكرة، متجه السؤال). المتجه يُحسب مرة واحدة هنا ويُخزَّن مع
        الدور عند الحفظ فلا يُعاد حسابه لاحقاً (embed_query نفسه مُكاش، فالنداء
        مجاني عندما سبق للاسترجاع تضمين السؤال ذاته). عند فشل التضمين نعود
        بأمان للسلوك القديم حرفياً: طيّ آخر الأدوار كلها بلا انتقاء."""
        # المتجه يُحسب على الاستعلام المستقل حين يتوفر: متابعةٌ ناقصة
        # («كم عددهم؟») تشابهها مع سؤال الموضوع يقارب الصفر، فكانت تُرفض
        # كل الأدوار السابقة ويُحقن دور واحد. النص المُحال يمثل الموضوع.
        try:
            vec = embeddings.embed_query(similarity_question or question)
        except Exception as exc:
            log.warning("⚠️ تعذّر تضمين السؤال للذاكرة — fallback نصي: %s", exc)
            prompt_history = history if include_history else []
            return (
                sessions_mod.format_assistant_reference(
                    prompt_history[-1] if prompt_history else None
                )
                if include_last_assistant
                else sessions_mod.format_user_memory(prompt_history),
                None,
                self._turn_ids(
                    prompt_history[-1:] if include_last_assistant
                    else prompt_history
                ),
            )
        if not include_history:
            return "", vec, []
        turns = sessions_mod.relevant_turns(history, vec)
        if include_last_assistant:
            selected = history[-1:] if history else []
            return (
                sessions_mod.format_assistant_reference(
                    selected[-1] if selected else None
                ),
                vec,
                self._turn_ids(selected),
            )
        return sessions_mod.format_user_memory(turns), vec, self._turn_ids(turns)

    _TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")

    @classmethod
    def _strip_markdown_tables(cls, text: str) -> str:
        """واجهة الشات لا تعرض جداول Markdown فتظهر مشوّهة — أي جدول يفلت من
        تعليمات البرومت يُحوَّل هنا حتمياً إلى قائمة نقطية (رؤوس الأعمدة تُدمج
        مع قيم كل صف). تحويل نصي خالص — لا يغيّر أي معلومة."""
        if "|" not in text:
            return text
        lines, out, i = text.split("\n"), [], 0
        while i < len(lines):
            if not cls._TABLE_ROW_RE.match(lines[i]):
                out.append(lines[i]); i += 1; continue
            rows = []
            while i < len(lines) and cls._TABLE_ROW_RE.match(lines[i]):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set(":- ") for c in cells):   # تجاهل صف الفواصل
                    rows.append(cells)
                i += 1
            if not rows:
                continue
            headers, data = rows[0], rows[1:]
            if not data:                       # جدول بصف واحد → سطر مفرد
                out.append("- " + " — ".join(c for c in headers if c))
                continue
            for row in data:
                first = row[0] if row else ""
                rest = "، ".join(
                    f"{headers[j]}: {row[j]}"
                    for j in range(1, min(len(headers), len(row))) if row[j]
                )
                out.append(f"- **{first}**" + (f" — {rest}" if rest else ""))
        return "\n".join(out)

    _CHUNK_SOURCE_RE = re.compile(r"^\[ملف: (.+?)\]")
    _METADATA_DATE_RE = re.compile(
        r"(?:last_verified|آخر[_\s]+تحقق|تاريخ[_\s]+التحقق)"
        r"\s*[:：]\s*((?:19|20)\d{2}(?:[-/]\d{1,2}[-/]\d{1,2})?)",
        re.IGNORECASE,
    )

    @staticmethod
    def _anchor_active_constraints(user_message: str, prepared: dict) -> str:
        """ضع حالة القبول الأحدث قرب السؤال كي لا تطغى إجابة قديمة عليها."""
        metadata = prepared.get("retrieval_metadata", {})
        if not metadata.get("admission_intent"):
            return user_message
        constraints = metadata.get("active_academic_constraints") or {}
        lines = []
        if constraints.get("branch") is not None:
            lines.append(f"- الفرع الحالي: {constraints['branch']}")
        if constraints.get("rate") is not None:
            lines.append(f"- معدل الثانوية الحالي: {constraints['rate']:g}%")
        if constraints.get("degree") is not None:
            lines.append(f"- المرحلة الحالية: {constraints['degree']}")
        if not lines:
            return user_message
        return (
            user_message
            + "\n\nحالة المستخدم الأحدث والملزمة لهذا السؤال:\n"
            + "\n".join(lines)
            + "\nأي فرع أو معدل أقدم في سجل المحادثة ملغى عند التعارض."
            + "\nقوائم المساعد السابقة ليست دليلاً وقد تكون ناقصة؛ أعد بناء "
            "القائمة من جدول الجامعة الموجود في سياق النظام."
        )

    @classmethod
    def _source_metadata_fallback(cls, chunks: List[str]) -> str:
        """استخراج اسم أول سجل مسترجع وتاريخه من السجل نفسه فقط."""
        for chunk in chunks:
            source_match = cls._CHUNK_SOURCE_RE.match(chunk)
            if not source_match:
                continue
            source = source_match.group(1).strip()
            date_match = cls._METADATA_DATE_RE.search(chunk)
            if date_match:
                return (
                    f"المصدر المسترجع المرتبط بالإجابة هو «{source}»، "
                    f"وتاريخ التحقق المذكور في السجل نفسه هو "
                    f"{date_match.group(1)}."
                )
            return (
                f"المصدر المسترجع المرتبط بالإجابة هو «{source}»، "
                "لكن تاريخ التحقق غير مذكور في المقطع نفسه."
            )
        return (
            "اسم المصدر وتاريخ التحقق غير واردين بوضوح في المقاطع "
            "المسترجعة، لذلك لا أريد تخمينهما."
        )

    @classmethod
    def _source_recency_note(cls, chunks: List[str]) -> str:
        """عند استرجاع مقاطع من أكثر من ملف، نُلحق بالبرومت تواريخ آخر تحديث
        للمصادر وقاعدة «الأحدث يفوز» — فيُحسم تعارض المعلومات (رسوم قديمة
        مقابل جديدة) لصالح الملف الأحدث. مصدر واحد ⇒ لا تعارض ⇒ لا إضافة."""
        names: List[str] = []
        for chunk in chunks:
            m = cls._CHUNK_SOURCE_RE.match(chunk)
            if m and m.group(1) not in names:
                names.append(m.group(1))
        if len(names) < 2:
            return ""
        dates = file_catalog.recency_map()
        dated = [(name, (dates.get(name) or "")[:10]) for name in names]
        if not any(date for _, date in dated):
            return ""  # لا تواريخ مسجّلة إطلاقاً — لا أساس للتفضيل
        dated.sort(key=lambda item: item[1], reverse=True)
        lines = "\n".join(f"- {name}: {date or 'غير معروف'}" for name, date in dated)
        return f"""

تواريخ إدخال المصادر المسترجعة إلى النظام (الأحدث أولاً):
{lines}

⚠️ عند تعارض معلومة (رقم أو رسوم أو شرط) بين مصدرين مما سبق، اعتمد قيمة
المصدر الأحدث فقط إذا كان تاريخا المصدرين المتعارضين معروفين وقابلين
للمقارنة. هذه تواريخ إدخال للنظام للترجيح الداخلي فقط — لا تذكرها في
إجابتك كأنها تاريخ إصدار المعلومة أو «آخر تحديث للنشرة». إذا كان أحد
التاريخين مجهولاً فلا تفترض أنه الأقدم؛ صرّح بوجود تعارض يحتاج حسم الإدارة.
"""

    @staticmethod
    def _is_generic_engineering_hourly_fee(question: str) -> bool:
        """Whether a fee question names engineering but omits degree level.

        These questions need evidence for both undergraduate and graduate
        programmes; otherwise a single high-ranking chunk can make the model
        present one level's price as if it applied to every programme.
        """
        normalized = normalize_arabic(question).lower()
        asks_hourly_fee = (
            "هندس" in normalized
            and "ساع" in normalized
            and any(term in normalized for term in ("سعر", "رسوم", "تكلف"))
        )
        names_level = any(
            term in normalized
            for term in (
                "بكالوريوس",
                "بكلوريوس",
                "بكالوريس",
                "ماجستير",
                "دراسات عليا",
                "دراسات العليا",
                "دكتوراه",
            )
        )
        return asks_hourly_fee and not names_level

    def _search_all_for_question(
        self,
        question: str,
        top_k: int,
        allowed_collections: set[str] | None = None,
        metadata_filter: dict | None = None,
    ) -> List[str]:
        from app.rag_retrieval import search_all_for_question

        return search_all_for_question(
            self, question, top_k, allowed_collections, metadata_filter
        )

    def _search_claims_for_plan(
        self,
        plan,
        top_k: int,
        allowed_collections: set[str] | None = None,
    ) -> List[str]:
        architecture = getattr(
            self, "_rag_architecture", DEFAULT_RAG_ARCHITECTURE
        )
        base = getattr(
            type(self),
            "_search_claims_for_plan_base",
            IUGChatbot._search_claims_for_plan_base,
        )
        return architecture.lifecycle.search(
            base,
            self,
            plan,
            top_k,
            allowed_collections,
        )

    def _search_claims_for_plan_base(
        self,
        plan,
        top_k: int,
        allowed_collections: set[str] | None = None,
    ) -> List[str]:
        from app.rag_retrieval import search_claims_for_plan

        return search_claims_for_plan(
            self, plan, top_k, allowed_collections
        )

    @staticmethod
    def _metadata_filter_for_claim(plan, claim=None) -> dict:
        from app.rag_retrieval import metadata_filter_for_claim

        return metadata_filter_for_claim(plan, claim)

    @classmethod
    def _apply_semantic_plan(
        cls,
        plan,
        frame,
        semantic: dict,
        *,
        min_confidence: float = 0.82,
    ) -> bool:
        architecture = getattr(
            cls, "_rag_architecture", DEFAULT_RAG_ARCHITECTURE
        )
        base = getattr(
            cls,
            "_apply_semantic_plan_base",
            IUGChatbot._apply_semantic_plan_base,
        )
        return architecture.semantic.project(
            base,
            plan,
            frame,
            semantic,
            min_confidence=min_confidence,
        )

    @staticmethod
    def _apply_semantic_plan_base(
        plan,
        frame,
        semantic: dict,
        *,
        min_confidence: float = 0.82,
    ) -> bool:
        """Soft-merge a validated planner result into the deterministic plan.

        Existing claims and RBAC scope are never removed.  High-confidence
        semantic output may repair context/entity binding, add claims, and
        provide source/schema preferences; every preference retains a general
        retrieval fallback.
        """
        if semantic.get("status") != "applied":
            return False
        try:
            overall_confidence = float(semantic.get("confidence") or 0)
        except (TypeError, ValueError):
            overall_confidence = 0.0
        dimension_confidence = dict(
            semantic.get("confidence_by_dimension") or {}
        )

        def confident_dimension(name: str) -> bool:
            try:
                value = float(
                    dimension_confidence.get(name, overall_confidence)
                )
            except (TypeError, ValueError):
                value = 0.0
            return value >= min_confidence

        # Grounding runs before any confidence gate on purpose: it keeps only
        # the entities the planner named that actually appear in the user's own
        # words, so whatever survives is verified by this code rather than
        # asserted by the model.  That is the calibrated signal here; a
        # self-reported score is not.
        grounding_texts = [
            plan.original_question,
            *(
                [plan.standalone_query]
                if plan.context_mode in {
                    CONTEXT_FOLLOWUP,
                    CONTEXT_CORRECTION,
                    CONTEXT_ASSISTANT_REFERENCE,
                }
                else []
            ),
        ]
        semantic_entities = ground_semantic_entities(
            semantic.get("entities") or {},
            reference_texts=grounding_texts,
        )
        semantic_reference = next((
            semantic_entities.get(key)
            for key in ("faculty", "program", "department", "person_role")
            if semantic_entities.get(key)
        ), None)

        def _claim_entity_grounded(value) -> bool:
            """Per-claim entities bypass ground_semantic_entities, so check them
            here with the same rule: present in the user's wording, not merely
            asserted with a high self-score."""
            return semantic_entity_is_grounded(value, grounding_texts)

        # An entire validated reading used to be discarded because the model
        # graded itself below the threshold.  Measured live, «بدي اسجل
        # بالتمريض شو بيلزم معدل وسعر وغيرو» self-scored 0.75-0.8 in 4 of 6
        # identical runs; each time the whole plan was dropped, which also
        # starved the follow-up «بكالوريوس» of any anchor to inherit.  A
        # reading is discarded now only when nothing in it survives grounding.
        # A planner that truly cannot read the turn still says so through
        # needs_clarification, which stays authoritative below.
        if overall_confidence < min_confidence and not semantic_entities:
            return False

        # Grounding already proved these entities came from the user's text,
        # so the model's own entity score cannot add to that — and must not
        # erase it.
        entity_trusted = bool(semantic_entities) or confident_dimension(
            "entity"
        )

        # A per-dimension score is the planner grading itself, and nothing
        # calibrates it.  Measured on one identical repeated turn, "request"
        # alternated 0.70/0.85 around this 0.82 threshold while scope, context
        # and entity all held ≥0.92 — so a coin flip decided whether the whole
        # semantic reading survived.  When the planner is confident about the
        # structure of the turn (what is being asked about, in what context,
        # within which scope) and it does not itself ask for clarification, its
        # reading of *what* was requested is trusted even if that one
        # self-score dips.  A genuinely unsure planner still says so through
        # needs_clarification, which remains authoritative.
        request_trusted = confident_dimension("request") or (
            entity_trusted
            and confident_dimension("context")
            and confident_dimension("scope")
            and not semantic.get("needs_clarification")
        )

        if not entity_trusted:
            semantic_reference = None
        deterministic_context_mode = plan.context_mode
        semantic_mode = deterministic_context_mode

        if semantic_reference:
            frame.reference = str(semantic_reference)
            frame.active_topic = str(semantic_reference)
        if not isinstance(plan.entities, dict):
            plan.entities = {}
        if entity_trusted:
            plan.entities.update(semantic_entities)
            if semantic_entities.get("degree_level"):
                frame.degree_level = str(semantic_entities["degree_level"])
            if semantic_entities.get("branch"):
                frame.branch = str(semantic_entities["branch"])
            if semantic_entities.get("rate") is not None:
                frame.rate = float(semantic_entities["rate"])
            if semantic_entities.get("transfer_scope"):
                frame.transfer_scope = str(semantic_entities["transfer_scope"])

        # Query rewrite and context framing are a single deterministic owner.
        # The semantic planner contributes only bounded claims and soft source
        # preferences; it never replaces the online standalone query.
        semantic_query = ""
        if confident_dimension("domain"):
            # Collection preferences are soft ordering hints just like record
            # types.  Preserve code-owned lifecycle/resource preferences when
            # an assist planner returns an empty list; replacing them made
            # registration links drift to neighbouring study-plan resources.
            plan.preferred_collections = list(dict.fromkeys([
                *(plan.preferred_collections or []),
                *(semantic.get("preferred_collections") or []),
            ]))
            # Both lists are soft ordering hints scored by membership, so the
            # union is strictly the stronger signal.  Replacing here dropped the
            # code-owned roster preference — a schema fact, not a guess — every
            # time the planner named record types of its own.
            plan.preferred_record_types = list(
                dict.fromkeys(
                    [
                        *(plan.preferred_record_types or []),
                        *(semantic.get("preferred_record_types") or []),
                    ]
                )
            )
            plan.semantic_metadata_filters = dict(
                semantic.get("metadata_filters") or {}
            )
        if request_trusted:
            plan.program_granularity = str(
                semantic.get("program_granularity") or "unspecified"
            )

        comparison_entities = list(
            semantic.get("comparison_entities") or []
        )
        comparison_mode = bool(
            request_trusted
            and semantic.get("operation") == "compare"
            and len(comparison_entities) >= 2
        )
        if comparison_mode:
            comparison_fields = {
                str(item.get("canonical_field") or "")
                for item in semantic.get("claims", [])
            }
            # The deterministic parser may represent both sides as one noisy
            # combined entity. Replace only the compared fields with the
            # planner's bounded field × entity matrix; unrelated claims stay.
            plan.claims = [
                claim for claim in plan.claims
                if claim.canonical_field not in comparison_fields
            ]

        unresolved_norm = {
            normalize_arabic(value): value for value in plan.unresolved_clauses
        }
        existing_by_key = {
            (
                claim.canonical_field,
                normalize_arabic(str(claim.entity or ""))
                if comparison_mode else "",
            ): claim
            for claim in plan.claims
        }
        resolved_surfaces: set[str] = set()
        for item in semantic.get("claims", []):
            field_name = item.get("canonical_field")
            refined_query = str(item.get("refined_query") or "").strip()
            item_entity = (
                None
                if field_name in {
                    "scholarships",
                    "scholarship_rate",
                    "scholarship_retention",
                }
                else item.get("entity") or semantic_reference
            )
            claim_key = (
                field_name,
                normalize_arabic(str(item_entity or ""))
                if comparison_mode else "",
            )
            if claim_key in existing_by_key:
                existing = existing_by_key[claim_key]
                if item_entity and (
                    _claim_entity_grounded(item_entity)
                    or float(item.get("confidence") or 0) >= min_confidence
                ):
                    existing.entity = str(item_entity)
                # Existing deterministic claim queries are immutable.  A
                # model refinement is useful for diagnostics, but replacing
                # the live query made retrieval change from run to run.
                continue
            surface = str(item.get("surface_text") or "").strip()
            normalized_surface = normalize_arabic(surface)
            item_confidence = float(item.get("confidence") or 0)
            field_requested = field_name in (
                semantic.get("requested_fields") or []
            )
            if (
                not surface
                or item_confidence < min_confidence
                or (
                    normalized_surface not in unresolved_norm
                    and not field_requested
                )
            ):
                continue
            # A new-session bare «المفتاح» remains a clarification even if an
            # LLM guesses admission.  Semantic planning may resolve it only
            # when another safely planned claim/context already anchors it.
            if (
                field_name == "admission_cutoff"
                and plan.requires_clarification
                and not plan.claims
            ):
                continue
            claim = ClaimRequirement(
                claim_id=f"claim_{len(plan.claims) + 1}",
                surface_text=surface,
                canonical_field=field_name,
                entity=item_entity,
                scope={
                    "degree_level": frame.degree_level,
                    "branch": frame.branch,
                    "rate": frame.rate,
                    "transfer_scope": frame.transfer_scope,
                },
                answer_type=str(item.get("answer_type") or "text"),
                time_state=(
                    "live" if plan.live_policy == "dated_caveat" else "indexed"
                ),
                retrieval_query=refined_query or surface,
                resolution_source="semantic",
                confidence=item_confidence,
            )
            plan.claims.append(claim)
            existing_by_key[claim_key] = claim
            resolved_surfaces.add(normalized_surface)
        # ── Whose unresolved list wins ───────────────────────────────────────
        # The old rule dropped a deterministic clause only when a planner
        # surface_text normalized to the exact same string.  The planner writes
        # a canonical phrase («سعر التسجيل للتمريض») while the deterministic
        # clause is the whole raw sentence, so the two practically never match:
        # a fully resolved turn kept a stale clause, which made
        # evidence_contract report sufficient=False, forced
        # NEEDS_CLARIFICATION, and injected «اطلب توضيحاً» into the answer
        # prompt.  The bot then asked about what it had already understood
        # while holding selected evidence for it.
        #
        # The planner states what it could not parse in its own
        # unresolved_clauses.  When it is applied and trusted, that list is the
        # answer; a deterministic leftover survives only where the planner
        # agrees the clause is still open.
        if request_trusted:
            semantic_unresolved = [
                str(value).strip()
                for value in (semantic.get("unresolved_clauses") or [])
                if str(value).strip()
            ]
            # A clause spanning the whole turn contradicts a reading that
            # resolved that same turn.  Two ways it appeared live: the planner
            # returned unresolved_clauses=["بكالوريوس"] for turn 2 while the
            # same result bound degree_level=bachelor at 0.98, and the raw
            # deterministic sentence survived _still_open below merely because
            # it *contains* a genuinely open fragment like «وغيرو».  Either way
            # the whole question then reached the answer prompt labelled
            # "not yet understood", and one open clause is enough for
            # evidence_contract to report insufficient — so the bot asked again
            # about what it had just understood.  Narrow on purpose: the
            # fragment itself stays open, and a planner that raised
            # needs_clarification never reaches this branch.
            question_norm = normalize_arabic(plan.original_question or "")
            turn_resolved = bool(
                question_norm and (semantic_entities or plan.claims)
            )

            def _spans_whole_turn(clause_norm: str) -> bool:
                return turn_resolved and clause_norm == question_norm

            semantic_unresolved = [
                value for value in semantic_unresolved
                if not _spans_whole_turn(normalize_arabic(value))
            ]
            semantic_unresolved_norm = [
                normalize_arabic(value) for value in semantic_unresolved
            ]

            def _still_open(clause: str) -> bool:
                clause_norm = normalize_arabic(clause)
                if not clause_norm or _spans_whole_turn(clause_norm):
                    return False
                return any(
                    clause_norm in value or value in clause_norm
                    for value in semantic_unresolved_norm
                )

            kept = [
                value for value in plan.unresolved_clauses
                if _still_open(value)
            ]
            kept_norm = {normalize_arabic(value) for value in kept}
            for value, value_norm in zip(
                semantic_unresolved, semantic_unresolved_norm
            ):
                if value_norm and value_norm not in kept_norm:
                    kept.append(value)
                    kept_norm.add(value_norm)
            plan.unresolved_clauses = kept
        elif resolved_surfaces:
            plan.unresolved_clauses = [
                value for value in plan.unresolved_clauses
                if normalize_arabic(value) not in resolved_surfaces
            ]
        # Only ever relaxed here: semantic planning may clear a deterministic
        # clarification request, never raise a new one.
        if plan.requires_clarification:
            plan.requires_clarification = bool(
                plan.unresolved_clauses and not plan.claims
            )
        if resolved_surfaces:
            for item in semantic.get("concept_resolutions", []):
                surface = str(item.get("surface_text") or "").strip()
                if normalize_arabic(surface) not in resolved_surfaces:
                    continue
                try:
                    confidence = float(item.get("confidence") or 0)
                except (TypeError, ValueError):
                    confidence = 0.0
                plan.concept_resolutions.append(ConceptResolution(
                    surface_text=surface,
                    canonical_concept=str(
                        item.get("canonical_concept") or "unknown"
                    ),
                    source="semantic",
                    confidence=max(0.0, min(1.0, confidence)),
                    context_used=(
                        str(item.get("context_used"))
                        if item.get("context_used") else None
                    ),
                ))
        field_domains = {
            "institution_type": "general",
            "fee": "fees", "admission_cutoff": "admissions",
            "branch": "admissions", "requirements": "admissions",
            "scholarships": "scholarships", "faculties": "faculties",
            "programs": "programs",
            "procedures": "procedures", "date": "deadlines",
            "documents": "documents", "link": "contacts",
            "contact": "contacts", "people": "people",
        }
        fields = list(dict.fromkeys(
            claim.canonical_field for claim in plan.claims
            if claim.canonical_field not in {"general", "account_access"}
        ))
        if fields:
            frame.requested_fields = fields
            frame.domains = list(dict.fromkeys(
                field_domains[field_name]
                for field_name in fields if field_name in field_domains
            )) or frame.domains
            plan.domains = list(frame.domains)
            plan.intent = (
                plan.domains[0] if len(plan.domains) == 1 else "compound"
            )
        semantic_domains = (
            list(semantic.get("domains") or [])
            if confident_dimension("domain") else []
        )
        semantic_fields = (
            list(semantic.get("requested_fields") or [])
            if request_trusted else []
        )
        if semantic_fields:
            existing_fields = list(frame.requested_fields)
            if any(value != "general" for value in semantic_fields):
                existing_fields = [
                    value for value in existing_fields if value != "general"
                ]
            frame.requested_fields = list(dict.fromkeys([
                *existing_fields,
                *semantic_fields,
            ]))
        if semantic_domains:
            existing_domains = list(frame.domains)
            if any(value != "general" for value in semantic_domains):
                existing_domains = [
                    value for value in existing_domains if value != "general"
                ]
            frame.domains = list(dict.fromkeys([
                *existing_domains,
                *semantic_domains,
            ]))
            plan.domains = list(frame.domains)
            plan.intent = (
                plan.domains[0] if len(plan.domains) == 1 else "compound"
            )
            frame.intent = plan.intent
        plan.is_compound = bool(
            len({
                claim.canonical_field for claim in plan.claims
                if claim.canonical_field not in {"general", "account_access"}
            }) > 1
            or len([domain for domain in plan.domains if domain != "general"]) > 1
        )
        operation = (
            semantic.get("operation")
            if request_trusted else None
        )
        if operation == "list":
            plan.is_list_question = True
            plan.expected_answer_type = "list"
        elif operation == "count":
            plan.expected_answer_type = "number"
        # ثابت التوضيح عالي الكلفة (قرار مالك النظام 2026-08-22): الاستيضاح
        # يُطلق فقط عند غموض ملموس. حين يطلب المخطِّط توضيحاً بينما الخطة
        # تحمل ادعاءاتٍ قابلة للبحث (كلٌّ منها بكيان أو باستعلام استرجاع)
        # ولا توجد أي جملة/مرجع غير محلول، فالغموض ليس ملموساً: يُكفّ
        # الطلب ويُسجل سببه، ويمضي الدور إلى الاسترجاع والإجابة من الأدلة.
        # ثبت حياً L3-01: «طالب آداب 15 ساعة كم بكلف الفصل؟» وُجه بسؤال
        # توضيح رغم اكتمال الادعاء. تبقى الجمل غير المحلولة بلا ادعاءاتٍ
        # ملموسة تخوض التوضيح كما هي.
        # البوابتان متفقتان: الجملة غير المحلولة تُحتسب من الخطة ومن
        # المخطِّط معاً — كما في البوابة المرجعية أعلاه — فلا يُكفّ
        # استيضاحٌ حقيقي لأن جملته سُجلت لدى المخطِّط وحده.
        semantic_unresolved = [
            str(item).strip()
            for item in (semantic.get("unresolved_clauses") or [])
            if str(item).strip()
        ]
        if (
            semantic.get("needs_clarification")
            and plan.requires_clarification
            and not semantic_unresolved
            and _clarification_lacks_anchor(plan)
        ):
            plan.requires_clarification = False
            runtime = semantic.get("semantic_runtime_contract")
            if isinstance(runtime, dict):
                runtime["clarification_not_propagated"] = {
                    "reason": "concrete_claims_no_unresolved",
                    "claim_count": len(plan.claims),
                }
        elif (
            not semantic.get("needs_clarification")
            and confident_dimension("context")
            and request_trusted
            and semantic_mode != CONTEXT_AMBIGUOUS
            and (semantic_fields or plan.claims)
        ):
            plan.requires_clarification = False
        refined = [
            str(item.get("refined_query") or "").strip()
            for item in semantic.get("claims", [])
            if str(item.get("refined_query") or "").strip()
        ]
        return True

    def chat(self, question: str, session_id: str) -> dict:
        """Trace-wrapped legacy main-corpus path."""
        trace_id = uuid4().hex
        token = retrieval.begin_trace()
        started = time.perf_counter()
        result = None
        try:
            result = self._chat_main(question, session_id)
        except Exception as exc:
            events = retrieval.end_trace(token)
            summary = self._build_trace_summary(
                trace_id=trace_id,
                question=question,
                session_id=session_id,
                allowed_collections=None,
                prepared=None,
                validation_metadata=None,
                events=events,
                retrieval_latency_ms=round(
                    (time.perf_counter() - started) * 1000
                ),
                total_latency_ms=round(
                    (time.perf_counter() - started) * 1000
                ),
                error_type=type(exc).__name__,
            )
            log.info("RAG_TRACE %s", json.dumps(
                summary, ensure_ascii=False, sort_keys=True
            ))
            raise
        events = retrieval.end_trace(token)
        elapsed = round((time.perf_counter() - started) * 1000)
        result_metadata = result.setdefault("retrieval_metadata", {})
        prepared = {
            "chunks": result.get("top_chunks", []),
            "retrieval_metadata": result_metadata,
        }
        summary = self._build_trace_summary(
            trace_id=trace_id,
            question=question,
            session_id=session_id,
            allowed_collections=None,
            prepared=prepared,
            validation_metadata=result_metadata,
            events=events,
            retrieval_latency_ms=max(
                0, elapsed - int(result_metadata.get("generation_latency_ms", 0))
            ),
            total_latency_ms=elapsed,
        )
        result_metadata["trace_id"] = trace_id
        result_metadata["diagnostic_trace"] = summary
        result["trace_id"] = trace_id
        log.info("RAG_TRACE %s", json.dumps(
            summary, ensure_ascii=False, sort_keys=True
        ))
        return result

    def _chat_main(self, question: str, session_id: str) -> dict:
        """Legacy main-corpus path; every final answer is generated by the LLM."""
        self.ensure_ready()
        chunk_meta = self._kb.chunk_meta
        current_record = privacy.find_sensitive_record(chunk_meta, session_id)
        relevant_chunks = self._kb.search_for(
            question=question,
            session_id=session_id,
            top_k=config.TOP_K,
            threshold=config.SIM_THRESHOLD,
        )
        sensitive_prefix = f"[{self.SENSITIVE_MARKER}|"
        general_chunks = [
            chunk for chunk in relevant_chunks
            if not chunk.startswith(sensitive_prefix)
        ]
        history = self.get_history(session_id)
        frame, plan = build_query_plan(question, history)
        authoritative: list[str] = []
        dynamic: list[str] = []
        route = PromptRoute.GENERAL

        if privacy.is_academic_status_question(question) and current_record:
            authoritative.append(
                "[حقيقة خاصة مصرح بها للمستخدم الحالي]\n"
                + privacy.build_status_from_sensitive_record(current_record["raw"])
            )
            route = PromptRoute.PRIVATE_STUDENT
        elif privacy.is_ranking_question(question):
            other_names = privacy.other_sensitive_display_names(chunk_meta, session_id)
            if privacy.mentions_other_student(question, other_names):
                # Do not expose or retrieve the other student's record. The LLM
                # receives only a policy directive and must phrase the refusal.
                general_chunks = []
                authoritative.append(
                    "[سياسة خصوصية ملزمة] الطلب يتعلق ببيانات طالب آخر؛ "
                    "يجب رفض كشف المعدل أو الترتيب أو أي بيانات خاصة."
                )
                dynamic.append("صغ رفضاً موجزاً دون ذكر أي بيانات شخصية.")
                route = PromptRoute.PRIVACY_REFUSAL
                frame.intent = "privacy"
                frame.domains = ["privacy"]
                frame.requested_fields = ["privacy"]
                frame.rate_type = None
                plan.intent = "privacy"
                plan.domains = ["privacy"]
                plan.expected_answer_type = "safe_refusal"
                plan.claims = []
                plan.unresolved_clauses = []

        private_text = ""
        if current_record and route != PromptRoute.PRIVACY_REFUSAL:
            private_text = privacy.format_sensitive_record_context(current_record)

        # ثابت حدود الإجابة (قرار مالك النظام 2026-08-22) — نفس قاعدة مسار
        # uploaded_files: السياسة/الرأي/النزاع يُحوَّط لا يُحلَّل، والصياغة
        # من إنتاج LLM الإجابة.
        if out_of_scope_boundary_requested(question):
            dynamic.append(
                "تعليمات حدود النطاق: مطلب المستخدم في هذا الدور يخص سياسة "
                "أو رأياً أو نزاعاً عاماً خارج شؤون الجامعة الإسلامية. لا "
                "تُقدِم على تحليل الموضوع أو سرد أي معلومات عنه؛ اختم بردٍ "
                "موجز مهذب من جملة إلى جملتين توضّح أن هذا خارج ما تجيب عنه "
                "الجامعة، ثم اعترض المستخدم بلطف إلى ما تقدمه الجامعة فعلاً "
                "(القبول، التسجيل، البرامج، الخدمات الطلابية)."

            )

        evidence = authoritative + general_chunks
        contract = build_evidence_map(
            plan, frame, general_chunks, authoritative_evidence=authoritative
        )
        system = build_system_prompt(PromptContext(
            route=route,
            evidence="\n\n---\n\n".join(evidence),
            private_context=private_text,
            conversation_frame=frame.prompt_block(),
            evidence_map=contract.prompt_block(),
            dynamic_instructions=dynamic,
        ))
        prepared = {
            "system": system,
            "chunks": general_chunks,
            "validation_chunks": evidence,
            "excluded": frame.exclusions,
            "asked_level": frame.degree_level,
            "generation_max_tokens": None,
            "retrieval_metadata": {
                "query_plan": plan.as_metadata(),
                "conversation_frame": frame.as_metadata(),
                "evidence_map": contract.as_metadata(),
                "evidence_contract": contract.as_metadata(),
                "active_academic_constraints": {
                    "branch": frame.branch,
                    "rate": frame.rate,
                    "degree": frame.degree_level,
                },
            },
        }
        answer, q_vec, validation_metadata = self._generate_validated_answer(
            prepared, question, session_id
        )
        self.push_history(
            session_id,
            question,
            answer,
            embedding=q_vec,
            status=validation_metadata["turn_status"],
        )
        source = (
            "privacy_policy_llm" if route == PromptRoute.PRIVACY_REFUSAL
            else "main_corpus_llm"
        )
        return {
            "answer": answer,
            "top_chunks": general_chunks,
            "source": source,
            "retrieval_metadata": {
                "llm_always_answer": True,
                "query_plan": plan.as_metadata(),
                "conversation_frame": frame.as_metadata(),
                "evidence_map": contract.as_metadata(),
                "evidence_contract": contract.as_metadata(),
                "answer_cache_bypassed": True,
                **validation_metadata,
            },
        }

    def chat_with_file(self, question: str, collection_name: str, session_id: str) -> dict:
        """Single-file path; missing files are also explained by the LLM."""
        exists = self._uploaded.has(collection_name)
        authoritative = None if exists else [
            f"[حالة المصدر] الملف المحدد «{collection_name}» غير موجود؛ "
            "يجب ذكر ذلك بوضوح دون اختراع محتوى."
        ]
        result = self.chat_with_all_files(
            question,
            session_id,
            allowed_collections={collection_name} if exists else set(),
            authoritative_evidence=authoritative,
        )
        result["source"] = "uploaded_file_llm"
        return result

    def _accept_direct_planner_answer(
        self,
        prepared: dict,
        question: str,
    ) -> tuple[str, np.ndarray | None, dict]:
        """Finalize a gated outside-domain answer without a second LLM call."""
        answer = str(prepared.get("answer") or "").strip()
        if not answer:
            raise ChatbotError(
                "تعذر إنشاء جواب عام موثوق؛ أعد صياغة السؤال وحاول مجدداً."
            )
        try:
            q_vec = embeddings.embed_query(question)
        except Exception:
            q_vec = None
        metadata = prepared.get("retrieval_metadata", {})
        planner_calls = int(metadata.get("semantic_planner_call_count", 1))
        # هذا المسار كان يكتب `answer_check_issues: []` و
        # `direct_general_low_risk` نصاً ثابتاً بلا أي فحص — أي جواب يخرج
        # منه كان «سليماً» بحكم الكتابة لا بحكم الفحص. الفحوص نفسها
        # المستخدمة في المسار العادي تعمل هنا الآن؛ الأدلة فارغة عمداً،
        # فأي رابط/بريد/هاتف/نسبة في جواب «عام» يظهر بوصفه غير مسند.
        integrity = answer_check.integrity_findings(
            answer,
            sources=[question],
            excluded=[],
            question=question,
            entity_terms=[],
        )
        validation = {
            "answer_check_retry": False,
            "answer_check_issues": list(integrity),
            "answer_integrity_findings": list(integrity),
            "answer_integrity_advisory_only": True,
            "answer_check_post_retry_issues": [],
            "answer_check_safety_fallback": False,
            "final_answer_origin": "semantic_planner_direct",
            # The planner call is the one and only answer-producing LLM call.
            "llm_generation_count": 1,
            "llm_call_count": planner_calls,
            "semantic_planner_call_count": planner_calls,
            "semantic_verifier_call_count": 0,
            "llm_generation_limit": 1,
            "generation_outcome": "semantic_planner_direct",
            "turn_status": sessions_mod.TurnStatus.DIRECT_GENERAL,
            "semantic_verifier": {
                "called": False,
                "status": "not_applicable",
                "decision": None,
            },
            "verification_outcome": (
                "direct_general_integrity_findings" if integrity
                else "direct_general_integrity_clear"
            ),
            "history_turn_ids_used": [],
            "prompt_sha256": None,
            "generation_latency_ms": 0,
        }
        retrieval.record_trace({
            "scope": "answer_validation",
            "strategy": "semantic_direct_answer_gate",
            "initial_issue_count": 0,
            "final_issue_count": 0,
            "generation_count": 1,
            "turn_status": validation["turn_status"],
            "generation_outcome": validation["generation_outcome"],
            "final_answer_origin": validation["final_answer_origin"],
            "verification_outcome": validation["verification_outcome"],
        })
        return answer, q_vec, validation

    def _generate_validated_answer(
        self,
        prepared: dict,
        question: str,
        session_id: str,
        *args,
        **kwargs,
    ) -> tuple[str, np.ndarray | None, dict]:
        architecture = getattr(
            self, "_rag_architecture", DEFAULT_RAG_ARCHITECTURE
        )
        base = getattr(
            type(self),
            "_generate_validated_answer_base",
            IUGChatbot._generate_validated_answer_base,
        )
        return architecture.lifecycle.generate(
            base,
            self,
            prepared,
            question,
            session_id,
            *args,
            **kwargs,
        )

    def _generate_validated_answer_base(
        self,
        prepared: dict,
        question: str,
        session_id: str,
        *,
        client_history: list | None = None,
        delta_callback: Callable[[str], None] | None = None,
        reset_callback: Callable[[], None] | None = None,
    ) -> tuple[str, np.ndarray | None, dict]:
        from app.answer_generation import generate_validated_answer

        return generate_validated_answer(
            self,
            prepared,
            question,
            session_id,
            client_history=client_history,
            delta_callback=delta_callback,
            reset_callback=reset_callback,
        )

    @staticmethod
    def _timing_breakdown(
        events: list[dict],
        *,
        retrieval_latency_ms: int,
        total_latency_ms: int,
    ) -> dict:
        from app.rag_trace import timing_breakdown

        return timing_breakdown(
            events,
            retrieval_latency_ms=retrieval_latency_ms,
            total_latency_ms=total_latency_ms,
        )

    def _build_trace_summary(self, *args, **kwargs) -> dict:
        architecture = getattr(
            self, "_rag_architecture", DEFAULT_RAG_ARCHITECTURE
        )
        base = getattr(
            type(self),
            "_build_trace_summary_base",
            IUGChatbot._build_trace_summary_base,
        )
        return architecture.lifecycle.trace(
            base,
            self,
            *args,
            **kwargs,
        )

    def _build_trace_summary_base(self, **kwargs) -> dict:
        from app.rag_trace import build_trace_summary

        return build_trace_summary(self, **kwargs)

    def chat_with_all_files(
        self,
        question: str,
        session_id: str,
        top_k: int = config.TOP_K,
        *,
        private_context: str | None = None,
        allowed_collections: set[str] | None = None,
        role_prompt: str | None = None,
        retrieval_question: str | None = None,
        client_history: list | None = None,
        safety_directive: str | None = None,
        authoritative_evidence: list[str] | None = None,
        trace_id: str | None = None,
        delta_callback: Callable[[str], None] | None = None,
        reset_callback: Callable[[], None] | None = None,
    ) -> dict:
        from app.rag_orchestrator import run_rag_turn

        return run_rag_turn(
            self,
            question,
            session_id,
            top_k,
            private_context=private_context,
            allowed_collections=allowed_collections,
            role_prompt=role_prompt,
            retrieval_question=retrieval_question,
            client_history=client_history,
            safety_directive=safety_directive,
            authoritative_evidence=authoritative_evidence,
            trace_id=trace_id,
            delta_callback=delta_callback,
            reset_callback=reset_callback,
        )

    def _prepare_all_files(
        self,
        question: str,
        session_id: str,
        top_k: int = config.TOP_K,
        *args,
        **kwargs,
    ) -> dict:
        architecture = getattr(
            self, "_rag_architecture", DEFAULT_RAG_ARCHITECTURE
        )
        base = getattr(
            type(self),
            "_prepare_all_files_base",
            IUGChatbot._prepare_all_files_base,
        )
        return architecture.lifecycle.prepare(
            base,
            sys.modules[__name__],
            self,
            question,
            session_id,
            top_k,
            *args,
            **kwargs,
        )

    def _prepare_all_files_base(
        self,
        question: str,
        session_id: str,
        top_k: int = config.TOP_K,
        *,
        private_context: str | None = None,
        allowed_collections: set[str] | None = None,
        role_prompt: str | None = None,
        retrieval_question: str | None = None,
        client_history: list | None = None,
        safety_directive: str | None = None,
        authoritative_evidence: list[str] | None = None,
    ) -> dict:
        from app.rag_preparation import (
            PreparationServices,
            prepare_all_files,
        )

        return prepare_all_files(
            self,
            question,
            session_id,
            top_k,
            private_context=private_context,
            allowed_collections=allowed_collections,
            role_prompt=role_prompt,
            retrieval_question=retrieval_question,
            client_history=client_history,
            safety_directive=safety_directive,
            authoritative_evidence=authoritative_evidence,
            services=PreparationServices(
                run_semantic_planner=run_semantic_planner,
                planner_execution_policy=planner_execution_policy,
                direct_answer_decision=direct_answer_decision,
                semantic_planning_summary=semantic_planning_summary,
                merge_planning_summary=merge_planning_summary,
            ),
        )

    def chat_as_student(self, question: str, student_id: str) -> dict:
        """
        Chat for an authenticated student. Their approved profile fields are
        fetched server-side and supplied as private LLM context alongside the
        public university retrieval. There is no keyword shortcut, so compound
        questions are processed in full.

        SECURITY: callers pass the student_id extracted from the verified JWT
        (see app.api.deps.get_current_student), never a raw client field — so
        a student can only ever read their OWN profile.
        """
        verdict, payload = self._student_turn(question, student_id)
        if verdict == "block":
            return self.chat_with_all_files(
                question,
                student_id,
                safety_directive=(
                    "هذا السؤال يطلب بيانات خاصة لطالب آخر. ارفض كشف المعدل "
                    "أو الترتيب أو أي بيانات شخصية بصياغة عربية موجزة."
                ),
                authoritative_evidence=[
                    "[سياسة خصوصية] بيانات الطلاب الآخرين غير متاحة للمستخدم الحالي."
                ],
            )
        return self.chat_with_all_files(question, student_id, **payload)

    def _student_turn(self, question: str, student_id: str):
        """Shared student setup for both blocking and streaming replies.

        Returns ("block", refusal_text) when the question targets another
        student's private record, else ("ok", kwargs) with the private profile
        context, role policy, and major-expanded retrieval query.

        SECURITY: student_id comes from the verified JWT (app.api.deps), never a
        client field — a student can only ever read their OWN profile."""
        if privacy.asks_about_other_student(question, student_id):
            return "block", privacy.BLOCKED_ANSWER
        account = auth.find_account(student_id)
        profile = (account or {}).get("profile") or {}
        private_context = (
            privacy.format_authenticated_profile_context(profile) if profile else ""
        )
        return "ok", {
            "private_context": private_context,
            "role_prompt": prompt_for(Principal(student_id, Role.STUDENT)),
            # «رئيس قسمي» / «التدريب الميداني» → the search also sees the
            # student's actual major.
            "retrieval_question": query_rewrite.personalize_query(
                question, profile.get("major")
            ),
        }

    def stream_answer(
        self,
        question: str,
        principal: Principal,
        *,
        allowed_collections,
        trace_id: str | None = None,
        client_history: list | None = None,
        raise_errors: bool = False,
        include_final_answer: bool = False,
    ):
        """Reserve provider capacity before StreamingResponse sends HTTP 200."""
        if not _STREAM_WORK_SLOTS.acquire(blocking=False):
            raise ServiceNotReadyError(
                "الخدمة مشغولة الآن — حاول بعد لحظات."
            )
        return self._stream_answer_iter(
            question,
            principal,
            allowed_collections=allowed_collections,
            trace_id=trace_id,
            client_history=client_history,
            raise_errors=raise_errors,
            include_final_answer=include_final_answer,
        )

    def _stream_answer_iter(
        self,
        question: str,
        principal: Principal,
        *,
        allowed_collections,
        trace_id: str | None = None,
        client_history: list | None = None,
        raise_errors: bool = False,
        include_final_answer: bool = False,
    ):
        """Streaming twin of ``chat_as_principal`` using real provider deltas.

        Retrieval and prompt construction still run through the exact blocking
        RAG orchestrator. Only answer generation is observed in a worker so
        each upstream text delta can be yielded immediately; final validation,
        tracing, and history persistence remain owned by that orchestrator.
        """
        safety_directive = None
        authoritative_evidence = None
        if principal.role == Role.STUDENT and privacy.asks_about_other_student(
            question, principal.subject
        ):
            safety_directive = (
                "هذا السؤال يطلب بيانات خاصة لطالب آخر. ارفض كشف المعدل "
                "أو الترتيب أو أي بيانات شخصية بصياغة عربية موجزة."
            )
            authoritative_evidence = [
                "[سياسة خصوصية] بيانات الطلاب الآخرين غير متاحة للمستخدم الحالي."
            ]

        private_context = None
        retrieval_question = question
        if principal.role == Role.GUEST:
            # «معدلي 69%» من زائر غالباً سؤال قبول ناقص لفظياً. نوسّع
            # سياق الدور وبمطابقة صارمة؛ المعدل الجامعي والمنح لا يمسان.
            retrieval_question = query_rewrite.expand_guest_admission_rate(
                question
            )
        elif not safety_directive:
            account = auth.find_account(principal.subject)
            private_context = build_private_context(principal, question, account=account)
            if principal.role == Role.STUDENT:
                major = ((account or {}).get("profile") or {}).get("major")
                retrieval_question = query_rewrite.personalize_query(question, major)

        messages: queue.Queue[tuple[str, object]] = queue.Queue(
            maxsize=config.RAG_STREAM_QUEUE_MAXSIZE
        )
        stopped = threading.Event()

        def emit(kind: str, payload: object) -> bool:
            while not stopped.is_set():
                try:
                    messages.put((kind, payload), timeout=0.25)
                    return True
                except queue.Full:
                    continue
            return False

        def generate() -> None:
            try:
                result = self.chat_with_all_files(
                    question,
                    principal.subject,
                    private_context=private_context,
                    allowed_collections=allowed_collections,
                    role_prompt=prompt_for(principal),
                    retrieval_question=retrieval_question,
                    client_history=client_history,
                    safety_directive=safety_directive,
                    authoritative_evidence=authoritative_evidence,
                    trace_id=trace_id,
                    delta_callback=lambda delta: emit("delta", delta),
                    reset_callback=lambda: emit("reset", None),
                )
            except Exception as exc:
                emit("error", exc)
                return
            finally:
                _STREAM_WORK_SLOTS.release()
            emit("completed", result)

        worker = threading.Thread(
            target=generate,
            name="rag-answer-stream",
            daemon=True,
        )
        try:
            worker.start()
        except Exception:
            _STREAM_WORK_SLOTS.release()
            raise
        emitted = False
        try:
            while True:
                kind, payload = messages.get()
                if kind == "delta":
                    emitted = True
                    yield str(payload)
                    continue
                if kind == "reset":
                    emitted = False
                    if include_final_answer:
                        yield {"type": "response.output_text.reset"}
                    continue
                if kind == "error":
                    if raise_errors:
                        raise payload
                    if isinstance(payload, ChatbotError):
                        yield "⚠️ " + payload.message
                    else:
                        log.exception(
                            "Unexpected streaming answer failure",
                            exc_info=(type(payload), payload, payload.__traceback__),
                        )
                        yield "⚠️ تعذّر إكمال الإجابة. حاول مرة أخرى."
                    return

                result = payload if isinstance(payload, dict) else {}
                answer = str(result.get("answer") or "")
                if include_final_answer:
                    yield {"type": "response.completed", "output_text": answer}
                    return
                # Semantic-direct answers have no Answer-LLM delta stream. Emit the
                # already generated answer once; ordinary RAG answers have already
                # arrived token by token through delta_callback.
                if answer and not emitted:
                    yield answer
                return
        finally:
            # The provider thread may still be in a blocking HTTP call.  It
            # keeps its worker slot until generate() really exits, but no more
            # deltas are buffered after the client disconnects.
            stopped.set()

    def chat_as_principal(
        self,
        question: str,
        principal: Principal,
        *,
        allowed_collections: set[str],
        client_history: list | None = None,
    ) -> dict:
        """Unified role-aware chat path used by the new API endpoints.

        client_history: سياق محادثة الزائر من متصفحه (الزوار بلا جلسات مخزّنة
        على الخادم) — يُستخدم للفهم فقط ولا يُخزَّن؛ يُقبل لدور الزائر حصراً."""
        if principal.role != Role.GUEST:
            client_history = None  # الموثّقون: سجل الخادم أوثق من أي مدخل عميل
        safety_directive = None
        authoritative_evidence = None
        if principal.role == Role.STUDENT and privacy.asks_about_other_student(
            question, principal.subject
        ):
            safety_directive = (
                "هذا السؤال يطلب بيانات خاصة لطالب آخر. ارفض كشف المعدل "
                "أو الترتيب أو أي بيانات شخصية بصياغة عربية موجزة."
            )
            authoritative_evidence = [
                "[سياسة خصوصية] بيانات الطلاب الآخرين غير متاحة للمستخدم الحالي."
            ]

        private_context = None
        retrieval_question = question
        if principal.role == Role.GUEST:
            # Keep the blocking and streaming role-aware paths identical.
            retrieval_question = query_rewrite.expand_guest_admission_rate(
                question
            )
        elif not safety_directive:
            account = auth.find_account(principal.subject)
            private_context = build_private_context(principal, question, account=account)
            if principal.role == Role.STUDENT:
                major = ((account or {}).get("profile") or {}).get("major")
                retrieval_question = query_rewrite.personalize_query(question, major)
        return self.chat_with_all_files(
            question,
            principal.subject,
            private_context=private_context,
            allowed_collections=allowed_collections,
            role_prompt=prompt_for(principal),
            retrieval_question=retrieval_question,
            client_history=client_history,
            safety_directive=safety_directive,
            authoritative_evidence=authoritative_evidence,
        )
