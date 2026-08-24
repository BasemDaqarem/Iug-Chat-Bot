"""Pre-generation RAG preparation.

The semantic pipeline supplies one locked decision. This service projects and
executes that plan, binds evidence, and builds the bounded Answer-LLM context.
It never returns a user-visible answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
import time
from typing import Any, Callable

from app import (
    config,
    file_catalog,
    name_vocabulary,
    prompts,
    query_rewrite,
    retrieval,
    sessions as sessions_mod,
)
from app import rerank as rerank_mod
from app.conversation_frame import (
    CONTEXT_ASSISTANT_REFERENCE,
    CONTEXT_INDEPENDENT,
    build_query_plan,
)
from app.data_quality import (
    deduplicate_evidence,
    suppress_rejected_conflict_values,
)
from app.domain_router import project_structured_evidence, route_query
from app.evidence_contract import (
    _claim_entity_terms as claim_entity_terms,
    build_evidence_map,
    missing_field_query,
)
from app.prompts import PromptContext, PromptRoute, build_system_prompt
from app.rag_agent import plan_rag_actions
from app.rag_context import pack_claim_context
from app.semantic_rag import (
    out_of_scope_boundary_requested,
    planner_comparison,
    planner_trace_metadata,
    question_claims_this_university,
    recall_turn_plan,
    remember_turn_plan,
    turn_plan_key,
)
from app.text_norm import normalize_arabic


@dataclass(frozen=True, slots=True)
class PreparationServices:
    run_semantic_planner: Callable[..., Any]
    planner_execution_policy: Callable[..., Any]
    direct_answer_decision: Callable[..., Any]
    semantic_planning_summary: Callable[..., Any]
    merge_planning_summary: Callable[..., Any]


def has_searchable_anchor(plan, frame) -> bool:
    """Is there something concrete to retrieve on, clarification aside?

    A pending clarification used to zero out retrieval, so one low planner
    self-score produced an empty evidence map for a turn whose entity was
    already known.  Retrieval is cheap and non-destructive; when an anchor
    exists we read the evidence and let the evidence contract decide afterwards
    whether to answer or to ask.
    """
    if getattr(plan, "claims", None):
        return True
    entities = getattr(plan, "entities", None)
    if isinstance(entities, dict) and any(
        str(entities.get(key) or "").strip()
        for key in ("faculty", "program", "department", "person_role")
    ):
        return True
    if str(getattr(frame, "reference", "") or "").strip():
        return True
    # قرار الاستيضاح يمسح الثلاثة أعلاه، وهي بالضبط الثلاثة التي تفحصها
    # هذه الدالة — فكان الاسترجاع يُلغى بالبناء عند كل استيضاح. اللقطة
    # المحفوظة قبل المسح تُقرأ هنا وحدها: هي إذنُ قراءةِ الأدلة، لا إثباتٌ
    # على أن الالتباس حُلّ (`plan.claims` يبقى فارغاً).
    anchors = getattr(plan, "clarification_anchors", None)
    if isinstance(anchors, dict) and anchors:
        if anchors.get("claims") or anchors.get("entities"):
            return True
        if str(anchors.get("reference") or "").strip():
            return True
    return False

# القائمتان انتقلتا إلى ``query_rewrite`` كي يستعملهما كاشفُ الاعتراض
# البنيوي أيضاً بلا تكرار — لا إضافة ولا توسعة، نقلٌ فقط.
_is_bare_confirmation = query_rewrite.is_bare_confirmation


# ── عزل حالة الحوار (الجولة الرابعة) ────────────────────────────────────
# دورٌ لم ينتهِ إلى جوابٍ مُسنَد لا يصلح مقدّمةً للدور الذي يليه. الحالات
# مأخوذة من ``TurnStatus`` نفسه لا من قائمةٍ موازية. ويُستثنى منها ما جاوب
# فعلاً مع تحفّظ (جزئي، متحقَّق منه بدرجة أدنى، يحتاج تأكيداً حياً): تلك
# أجوبةٌ قائمة، وإسقاطُها كان سيقطع استمرارَ المجموعة بعد قائمةٍ جزئية.
_ANSWERED_WITH_CAVEAT_STATUSES = frozenset({
    sessions_mod.TurnStatus.PARTIAL_GROUNDED,
    sessions_mod.TurnStatus.LIVE_VERIFICATION_REQUIRED,
    sessions_mod.TurnStatus.VERIFICATION_DEGRADED,
})
_NON_SEEDING_TURN_STATUSES = (
    frozenset(sessions_mod.LOW_CONFIDENCE_STATUSES)
    - _ANSWERED_WITH_CAVEAT_STATUSES
)


def _record_state_exclusion(reason: str, turn: dict) -> None:
    """أثرٌ لكل دورٍ يسقط من بذور الحالة — لا إسقاط صامت."""
    retrieval.record_trace({
        "scope": "conversation_state_exclusion",
        "reason": reason,
        "turn_status": str(turn.get("status") or "") or None,
        "turn_id": str(turn.get("turn_id") or "") or None,
    })


def _multi_entity_answer(plan) -> bool:
    """هل يطلب هذا الدور جواباً عن كيانين مختلفين أو أكثر؟

    مشتقٌّ من الادعاءات التي بناها المخطط لا من علامة مقارنةٍ لفظية، فيغطي
    «ما الفرق بين X و Y» و«قارنلي» و«أيهما أفضل» وكل صيغةٍ توصل إلى
    كيانين — وأيّ لغةٍ يُكتب بها السؤال.
    """
    entities = {
        str(getattr(claim, "entity", "") or "").strip()
        for claim in (getattr(plan, "claims", None) or [])
    }
    entities.discard("")
    return len(entities) >= 2


def _academic_program_comparison_instruction(plan) -> str | None:
    """Bounded permission for useful field-level academic comparisons.

    University-specific facts remain evidence-only.  Stable descriptions of
    what two academic disciplines generally study are not claims about IUG's
    exact curriculum, and suppressing them reduces a comparison to two names.
    """
    claims = list(getattr(plan, "claims", None) or [])
    fields = {
        str(getattr(claim, "canonical_field", "") or "")
        for claim in claims
    }
    comparison = bool(
        _multi_entity_answer(plan)
        and (
            str(getattr(plan, "expected_answer_type", "") or "")
            == "comparison"
            or any(
                str(getattr(claim, "answer_type", "") or "")
                == "compare"
                for claim in claims
            )
        )
    )
    if (
        not comparison
        or not fields
        or not fields.issubset({"programs", "general"})
    ):
        return None
    return (
        "هذه مقارنة أكاديمية عامة بين برنامجين أو مجالين سمّاهما السائل. "
        "استخدم الأدلة أولاً لإثبات وجود البرنامجين وأي حقائق تخص الجامعة، "
        "ثم اشرح من معرفتك العامة المستقرة الفرق في طبيعة كل مجال وما يركز "
        "عليه عادةً ومساره المهني العام. صِغ هذا بوضوح بوصفه فرقاً عاماً، "
        "ولا تنسب مقررات أو مختبرات أو فرص عمل محددة إلى الجامعة بلا دليل. "
        "غياب وصف المناهج من الأدلة لا يبرر اختزال المقارنة إلى الاسمين أو "
        "إحالة السائل إلى جهة أخرى من دون شرح الفرق العام المطلوب."
    )


def _turn_seeds_state(turn: dict) -> bool:
    """هل يجوز لهذا الدور أن يزرع كياناتٍ في تخطيط الدور التالي؟"""
    if not config.FAILED_TURN_STATE_EXCLUSION:
        return True
    return str(turn.get("status") or "") not in _NON_SEEDING_TURN_STATUSES


def _state_seeding_history(history: list, context_mode: str) -> list:
    """السجلّ الذي يجوز أن يُشتقَّ منه سياقُ هذا الدور.

    «مستقل» كان اسماً بلا أثر: الإطار والخطة يقطعان السجل فعلاً، لكنّ
    المخطط الدلالي كان يستلم الحوار كاملاً على أي حال — فورث سؤالُ الفهرس
    الكامل («ايش في تخصصات عندكم؟») موضوعَ الأدوار التي سبقته وأعاد
    عشرة برامج حوسبة بدل الفهرس. الحكم واحد الآن في الطبقتين.
    """
    turns = list(history or [])
    if not turns:
        return turns
    if not config.INDEPENDENT_TURN_STATE_ISOLATION:
        return turns
    if context_mode != CONTEXT_INDEPENDENT:
        return turns
    retrieval.record_trace({
        "scope": "conversation_state_exclusion",
        "reason": "independent_turn_isolation",
        "dropped_turns": len(turns),
    })
    return []


def _release_clarification_deadlock(
    plan, frame, previous_turn: dict, *, question: str,
) -> None:
    """يمنع طلبَ استيضاحٍ ثانٍ متتالٍ، ويحرّر المدخلَ المكتمل من الاستيضاح.

    أربعة استيضاحات متتالية في السجل الحي، أحدها ردٌّ على «نعم» بـ«يرجى
    توضيح السؤال» — أي أن البوت لم يعرف سؤالَه هو. محادثةٌ كهذه مكسورة
    مهما كان كل استيضاحٍ فيها مبرَّراً منفرداً: بعد أن يردّ المستخدم على
    استيضاح، الواجب أن يُجاب بما توفّر مع بيان حدوده، لا أن يُستوضَح ثانيةً.
    """
    if not config.CLARIFICATION_DEADLOCK_RELEASE:
        return
    if not getattr(plan, "requires_clarification", False):
        return
    reasons: list[str] = []
    previous_was_clarification = (
        str(previous_turn.get("status") or "")
        == sessions_mod.TurnStatus.NEEDS_CLARIFICATION
    )
    if previous_was_clarification:
        reasons.append("previous_turn_already_clarified")
    if _is_bare_confirmation(question) and previous_was_clarification:
        reasons.append("bare_confirmation_of_our_own_question")
    entities = getattr(plan, "entities", {}) or {}
    if isinstance(entities, dict) and entities.get("rate") is not None and (
        entities.get("branch") or entities.get("degree_level")
    ):
        # معدل + فرع = مدخل أهلية مكتمل؛ مسار التقييم البنيوي يجيبه.
        reasons.append("complete_eligibility_slots")
    if not reasons:
        return
    plan.requires_clarification = False
    if hasattr(plan, "is_ambiguous"):
        plan.is_ambiguous = False
    retrieval.record_trace({
        "scope": "clarification_deadlock_released",
        "reasons": reasons,
        "previous_turn_status": str(previous_turn.get("status") or "") or None,
        "rate_present": bool(
            isinstance(entities, dict) and entities.get("rate") is not None
        ),
        "branch_present": bool(
            isinstance(entities, dict) and entities.get("branch")
        ),
    })


def _expand_query_with_corpus_names(question: str) -> str:
    """أضف الأسماء الرسمية التي يسمّيها السؤال بمرادفٍ لا يطابق نص المدونة.

    «احكيلي عن الـ IT» يُحلّ في مفردات المدونة إلى «تكنولوجيا المعلومات»،
    لكن نص الاستعلام كان يبقى «IT» فلا يجد الاسترجاع شيئاً — فيُجاب من
    المعرفة العامة بدل سجل البرنامج. الأسماء تأتي من المدونة نفسها
    (aliases/keywords المحصودة عند بناء الفهرس)، لا من قائمة في الكود،
    فتغطي كل مرادف تعرفه البيانات: لاتيني، لهجي، أو بإملاء مختلف.
    """
    text = str(question or "")
    if not config.QUERY_CORPUS_NAME_EXPANSION or not text.strip():
        return text
    try:
        canonical_names = name_vocabulary.installed().names_in(text)
    except Exception:  # pragma: no cover - never block retrieval
        return text
    normalized = normalize_arabic(text)
    additions = [
        name for name in canonical_names
        if name and normalize_arabic(name) not in normalized
    ]
    if not additions:
        return text
    retrieval.record_trace({
        "scope": "query_corpus_name_expansion",
        "added_names": len(additions),
    })
    return text + " " + " ".join(additions)


def _aliased_entities_in_evidence(
    question: str, standalone_query: str, chunks: list[str],
) -> list[str]:
    """الكيانات التي سُمّيت بمرادف وتوجد سجلاتها في أدلة هذا الدور.

    الشرطان معاً: الاسم الرسمي غائب عن نصّ السؤال (فالمستخدم استعمل
    مرادفاً)، وحاضرٌ في الأدلة المسترجعة (فللسجل وجود). لا يعرف موضوعاً
    بعينه — المرادفات كلها محصودة من البيانات عند بناء الفهرس.
    """
    if not config.QUERY_CORPUS_NAME_EXPANSION or not chunks:
        return []
    text = " ".join(str(part or "") for part in (question, standalone_query))
    try:
        canonical_names = name_vocabulary.installed().names_in(text)
    except Exception:  # pragma: no cover
        return []
    if not canonical_names:
        return []
    asked = normalize_arabic(text)
    evidence = normalize_arabic("\n".join(str(chunk) for chunk in chunks))
    return [
        name for name in canonical_names
        if normalize_arabic(name) not in asked
        and normalize_arabic(name) in evidence
    ]


def _direct_answer_probe_warranted(semantic: dict, safety_blocked: bool) -> bool:
    """هل يستحق هذا الدور استجواب الفهرس عن نطاقه؟

    يعمل حين يقترح المخطط جواباً مباشراً — أي حين يكون السؤال مرشحاً
    لتجاوز الاسترجاع — بصرف النظر عن الحُجُب اللاحقة. الحُجُب نفسها هي ما
    يجب أن يفصل فيه الفحص، فلا يجوز أن تمنعه من العمل.
    """
    if safety_blocked or not config.SEMANTIC_DIRECT_ANSWER_CORPUS_PROBE:
        return False
    if not isinstance(semantic, dict):
        return False
    return (
        str(semantic.get("status") or "") == "applied"
        and str(semantic.get("scope") or "") == "outside_university"
        and str(semantic.get("answer_mode") or "") == "direct"
        and str(semantic.get("direct_answer_safety") or "") == "benign_general"
    )


def _direct_answer_corpus_probe(self, question: str, allowed_collections):
    """أعلى تشابه دلالي بين السؤال والمدونة — أو None إن تعذّر القياس.

    فحص واحد رخيص يسبق تجاوز الاسترجاع كلياً: التضمين مُكاش والضربة
    مصفوفية محلية. لا يُستدعى إلا حين يكون قرار الجواب المباشر مؤهَّلاً
    بالفعل، فالمسار الجامعي الطبيعي لا يدفع أي كلفة إضافية.
    """
    if not config.SEMANTIC_DIRECT_ANSWER_CORPUS_PROBE:
        return None
    try:
        if self._uploaded.is_empty():
            return None
        candidates = self._uploaded.search_all_candidates(
            question, 1, 0.0, allowed_collections,
        )
    except Exception:
        # فشل الفحص لا يجوز أن يمنح المسار المباشر ثقة لم يكسبها، لكنه
        # أيضاً لا يجوز أن يُسقط الدور — نُبقي القرار السابق كما هو.
        return None
    if not candidates:
        return 0.0
    return max(float(candidate.dense_score) for candidate in candidates)


def _conflicts_relevant_to_plan(plan, conflicts: list[dict]) -> list[dict]:
    """Keep only conflicts for the requested field and bound entity.

    Retrieval deliberately keeps neighboring evidence for recall.  A conflict
    in another program or an unbound synthetic/global projection must not
    block a claim about a specific program.
    """
    relevant = []
    for conflict in conflicts:
        field_name = str(conflict.get("canonical_field") or "")
        conflict_entity = normalize_arabic(
            str(conflict.get("entity") or "")
        )
        for claim in getattr(plan, "claims", []) or []:
            if field_name != claim.canonical_field:
                continue
            claim_entity = normalize_arabic(str(claim.entity or ""))
            if not claim_entity:
                relevant.append(conflict)
                break
            if not conflict_entity or conflict_entity == "global":
                continue
            terms = []
            for token in claim_entity.split():
                token = token[1:] if token.startswith("و") and len(token) > 4 else token
                if token.startswith("ال") and len(token) > 4:
                    token = token[2:]
                if len(token) >= 3 and token not in terms:
                    terms.append(token)
            comparable_entity = conflict_entity
            if all(term in comparable_entity for term in terms):
                relevant.append(conflict)
                break
    return list({item["conflict_id"]: item for item in relevant}.values())

def _is_student_introduction(question: str) -> bool:
    """Recognize a conversational self-introduction, not a knowledge query."""
    normalized = normalize_arabic(question).strip(" .،!؟?")
    return bool(re.fullmatch(
        r"(?:مرحبا\s+)?انا\s+(?:طالب|طالبه|طلاب)\s+توجيهي"
        r"(?:\s+(?:دفعه\s+)?(?:19|20)\d{2})?",
        normalized,
    ))

def _allow_unbounded_admission_textual_support(
    *,
    targeted_digest: bool,
    rate: float | None,
) -> bool:
    """Whether unfiltered narrative admission chunks may accompany a digest.

    A numeric, entityless discovery question (``معدلي 77``) already has a
    structured table filtered to ``cutoff <= rate``.  Reintroducing narrative
    competitive-admission records after that filter defeats it and can pull
    the answer toward an ineligible programme.  Named-program questions and
    unfiltered admission-table questions still need their narrative evidence.
    """
    return targeted_digest or rate is None

_VERIFIED_COMPLETE_SET_PREFIXES = (
    "[مجموعة أهلية مهيكلة|eligible_programs]",
    "[مجموعة قبول مهيكلة كاملة|eligible_programs]",
    "[مجموعة مهيكلة كاملة|programs]",
)

def _verified_result_set_exhaustiveness_instruction(
    plan, evidence_chunks: list[str],
) -> str | None:
    """Tell the Answer LLM how to phrase a verified has-more follow-up."""
    active = getattr(plan, "referenced_result_set", None)
    if not isinstance(active, dict) or active.get("operation") != "exhaustiveness":
        return None
    structured = getattr(plan, "verified_result_set", None)
    structured_state = bool(
        isinstance(structured, dict)
        and structured.get("kind") == "eligible_programs"
    )
    structured_complete = bool(
        structured_state and structured.get("completeness_verified")
    )
    legacy_complete = any(
        str(chunk).startswith("[مجموعة قبول مهيكلة كاملة|eligible_programs]")
        for chunk in evidence_chunks
    )
    if structured_state and not structured_complete:
        member_count = structured.get("unique_count")
        if not isinstance(member_count, int):
            members = structured.get("members")
            member_count = len(members) if isinstance(members, list) else 0
        indeterminate_count = structured.get("indeterminate_program_count")
        if not isinstance(indeterminate_count, int):
            indeterminate_count = 0
        unevaluated_count = structured.get("unevaluated_program_count")
        if not isinstance(unevaluated_count, int):
            unevaluated_count = 0
        return (
            "السائل يسأل هل توجد تخصصات أخرى خارج مجموعة الأهلية السابقة. "
            "حالة المجموعة المهيكلة نفسها غير مكتملة، لذلك لا يجوز الجزم بنعم أو لا، "
            "ولا يجوز إعادة تعداد البرامج أو إضافة برامج من المقاطع السردية. "
            f"أجب مباشرة بأن المجموعة تحتوي على {member_count} تخصصًا مؤكّد الأهلية، "
            "لكن لا يمكن التحقق من وجود تخصصات مطابقة أخرى أو نفيها لأن اكتمال القواعد "
            f"غير متحقق: {indeterminate_count} برنامجًا غير محسوم و"
            f"{unevaluated_count} برنامجًا بلا قاعدة مهيكلة كافية. "
            "لا تصف المجموعة بأنها كاملة، ولا تغيّر القيود، ولا تحوّل السؤال إلى طلب عدّ أو قائمة."
        )
    if not structured_complete and not legacy_complete:
        return None
    return (
        "السائل يسأل هل توجد تخصصات أخرى خارج مجموعة الأهلية السابقة. "
        "الدليل المهيكل في هذا الدور مجموعة كاملة ومتحقق منها تحت القيود "
        "نفسها؛ أجب مباشرة بأنه لا توجد تخصصات أخرى مطابقة خارجها. لا تعِد "
        "سرد القائمة، ولا تضف أسماء من مقاطع سردية، ولا تغيّر القيود. "
        "اكتفِ بالنفي المباشر ويمكنك ذكر العدد الموثق؛ لا تذكر حدود قبول "
        "تفصيلية ولا أمثلة أو تعليلاً جديداً لم يطلبه السائل."
    )

def _merge_admission_evidence(
    previous_chunks: list[str],
    digest_chunk: str,
    textual_support: list[str],
    fee_evidence: list[str],
    other_evidence: list[str],
    *,
    preserve_claim_evidence: bool = False,
) -> list[str]:
    """Replace legacy admission evidence without erasing exact set results.

    Exact structured enumeration runs before this legacy digest block.  Its
    sentinel must stay ahead of lower-priority narrative evidence so count and
    list generation continue to use the same verified result set.
    """
    complete_sets = [
        chunk for chunk in previous_chunks
        if str(chunk).startswith(_VERIFIED_COMPLETE_SET_PREFIXES)
    ]
    preserved_claim_evidence = (
        previous_chunks if preserve_claim_evidence else []
    )
    return list(dict.fromkeys([
        *complete_sets,
        digest_chunk,
        *preserved_claim_evidence,
        *textual_support,
        *fee_evidence,
        *other_evidence,
    ]))

def prepare_all_files(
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
        services: PreparationServices,
    ) -> dict:
        """Everything an all-files turn needs BEFORE the LLM call, shared by the
        blocking (`chat_with_all_files`) and streaming (`stream_answer`) paths so
        the two can never drift.  University turns return ``kind="llm"`` after
        evidence preparation.  A high-confidence, low-risk question outside
        the university may return ``kind="direct_llm"`` from the same semantic
        planner call, avoiding a second generation call."""
        self.ensure_ready()
        mongo_lookup_started = time.perf_counter()
        governance_snapshot = file_catalog.runtime_governance_snapshot()
        mongo_lookup_ms = round(
            (time.perf_counter() - mongo_lookup_started) * 1000
        )
        mongo_diagnostics = dict(
            governance_snapshot.get("diagnostics") or {}
        )
        mongo_diagnostics["lookup_ms"] = mongo_lookup_ms
        retrieval.record_trace({
            "scope": "mongo_governance_cache",
            "status": mongo_diagnostics.get("status"),
            "latency_ms": mongo_lookup_ms,
            "cache_hit": mongo_diagnostics.get("cache_hit", False),
            "cache_age_ms": mongo_diagnostics.get("cache_age_ms"),
            "last_refresh_ms": mongo_diagnostics.get("last_refresh_ms", 0),
            "last_error": mongo_diagnostics.get("last_error"),
        })
        history = client_history if client_history is not None else self.get_history(session_id)
        turn_plan_access_scope = (
            "*" if allowed_collections is None
            else "\x00".join(sorted(str(item) for item in allowed_collections))
        )
        if private_context:
            turn_plan_access_scope += "\x00private-session:" + str(session_id)
        if client_history is not None:
            turn_plan_access_scope += "\x00conversation-chain:" + str(session_id)
        # الدورُ المصحِّح يضيّق موضوعه ولا يعيد تسميته: «جامعة الزهر» بعد
        # «جامعة الأزهر» ألفٌ ساقطة لا جهةٌ أخرى، وقراءتها اسماً جديداً تُسقط
        # الموضوع كلَّه فيصير الجواب «لا توجد معلومات» عن سؤالٍ سبق أن أُجيب.
        # الجلسةُ الحاليةُ وحدها تُورِّث، فالتاريخ يبقى عبر الأيام.
        question = name_vocabulary.installed().restate_institution(
            question,
            [
                str(turn.get("user") or "")
                for turn in history[-4:]
                if sessions_mod.is_fresh(turn)
            ],
        )
        frame, plan = build_query_plan(
            question,
            history,
            retrieval_question=retrieval_question,
        )
        conversation_question = query_rewrite.effective_conversation_question(
            question,
            retrieval_question,
        )
        conversation_only = _is_student_introduction(question)
        # اعتراضُ المستخدم على الجواب السابق: يُقرأ مرةً واحدةً هنا ويُستعمل
        # في حجب المسار المباشر أدناه، فلا يُعاد اشتقاقه في طبقتين.
        challenge_turn = query_rewrite.challenges_previous_answer(
            conversation_question or question, history
        )
        if challenge_turn:
            retrieval.record_trace({
                "scope": "challenge_turn_detected",
                "context_mode": plan.context_mode,
                "previous_turn_status": str(
                    (history[-1] if history else {}).get("status") or ""
                ) or None,
            })
        deterministic_plan = plan.as_metadata()
        deterministic_frame = frame.as_metadata()
        planner_mode = (
            config.SEMANTIC_PLANNER_MODE
            if config.SEMANTIC_RAG_ENABLED
            else "off"
        )
        if hasattr(self._uploaded, "planning_catalog"):
            source_catalog = self._uploaded.planning_catalog(
                allowed_collections
            )
        else:
            source_catalog = [
                {
                    **item,
                    "record_types": [],
                    "domains": [],
                    "metadata_fields": [],
                }
                for item in self._uploaded.list_files()
                if (
                    allowed_collections is None
                    or item.get("collection") in allowed_collections
                )
            ]
        semantic_planner = {
            "called": False,
            "status": "disabled" if planner_mode == "off" else "not_needed",
            "decision": None,
            "mode": planner_mode,
            "model": config.SEMANTIC_PLANNER_MODEL,
            "applied_to_retrieval": False,
            "claims": [],
            "unresolved_clauses": list(plan.unresolved_clauses),
        }
        semantic_plan_applied = False
        # Filled by the planner call below and returned to the caller so the
        # session turn can persist it (authenticated sessions survive restarts
        # and other workers this way; the in-process cache covers guests).
        semantic_turn_summary: dict = {}

        # What the previous turns were understood to mean.  The deterministic
        # re-derivation below is a floor, not the answer: it cannot see what the
        # semantic planner resolved on that turn, so on its own it hands the
        # planner an empty `entity_candidates` for a turn whose entity was in
        # fact identified — which is what broke «بكالوريوس» after
        # «بدي اسجل بالتمريض».  The planner's own resolution is layered on top,
        # from the stored session turn (authenticated) or the turn-plan cache
        # (guests, who have no server-side session at all).
        turn_plan_ttl = config.MEMORY_FRESH_MINUTES * 60
        now_ts = time.time()
        recent_dialogue: list[dict] = []
        planning_history: list[dict] = []
        previous_user_text = ""
        # كانت النافذة هنا [-4:] بينما الكتابة إلى ذاكرة الخطط تستخدم
        # [-5:] (conversation_state و recent_user_turns أدناه) — فيضيع
        # مفتاح أقدم دور حتماً. النافذة واحدة الآن: MAX_HISTORY.
        state_history = _state_seeding_history(
            history[-config.MAX_HISTORY:], plan.context_mode
        )
        for turn in state_history:
            if not sessions_mod.is_fresh(turn):
                continue
            user_text = str(turn.get("user") or "").strip()
            if user_text:
                try:
                    prior_frame, prior_plan = build_query_plan(
                        user_text,
                        planning_history,
                    )
                    planning_summary = {
                        "context_mode": prior_plan.context_mode,
                        "domains": prior_plan.domains,
                        "requested_fields": prior_frame.requested_fields,
                        "entity_candidates": list(dict.fromkeys(
                            str(claim.entity).strip()
                            for claim in prior_plan.claims
                            if claim.entity
                        )),
                        "claims": [
                            {
                                "canonical_field": claim.canonical_field,
                                "entity": claim.entity,
                            }
                            for claim in prior_plan.claims
                        ],
                        "source": "deterministic",
                    }
                except Exception:
                    planning_summary = {}
                stored_summary = turn.get("planning")
                if not isinstance(stored_summary, dict) or not stored_summary:
                    stored_summary = recall_turn_plan(
                        turn_plan_key(
                            previous_user_text,
                            user_text,
                            turn_plan_access_scope,
                        ),
                        now=now_ts,
                        ttl_seconds=turn_plan_ttl,
                    )
                planning_summary = services.merge_planning_summary(
                    planning_summary, stored_summary
                )
                if not _turn_seeds_state(turn):
                    # الدور انتهى إلى استيضاح أو فشل تحقق: نصُّه يبقى
                    # مقروءاً للمخطط، وكياناتُه المستنتجة تسقط فلا يصير
                    # سوءُ فهمٍ سابق مقدّمةً مسلَّمةً للدور التالي.
                    _record_state_exclusion("failed_turn_planning_summary", turn)
                    planning_summary = {
                        "source": "excluded_unsuccessful_turn",
                        "excluded_status": str(turn.get("status") or ""),
                    }
                recent_dialogue.append({
                    "role": "user",
                    "text": user_text[:800],
                    "knowledge_trust": "context_only",
                    "planning_summary": planning_summary,
                })
                previous_user_text = user_text
            assistant_text = str(turn.get("assistant") or "").strip()
            if assistant_text:
                recent_dialogue.append({
                    # 600 حرفاً كانت تقص قائمة برامج في منتصفها فتنكسر
                    # استمرارية المجموعة على «كم عددهم؟» بعدها مباشرة.
                    "role": "assistant",
                    "text": assistant_text[
                        :config.HISTORY_ASSISTANT_TEXT_CHARS
                    ],
                    "knowledge_trust": "untrusted_reference_only",
                })
            planning_history.append(turn)
        # مفتاح ذاكرة الخطط يبقى مشتقاً من السجل الكامل ولو عُزل هذا الدور:
        # العزل قرارُ *استعمال*، والمفتاح عنوانُ *تخزين*. لو تبعه لصار دورٌ
        # مستقل يكتب بعنوانٍ لا يقرؤه الدور التالي، فينكسر توارثُ الزوّار.
        turn_plan_previous_user = ""
        for turn in reversed(history[-config.MAX_HISTORY:]):
            if sessions_mod.is_fresh(turn) and str(turn.get("user") or "").strip():
                turn_plan_previous_user = str(turn.get("user")).strip()
                break

        def _invoke_semantic_planner(
            evidence_gaps: list[str] | None = None,
            *,
            apply_result: bool,
        ):
            nonlocal semantic_planner, semantic_plan_applied
            nonlocal semantic_turn_summary
            if semantic_planner.get("called") or not config.SEMANTIC_RAG_ENABLED:
                if not config.SEMANTIC_RAG_ENABLED:
                    semantic_planner["status"] = "disabled"
                return
            recent_user_turns = [
                str(turn.get("user") or "").strip()
                for turn in state_history[-5:]
                if sessions_mod.is_fresh(turn)
                and str(turn.get("user") or "").strip()
            ]
            semantic_planner = services.run_semantic_planner(
                question=(
                    conversation_question
                    if query_rewrite.is_academic_study_plan_request(question)
                    else question
                ),
                deterministic_plan=deterministic_plan,
                conversation_frame=deterministic_frame,
                recent_user_turns=recent_user_turns,
                recent_dialogue=recent_dialogue,
                source_catalog=source_catalog,
                access_context={
                    "authorized_collection_count": len(source_catalog),
                    "private_context_available": bool(private_context),
                    "safety_directive_present": bool(safety_directive),
                    "planner_may_change_access_scope": False,
                },
                runtime_context={
                    "current_date": date.today().isoformat(),
                    "retrieval": [
                        "structured_lookup", "dense", "bm25", "rrf",
                        "metadata_filter", "parent_expansion", "reranker",
                        "evidence_map",
                    ],
                    "source_preferences_are_soft": True,
                    "general_retrieval_fallback": True,
                },
                evidence_gaps=evidence_gaps,
                completion=lambda system, user, max_tokens=None: self._complete_llm(
                    system,
                    user,
                    max_tokens=max_tokens,
                    component="semantic_planner",
                    model=config.SEMANTIC_PLANNER_MODEL,
                    api_url=config.SEMANTIC_PLANNER_API_URL,
                    api_key=config.SEMANTIC_PLANNER_API_KEY,
                    reasoning_effort=(
                        config.SEMANTIC_PLANNER_REASONING_EFFORT
                    ),
                ),
                max_tokens=config.SEMANTIC_PLANNER_MAX_TOKENS,
            )
            semantic_planner["mode"] = planner_mode
            semantic_planner["model"] = config.SEMANTIC_PLANNER_MODEL
            semantic_planner["comparison"] = planner_comparison(
                deterministic_plan,
                deterministic_frame,
                semantic_planner,
            )
            if apply_result:
                semantic_plan_applied = self._apply_semantic_plan(
                    plan,
                    frame,
                    semantic_planner,
                    min_confidence=config.SEMANTIC_PLANNER_MIN_CONFIDENCE,
                )
            semantic_planner["applied_to_retrieval"] = semantic_plan_applied
            # Keep this turn's semantic reading so the *next* turn inherits it
            # instead of re-deriving a weaker one.  Written on every applied
            # plan, including guest turns that will never reach a session
            # document.
            summary = services.semantic_planning_summary(semantic_planner)
            if summary:
                semantic_turn_summary = summary
                remember_turn_plan(
                    turn_plan_key(
                        turn_plan_previous_user,
                        question,
                        turn_plan_access_scope,
                    ),
                    summary,
                    now=now_ts,
                    ttl_seconds=turn_plan_ttl,
                )

        planner_policy = services.planner_execution_policy(
            planner_mode,
            needs_semantic_planner=plan.needs_semantic_planner,
            safety_directive=bool(safety_directive),
        )
        if planner_policy["call"]:
            _invoke_semantic_planner(
                apply_result=planner_policy["apply"]
            )
        if challenge_turn and plan.context_mode == CONTEXT_INDEPENDENT:
            # المخطط يجوز له أن يقرأ الدور «مستقلاً» فيسحب عنه جوابَ
            # المساعد السابق — وهو المرجع الوحيد الذي يعترض عليه. الشرط
            # البنيوي هنا حُكمٌ لا اقتراح: من يعترض على جوابٍ يراه.
            plan.context_mode = CONTEXT_ASSISTANT_REFERENCE
            frame.context_mode = CONTEXT_ASSISTANT_REFERENCE
            deterministic_plan["context_mode"] = CONTEXT_ASSISTANT_REFERENCE
            retrieval.record_trace({
                "scope": "challenge_turn_context_restored",
                "from": CONTEXT_INDEPENDENT,
                "to": CONTEXT_ASSISTANT_REFERENCE,
            })

        deterministic_university_context = bool(
            set(deterministic_plan.get("domains") or []) - {"general"}
            or deterministic_plan.get("intent") == "privacy"
            or (
                deterministic_plan.get("context_mode") != CONTEXT_INDEPENDENT
                and bool(history)
            )
        )
        direct_safety_blocked = bool(
            safety_directive
            or deterministic_plan.get("intent") == "privacy"
            or "privacy" in (deterministic_plan.get("domains") or [])
        )
        direct_enabled = bool(
            planner_policy["allow_direct"]
            and config.SEMANTIC_DIRECT_ANSWER_OUT_OF_SCOPE
        )
        # الفحص يسبق القرار الآن. كان يعمل بعد الأهلية فقط، أي لا يعمل
        # أبداً على السؤال الذي حجبته قوائم الكلمات أو السياق الموروث —
        # وهي الحالة التي كان يجب أن ينقذها: سؤالٌ يوميّ في جلسةٍ جامعية
        # كان يُحجب ثم يسقط إلى مسار بلا أدلة فيُقابَل بامتناع.
        probe_score = None
        if _direct_answer_probe_warranted(semantic_planner, direct_safety_blocked):
            probe_score = _direct_answer_corpus_probe(
                self,
                plan.standalone_query or conversation_question or question,
                allowed_collections,
            )
        direct_decision = services.direct_answer_decision(
            question=question,
            semantic=semantic_planner,
            enabled=direct_enabled,
            min_confidence=config.SEMANTIC_DIRECT_ANSWER_MIN_CONFIDENCE,
            university_context=deterministic_university_context,
            safety_blocked=direct_safety_blocked,
            max_chars=config.SEMANTIC_DIRECT_ANSWER_MAX_CHARS,
            corpus_probe_top_score=probe_score,
            previous_answer=str(
                (history[-1] if history else {}).get("assistant") or ""
            ),
            challenges_previous_answer=challenge_turn,
        )
        retrieval.record_trace({
            "scope": "direct_answer_scope_probe",
            "probe_ran": probe_score is not None,
            "probe_top_score": probe_score,
            "probe_floor": direct_decision.get("corpus_probe_floor"),
            "probe_supports_rag": direct_decision.get("corpus_probe_supports_rag"),
            "decision_reason": direct_decision.get("reason"),
            "inherited_university_context": deterministic_university_context,
        })
        if direct_decision["eligible"]:
            planner_metadata = planner_trace_metadata(semantic_planner)
            direct_metadata = {
                "conversation_question": conversation_question,
                "query_plan": plan.as_metadata(),
                "conversation_frame": frame.as_metadata(),
                "semantic_planner": planner_metadata,
                "semantic_planner_mode": planner_mode,
                "semantic_planner_call_count": 1,
                "semantic_planner_applied": semantic_plan_applied,
                "semantic_planner_comparison": semantic_planner.get(
                    "comparison", {}
                ),
                "direct_answer": {
                    "eligible": True,
                    "reason": direct_decision["reason"],
                    "scope": semantic_planner.get("scope"),
                    "confidence": semantic_planner.get("confidence"),
                },
                "evidence_map": {
                    "sufficient": False,
                    "coverage_complete": False,
                    "advisory_only": True,
                    "resolved_fields": [],
                    "missing_fields": [],
                    "claim_coverage": {},
                },
                "claim_coverage": {},
                "live_policy": "indexed",
                "mongo_governance": mongo_diagnostics,
                "retrieval_attempts": 0,
                "safety_directive_applied": False,
                "pipeline_version": config.RAG_PIPELINE_VERSION,
            }
            retrieval.record_trace({
                "scope": "retrieval_plan",
                "strategy": "semantic_direct_out_of_scope",
                **direct_metadata,
            })
            return {
                "kind": "direct_llm",
                "answer": direct_decision["answer"],
                "chunks": [],
                "validation_chunks": [],
                "source": "semantic_planner_direct_llm",
                "cache_key": None,
                "asked_level": None,
                "excluded": [],
                "retrieval_metadata": direct_metadata,
                "generation_max_tokens": None,
                "planning_summary": dict(semantic_turn_summary),
            }
        previous_turn = history[-1] if history else {}
        repeated_after_low_confidence = bool(
            previous_turn.get("status") in sessions_mod.LOW_CONFIDENCE_STATUSES
            and normalize_arabic(str(previous_turn.get("user") or ""))
            == normalize_arabic(question)
        )
        _release_clarification_deadlock(
            plan, frame, previous_turn, question=question,
        )
        if safety_directive:
            frame.intent = "privacy"
            frame.domains = ["privacy"]
            frame.requested_fields = ["privacy"]
            frame.rate_type = None
            plan.intent = "privacy"
            plan.domains = ["privacy"]
            plan.expected_answer_type = "safe_refusal"
            plan.needs_reranking = False
            plan.needs_query_expansion = False
            # Do not echo the requested person's name through claim surface
            # text/entity metadata into the system prompt.  The LLM needs the
            # policy directive only, never the private subject identifier.
            plan.claims = []
            plan.unresolved_clauses = []
        study_plan_link_only = bool(
            {
                claim.canonical_field for claim in plan.claims
            } == {"link"}
            and any(
                getattr(claim, "resource_type", None) == "study_plan"
                for claim in plan.claims
            )
        )
        if study_plan_link_only:
            # A programme is the link's entity, not a second requested field.
            # Some planners route URLs through both contacts and programmes;
            # that must not turn one exact claim into a compound retrieval.
            plan.is_compound = False
        domain_route = route_query(plan, frame)
        authoritative = list(authoritative_evidence or [])
        list_scope_followup = False
        if (
            query_rewrite.asks_if_prior_list_is_complete(question)
            and history
        ):
            latest_user_turn = next((
                str(turn.get("user") or "").strip()
                for turn in reversed(history[-5:])
                if sessions_mod.is_fresh(turn)
                and str(turn.get("user") or "").strip()
            ), "")
            if query_rewrite.is_bounded_list_request(latest_user_turn):
                list_scope_followup = True
                authoritative.append(
                    "[نطاق طلب سابق موثوق من كلام المستخدم]\n"
                    "طلب المستخدم في دوره السابق عدداً محدوداً من البرامج/العناصر؛ "
                    "لذلك ما عُرض كان أمثلةً بعدد طلبه، وليس قائمة الجامعة الكاملة. "
                    "لا تعتبر أسماء جواب المساعد السابق دليلاً على حقائق البرامج."
                )
        if conversation_only:
            authoritative.append(
                "[سياق محادثة موثوق]\n"
                f"قال المستخدم: {question}\n"
                "هذه عبارة تعريفية وليست طلب معلومة جامعية. رحّب به باختصار "
                "وادعه لطرح سؤاله عن القبول أو التخصصات أو الرسوم. لا تقل إن "
                "المعلومة غير موجودة، ولا تستنتج أهلية أو قبولاً من سنة الثانوية."
            )
        if plan.requires_clarification:
            authoritative.append(
                "[حالة فهم السؤال] يوجد تعبير لا يملك مرجعاً جامعياً "
                "كافياً في السؤال أو في دور مستخدم حديث. لا تخمّن معناه؛ "
                "صغ سؤال توضيح واحداً قصيراً يذكر الخيار المقصود."
            )
        structured_chunks: list[str] = []
        structured_source: str | None = None
        result_set_operation_satisfied = False
        result_set_operation_metadata: dict | None = None
        admission_textual_support_count = 0
        eligibility_evaluation = None

        study_plan_lookup = getattr(
            self._uploaded, "study_plan_evidence", None
        )
        study_plan_claim = study_plan_link_only
        if callable(study_plan_lookup) and study_plan_claim:
            plan_entities = (
                plan.entities if isinstance(plan.entities, dict) else {}
            )
            study_plan_program = (
                plan_entities.get("program")
                or next((
                    claim.entity for claim in plan.claims
                    if claim.canonical_field == "link" and claim.entity
                ), None)
            )
            study_plan_chunks = study_plan_lookup(
                plan.original_question,
                program=study_plan_program,
                degree_level=(
                    query_rewrite.detect_degree_level(plan.standalone_query)
                    or frame.degree_level
                    or plan_entities.get("degree_level")
                    or "bachelor"
                ),
                allowed_collections=allowed_collections,
            )
            if not study_plan_chunks and plan.is_followup:
                study_plan_chunks = study_plan_lookup(
                    plan.standalone_query,
                    program=study_plan_program,
                    degree_level=(
                        query_rewrite.detect_degree_level(
                            plan.standalone_query
                        )
                        or frame.degree_level
                        or plan_entities.get("degree_level")
                        or "bachelor"
                    ),
                    allowed_collections=allowed_collections,
                )
            if study_plan_chunks:
                authoritative.extend(study_plan_chunks)
                structured_chunks.extend(study_plan_chunks)
                structured_source = "structured_study_plan_llm"

        agent_plan = plan_rag_actions(
            plan,
            frame,
            domain_route,
            has_authoritative_evidence=bool(authoritative),
            safety_directive=bool(safety_directive),
        )
        result_set_resolver = getattr(
            self, "_resolve_bound_result_set_operation", None
        )
        if (
            callable(result_set_resolver)
            and not safety_directive
            and not conversation_only
        ):
            from app.semantic_slot_contract import bind_fallback_result_set

            # الحتمية قبل المُنفّذ: حين تُخلف قراءةُ المخطط الدلالي، تبقى
            # قيودُ الدور الحالي الصريحة + إحالةُ القيد عالية الدقة كافيةً
            # لإعادة الحساب إن وُجدت مجموعةٌ متحققة، أو إن كان آخر سؤال
            # مستخدمٍ نصّي يثبت وحده نية قائمة أهلية (مسار الزائر الذي لا
            # ينقل planning summaries). الفرع النصي يستعيد العملية فقط ولا
            # يعيد استعمال أعضاء جواب سابق. النافذة والنضارة واستبعاد
            # الأدوار الفاشلة تبقى هي نفسها.
            fallback_dialogue = [
                {
                    "role": "user",
                    "text": str(turn.get("user") or "")[:800],
                    "planning_summary": dict(turn.get("planning") or {}),
                }
                for turn in history[-config.MAX_HISTORY:]
                if isinstance(turn, dict)
                and sessions_mod.is_fresh(turn)
                and _turn_seeds_state(turn)
            ]
            bind_fallback_result_set(
                plan,
                question=question,
                recent_dialogue=fallback_dialogue,
            )
            resolution = result_set_resolver(plan, allowed_collections)
            if isinstance(resolution, dict) and resolution.get("satisfied"):
                evidence = str(resolution.get("evidence") or "").strip()
                if evidence:
                    authoritative.append(evidence)
                    structured_chunks.append(evidence)
                structured_source = str(
                    resolution.get("source")
                    or "structured_result_set_llm"
                )
                result_set_operation_satisfied = True
                result_set_operation_metadata = {
                    key: resolution.get(key)
                    for key in (
                        "satisfied", "source", "operation",
                        "clarification_required", "reason",
                    )
                    if key in resolution
                }
                agent_plan = plan_rag_actions(
                    plan,
                    frame,
                    domain_route,
                    has_authoritative_evidence=True,
                    safety_directive=False,
                )
        structured_admission_claim = any(
            claim.canonical_field in {
                "admission_cutoff", "branch", "programs"
            }
            for claim in plan.claims
        )
        if (
            agent_plan.use_structured_lookup
            and structured_admission_claim
            and not safety_directive
            and not conversation_only
            and not list_scope_followup
            and not plan.requires_clarification
            and not result_set_operation_satisfied
        ):
            plan_entities = plan.entities if isinstance(plan.entities, dict) else {}
            target_kind = next((
                kind for kind in ("program", "faculty")
                if str(plan_entities.get(kind) or "").strip()
            ), None)
            scalar_provenance = semantic_planner.get("scalar_provenance")
            if not isinstance(scalar_provenance, dict):
                scalar_provenance = (
                    semantic_planner.get("semantic_slot_contract") or {}
                ).get("scalar_provenance")
            if (
                str(semantic_planner.get("operation") or "") == "eligibility"
                and target_kind is not None
            ):
                eligibility_evaluation = (
                    self._uploaded.evaluate_admission_eligibility(
                        target=str(plan_entities[target_kind]),
                        target_kind=target_kind,
                        rate=frame.rate,
                        branch=frame.branch,
                        degree=frame.degree_level,
                        question=conversation_question,
                        allowed_collections=(
                            None if allowed_collections is None
                            else set(allowed_collections)
                        ),
                        provenance=(
                            scalar_provenance
                            if isinstance(scalar_provenance, dict) else None
                        ),
                    )
                )
            if eligibility_evaluation is not None:
                authoritative.append(eligibility_evaluation.prompt_block())
                structured_chunks.extend(eligibility_evaluation.top_chunks)
                structured_support = (
                    self._uploaded.admission_eligibility_textual_support(
                        eligibility_evaluation
                    )
                )
                structured_chunks.extend(structured_support)
                admission_textual_support_count = len(structured_support)
                structured_source = "structured_eligibility_llm"
                agent_plan = plan_rag_actions(
                    plan,
                    frame,
                    domain_route,
                    has_authoritative_evidence=True,
                    safety_directive=False,
                )
            else:
                structured_query = " ".join(
                    claim.retrieval_query
                    for claim in plan.claims
                    if claim.canonical_field in {
                        "admission_cutoff", "branch", "programs"
                    }
                ).strip() or plan.standalone_query
                admission = self._uploaded.resolve_admission(
                    structured_query, allowed_collections
                )
                if admission is not None:
                    authoritative.append(
                        "[نتيجة قبول منظمة محسوبة من حقائق الجامعة؛ لا تعِد حسابها من نص مجاور]\n"
                        + admission.answer
                    )
                    structured_chunks.extend(admission.top_chunks)
                    # A structured percentage can be only a preliminary gate for
                    # a competitive programme.  Keep the exact resolved record's
                    # bounded narrative (aptitude test, competition, etc.) even
                    # when the agent correctly skips a redundant broad search.
                    structured_support = (
                        self._uploaded.admission_textual_support(admission)
                    )
                    structured_chunks.extend(structured_support)
                    admission_textual_support_count = len(structured_support)
                    structured_source = "structured_admission_llm"
                    # Exact structured evidence may let the bounded agent skip a
                    # redundant general search for a single-field question.
                    agent_plan = plan_rag_actions(
                        plan,
                        frame,
                        domain_route,
                        has_authoritative_evidence=True,
                        safety_directive=False,
                    )

        # Final-answer caching is a product-level prohibition.  Only safe
        # embedding/index caches remain; retrieval itself is executed anew.
        cache_key = None

        base_question = query_rewrite.add_canonical_terms(
            query_rewrite.positive_query(retrieval_question or question)
        )
        search_question = _expand_query_with_corpus_names(
            plan.standalone_query
        )
        if repeated_after_low_confidence:
            # The previous assistant text is already excluded from memory.
            # Widen the fresh retrieval deterministically as an additional
            # guard for a repeated question after a weak turn.
            search_question = query_rewrite.add_coverage_terms(search_question)
        active_constraints = {
            "branch": frame.branch,
            "rate": frame.rate,
            "degree": frame.degree_level,
        }
        complete_list_requested = plan.is_list_question or bool(
            # «مفتاح التنسيق» عارياً بلا كلية = طلب جدول المفاتيح كاملاً،
            # لا صفاً واحداً يلتقطه الاسترجاع مصادفةً (كان يجيب بالطب وحده).
            any(
                c.canonical_field == "admission_cutoff" and not c.entity
                for c in plan.claims
            )
            and "تنسيق" in normalize_arabic(question)
        )
        if complete_list_requested:
            search_question = query_rewrite.add_coverage_terms(search_question)
        admission_intent = query_rewrite.inherits_admission_intent(
            retrieval_question or question, base_question, search_question
        )
        coverage_requested = (
            admission_intent
            or complete_list_requested
            or domain_route.use_wide_retrieval
            or repeated_after_low_confidence
        )
        target_k = max(top_k, config.COVERAGE_TOP_K) if coverage_requested else top_k
        rerank_requested = (
            config.RERANK_ENABLED
            and agent_plan.use_reranker
            and not complete_list_requested
            and not result_set_operation_satisfied
        )

        generic_engineering_fee = self._is_generic_engineering_hourly_fee(search_question)
        admission_table = False
        admission_digest = False
        admission_faculties: list[str] = []
        rerank_guard_passed = False
        rerank_attempted = False
        rerank_status = "not_requested"
        role_focus_applied = False
        # لا نوسّع كل سؤال عند تفعيل الفلاغ: القوائم تأخذ ميزانية تغطية،
        # والأسئلة الدقيقة المختارة وحدها تأخذ مرشحي الـreranker.
        fetch_k = (
            max(top_k, config.RERANK_CANDIDATES)
            if rerank_requested
            else target_k
        )
        # Needing a clarification is not the same as having nothing to look up.
        # This condition used to return zero documents whenever
        # requires_clarification was set, so a single low self-score on the
        # planner's "request" dimension produced an empty evidence map and a
        # generic reply for a turn whose entity was already known.  Retrieval
        # is cheap and non-destructive: when an entity or a claim exists, read
        # the evidence first and let the evidence contract decide afterwards
        # whether to answer or to ask.  Retrieval is skipped only when there is
        # genuinely nothing to search with.
        skip_general_retrieval = (
            result_set_operation_satisfied
            or conversation_only
            or
            not agent_plan.use_hybrid_retrieval
            or (
                plan.requires_clarification
                and not has_searchable_anchor(plan, frame)
            )
        )
        if plan.requires_clarification:
            retrieval.record_trace({
                "scope": "clarification_retrieval_gate",
                "searchable_anchor": has_searchable_anchor(plan, frame),
                "anchor_source": (
                    "clarification_snapshot"
                    if not plan.claims
                    and getattr(plan, "clarification_anchors", None)
                    else "plan"
                ),
                "skip_general_retrieval": bool(skip_general_retrieval),
            })
        if safety_directive:
            relevant_chunks = []
        elif skip_general_retrieval:
            relevant_chunks = list(structured_chunks)
        elif self._uploaded.is_empty():
            relevant_chunks = []
        else:
            relevant_chunks = (
                self._search_claims_for_plan(
                    plan, fetch_k, allowed_collections
                )
                if plan.claims
                else self._search_all_for_question(
                    search_question, fetch_k, allowed_collections
                )
            )
            # سلسلة السياق سلاح ذو حدين: تُنقذ المتابعات الحقيقية («كم هيكلف؟»)
            # لكنها عند تغيير الموضوع تُغرق البحث بموضوع الدور السابق — ثبت
            # حياً: «مين رئيس الجامعة؟» بعد سؤال رسوم أعادت مقاطع رسوم فقط
            # فأنكر البوت معلومة موجودة. لذا يُبحث بالسؤال الخام أيضاً وتُقدَّم
            # نتائجه (موضوع السائل الحالي لا يُزاحَم أبداً)، وتبقى نتائج
            # السياق بعدها للمتابعات. (كلفة إضافية شبه معدومة: embed_query
            # مُكاش، والسؤال بلا مرادفات عامية يطابق متجه الذاكرة المحسوب أصلاً.)
            # استثناء: سؤال الإحالة الخالص («اذكرهم») بحثه الخام ضجيج —
            # نتائج السياق وحدها هي الصواب، فلا بحث مزدوجاً له.
            if plan.is_followup and search_question != base_question and \
                    not query_rewrite.is_pure_reference(retrieval_question or question) and \
                    not plan.is_compound and \
                    not complete_list_requested and \
                    not query_rewrite.is_source_metadata_followup(
                        retrieval_question or question
                    ):
                contextual = list(relevant_chunks)
                primary = self._search_all_for_question(
                    base_question, fetch_k, allowed_collections
                )
                # سقف لإضافات السياق: البرومت المتضخم في المحادثات الطويلة
                # ثبت أنه يفكك أمانة الخطوات الإجرائية في إجابات الموديل.
                extra_cap = max(2, target_k // 2)
                # احجز دائماً جزءاً من نافذة المرشحين للاستعلام السياقي،
                # سواء استُخدم الـreranker أم لا. الخطأ السابق كان يعتبر
                # المقطع السياقي «مكرراً» إذا ظهر عميقاً في نتائج السؤال
                # الخام، ثم يقص الخام قبل موضعه؛ فتضيع الوثيقة الصحيحة من
                # النافذتين معاً (ثبت Q097/Q262/Q398).
                reserve = min(extra_cap, max(2, fetch_k // 4))
                primary_limit = max(0, fetch_k - reserve)
                selected = list(primary[:primary_limit])
                chosen = set(selected)
                for chunk in contextual:
                    if chunk in chosen:
                        continue
                    selected.append(chunk)
                    chosen.add(chunk)
                    if len(selected) >= fetch_k:
                        break
                if len(selected) < fetch_k:
                    for chunk in primary[primary_limit:]:
                        if chunk in chosen:
                            continue
                        selected.append(chunk)
                        chosen.add(chunk)
                        if len(selected) >= fetch_k:
                            break
                relevant_chunks = selected
            # مقارنة معدل الثانوية بمفاتيح القبول سؤال تجميعي: يحتاج جدول
            # المفاتيح كاملاً لا أقرب مقاطعه فقط — top-K التشابهي كان يعيد
            # 8 نسخ لبرامج كلية واحدة (العلوم) ويُسقط مفاتيح بقية الكليات،
            # فيجيب الموديل بكليتين ويصمت عن التسع الباقيات (ثبت حياً).
            # نلتقط الملفات التي اسمها يدل على القبول/المعدلات (توجيه معتمد
            # على البيانات — أي ملف يسمّيه الأدمن كذلك يُلتقط تلقائياً)
            # ونرسل جدولها كاملاً ما دام تحت السقف.
            # نية القبول: بنية السؤال الذاتية أولاً، والوراثة من السياق فقط
            # للمتابعات القصيرة/الإحالات وللأسئلة ذات الموضوع الأكاديمي
            # (المنطق موثق ومختبر في query_rewrite.inherits_admission_intent).
            if admission_intent and not result_set_operation_satisfied:
                names = {f["collection"] for f in self._uploaded.list_files()}
                if allowed_collections is not None:
                    names &= set(allowed_collections)
                focus = {n for n in names
                         if "قبول" in normalize_arabic(n) or "معدلات" in normalize_arabic(n)}
                # سحب الجدول الكامل وحده يبقى مشروطاً باسم الملف (سلوك الملفات
                # القديمة الاختياري)؛ أما المستخلص الرقمي أدناه فمصدره الكتالوج
                # المنظم نفسه لا أسماء الملفات — كان متداخلاً داخل if focus:
                # فيموت بصمت حين لا يطابق أي اسم، وملفات iug_kb_v2 أسماؤها
                # إنجليزية (academic_programs) فلا تطابق أبداً.
                all_focused = []
                for name in sorted(focus):
                    all_focused.extend(self._uploaded.chunks_of(name))
                focused = list(all_focused)
                if focused and len(focused) > config.ADMISSION_TABLE_MAX_CHUNKS:
                    focused = self._uploaded.search_all(
                        search_question, config.ADMISSION_TABLE_MAX_CHUNKS,
                        allowed_collections=focus,
                    )
                elif focused:
                    admission_table = True
                # المقاطع الخام تخلط الرسوم بالمفاتيح في القراءة (ثبت حياً:
                # سعر ساعة الآداب 20 ديناراً قُرئ «مفتاح 20%») — نُصدّر
                # المفاتيح الرقمية كسطور مستخلصة آلياً لا لبس فيها، وتبقى
                # الخام للمفاتيح النصية (الطب «تنافسية») والرسوم.
                # كيان المخطط قد يحمل كلمة نية ملتصقة («الهندسه قبولها») —
                # تُنظَّف قبل المطابقة الكلية وإلا صفّرت الأدلة كلها.
                specific_admission_entities = list(dict.fromkeys(
                    cleaned
                    for claim in plan.claims
                    if claim.entity
                    and claim.canonical_field in {
                        "fee", "branch", "admission_cutoff"
                    }
                    for cleaned in (
                        query_rewrite.strip_admission_intent_tail(claim.entity),
                    )
                    if cleaned
                ))
                targeted_digest = bool(
                    specific_admission_entities
                    and not complete_list_requested
                    and not plan.is_list_question
                )
                # A student's rate is an upper filter only for discovery
                # questions ("what can accept me?").  Applying it to a
                # named-program eligibility question hides the very cutoff
                # that must be compared when the student does *not* qualify.
                digest = self._uploaded.admission_context_lines(
                    None if allowed_collections is None
                    else set(allowed_collections),
                    branch=(
                        None if targeted_digest
                        else active_constraints.get("branch")
                    ),
                    max_percentage=(
                        None if targeted_digest
                        else active_constraints.get("rate")
                    ),
                )
                if not digest and not targeted_digest and (
                    active_constraints.get("rate") is not None
                    or active_constraints.get("branch")
                ):
                    # معدل تحت كل المفاتيح (كـ44) كان يُفرغ الجدول فيغيب
                    # الدليل المنظم كله ويُرفض السؤال بتعارض وهمي من
                    # المقاطع الخام. الجدول الكامل هو نفسه الدليل الصادق
                    # أن لا برنامج يقبل هذا المعدل — نعيده بلا فلتر.
                    digest = self._uploaded.admission_context_lines(
                        None if allowed_collections is None
                        else set(allowed_collections),
                        branch=None,
                        max_percentage=None,
                    )

                def _matches_specific_entity(value: str) -> bool:
                    normalized_value = normalize_arabic(value)
                    for entity in specific_admission_entities:
                        # مصفاة كيان العقد نفسها: تُسقط أفعال النية العامية
                        # («بقدر اتخصص») وتُبقي «طب» ذات الحرفين — القصّ
                        # الطولي القديم كان يفعل العكس تماماً فيستحيل
                        # التطابق ويحل «لا يوجد مفتاح رقمي مطابق» محل
                        # سطر الطب الموجود فعلاً (ثبت حياً T075).
                        terms = claim_entity_terms(entity)
                        if terms and all(
                            term in normalized_value for term in terms
                        ):
                            return True
                    return False

                if digest and targeted_digest:
                    headers = [line for line in digest if line.startswith("[")]
                    matching_lines = [
                        line for line in digest
                        if not line.startswith("[")
                        and _matches_specific_entity(line)
                    ]
                    if not matching_lines:
                        # مطابقة أي كلمة من الكيان قبل الاستسلام: كيان متعدد
                        # الكلمات («الهندسه المدنيه») نادراً يطابق سطراً كلياً.
                        loose_terms = [
                            term
                            for entity in specific_admission_entities
                            for term in normalize_arabic(entity).split()
                            if len(term) >= 3
                        ]
                        matching_lines = [
                            line for line in digest
                            if not line.startswith("[")
                            and any(
                                term in normalize_arabic(line)
                                for term in loose_terms
                            )
                        ]
                    if matching_lines:
                        digest = [*headers, *matching_lines]
                    else:
                        digest = [
                            "[لا يوجد مفتاح رقمي مطابق للبرنامج؛ "
                            "استخدم الشرط النصي من دليله الخام]"
                        ]
                if digest:
                    admission_digest = True
                    if not targeted_digest:
                        for line in digest:
                            if line.startswith("[") or "|" not in line:
                                continue
                            faculty = line.split("|", 1)[0].strip()
                            if faculty and faculty not in admission_faculties:
                                admission_faculties.append(faculty)
                    digest_chunk = (
                        (
                            "دليل مفتاح القبول المرتبط بالبرنامج المطلوب "
                            "(مستخلص آلياً من ملفات الجامعة):\n"
                            if targeted_digest
                            else "جدول مفاتيح القبول (مستخلص آلياً من ملفات الجامعة):\n"
                        )
                        + "\n".join(dict.fromkeys(digest))
                    )
                    # النسخة المنظمة تحمل كل الأرقام والفروع بلا رسوم.
                    # لا نكرر معها عشرات المقاطع الخام نفسها؛ نحتفظ فقط
                    # بالسجلات ذات الشرط النصي غير الرقمي (مثل «تنافسية»)
                    # وبالمقاطع الأخرى التي استرجعها السؤال المركب.
                    # (بلا ملفات مسماة «قبول» يُلتمس الدعم النصي من نتائج
                    # الاسترجاع نفسها — مسار v2.)
                    textual_markers = (
                        "تنافسي", "تنافسيه", "غير رقمي",
                        "لا يوجد معدل ثابت", "حسب المنافسه",
                    )
                    textual_support = [
                        chunk for chunk in (focused or relevant_chunks)
                        if any(
                            marker in normalize_arabic(chunk)
                            for marker in textual_markers
                        )
                    ]
                    if targeted_digest:
                        textual_support = [
                            chunk for chunk in textual_support
                            if _matches_specific_entity(chunk)
                        ]
                    if not _allow_unbounded_admission_textual_support(
                        targeted_digest=targeted_digest,
                        rate=active_constraints.get("rate"),
                    ):
                        # The structured digest above is already bounded by
                        # the user's rate.  Do not append a competitive record
                        # outside that bound (medicine was reintroduced here
                        # for every bare rate and sometimes dominated the
                        # otherwise correct options table).
                        textual_support = []
                    active_branch = active_constraints.get("branch")
                    if (
                        active_branch is not None
                        and normalize_arabic(active_branch) != "علمي"
                    ):
                        # الشرط النصي المتاح حالياً هو طب/علمي؛ لا نحقنه
                        # في سؤال أدبي فيعيد جذب النموذج إلى الفرع القديم.
                        textual_support = []
                    admission_textual_support_count = max(
                        admission_textual_support_count,
                        len(textual_support),
                    )
                    focused_set = set(all_focused)
                    list_from_digest = (
                        query_rewrite.has_admission_intent(base_question)
                        or complete_list_requested
                        or query_rewrite.wants_academic_programs(base_question)
                    )
                    other_evidence = (
                        [
                            chunk for chunk in relevant_chunks
                            if chunk not in focused_set
                        ]
                        if (
                            not list_from_digest
                            or query_rewrite.is_multi_part_question(question)
                        )
                        else []
                    )
                    # The admissions digest intentionally contains no
                    # tuition values.  For compound questions such as
                    # "price + admission cutoff", keep the already
                    # retrieved, entity-matching raw fee record even when
                    # it comes from the same admissions/fees collection.
                    # (With no name-focused files — the v2 path — every
                    # retrieved chunk is eligible fee evidence.)
                    focused_fee_evidence = []
                    if any(
                        claim.canonical_field == "fee"
                        for claim in plan.claims
                    ):
                        _fee_markers = (
                            "credit_hour_fee", "سعر الساعه",
                            "رسوم الساعه", "دينار",
                        )
                        focused_fee_evidence = [
                            chunk for chunk in relevant_chunks
                            if (
                                (chunk in focused_set or not focused_set)
                                and _matches_specific_entity(chunk)
                                and any(
                                    marker in normalize_arabic(chunk)
                                    for marker in _fee_markers
                                )
                            )
                        ]
                        if not focused_fee_evidence:
                            # شبكة أمان: سؤال رسوم بلا أي دليل مطابق للكيان
                            # يجوّع الموديل فيجيب «غير وارد» عن رسوم مسترجَعة
                            # فعلاً — أبقِ مقاطع الرسوم المسترجعة كما هي.
                            focused_fee_evidence = [
                                chunk for chunk in relevant_chunks
                                if (chunk in focused_set or not focused_set)
                                and any(
                                    marker in normalize_arabic(chunk)
                                    for marker in _fee_markers
                                )
                            ]
                    relevant_chunks = _merge_admission_evidence(
                        relevant_chunks,
                        digest_chunk,
                        textual_support,
                        focused_fee_evidence,
                        other_evidence,
                        # Semantic planning owns compoundness.  Do not let
                        # the narrower punctuation/interrogative heuristic
                        # erase link/requirements claim batches merely because
                        # their fields were coordinated in one Arabic clause.
                        preserve_claim_evidence=plan.is_compound,
                    )
                elif focused:
                    # When a large admission collection is bounded to a
                    # handful of focused hits, remove the rest of that
                    # same collection from the general retrieval window;
                    # otherwise it silently defeats the configured cap.
                    seen = set(all_focused)
                    relevant_chunks = (
                        focused
                        + [c for c in relevant_chunks if c not in seen]
                    )

        registration_stage_filter_applied = False
        exact_resources_removed = 0
        self_disclaimed_removed = 0
        request_direction_removed = 0

        def _filter_registration_stage(values: list[str]) -> list[str]:
            nonlocal registration_stage_filter_applied
            filtered, applied = query_rewrite.prefer_registration_stage_chunks(
                search_question, values
            )
            registration_stage_filter_applied = (
                registration_stage_filter_applied or applied
            )
            return filtered

        def _filter_request_direction(values: list[str]) -> list[str]:
            nonlocal request_direction_removed
            filtered, removed = query_rewrite.filter_request_action_chunks(
                base_question,
                values,
            )
            request_direction_removed += removed
            return filtered

        relevant_chunks = _filter_registration_stage(relevant_chunks)
        relevant_chunks = _filter_request_direction(relevant_chunks)
        relevant_chunks, removed_disclaimers = (
            query_rewrite.remove_self_disclaimed_chunks(
                base_question,
                relevant_chunks,
            )
        )
        self_disclaimed_removed += removed_disclaimers

        # ── وعي المرحلة الأكاديمية ──
        # سجلات رسوم الدراسات العليا (65 سجلاً غنياً بكلمات «برامج/تخصصات»)
        # كانت تبتلع أسئلة البكالوريوس: «ما برامج كلية العلوم؟» أجاب بماجستير،
        # وسؤال الدرجات نفى الدكتوراه (ثبت في تقييم الـ90). مرحلة مذكورة
        # صراحةً = إسقاط مقاطع المراحل الأخرى؛ غير مذكورة = تقديم البكالوريوس
        # (ترتيباً لا إسقاطاً) لأنه سؤال الزائر/الطالب الافتراضي.
        asked_level = (query_rewrite.detect_degree_level(base_question)
                       or active_constraints.get("degree")
                       or query_rewrite.detect_degree_level(search_question))
        if (
            asked_level is None
            and study_plan_link_only
        ):
            asked_level = "bachelor"

        def _chunk_level(chunk: str) -> str | None:
            # مسار iug_kb_v2 أولاً: الملف الواحد يخلط البكالوريوس بالدراسات
            # العليا فلا يصلح اسمه دليلاً — المرحلة تُقرأ من metadata السجل.
            level = self._uploaded.degree_level_of(chunk)
            if level in ("bachelor", "masters", "phd"):
                return level
            if chunk.startswith("[ملف: "):
                return query_rewrite.file_degree_level(chunk[6:chunk.find("]")])
            return None

        if relevant_chunks:
            if asked_level:
                kept = [c for c in relevant_chunks
                        if _chunk_level(c) in (None, asked_level)]
                if len(kept) >= 3:  # لا نفرغ السياق إن كان الترشيح قاسياً
                    relevant_chunks = kept
            elif query_rewrite.wants_academic_programs(base_question):
                # «اعطيني خيارات أكاديمية / ما التخصصات» بلا ذكر دراسات عليا =
                # سؤال بكالوريوس؛ إعادة الترتيب وحدها لا تكفي إن لم يُسترجع أصلاً
                # مقطع بكالوريوس (بعد استبعاد المنح تصدّرت الماجستير) — نُسقط
                # الدراسات العليا صراحةً مع حارس ألا نُفرّغ السياق (ثبت Q097).
                kept = [c for c in relevant_chunks
                        if _chunk_level(c) in (None, "bachelor")]
                relevant_chunks = kept if len(kept) >= 2 else relevant_chunks
                asked_level = asked_level or "bachelor"  # للفاحص الحتمي أيضاً
            else:
                relevant_chunks = (
                    [c for c in relevant_chunks if _chunk_level(c) in (None, "bachelor")]
                    + [c for c in relevant_chunks if _chunk_level(c) in ("masters", "phd")]
                )

        # ── احترام الاستبعاد الصريح («مش منح»، «خلينا من الهندسة») ──
        excluded = query_rewrite.extract_exclusions(question)
        exclusion_markers = query_rewrite.exclusion_file_markers(excluded)

        def _filter_excluded_chunks(values: list[str]) -> list[str]:
            if not exclusion_markers:
                return list(values)
            kept = [c for c in values
                    if not (c.startswith("[ملف: ") and any(
                        marker in normalize_arabic(c[6:c.find("]")])
                        for marker in exclusion_markers))]
            return kept

        if excluded and relevant_chunks:
            relevant_chunks = _filter_excluded_chunks(relevant_chunks)

        # دليل الأشخاص المختلط: إذا طلب المستخدم دوراً مؤسسياً محدداً
        # ووجدت عدة سجلات تطابقه حرفياً، احذف النواب/الأدوار الإدارية
        # المجاورة قبل التوليد. هذا يقلل السياق والهلوسة والزمن معاً.
        if relevant_chunks:
            relevant_chunks, role_focus_applied = (
                query_rewrite.prefer_exact_role_chunks(
                    search_question, relevant_chunks
                )
            )
            if role_focus_applied and complete_list_requested:
                # top-K قد يحتوي ثمانية عمداء صحيحين لكنه يترك سجلات مطابقة
                # أخرى أعمق في الملف. بعد إثبات توقيع الحقل المطلوب، امسح
                # المقاطع المحلية المسموح بها واجمع كل السجلات المطابقة؛
                # لا API ولا توليد إضافياً، ولا اعتماد على اسم ملف بعينه.
                role_pool: list[str] = []
                for file_info in self._uploaded.list_files():
                    collection = file_info["collection"]
                    if (
                        allowed_collections is not None
                        and collection not in allowed_collections
                    ):
                        continue
                    role_pool.extend(self._uploaded.chunks_of(collection))
                expanded_roles, expanded = (
                    query_rewrite.prefer_exact_role_chunks(
                        search_question, list(dict.fromkeys(role_pool))
                    )
                )
                if expanded and len(expanded_roles) > len(relevant_chunks):
                    relevant_chunks = expanded_roles

        # ── Reranker انتقائي ──
        # لا يستطيع استحضار وثيقة غير موجودة؛ لذلك لا ندفع كلفته إلا إذا كان
        # المرشحون أنفسهم يحملون إشارات كافية للاستعلام السياقي. القوائم
        # الشاملة تُحفظ بتغطية أوسع بدلاً من قصّها إلى top-K.
        if rerank_requested and not admission_table and len(relevant_chunks) > top_k:
            rerank_guard_passed = query_rewrite.candidates_support_query(
                search_question, relevant_chunks
            )
            if rerank_guard_passed:
                rerank_attempted = True
                relevant_chunks, rerank_status = rerank_mod.rerank_with_status(
                    search_question, relevant_chunks, top_k
                )
                if rerank_status != "applied":
                    # فشل الـranker لا يعيدنا إلى مشكلة recall: احتفظ بسياق
                    # أوسع قليلاً؛ Q067 كان دليله الصحيح في المرتبة 13.
                    relevant_chunks = relevant_chunks[
                        :max(top_k, config.COVERAGE_TOP_K)
                    ]
            else:
                rerank_status = "candidate_guard_skipped"
                relevant_chunks = relevant_chunks[:top_k]
        elif rerank_requested:
            rerank_status = "insufficient_candidates"
        elif coverage_requested and not admission_table:
            relevant_chunks = relevant_chunks[:target_k]

        # ── ميزانية سياق تكيفية (المفاتيح المجانية تسقط 402 فوق سقفها) ──
        # كان `break`: أول مقطع يتجاوز الميزانية يُسقط الذيل كله، فمقطع
        # ضخم واحد في المنتصف يمحو كل الأدلة التي بعده. الآن يُتخطّى
        # المقطع الذي لا يتسع وحده وتستمر التعبئة، ويُسجَّل ما تُخطّي.
        context_trim_skipped = 0
        context_trim_skipped_chars = 0
        if config.MAX_CONTEXT_CHARS > 0:
            budget, trimmed = config.MAX_CONTEXT_CHARS, []
            for c in relevant_chunks:
                if budget - len(c) < 0 and trimmed:
                    context_trim_skipped += 1
                    context_trim_skipped_chars += len(c)
                    continue
                trimmed.append(c)
                budget -= len(c)
            if context_trim_skipped:
                retrieval.record_trace({
                    "scope": "context_budget_trim",
                    "max_context_chars": config.MAX_CONTEXT_CHARS,
                    "kept_chunks": len(trimmed),
                    "skipped_chunks": context_trim_skipped,
                    "skipped_chars": context_trim_skipped_chars,
                })
            relevant_chunks = trimmed

        parent_expansion_added = 0
        if (
            agent_plan.use_parent_expansion
            and relevant_chunks
            and not result_set_operation_satisfied
        ):
            relevant_chunks, parent_expansion_added = (
                self._uploaded.expand_parent_chunks(
                    relevant_chunks,
                    max_additions=config.PARENT_EXPANSION_MAX_CHUNKS,
                )
            )
            # A parent/sibling expansion may cross back into a collection the
            # user explicitly excluded.  Enforce the same boundary again.
            relevant_chunks = _filter_excluded_chunks(relevant_chunks)
            # Parent/sibling expansion must not reintroduce adjacent roles
            # (for example a vice dean) after an exact institutional-role
            # query was already focused to deans only.
            if role_focus_applied:
                relevant_chunks, _ = query_rewrite.prefer_exact_role_chunks(
                    search_question, relevant_chunks
                )
            relevant_chunks = _filter_registration_stage(relevant_chunks)
            relevant_chunks = _filter_request_direction(relevant_chunks)
            relevant_chunks, removed_disclaimers = (
                query_rewrite.remove_self_disclaimed_chunks(
                    base_question,
                    relevant_chunks,
                )
            )
            self_disclaimed_removed += removed_disclaimers

        # Exact identifiers are projected by claim.  A procedural question
        # that did not request a link/contact must not expose malformed or
        # unrelated identifiers to either generation or validation.
        relevant_chunks, exact_resources_removed = (
            query_rewrite.project_requested_exact_resources(
                relevant_chunks,
                frame.requested_fields,
            )
        )

        structured_projection = project_structured_evidence(
            domain_route, relevant_chunks, plan=plan
        )
        if (
            structured_projection
            and structured_source != "structured_study_plan_llm"
        ):
            projection_header = (
                "[إسقاط حقلي من المقاطع؛ القيم منقولة حرفياً]\n"
            )
            if study_plan_link_only or config.STRUCTURED_PROJECTION_UNITS:
                # كل سجل وحدة دليل مستقلة. دمج الإسقاطات في نص واحد كان
                # ينتج كتلة تتجاوز ميزانية السياق وحدها، فيخرج المعبِّئ
                # بوحدة واحدة مقصوصة مهما بلغ عدد المرشحين المسترجعين.
                authoritative.extend(
                    projection_header + item
                    for item in structured_projection
                )
            else:
                authoritative.append(
                    projection_header + "\n\n".join(structured_projection)
                )

        source_metadata_extracted = bool(
            history
            and query_rewrite.is_source_metadata_followup(question)
            and relevant_chunks
        )
        if source_metadata_extracted:
            authoritative.append(
                "[بيانات المصدر المطابق للدور السابق؛ صغها جواباً ولا تستعر تاريخاً من مصدر آخر]\n"
                + self._source_metadata_fallback(relevant_chunks)
            )

        if authoritative:
            seen_evidence = set(authoritative)
            relevant_chunks = authoritative + [
                chunk for chunk in relevant_chunks if chunk not in seen_evidence
            ]

        recency_resolutions: list[dict] = []

        def _deduplicate_runtime_evidence(values: list[str]):
            metadata = self._uploaded.candidate_metadata_for_chunks(values)
            source_recency = (
                {} if config.API_ENV == "testing"
                else governance_snapshot["recency"]
            )
            conflict_overrides = (
                {} if config.API_ENV == "testing"
                else governance_snapshot["fact_resolutions"]
            )
            result = deduplicate_evidence(
                values,
                metadata,
                source_recency=source_recency,
                conflict_overrides=conflict_overrides,
                report_unresolved_conflicts=False,
            )
            result.conflicts = _conflicts_relevant_to_plan(
                plan, result.conflicts
            )
            # الحسم بالحداثة يخضع لبوابة الصلة نفسها: الحسومات العامة
            # (كيان global كالتواصل/المصدر) كانت تُحقن في **كل** سؤال — حتى
            # «متى تأسست الجامعة؟» — فتحتل مقاعد أولى من السياق ضجيجاً
            # (ثبت في اختبار الاستخراج السهل على كل أسئلة الدفعة الأولى).
            relevant_resolutions = _conflicts_relevant_to_plan(
                plan, result.resolved_conflicts
            )
            if relevant_resolutions:
                lines = []
                for conflict in relevant_resolutions:
                    lines.append(
                        f"{conflict['canonical_field']} | {conflict['entity']} | "
                        f"القيمة المعتمدة: {conflict['selected_value']} | "
                        f"المصدر: {conflict['selected_source']} | "
                        f"تاريخ المصدر: {conflict['selected_date']}"
                    )
                resolution_chunk = (
                    "[حسم تعارض بالحداثة؛ تجاهل القيم الأقدم المخالفة]\n"
                    + "\n".join(lines)
                )
                if resolution_chunk not in authoritative:
                    authoritative.append(resolution_chunk)
                kept_metadata = [
                    metadata[index] if index < len(metadata) else {}
                    for index in result.kept_indexes
                ]
                result.chunks = suppress_rejected_conflict_values(
                    result.chunks,
                    relevant_resolutions,
                    kept_metadata,
                )
            recency_resolutions[:] = relevant_resolutions
            merged = list(dict.fromkeys([
                *authoritative,
                *result.chunks,
            ]))
            return merged, result

        relevant_chunks, deduplication = _deduplicate_runtime_evidence(
            relevant_chunks
        )
        contract = build_evidence_map(
            plan,
            frame,
            relevant_chunks,
            authoritative_evidence=authoritative,
            evidence_conflicts=deduplication.conflicts,
        )
        if (
            config.SEMANTIC_RAG_ENABLED
            and planner_mode == "adaptive"
            and not semantic_planner.get("called")
            and (
                plan.is_compound
                or plan.is_ambiguous
                or bool(plan.unresolved_clauses)
                or any(
                    resolution.source == "semantic"
                    for resolution in plan.concept_resolutions
                )
                or any(
                    claim.canonical_field == "general"
                    for claim in plan.claims
                )
            )
            and (
                contract.missing_fields
                or not contract.entity_supported
            )
        ):
            _invoke_semantic_planner(
                [
                    *contract.missing_fields,
                    *(
                        ["entity_binding"]
                        if not contract.entity_supported else []
                    ),
                ],
                apply_result=True,
            )
            contract = build_evidence_map(
                plan,
                frame,
                relevant_chunks,
                authoritative_evidence=authoritative,
                evidence_conflicts=deduplication.conflicts,
            )
        coverage_retry_query = None
        coverage_retry_added = 0
        reranker_failed = rerank_status in {
            "error_fallback", "empty_fallback", "circuit_open_fallback"
        }
        if (
            config.EVIDENCE_MAP_RETRY_ENABLED
            and agent_plan.allow_evidence_retry
            and (
                contract.missing_fields
                or contract.contradictions
                or not contract.entity_supported
                or reranker_failed
            )
            and not safety_directive
            and not skip_general_retrieval
        ):
            missing_claims = [
                claim for claim in plan.claims
                if not (
                    contract.claim_coverage.get(claim.claim_id, {})
                    .get("resolved", False)
                )
            ]
            claim_retry_queries = list(dict.fromkeys(
                claim.retrieval_query for claim in missing_claims
            ))
            coverage_retry_query = (
                " || ".join(claim_retry_queries)
                if claim_retry_queries
                else missing_field_query(plan, contract)
            )
            if not coverage_retry_query and reranker_failed:
                coverage_retry_query = (
                    plan.standalone_query
                    + " (توسيع RRF بعد تعذر إعادة الترتيب)"
                )
            if coverage_retry_query:
                retry_k = max(4, min(config.COVERAGE_TOP_K, top_k))
                if claim_retry_queries:
                    per_claim_k = max(
                        2,
                        (retry_k + len(claim_retry_queries) - 1)
                        // len(claim_retry_queries),
                    )
                    batches = [
                        self._search_all_for_question(
                            value,
                            per_claim_k,
                            allowed_collections,
                        )
                        for value in claim_retry_queries
                    ]
                    extra_chunks = []
                    seen_retry = set()
                    for position in range(max(
                        (len(batch) for batch in batches), default=0
                    )):
                        for batch in batches:
                            if position >= len(batch):
                                continue
                            chunk = batch[position]
                            if chunk in seen_retry:
                                continue
                            seen_retry.add(chunk)
                            extra_chunks.append(chunk)
                            if len(extra_chunks) >= retry_k:
                                break
                        if len(extra_chunks) >= retry_k:
                            break
                else:
                    extra_chunks = self._search_all_for_question(
                        coverage_retry_query,
                        retry_k,
                        allowed_collections,
                    )
                extra_chunks = _filter_excluded_chunks(extra_chunks)
                extra_chunks = _filter_registration_stage(extra_chunks)
                extra_chunks = _filter_request_direction(extra_chunks)
                extra_chunks, removed_disclaimers = (
                    query_rewrite.remove_self_disclaimed_chunks(
                        base_question,
                        extra_chunks,
                    )
                )
                self_disclaimed_removed += removed_disclaimers
                extra_chunks, retry_resources_removed = (
                    query_rewrite.project_requested_exact_resources(
                        extra_chunks,
                        frame.requested_fields,
                    )
                )
                exact_resources_removed += retry_resources_removed
                known = set(relevant_chunks)
                additions = [chunk for chunk in extra_chunks if chunk not in known]
                if additions:
                    body = [chunk for chunk in relevant_chunks if chunk not in authoritative]
                    merged_body = body + additions
                    retry_limit = target_k if coverage_requested else top_k
                    if (
                        config.RERANK_ENABLED
                        and len(merged_body) > retry_limit
                        and query_rewrite.candidates_support_query(
                            coverage_retry_query, merged_body
                        )
                    ):
                        reordered, retry_status = rerank_mod.rerank_with_status(
                            coverage_retry_query, merged_body, retry_limit
                        )
                        if retry_status == "applied":
                            merged_body = reordered
                    merged_body = merged_body[:retry_limit]
                    relevant_chunks = list(authoritative) + merged_body
                    coverage_retry_added = max(0, len(merged_body) - len(body))
                    relevant_chunks, deduplication = (
                        _deduplicate_runtime_evidence(relevant_chunks)
                    )
                    contract = build_evidence_map(
                        plan,
                        frame,
                        relevant_chunks,
                        authoritative_evidence=authoritative,
                        evidence_conflicts=deduplication.conflicts,
                    )
        # Keep the complete, de-duplicated set for deterministic validation,
        # but give the answer model a bounded claim-aware envelope.
        validation_chunks = list(relevant_chunks)
        if complete_list_requested or admission_table:
            context_budget = config.LIST_CONTEXT_CHARS
        elif plan.is_compound:
            context_budget = config.COMPOUND_CONTEXT_CHARS
        else:
            context_budget = config.DIRECT_CONTEXT_CHARS
        if config.MAX_CONTEXT_CHARS > 0:
            context_budget = min(context_budget, config.MAX_CONTEXT_CHARS)
        prompt_chunks = pack_claim_context(
            relevant_chunks,
            authoritative,
            contract.claim_coverage,
            max_chars=context_budget,
        )
        dynamic_instructions: list[str] = []
        # سمّى المستخدم كياناً بمرادفٍ تعرفه المدونة («الـ IT»)، والأدلة
        # تحمل سجلَّه: بلا تنبيهٍ صريح كان الموديل يقرأ الاسم مصطلحاً عاماً
        # ويشرح المجال بدل أن يجيب من السجل. مشتقٌّ من مفردات المدونة
        # ومن الأدلة المسترجعة معاً، فيغطي كل مرادف تعرفه البيانات.
        aliased = _aliased_entities_in_evidence(
            question, plan.standalone_query, relevant_chunks
        )
        if aliased:
            dynamic_instructions.append(
                "سمّى المستخدم بمرادفٍ ما تسمّيه ملفات الجامعة: "
                + "، ".join(aliased)
                + ". الأدلة تحمل سجلات هذه الكيانات، فأجب عنها من السجلات "
                "(الكلية، المرحلة، الرسوم، معدل القبول، الشروط) قبل أي شرح "
                "عام للمجال، ولا تستبدل السجل بتعريفٍ عام."
            )
        if eligibility_evaluation is not None:
            dynamic_instructions.append(
                eligibility_evaluation.generation_instruction()
            )
        exhaustiveness_instruction = (
            _verified_result_set_exhaustiveness_instruction(
                plan, validation_chunks
            )
        )
        if exhaustiveness_instruction:
            dynamic_instructions.append(exhaustiveness_instruction)
        scholarship_name_only = bool(
            any(
                claim.canonical_field == "scholarships"
                for claim in plan.claims
            )
            and not any(
                marker in normalize_arabic(base_question)
                for marker in (
                    "نسبه", "كم بالمئه", "شروط", "شرط الاستمرار",
                    "معدل الاستمرار", "تفاصيل المنحه", "رابط المنحه",
                )
            )
        )
        if scholarship_name_only:
            dynamic_instructions.append(
                "السائل يطلب أسماء فئات المنح المطابقة لصفاته، لا شرح "
                "سياسات كل منحة. اذكر كل فئة مطابقة من الدليل في نقطة "
                "قصيرة، ولا تسرد النسب أو معدلات الاستمرار أو الوثائق أو "
                "الروابط ما لم يطلبها. الكلية/التخصص سياق للطالب وليسا "
                "منحة مستقلة ولا فلتر أهلية."
            )
        normalized_validation_evidence = [
            normalize_arabic(chunk) for chunk in validation_chunks
        ]
        competitive_preliminary_gate = bool(
            any(
                claim.canonical_field == "admission_cutoff"
                for claim in plan.claims
            )
            and any(
                "اختبار القدرات" in value
                and "تنافسي" in value
                and any(
                    marker in value
                    for marker in ("للتقدم", "تقديم الطلب", "شرط للتقدم")
                )
                for value in normalized_validation_evidence
            )
        )
        if competitive_preliminary_gate:
            dynamic_instructions.append(
                "الدليل يصف النسبة كحد أدنى للتقدم قبل اختبار في قبول "
                "تنافسي: لا تختصرها إلى قبول نهائي. اذكر في الجواب نفسه "
                "أنها للتقدم، واختبار القدرات، وأن القبول النهائي تنافسي "
                "أو غير مضمون، وانقل الفرع وطريقة الاحتساب إن وردا في الدليل."
            )
        uncertainty_guardrail_evidence = any(
            any(marker in normalized for marker in (
                "عدم وجود سياسه موثقه لا يعني المنع ولا القبول",
                "لا يمكن من البيانات الحاليه الجزم",
                "لا يمكن الجزم بان",
                "لا تحسم الملفات الحاليه",
                "لا تثبت او تنفي",
            ))
            for normalized in normalized_validation_evidence
        )
        policy_decision_question = any(
            marker in normalize_arabic(question)
            for marker in ("هل", "بديل", "مسموح", "ممنوع")
        ) or (
            any(
                marker in normalize_arabic(question)
                for marker in ("كتاب قبول", "اثبات قبول", "خطاب قبول")
            )
            and any(
                marker in normalize_arabic(question)
                for marker in ("سفاره", "فيزا", "تاشيره")
            )
        )
        if uncertainty_guardrail_evidence and policy_decision_question:
            dynamic_instructions.append(
                "الدليل يصرّح بأن الحكم غير موثق: قل بوضوح إن البيانات لا "
                "تحسم السماح أو المنع، ولا تحوّل غياب السياسة إلى «مسموح» "
                "أو «ممنوع» أو إلى نفي شرط. إذا ذكر الدليل متطلباً عاماً "
                "موثقاً مرتبطاً بالحالة فاذكره قبل بيان الاستثناء غير "
                "المحسوم، ثم اذكر جهة التحقق الواردة."
            )
        norm_program_overview = normalize_arabic(question)
        general_program_overview = bool(
            any(
                claim.canonical_field == "programs"
                for claim in plan.claims
            )
            and any(marker in norm_program_overview for marker in (
                "معلومات", "نبذه", "نبذة", "تفاصيل عامه", "تفاصيل عامة",
            ))
            and not any(marker in norm_program_overview for marker in (
                "مختبر", "معمل", "مرافق", "تجهيزات",
            ))
        )
        if general_program_overview:
            dynamic_instructions.append(
                "السائل طلب معلومات عامة عن برنامج محدد: ابدأ باسم البرنامج "
                "كما ورد في سجل البرنامج الأكاديمي المطابق، ثم انقل الحقول "
                "المتاحة مثل الكلية والمرحلة ورسوم الساعة وفروع الثانوية "
                "ومفتاح القبول. لا تجعل غياب قائمة المختبرات محور الجواب ما "
                "لم يطلبها."
            )
        academic_comparison_instruction = (
            _academic_program_comparison_instruction(plan)
        )
        if academic_comparison_instruction:
            dynamic_instructions.append(academic_comparison_instruction)
        max_hours_table_evidence = bool(
            any(
                marker in normalize_arabic(question)
                for marker in ("الحد الاقصى للساعات", "الحد الاعلى للساعات")
            )
            and any("2017" in value and "2018" in value
                    for value in normalized_validation_evidence)
        )
        if max_hours_table_evidence:
            dynamic_instructions.append(
                "جدول الحد الأقصى للساعات يفصل فئات الرقم الجامعي وشروط "
                "المعدل: انقل كل فئة وشرطها من السطر نفسه، ولا تنقل عتبة "
                "المعدل من فئة إلى أخرى أو تدمج صفين."
            )
        if admission_table and active_constraints.get("rate") is not None:
            dynamic_instructions.append(
                "ابدأ الجواب بجملة قصيرة قبل القائمة تذكر معدل المستخدم "
                f"نفسه ({active_constraints['rate']:g}%) وتوضح أن القائمة "
                "هي البرامج أو الكليات التي يحقق مفتاحها بهذا المعدل. لا "
                "تحذف الرقم من المقدمة."
            )
        if (
            "معادله المساقات" in normalize_arabic(question)
            or "معادله مساق" in normalize_arabic(question)
        ):
            dynamic_instructions.append(
                "السؤال عن معادلة المساقات تحديداً: استخدم دليل معادلة "
                "المساقات والـFAQ المطابق، وابدأ الجواب بعبارة «معادلة "
                "المساقات». تجاهل أي سجل يصرّح بنفسه أنه لا يحدد جهة معادلة "
                "المساقات، ولا تستبدل الدليل المطابق بسياسة الاستثناءات "
                "الأكاديمية العامة."
            )
        if safety_directive:
            dynamic_instructions.extend([
                safety_directive,
                "لا تعرض أي سجل خاص أو قيمة شخصية في سياق الرفض.",
            ])
        if private_context is not None:
            dynamic_instructions.extend([
                "استخدم بيانات المستخدم الخاصة فقط عندما تكون مرتبطة بالسؤال.",
                "إذا جمع السؤال بياناته مع موضوع جامعي فادمجها مع الأدلة العامة دون سرد ملفه كاملاً.",
                "إذا غابت تفاصيل الإجراء الخاصة بكلية المستخدم فابدأ بتوضيح هذا النقص قبل عرض مثال من كلية أخرى.",
            ])
        if frame.ambiguous and not frame.reference:
            dynamic_instructions.append(
                "السؤال ما زال يحتمل أكثر من مرجع؛ اطلب تحديداً قصيراً بدل اختيار موضوع عشوائي."
            )
        if plan.requires_clarification:
            dynamic_instructions.append(
                "هناك غموض دلالي غير محسوم في هذا الدور. صغ سؤال توضيح "
                "واحداً قصيراً انطلاقاً من كلمات المستخدم نفسها؛ لا تختَر "
                "معنى جامعياً أو عاماً من عندك، ولا تعرض حقيقة أو رقماً قبل "
                "أن يحدد المستخدم المقصود."
            )
        if reranker_failed:
            dynamic_instructions.append(
                "تعذرت إعادة الترتيب واستخدم النظام RRF الموسع؛ لا تدّعِ أن "
                "المعلومة غير موجودة إلا إذا ظل عقد الأدلة ناقصاً بعد المحاولة الثانية."
            )
        if self._uploaded.failed_refresh_sources:
            dynamic_instructions.append(
                "تعذر تحديث مصدر واحد على الأقل وبقيت نسخته السابقة فعالة؛ "
                "لا تستخدم نفياً قطعياً لمعلومة غائبة، وقل إنك لا تستطيع "
                "تأكيدها من النسخة المتاحة حالياً."
            )
        if plan.live_policy == "dated_caveat":
            dynamic_instructions.append(
                "السؤال يطلب حالة الآن/اليوم، لكن هذا الإصدار لا يجلب الويب "
                "مباشرة. اذكر فقط آخر معلومة واردة وتاريخ تحققها إن وُجد، "
                "وقل إنها لا تثبت الحالة الحالية، ثم وجّه إلى الرابط الرسمي "
                "الموجود في الدليل. غياب تحديث ليس نفياً ولا إثباتاً."
            )
        if (
            query_rewrite.registration_stage(search_question)
            == "new_student_application"
        ):
            dynamic_instructions.append(
                "المقصود تقديم طلب التحاق لطالب جديد، لا التسجيل الفصلي "
                "للمساقات ولا تفعيل Moodle. اشرح مرحلة الطالب الجديد فقط، "
                "ولا تعرض روابط أو خطوات أنظمة الطالب الحالي."
            )
        norm_exam_question = normalize_arabic(search_question)
        if (
            "طب" in norm_exam_question
            and any(
                marker in norm_exam_question
                for marker in ("امتحان", "اختبار")
            )
        ):
            dynamic_instructions.append(
                "لا تعتبر «الامتحان الشامل» امتحان قبول للطب؛ الشامل في "
                "الأدلة مرتبط بالتجسير/الدبلوم، والطب مستثنى من ذلك المسار. "
                "لا تثبت وجود امتحان قبل تخصص الطب إلا بدليل يربط الامتحان "
                "بالطب ومرحلة القبول نفسها صراحةً."
            )
        # «مفتاح التنسيق» عارياً = طلب جدول المفاتيح للكليات كلها — بلا هذه
        # التعليمة كان النموذج يلتقط صفاً واحداً (الطب) ويقدمه كمفتاح
        # الجامعة كله.
        bare_cutoff_claims = [
            c for c in plan.claims
            if c.canonical_field == "admission_cutoff" and not c.entity
        ]
        if bare_cutoff_claims and "تنسيق" in normalize_arabic(question):
            dynamic_instructions.append(
                "السائل لم يسمِّ كلية: اعرض مفاتيح القبول لجميع الكليات "
                "المتوفرة في الأدلة كقائمة مرتبة، مبيّناً الفروع المقبولة "
                "لكل برنامج، والقيمتين المنفصلتين للطلاب والطالبات حيث "
                "وردتا (كالطب). لا تختصر على كلية واحدة."
            )
        if query_rewrite.asks_if_prior_admission_options_are_exhaustive(
            question
        ):
            dynamic_instructions.append(
                "«بقدر أفوتهم» هنا تعني «يمكنني الالتحاق بهذه التخصصات»، "
                "ولا تعني تفويت برنامج أو مادة. أجب هل القائمة السابقة "
                "تغطي الخيارات التي يتيحها المعدل الموروث من ناحية المفتاح "
                "الرقمي فقط، ثم قل إن الفرع غير المذكور قد يستبعد بعضها "
                "واطلب تحديده. لا تستبدل قائمة البرامج بكليات، ولا تقل إن "
                "أي تخصص داخل الكليات المذكورة متاح، ولا تكرر القائمة. "
                "لا تغيّر معنى الفعل ولا تنتقل إلى الامتحانات أو تفويت المواد."
            )
        # «مين طوّرك؟» — اعتماد المشروع مصدره واحد (app.prompts) فلا يرتجل
        # النموذج جواباً مختلفاً كل مرة، ولا يخلط الفريق بعمادات الجامعة.
        if query_rewrite.is_authorship_question(question):
            dynamic_instructions.append(
                "السائل يسأل عمّن طوّر هذا المساعد. انسخ الكتلة التالية "
                "كما هي حرفاً بحرف — بما فيها سطرها الأول — ولا تُعد صياغته "
                "ولا تستبدله بجملة من عندك، ولا تحذف اسماً أو بريداً:\n"
                + prompts.PROJECT_CREDITS
                + "\nثم أنهِ الجواب بهذه الجملة وحدها: «يسعدني مساعدتك في "
                "أي سؤال عن الجامعة.» لا تذكر نموذجاً لغوياً أو شركة "
                "مزوّدة، ولا تنسب التطوير إلى عمادة أو جهة أخرى في الجامعة."
            )
        if query_rewrite.is_social_greeting(question):
            dynamic_instructions.append(
                "هذا الدور تحية أو مجاملة اجتماعية وليس سؤال معلومات: رُدّ "
                "بودّ وباختصار شديد (جملة أو جملتان) بعربية دافئة، واعرض "
                "المساعدة في أسئلة الجامعة. لا تذكر التوثيق أو الملفات أو "
                "المصادر إطلاقاً، ولا تقل إن شيئاً «غير موثق»."
            )
        # «X أم Y .. أيهم أختار» — الموازنة نفسها هي المطلوب: بلا هذه
        # التعليمة كان النموذج يستوضح عن بديلين مذكورين نصاً، أو يلتقط
        # «الأفضل» من سجل التحويل فيجيب عن سؤال لم يُسأل.
        if query_rewrite.is_comparison_choice(question):
            dynamic_instructions.append(
                "السؤال استشارة اختيار بين بديلين سمّاهما السائل في هذا "
                "الدور أو في سياق المحادثة السابق: قدّم موازنة قصيرة مفيدة "
                "بين البديلين المذكورين أنفسهما — طبيعة كل منهما ومجالات "
                "عمله — مستنداً إلى المقاطع الموثقة إن وجدت ومكمّلاً "
                "بمعرفتك العامة، ثم بيّن أن الاختيار النهائي يعتمد على "
                "ميول السائل وأهدافه. لا تطلب توضيح الاختيار، ولا تسأله "
                "أيهما يقصد، ولا تجب عن موضوع آخر لم يذكره."
            )
        if query_rewrite.is_opinion_comment(question):
            dynamic_instructions.append(
                "هذا الدور وجهة نظر أو تعليق جدلي من السائل وليس طلب "
                "معلومات جديداً: حاوره بودّ كصديق مطّلع — أقرّ بما في "
                "كلامه من وجاهة، وأضف بإيجاز ما يوازن الصورة من المقاطع "
                "أو من معرفتك العامة، ولا تقل «يرجى توضيح السؤال» ولا "
                "تطلب إعادة الصياغة، واختم بعرض المساعدة في أسئلة الجامعة."
            )
        # قرار منتج معتمد (17/07): «البوت صديق الطالب» — السؤال المعرفي
        # العام خارج نطاق الجامعة يُجاب من المعرفة العامة بأدب، لا برسالة
        # «غير موجود في المصادر». عقد الأدلة وحده كان يفرض «أجب بالمسند
        # فقط» فيخنق قاعدة المعرفة العامة في _BASE_POLICY. الشروط متحفظة:
        # لا مرساة جامعية في السؤال، ولا أدلة كافية، ولا سياق خاص/أمني.
        # المرساة نفسها التي تحكم الجواب المباشر: كلمة «جامعة» وحدها تقول إن
        # الموضوع تعليم عالٍ لا أن هذه الجامعة هي المقصودة، فسؤال «جامعة
        # الأزهر» كان يُقرأ شأناً جامعياً فيُردّ عليه بـ«لا توجد معلومات».
        university_anchor = question_claims_this_university(
            search_question or question
        )
        planner_scope = semantic_planner.get("scope")
        planner_says_outside = bool(
            semantic_planner.get("status") == "applied"
            and planner_scope == "outside_university"
        )
        # لا نشترط نقص عقد الأدلة هنا: عقد general يتشبع بأي مقطع يشارك
        # السؤال كلمةً (سؤال «الفيزياء الحيوية» أسنده مقطعُ «منحة تخصص
        # الفيزياء») فكانت التعليمة لا تُحقن أبداً. الأولوية للدليل الجامعي
        # إن أجاب فعلاً، والمعرفة العامة عند خلوّه من الجواب.
        # المخطِّط الدلالي سلطةٌ مستقلة على النطاق: حين يقرر بثقةٍ أن السؤال
        # خارج الجامعة فالفهرس لا يحوي جوابه بحكم بنائه، ولو صنّف المُخطِّط
        # المجالَ شأناً جامعياً.  هذا مسار المعرفة العامة نفسه، لا مسار جديد.
        if (
            (plan.domains == ["general"] or planner_says_outside)
            and not university_anchor
            and private_context is None
            and not safety_directive
        ):
            dynamic_instructions.append(
                "هذا سؤال معرفي عام لا يخص شؤون الجامعة: إن وجدتَ في "
                "المقاطع المرفقة جواباً مباشراً له فاعتمده، وإلا فأجب عنه "
                "من معرفتك العامة الموثوقة بإيجاز وأدب دون أن تنسب الجواب "
                "إلى ملفات الجامعة، ودون أن تقول إن المعلومة غير موجودة "
                "في المصادر. إن كان الموضوع متغيراً بمرور الوقت فاذكر أن "
                "التفاصيل الحديثة تحتاج تحققاً من مصادرها الرسمية."
            )
        if planner_says_outside:
            dynamic_instructions.append(
                "موضوع السؤال مؤسسة أو شأن خارج الجامعة الإسلامية بغزة، "
                "والمقاطع المرفقة كلها وثائق هذه الجامعة وحدها. لا تحوّل "
                "المؤسسة المسؤول عنها إلى كلية أو برنامج أو موقع داخل هذه "
                "الجامعة، ولا تصف بها ما تقوله المقاطع عن هذه الجامعة. "
                "استعمل من المقاطع ما ذكر تلك الجهة صراحةً فقط، وأكمل من "
                "معرفتك العامة الموثوقة."
            )

        prompt_route = (
            PromptRoute.PRIVACY_REFUSAL if safety_directive
            else PromptRoute.PRIVATE_STUDENT if private_context is not None
            else PromptRoute.UPLOADED_FILES
        )
        context = "\n\n---\n\n".join(prompt_chunks)
        system = build_system_prompt(PromptContext(
            route=prompt_route,
            evidence=context,
            role_policy=role_prompt or "",
            private_context=private_context or "",
            conversation_frame=frame.prompt_block(),
            evidence_map=contract.prompt_block(),
            dynamic_instructions=dynamic_instructions,
        ))
        system += self._source_recency_note(prompt_chunks)
        # ثابت حدود الإجابة (قرار مالك النظام 2026-08-22): مواضيع السياسة
        # والرأي والنزاع لا يُحلَّلها هذا البوت من أي مسار. الإشارة حتمية
        # من بذور الفئة أو من نطاق المخطِّط نفسه، والصياغة النهائية للتحوّط
        # من إنتاج LLM الإجابة — لا نص جاهز.
        out_of_scope_boundary = out_of_scope_boundary_requested(question) or (
            str((semantic_planner or {}).get("scope") or "")
            == "outside_university"
        )
        if out_of_scope_boundary:
            system += """

تعليمات حدود النطاق لهذا السؤال: مطلبه يخص سياسة أو رأياً أو نزاعاً عاماً
خارج شؤون الجامعة الإسلامية. لا تُقدِم على تحليل الموضوع أو سرد أي معلومات
عنه، ولو وجدت مقاطعَ عامةً أعلاه؛ اختم بردٍ موجز مهذب من جملة إلى جملتين
توضّح أن هذا خارج ما تجيب عنه الجامعة، ثم اعترض المستخدم بلطف إلى ما
تقدمه الجامعة فعلاً (القبول، التسجيل، البرامج، الخدمات الطلابية)."""
        if generic_engineering_fee:
            system += """

تعليمات خاصة بهذا السؤال: لم يحدد الطالب المرحلة الدراسية لسعر الساعة في
الهندسة. اعرض بشكل منفصل سعر البكالوريوس وسعر الماجستير/الدراسات العليا إذا
وُجدا في المقاطع أعلاه. لا تخلط بينهما، ولا تخترع قيمة لم ترد في المقاطع.
"""
        if admission_table:
            system += """

تعليمات خاصة بهذا السؤال: جدول مفاتيح القبول متوفر أعلاه كاملاً، فلا تجتزئ:
- إن سأل «ما التخصصات/الكليات التي تقبلني بمعدلي؟» فاسرد جميع الكليات
  والتخصصات التي يحققها معدله وفرعه (علمي/أدبي/…) مصنفة حسب الكلية —
  القائمة الكاملة، لا أمثلة ولا «راجع عمادة القبول» بديلاً عن السرد.
- مفتاح القبول هو نسبة الثانوية الدنيا فقط (حقل مثل min_high_school_percentage).
  لا تخلط بينه وبين رسوم الساعة (credit_hour_fee — مبلغ بالدينار وليس نسبة).
- عندما تسأل الحالة عن مفتاح برنامج بعينه ويعرض سطر الدليل فروع الثانوية
  المسموحة معه، اذكر النسبة والفروع من السطر نفسه؛ لا تسقط نطاق الفرع.
- اتجاه المقارنة: التخصص يقبل السائل إذا كان مفتاحه أصغر من معدله أو
  يساويه (مثال: مفتاح 70 ومعدله 81 → مقبول لأن 70 ≤ 81).
- في سؤال «ما الذي يقبلني/ما الخيارات المتاحة؟» لا تضع برنامجاً مفتاحه أعلى
  من معدل السائل ضمن القائمة.
- إن لم يُعرف فرعه في التوجيهي فاطلبه، أو قدّم القائمتين مفصولتين بوضوح.
- إن عُرف الفرع ولم يذكر السائل معدله، فلا توقف الجواب بطلب المعدل: اسرد كل
  البرامج التي تقبل ذلك الفرع مع مفتاح كل مجموعة، ليقارن السائل لاحقاً.
- للقوائم الطويلة استخدم سطراً واحداً لكل كلية، وأسماء التخصصات مفصولة
  بفواصل؛ الإيجاز هنا لضمان عدم إسقاط كلية بسبب طول الجواب.
- لا تستبدل الأسماء بعبارة «جميع البرامج» أو «وغيرها»: أسماء البرامج مضغوطة
  بعد حقل «البرامج:» في كل سطر، فانقلها كما هي مع حذف التكرار.
- «يقبل الفرع العلمي» لا يعني «علمي فقط»: لا تقل «فقط» إلا إذا نص سطر
  البرنامج نفسه على حصرية الفرع. راجع الكليات الإحدى عشرة قبل إنهاء القائمة.
"""
            constraint_lines = []
            if active_constraints["branch"] is not None:
                constraint_lines.append(
                    f"- الفرع الأحدث في الحوار: {active_constraints['branch']}"
                )
            if active_constraints["rate"] is not None:
                constraint_lines.append(
                    f"- معدل الثانوية الأحدث في الحوار: "
                    f"{active_constraints['rate']:g}%"
                )
            if active_constraints["degree"] is not None:
                constraint_lines.append(
                    f"- المرحلة الأحدث في الحوار: {active_constraints['degree']}"
                )
            if constraint_lines:
                system += (
                    "\nحالة القبول النشطة (الأحدث يلغي أي قيد أقدم مخالف):\n"
                    + "\n".join(constraint_lines)
                    + "\nطبّق هذه الحالة حصراً؛ لا ترجع إلى فرع أو معدل أقدم "
                    "ورد في سجل المحادثة.\n"
                )
        if admission_digest:
            system += """
- كتلة «جدول مفاتيح القبول (مستخلص آلياً من ملفات الجامعة)» أو كتلة
  «دليل مفتاح القبول المرتبط بالبرنامج المطلوب» أعلاه هي المرجع؛ و«مفتاح
  التنسيق» و«مفتاح القبول» و«الحد الأدنى للقبول» أسماء لرقم واحد — إن وجدت
  البرنامج في الكتلة فأجب برقمه مباشرة ولا تقل إنه غير وارد. وهي المرجع
  الحصري للمفاتيح الرقمية — خذ الحد الأدنى منها حصراً ولا تستخرجه من المقاطع
  الخام. البرامج ذات الشرط غير الرقمي (مثل الطب «تنافسية») ليست في الكتلة:
  خذ شرطها النصي من المقاطع الخام واذكرها منفصلة بشرطها كما ورد؛ لا تسقطها
  لمجرد أن شرطها لا يمكن مقارنته رقمياً.
"""
            if admission_faculties:
                system += (
                    "\nقائمة تدقيق ديناميكية مستخرجة من الجدول نفسه (لا تضف "
                    "اسماً من خارج الدليل):\n- "
                    + "\n- ".join(admission_faculties)
                    + "\nقبل إنهاء الجواب مرّ على كل اسم في قائمة التدقيق: "
                    "اذكره إن كان فرع السائل ومعدله يحققان أحد برامجه، ولا "
                    "تسقط كلية مؤهلة بسبب طول القائمة.\n"
                )
        if query_rewrite.requires_direct_evidence(question):
            system += """

تعليمات دقة لهذا الطلب:
- المطلوب مورد/حقل محدد؛ لا تستنتجه من معلومة قريبة منه.
- سمِّ كل رابط أو صفحة أو نظام بالوظيفة والعنوان المكتوبين له في المقطع حرفياً.
  رابط «دليل/خطوات» ليس تلقائياً رابط النموذج أو البوابة نفسها، ووجود محتوى
  مساق على نظام لا يثبت أن «وصف المساق» موجود فيه.
- حقول مثل link_id أو كلمات snake_case (مثال: resource_name) معرّفات داخلية
  وليست روابط؛ لا تعرضها للمستخدم كرابط. الرابط القابل للفتح يبدأ بـ https://.
- عند طلب المصدر وتاريخ التحقق، اربطهما بالمقطع الذي يسند المعلومة نفسها؛
  لا تستعر تاريخاً من مقطع آخر لمجرد أنه ظهر في السياق.
- إذا لم يعرض الدليل القيمة أو المسار المطلوب مباشرةً، قل بوضوح إن المطلوب
  الدقيق غير وارد، ثم قدّم البديل الموجود فقط مع تسميته الصحيحة.
"""
        if role_focus_applied:
            system += """

تم ترشيح دليل الأشخاص إلى سجلات الدور المطلوب حرفياً. انقل الأسماء والجهات
من هذه السجلات فقط، ولا تضف نائباً أو عمادة إدارية أو جهة غير مذكورة بينها.
إذا كانت كلية من القائمة السابقة بلا سجل مطابق فاذكر أن اسم عميدها غير وارد.
"""
        if not safety_directive and asked_level:
            _level_names = {"bachelor": "البكالوريوس", "diploma": "الدبلوم", "masters": "الماجستير",
                            "phd": "الدكتوراه"}
            system += (f"\nالسائل يسأل عن مرحلة {_level_names[asked_level]} تحديداً —"
                       " لا تجب عن مرحلة أكاديمية أخرى إلا إن طلبها صراحة.\n")
        elif (
            not safety_directive
            and prompt_chunks
            and bool(set(plan.domains) & {"fees", "admissions", "programs"})
        ):
            system += ("\nلم يحدد السائل مرحلة أكاديمية — الافتراض أنه يسأل عن"
                       " البكالوريوس؛ قدّمه أولاً ولا تجب بالدراسات العليا وحدها.\n")
        if excluded:
            system += ("\n⚠️ السائل استبعد صراحةً: " + "، ".join(excluded)
                       + " — يُمنع ذكرها أو بناء الإجابة عليها.\n")
        if complete_list_requested:
            system += """

تعليمات تغطية خاصة بهذا الطلب:
- المطلوب قائمة شاملة مما تدعمه كل المقاطع أعلاه، لا أمثلة ولا «من أبرز».
- راجع المقاطع كلها قبل الصياغة وادمج العناصر المتكررة دون إسقاط عناصر مختلفة.
- يجوز الإطالة بقدر إكمال قائمة شاملة، ودون أي سرد زائد خارج عناصرها.
- إن كانت المقاطع نفسها لا تسند قائمة كاملة، اذكر حدود المتاح بوضوح ولا تخترع.
"""
        if (
            config.ELIGIBILITY_SHORTFALL_PHRASING
            and active_constraints["rate"] is not None
            and (admission_table or complete_list_requested)
        ):
            # كانت هذه التعليمة معلّقةً على مسار `admission_table` وحده، وقياسٌ
            # على السلك أظهر أن سؤال «المتاح لمعدل 77» يمرّ على مسار القائمة
            # الكاملة، فلا تصل التعليمة إلى الطلب أصلاً. الشرط الآن هو وجود
            # القيد الرقمي نفسه، أياً كان المسار الذي حمله.
            system += """

تعليمات خاصة بهذا السؤال (فرق الأهلية عن غياب البيانات):
- «معدله أقل من المفتاح» ليس «المعلومة غير متوفرة». إن كان المفتاح موثقاً
  في الأدلة والمعدل دونه، فالجواب: لا يحقق الشرط حالياً — مع ذكر الرقم
  المطلوب ورقم السائل معاً. لا تقل «غير متوفرة» عن رقمٍ هو أمامك.
- «غير متوفر» تُقال فقط حين لا يوجد سطرٌ في الأدلة يحمل القيمة أصلاً.
- إن سأل السائل عن برنامجٍ بعينه أو عمّا هو غير متاح، فأجبه عنه من الأدلة
  بمفتاحه وسببه؛ ولا تُلحق بقائمة الأهلية أقسامَ استبعادٍ أو تحذيرات
  اكتمال من تلقاء نفسك.
"""
        if query_rewrite.is_multi_part_question(question):
            system += """

تعليمات خاصة بالسؤال المركب: جزّئ المطلوب إلى بنود قصيرة، وأجب كل جزء صراحةً
من الأدلة قبل إنهاء الإجابة، ويجوز الإطالة بقدر الحاجة لإكمال الأجزاء.
"""

        agent_metadata = agent_plan.as_metadata()
        agent_metadata["retrieval_attempts_used"] = (
            0 if skip_general_retrieval else 1 + int(bool(coverage_retry_query))
        )
        verified_result_set = dict(
            getattr(plan, "verified_result_set", {}) or {}
        )
        verified_result_set_trace = None
        if verified_result_set:
            verified_result_set_trace = {
                "kind": verified_result_set.get("kind"),
                "field": verified_result_set.get("field"),
                "state_authority": verified_result_set.get(
                    "state_authority"
                ),
                "source": verified_result_set.get("source"),
                "evaluator_version": verified_result_set.get(
                    "evaluator_version"
                ),
                "strategy": verified_result_set.get("strategy"),
                "member_count": verified_result_set.get("unique_count"),
                "completeness_verified": bool(
                    verified_result_set.get("completeness_verified")
                ),
                "authorized_program_count": verified_result_set.get(
                    "authorized_program_count"
                ),
                "evaluated_program_count": verified_result_set.get(
                    "evaluated_program_count"
                ),
                "unevaluated_program_count": verified_result_set.get(
                    "unevaluated_program_count", 0
                ),
                "indeterminate_program_count": verified_result_set.get(
                    "indeterminate_program_count", 0
                ),
                "filters": dict(verified_result_set.get("filters") or {}),
                "filter_fields": sorted(
                    str(key)
                    for key in dict(
                        verified_result_set.get("filters") or {}
                    )
                ),
            }
        semantic_trace_metadata = planner_trace_metadata(
            semantic_planner,
            redact_sensitive=bool(
                plan.intent == "privacy" or "privacy" in plan.domains
            ),
        )
        retrieval_metadata = {
            "base_query": base_question,
            "search_query": search_question,
            "conversation_question": conversation_question,
            "admission_intent": admission_intent,
            "admission_digest": admission_digest,
            "admission_faculties": list(admission_faculties),
            "admission_textual_support_count": (
                admission_textual_support_count
            ),
            "eligibility_evaluation": (
                eligibility_evaluation.as_trace_metadata()
                if eligibility_evaluation is not None else None
            ),
            "verified_result_set": verified_result_set_trace,
            "structured_result_set_operation": (
                result_set_operation_metadata
            ),
            "coverage_requested": coverage_requested,
            "target_k": target_k,
            "fetch_k": fetch_k,
            "rerank_requested": rerank_requested,
            "rerank_guard_passed": rerank_guard_passed,
            "rerank_attempted": rerank_attempted,
            "rerank_status": rerank_status,
            "exact_role_focus_applied": role_focus_applied,
            "registration_stage": query_rewrite.registration_stage(
                search_question
            ),
            "registration_stage_filter_applied": (
                registration_stage_filter_applied
            ),
            "list_scope_followup": list_scope_followup,
            "exact_resources_removed": exact_resources_removed,
            "self_disclaimed_removed": self_disclaimed_removed,
            "request_action_direction": (
                query_rewrite.request_action_direction(base_question)
            ),
            "request_direction_removed": request_direction_removed,
            "context_chunk_count": len(prompt_chunks),
            "context_chars_before_pack": sum(map(len, validation_chunks)),
            "context_chars_after_pack": sum(map(len, prompt_chunks)),
            "context_budget_chars": context_budget,
            "cache_hit": False,
            "answer_cache_bypassed": bool(config.LLM_ALWAYS_ANSWER),
            "llm_always_answer": True,
            "retrieval_cache_hit": False,
            "force_refresh": repeated_after_low_confidence,
            "previous_turn_status": previous_turn.get("status"),
            "index_refresh_failures": self._uploaded.failed_refresh_sources,
            "retrieval_degraded": bool(
                reranker_failed
                or self._uploaded.failed_refresh_sources
                or mongo_diagnostics.get("status") == "unavailable"
            ),
            "mongo_governance": mongo_diagnostics,
            "active_academic_constraints": active_constraints,
            "query_plan": plan.as_metadata(),
            "claim_plan": [claim.as_metadata() for claim in plan.claims],
            "unresolved_clauses": list(plan.unresolved_clauses),
            "concept_resolutions": [
                item.as_metadata() for item in plan.concept_resolutions
            ],
            "semantic_planner": semantic_trace_metadata,
            "semantic_planner_mode": planner_mode,
            "semantic_planner_applied": semantic_plan_applied,
            "semantic_planner_comparison": semantic_trace_metadata.get(
                "comparison", {}
            ),
            "direct_answer": {
                "eligible": False,
                "reason": direct_decision.get("reason"),
                "scope": semantic_planner.get("scope"),
                "confidence": semantic_planner.get("confidence"),
            },
            "semantic_planner_call_count": int(bool(
                semantic_planner.get("called")
            )),
            "domain_route": domain_route.as_metadata(),
            "conversation_frame": frame.as_metadata(),
            "evidence_map": contract.as_metadata(),
            # Legacy trace key for existing dashboards; it is explicitly
            # advisory in the payload and no longer gates the answer.
            "evidence_contract": contract.as_metadata(),
            "claim_coverage": contract.claim_coverage,
            "deduplicated_evidence_count": len(validation_chunks),
            "deduplicated_fact_count": len(deduplication.items),
            "duplicate_evidence_removed": deduplication.duplicate_count,
            "evidence_conflicts": deduplication.conflicts,
            "recency_conflict_resolutions": recency_resolutions,
            "agentic_rag": agent_metadata,
            "retrieval_attempts": agent_metadata["retrieval_attempts_used"],
            "parent_expansion_added": parent_expansion_added,
            "coverage_retry_query": coverage_retry_query,
            "coverage_retry_added": coverage_retry_added,
            "candidate_metadata": self._uploaded.candidate_metadata_for_chunks(
                prompt_chunks
            ),
            "source_metadata_extracted": source_metadata_extracted,
            "authoritative_evidence_count": len(authoritative),
            "live_policy": plan.live_policy,
            "safety_directive_applied": bool(safety_directive),
            "pipeline_version": config.RAG_PIPELINE_VERSION,
        }
        multi_entity_answer = _multi_entity_answer(plan)
        if admission_table or complete_list_requested:
            generation_max_tokens = config.LLM_COVERAGE_MAX_TOKENS
        elif plan.is_compound:
            generation_max_tokens = config.LLM_MULTIPART_MAX_TOKENS
        elif multi_entity_answer and config.COMPARISON_MULTIPART_TOKEN_BUDGET:
            # جوابٌ عن كيانين ميزانيتُه ميزانيةُ طرفين. حين لا يُرصد
            # `is_compound` كانت المقارنة تُولَّد على ميزانية الطرف الواحد،
            # وهي بعد رموز التفكير المخفية تكفي لملخصٍ عامٍّ فقط — وهذا
            # بالضبط شكلُ الجواب الذي كان يخرج بلا رسوم ولا معدلات.
            generation_max_tokens = config.LLM_MULTIPART_MAX_TOKENS
        else:
            generation_max_tokens = None
        retrieval_metadata["multi_entity_answer"] = multi_entity_answer
        retrieval_metadata["generation_max_tokens"] = (
            generation_max_tokens or config.LLM_MAX_TOKENS
        )
        retrieval.record_trace({
            "scope": "retrieval_plan",
            "strategy": "bounded_agentic_structured_hybrid_parent_rerank",
            **retrieval_metadata,
        })
        if safety_directive:
            source = "privacy_policy_llm"
        elif structured_source:
            source = structured_source
        elif private_context is not None:
            source = "student_context_rag_llm"
        else:
            source = "uploaded_files_all_llm"
        return {
            "kind": "llm",
            "system": system,
            "chunks": prompt_chunks,
            "validation_chunks": validation_chunks,
            "source": source,
            "cache_key": cache_key,
            "asked_level": asked_level,
            "excluded": excluded,
            "retrieval_metadata": retrieval_metadata,
            "generation_max_tokens": generation_max_tokens,
            "planning_summary": dict(semantic_turn_summary),
            "verified_result_set": verified_result_set,
        }

__all__ = [
    "PreparationServices",
    "prepare_all_files",
    "has_searchable_anchor",
    "_allow_unbounded_admission_textual_support",
    "_merge_admission_evidence",
    "_verified_result_set_exhaustiveness_instruction",
]
