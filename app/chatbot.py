"""
IUGChatbot — thin facade that composes the feature services and keeps the
exact public API the rest of the system (console harness, future REST
layer) already relies on. All heavy lifting lives in the feature modules;
this class only orchestrates.
"""

import hashlib
import hmac
import json
import queue
import re
import sys
import threading
import time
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
from app import rerank as rerank_mod
from app.conversation_frame import (
    ClaimRequirement,
    ConceptResolution,
    CONTEXT_ASSISTANT_REFERENCE,
    CONTEXT_AMBIGUOUS,
    CONTEXT_CORRECTION,
    CONTEXT_FOLLOWUP,
    CONTEXT_INDEPENDENT,
    build_query_plan,
)
from app.data_quality import (
    deduplicate_evidence,
    suppress_rejected_conflict_values,
)
from app.evidence_contract import (
    _claim_entity_terms as claim_entity_terms,
    build_evidence_map,
    missing_field_query,
)
from app.domain_router import project_structured_evidence, route_query
from app.cache import TTLCache
from app.chunking import SENSITIVE_MARKER
from app.errors import ChatbotError, ServiceNotReadyError
from app.knowledge_base import KnowledgeBase
from app.llm import StreamTruncatedError, chat_completion, stream_completion
from app.log import get_logger
from app import prompts
from app.prompts import (
    PromptContext,
    PromptRoute,
    build_system_prompt,
)
from app import name_vocabulary
from app import sessions as sessions_mod
from app.sessions import SessionStore, make_session_store
from app.text_norm import normalize_arabic, repair_structural_typos
from app.uploaded_files import UploadedFilesStore
from app.context_builder import build_private_context
from app.rbac import Principal, Role, prompt_for
from app.rag_agent import plan_rag_actions
from app.rag_architecture import (
    DEFAULT_RAG_ARCHITECTURE,
    RAGArchitecture,
)
from app.semantic_rag import (
    direct_answer_decision,
    ground_semantic_entities,
    merge_planning_summary as _merge_planning_summary_base,
    planner_comparison,
    planner_execution_policy,
    planner_trace_metadata,
    question_claims_this_university,
    recall_turn_plan,
    remember_turn_plan,
    run_semantic_planner as _run_semantic_planner_base,
    semantic_entity_is_grounded,
    semantic_planning_summary as _semantic_planning_summary_base,
    turn_plan_key,
)

log = get_logger("chatbot")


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
    return bool(str(getattr(frame, "reference", "") or "").strip())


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


def _pack_claim_context(
    chunks: list[str],
    authoritative: list[str],
    claim_coverage: dict,
    *,
    max_chars: int,
) -> list[str]:
    """Pack whole evidence units, prioritizing every claim before filler."""
    if max_chars <= 0:
        return list(dict.fromkeys(chunks))
    wanted_ids: list[str] = []
    for coverage in claim_coverage.values():
        if not isinstance(coverage, dict):
            continue
        for evidence_id in coverage.get("evidence_ids") or []:
            if evidence_id not in wanted_ids:
                wanted_ids.append(str(evidence_id))
    by_id = {
        hashlib.sha256(chunk.encode("utf-8")).hexdigest(): chunk
        for chunk in chunks
    }
    ordered = list(dict.fromkeys([
        *authoritative,
        *(by_id[evidence_id] for evidence_id in wanted_ids if evidence_id in by_id),
        *chunks,
    ]))
    result: list[str] = []
    used = 0
    for chunk in ordered:
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            if not result:
                lines = []
                for line in chunk.splitlines():
                    if lines and len("\n".join([*lines, line])) > remaining:
                        break
                    lines.append(line[:remaining])
                if lines:
                    result.append("\n".join(lines))
                break
            # Do not let one oversized, lower-priority evidence unit prevent
            # smaller evidence for another claim from using the remaining
            # budget.
            continue
        result.append(chunk)
        used += len(chunk) + 7
    return result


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


_TRACE_FREE_TEXT_KEYS = {
    "question", "original_question", "standalone_query",
    "retrieval_question", "retrieval_query", "refined_query",
    "surface_text", "entity", "reference", "active_topic", "subject",
    "observed_current_subject", "resolved_entity", "clarification_question",
    "context_used", "direct_answer",
}
_TRACE_FREE_TEXT_COLLECTION_KEYS = {
    "comparison_entities", "entity_candidates", "unresolved_clauses",
    "rejected_history_academic_anchor", "entity_terms",
    "unevaluated_programs", "indeterminate_programs", "members",
}
_TRACE_SENSITIVE_MAPPING_KEYS = {
    "entities", "metadata_filters", "filters", "current_explicit_slots",
    "active_academic_constraints", "semantic_metadata_filters",
    "context_only_entities",
}


def _trace_pseudonym(value: object, *, purpose: str, length: int = 64) -> str:
    digest = hmac.new(
        config.JWT_SECRET.encode("utf-8"),
        f"rag-trace:{purpose}\x00{value}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:length]


def _redact_trace_payload(value, replacement: str):
    """Recursively redact free text while retaining diagnostic structure."""
    if isinstance(value, dict):
        result = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if key in _TRACE_FREE_TEXT_KEYS:
                result[raw_key] = (
                    replacement if item not in (None, "", [], {}) else item
                )
            elif key in _TRACE_FREE_TEXT_COLLECTION_KEYS:
                result[raw_key] = (
                    [replacement] if item else item
                )
            elif key in _TRACE_SENSITIVE_MAPPING_KEYS and isinstance(item, dict):
                result[raw_key] = {
                    child_key: replacement
                    for child_key, child_value in item.items()
                    if child_value not in (None, "")
                }
            else:
                result[raw_key] = _redact_trace_payload(item, replacement)
        return result
    if isinstance(value, list):
        return [_redact_trace_payload(item, replacement) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_trace_payload(item, replacement) for item in value)
    return value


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

    def readiness(self) -> dict:
        index_ready = bool(
            self._readiness_state == "ready"
            and self._kb.index_ready
            and self._uploaded.index_ready
        )
        mongo_governance = file_catalog.runtime_governance_snapshot(
            schedule_refresh=False
        )["diagnostics"]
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
            "index_backend": config.INDEX_BACKEND,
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
    ):
        self._sessions.push(
            sid, user, assistant, embedding, status=status,
            verification=verification, planning=planning,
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
                q_vec = embeddings.embed_query(question)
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
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "cost": 0.0,
        }

        def capture_usage(item: dict) -> None:
            usage["calls"] += 1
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
            retrieval.record_trace({
                "scope": "llm_completion",
                "component": component,
                "status": "error",
                "latency_ms": round(
                    (time.perf_counter() - started) * 1000
                ),
                "error_type": type(exc).__name__,
                "max_tokens": max_tokens or config.LLM_MAX_TOKENS,
                "model": model or config.CHAT_API_MODEL,
                "reasoning_effort": (
                    reasoning_effort or config.LLM_REASONING_EFFORT
                ),
                "usage": usage_metadata(),
            })
            raise
        retrieval.record_trace({
            "scope": "llm_completion",
            "component": component,
            "status": "applied",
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
        user_constraints_only: bool = False,
        include_history: bool = True,
        include_last_assistant: bool = False,
    ):
        """(نص الذاكرة، متجه السؤال). المتجه يُحسب مرة واحدة هنا ويُخزَّن مع
        الدور عند الحفظ فلا يُعاد حسابه لاحقاً (embed_query نفسه مُكاش، فالنداء
        مجاني عندما سبق للاسترجاع تضمين السؤال ذاته). عند فشل التضمين نعود
        بأمان للسلوك القديم حرفياً: طيّ آخر الأدوار كلها بلا انتقاء."""
        try:
            vec = embeddings.embed_query(question)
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

    @staticmethod
    def _trusted_direct_answer(question: str) -> str:
        """Return canonical answers for a tiny set of verified core facts.

        These are intentionally deterministic because confusing Ramallah with
        Palestine's capital, or failing to provide IUG's own official URL,
        would make the student assistant confidently misleading.
        """
        normalized = normalize_arabic(question).lower()
        if "عاصم" in normalized and "فلسطين" in normalized:
            return "عاصمة فلسطين هي القدس."
        if (
            any(term in normalized for term in ("رابط", "موقع"))
            and "جامع" in normalized
            and any(term in normalized for term in ("اسلام", "غزه", "الجامعه"))
            # «الموقع الجغرافي/العنوان/وين مكانها» سؤال مكان لا رابط — يُترك
            # للاسترجاع (كان الاختصار يخطفه ويجيب بالرابط الإلكتروني).
            and not any(term in normalized for term in ("جغراف", "عنوان", "مكان", "وين"))
        ):
            return (
                "رابط الموقع الرسمي للجامعة الإسلامية بغزة هو: "
                "https://www.iugaza.edu.ps/"
            )
        return ""

    def _search_all_for_question(
        self,
        question: str,
        top_k: int,
        allowed_collections: set[str] | None = None,
        metadata_filter: dict | None = None,
    ) -> List[str]:
        """Retrieve uploaded-file evidence, expanding ambiguous fee queries.

        Values remain fully data-driven: the expansion only asks the existing
        uploaded-files index for each degree level, then interleaves and
        deduplicates its results so both levels fit in the final context.
        """
        queries = [question]
        if self._is_generic_engineering_hourly_fee(question):
            queries.extend((
                f"{question} بكالوريوس",
                f"{question} ماجستير دراسات عليا",
            ))

        per_query_k = max(2, (top_k + len(queries) - 1) // len(queries))
        query_vectors = embeddings.embed_queries(queries)
        batches = []
        for query, query_vector in zip(queries, query_vectors):
            try:
                batches.append(self._uploaded.search_all(
                    query,
                    per_query_k,
                    allowed_collections=allowed_collections,
                    metadata_filter=metadata_filter,
                    query_vector=query_vector,
                ))
            except TypeError as exc:
                # Backward-compatible adapter for injected stores/wrappers that
                # still implement the pre-v4 search signature.  Never swallow
                # an arbitrary TypeError raised by the search implementation.
                if "unexpected keyword argument" not in str(exc):
                    raise
                if allowed_collections is None:
                    batches.append(
                        self._uploaded.search_all(query, per_query_k)
                    )
                else:
                    batches.append(self._uploaded.search_all(
                        query,
                        per_query_k,
                        allowed_collections=allowed_collections,
                    ))

        merged: List[str] = []
        seen = set()
        max_batch_size = max((len(batch) for batch in batches), default=0)
        for position in range(max_batch_size):
            for batch in batches:
                if position >= len(batch):
                    continue
                chunk = batch[position]
                if chunk in seen:
                    continue
                seen.add(chunk)
                merged.append(chunk)
                if len(merged) >= top_k:
                    return merged
        return merged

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
        """Retrieve a reserved quota for every requested claim.

        One search *wave* may contain several claim queries; it still counts as
        one bounded retrieval attempt.  Round-robin merging prevents a strong
        fee match from evicting all admission-cutoff evidence (or vice versa).
        """
        claims = list(getattr(plan, "claims", []) or [])
        preferred_collections = set(
            getattr(plan, "preferred_collections", []) or []
        )
        preferred_record_types = set(
            getattr(plan, "preferred_record_types", []) or []
        )
        semantic_metadata_preferences = dict(
            getattr(plan, "semantic_metadata_filters", {}) or {}
        )
        if allowed_collections is not None:
            preferred_collections &= set(allowed_collections)

        def search_with_soft_source_preference(
            query: str,
            limit: int,
            metadata_filter: dict | None,
        ) -> List[str]:
            values = self._search_all_for_question(
                query,
                limit,
                allowed_collections,
                metadata_filter,
            )
            has_soft_preferences = bool(
                preferred_collections
                or preferred_record_types
                or semantic_metadata_preferences
            )
            if not has_soft_preferences or len(values) < 2:
                return values
            metadata = self._uploaded.candidate_metadata_for_chunks(values)

            def metadata_values(item: dict, key: str) -> list:
                candidates = [item]
                candidates.extend(
                    child for child in (item.get("constituents") or [])
                    if isinstance(child, dict)
                )
                return [
                    candidate.get(key)
                    for candidate in candidates
                    if candidate.get(key) not in (None, "")
                ]

            def matches_preference(item: dict, key: str, expected) -> bool:
                wanted = normalize_arabic(str(expected))
                return bool(wanted) and any(
                    normalize_arabic(str(value)) == wanted
                    for value in metadata_values(item, key)
                )

            def preference_score(item: dict) -> int:
                score = 0
                if any(
                    value in preferred_collections
                    for value in metadata_values(item, "source")
                ):
                    score += 4
                if any(
                    value in preferred_record_types
                    for value in metadata_values(item, "record_type")
                ):
                    score += 2
                score += sum(
                    1
                    for key, expected in semantic_metadata_preferences.items()
                    if matches_preference(item, key, expected)
                )
                return score

            # LLM-owned routing hints may break ties, but they must not evict
            # the strongest semantic/lexical matches.  Keep two retrieval
            # anchors in place and reorder only the remaining candidates.
            # Every original candidate remains in the result exactly once.
            anchor_count = min(2, len(values))
            ranked_tail = sorted(
                range(anchor_count, len(values)),
                key=lambda position: (
                    -preference_score(
                        metadata[position]
                        if position < len(metadata) else {}
                    ),
                    position,
                ),
            )
            return [
                *values[:anchor_count],
                *(values[position] for position in ranked_tail),
            ]

        if len(claims) <= 1:
            query = claims[0].retrieval_query if claims else plan.standalone_query
            try:
                return search_with_soft_source_preference(
                    query,
                    top_k,
                    self._metadata_filter_for_claim(
                        plan, claims[0] if claims else None
                    ),
                )
            except TypeError as exc:
                if "positional argument" not in str(exc):
                    raise
                return self._search_all_for_question(
                    query, top_k, allowed_collections
                )
        quota = max(2, (top_k + len(claims) - 1) // len(claims))
        candidate_k = max(quota, min(config.RERANK_CANDIDATES, quota * 2))
        # Warm all distinct claim-query vectors in one provider request.  Each
        # search below then hits the in-process cache instead of making a
        # sequential remote call.
        embeddings.embed_queries([
            claim.retrieval_query for claim in claims
        ])
        batches = []
        for claim in claims:
            try:
                values = search_with_soft_source_preference(
                    claim.retrieval_query,
                    candidate_k,
                    self._metadata_filter_for_claim(plan, claim),
                )
            except TypeError as exc:
                if "positional argument" not in str(exc):
                    raise
                values = self._search_all_for_question(
                    claim.retrieval_query,
                    candidate_k,
                    allowed_collections,
                )
            if (
                config.RERANK_ENABLED
                and len(values) > quota
                and query_rewrite.candidates_support_query(
                    claim.retrieval_query, values
                )
            ):
                reordered, status = rerank_mod.rerank_with_status(
                    claim.retrieval_query, values, quota
                )
                if status == "applied":
                    values = reordered
            batches.append(values[:quota])
        merged: List[str] = []
        seen = set()
        for position in range(max((len(batch) for batch in batches), default=0)):
            for batch in batches:
                if position >= len(batch):
                    continue
                chunk = batch[position]
                if chunk in seen:
                    continue
                seen.add(chunk)
                merged.append(chunk)
                if len(merged) >= top_k:
                    return merged
        return merged

    @staticmethod
    def _metadata_filter_for_claim(plan, claim=None) -> dict:
        """Translate reliable planner fields into conservative index filters."""
        entities = getattr(plan, "entities", {}) or {}
        if not isinstance(entities, dict):
            entities = {
                "degree_level": getattr(entities, "degree_level", None),
            }
        field_name = getattr(claim, "canonical_field", None)
        record_types_by_field = {
            "fee": ["fee", "academic_program", "payment_method"],
            "admission_cutoff": [
                "academic_program", "program_catalog",
                "admission_knowledge", "admission_rule",
            ],
            "branch": ["academic_program", "program_catalog", "admission_rule"],
            "programs": ["academic_program", "program_catalog"],
            "faculties": [],
            "scholarships": ["scholarship", "scholarship_policy"],
            "scholarship_rate": ["scholarship", "scholarship_policy"],
            "scholarship_retention": ["scholarship", "scholarship_policy"],
            # ملاحظة مثبتة تجريبياً: قصر ادعاءات الأشخاص على سجلات المناصب
            # (person_role/person_role_directory) يُصلح عمادات الخدمات لكنه
            # يُجوّع فرع البريد في الأسئلة المركّبة («مين العميد وشو ايميل
            # الكلية؟») فتتحول من ناجحة إلى مرفوضة — جُرّب وسُحب 2026-07-29.
            # إجراءات القبول الخارجية (التصديق/المعادلة/تصنيف الشهادة)
            # محفوظة أيضاً كسجلات admission_knowledge/admission_rule. حصر
            # الحقل في procedure/faq كان يخفي الدليل المطابق ثم يسمح لسجل
            # FAQ جديد قريب لغوياً أن يحتل السياق.
            "procedures": [
                "procedure", "payment_method", "faq",
                "admission_knowledge", "admission_rule",
            ],
            "documents": ["procedure", "faq", "admission_rule"],
            "requirements": [
                "academic_program", "program_catalog", "admission_rule",
                "admission_knowledge", "faq", "procedure",
            ],
        }
        scope = getattr(claim, "scope", {}) or {}
        raw_entity = getattr(claim, "entity", None)
        cleaned_entity = (
            query_rewrite.strip_admission_intent_tail(raw_entity)
            if raw_entity else None
        )
        # HEAD's fee-starvation fix intentionally keeps retrieved fee rows
        # available when entity matching fails.  A hard entity pre-filter
        # would run before that safety net and could hide the correct row, so
        # fee claims are narrowed only by degree/record type here.  The
        # existing downstream cleanup + loose match + fee fallback remains
        # authoritative.
        # سجلات الأشخاص تحمل جهتها في organizational_unit (وفي نص المنصب
        # نفسه: «عميد كلية الطب»)، لا في حقلي program/faculty اللذين يطابقهما
        # فلتر الكيان — فكان الفلتر يستبعد سجل العميد قبل الترتيب أصلاً
        # فيُجاب «غير موثق» رغم وجود السجل حرفياً (ثبت حياً: 10 من 18 عميداً،
        # بينما سؤال الدليل الجامع بلا كيان كان يسردهم كلهم صحيحين).
        # الترتيب وشروط الكيان في عقد الأدلة تبقى هي الحكم بعد الاسترجاع.
        # Scholarship eligibility labels (امتياز، أبناء الشهداء...) are
        # record categories, while faculty/program mentions describe the
        # student's context.  Binding either as a hard entity filter hid the
        # two authoritative scholarship rows even though lexical/vector
        # retrieval had them.  Category matching remains a ranking concern.
        non_exclusionary_entity_fields = {
            "fee", "people", "contact", "link", "scholarships",
            "scholarship_rate", "scholarship_retention",
        }
        filter_entity = (
            None
            if field_name in non_exclusionary_entity_fields
            else cleaned_entity or raw_entity
        )
        deterministic_record_types = record_types_by_field.get(field_name, [])
        # A link can belong to the named programme (for example a study
        # plan), or to the institution-wide action the user asked for (for
        # example the new-student application portal).  Keep entity/degree in
        # the semantic claim and retrieval query, but do not turn either into
        # a pre-ranking exclusion: doing so hid the authoritative admissions
        # portal from compound programme questions.
        filter_degree_level = None if field_name == "link" else (
            entities.get("degree_level")
            or (
                scope.get("degree_level")
                if isinstance(scope, dict) else None
            )
        )
        # Only code-owned field mappings are exclusionary.  The semantic
        # planner is intentionally advisory: its preferred record types and
        # metadata are applied as soft ordering hints in
        # ``_search_claims_for_plan``.  Turning them into an allow-list can
        # return a non-empty but wrong slice, so the ordinary empty-result
        # fallback never gets a chance to recover the authoritative record.
        result = {
            "degree_level": filter_degree_level,
            "record_types": deterministic_record_types,
            # Reuse HEAD's cleanup for non-fee claims; fee claims deliberately
            # defer entity binding to HEAD's anti-starvation path above.
            "entity": filter_entity,
            "strict_entity": bool(
                filter_entity and field_name == "requirements"
            ),
        }
        return result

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
            plan.preferred_collections = list(
                semantic.get("preferred_collections") or []
            )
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
        if (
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
        validation = {
            "answer_check_retry": False,
            "answer_check_issues": [],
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
            "verification_outcome": "direct_general_low_risk",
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
        """Generate exactly one answer and record non-gating integrity hints.

        Retrieval, RBAC/privacy, prompt construction, and evidence mapping have
        already completed.  No model is allowed to judge another model here;
        semantic verification, repair, and conservative rescue were removed
        from this orchestrator. Offline evaluators consume the emitted trace.
        """
        retrieval_metadata = prepared.get("retrieval_metadata", {})
        conversation_question = str(
            retrieval_metadata.get("conversation_question") or question
        )
        structured_answer = prepared.get("structured_answer")
        if (
            isinstance(structured_answer, dict)
            and structured_answer.get("authoritative") is True
        ):
            # The structured collection is the only discourse authority for
            # this operation. Previous assistant prose is neither evidence nor
            # prompt context, and no answer-pipeline embedding is needed.
            user_message = "السؤال الحالي:\n" + conversation_question
            q_vec = None
            history_turn_ids = []
        else:
            user_message, q_vec, history_turn_ids = self._build_user_message(
                conversation_question,
                session_id,
                client_history,
                user_constraints_only=bool(
                    retrieval_metadata.get("admission_intent")
                ),
                context_mode=(
                    retrieval_metadata.get("query_plan", {})
                    .get("context_mode", "independent")
                ),
            )
        user_message = self._anchor_active_constraints(user_message, prepared)
        prompt_sha256 = hashlib.sha256(
            (prepared["system"] + "\x00" + user_message).encode("utf-8")
        ).hexdigest()
        generation_started = time.perf_counter()
        completion_kwargs = {
            "max_tokens": prepared.get("generation_max_tokens"),
            "component": "answer_generation",
        }
        if delta_callback is not None:
            completion_kwargs["delta_callback"] = delta_callback
        if reset_callback is not None:
            completion_kwargs["reset_callback"] = reset_callback
        answer = self._complete_llm(
            prepared["system"],
            user_message,
            **completion_kwargs,
        )

        validation_sources = list(
            prepared.get("validation_chunks", prepared.get("chunks", []))
        ) + [question]
        active_constraints = retrieval_metadata.get(
            "active_academic_constraints", {}
        )
        if active_constraints.get("branch") is not None:
            validation_sources.append(
                "الفرع الحالي الذي ذكره المستخدم: "
                + str(active_constraints["branch"])
            )
        if active_constraints.get("rate") is not None:
            validation_sources.append(
                "معدل الثانوية الذي ذكره المستخدم: "
                + f"{float(active_constraints['rate']):g}%"
            )

        evidence_map = (
            retrieval_metadata.get("evidence_map")
            or retrieval_metadata.get("evidence_contract")
            or {}
        )
        integrity = answer_check.integrity_findings(
            answer,
            sources=validation_sources,
            excluded=prepared.get("excluded", []),
            question=question,
            entity_terms=evidence_map.get("entity_terms", []),
        )
        resolved_fields = list(evidence_map.get("resolved_fields", []))
        missing_fields = list(evidence_map.get("missing_fields", []))
        plan_metadata = retrieval_metadata.get("query_plan", {})
        if (
            plan_metadata.get("requires_clarification")
            or evidence_map.get("unresolved_clauses")
        ):
            turn_status = sessions_mod.TurnStatus.NEEDS_CLARIFICATION
        elif retrieval_metadata.get("live_policy") == "dated_caveat":
            turn_status = sessions_mod.TurnStatus.LIVE_VERIFICATION_REQUIRED
        elif evidence_map.get("coverage_complete", evidence_map.get("sufficient")):
            turn_status = sessions_mod.TurnStatus.VERIFIED
        elif resolved_fields and missing_fields:
            turn_status = sessions_mod.TurnStatus.PARTIAL
        elif not prepared.get("chunks"):
            turn_status = sessions_mod.TurnStatus.RETRIEVAL_FAILURE
        else:
            turn_status = sessions_mod.TurnStatus.INSUFFICIENT_EVIDENCE

        generation_outcome = (
            "first_pass_with_advisories" if integrity else "first_pass"
        )
        verification_outcome = (
            "advisory_integrity_findings"
            if integrity else "advisory_integrity_clear"
        )
        generation_latency_ms = round(
            (time.perf_counter() - generation_started) * 1000
        )
        semantic_verifier = {
            "called": False,
            "status": "disabled_online",
            "decision": None,
        }
        retrieval.record_trace({
            "scope": "answer_validation",
            "strategy": "single_pass_advisory_integrity",
            "initial_issue_count": len(integrity),
            "final_issue_count": len(integrity),
            "generation_count": 1,
            "turn_status": turn_status,
            "generation_outcome": generation_outcome,
            "final_answer_origin": "llm",
            "semantic_verifier": semantic_verifier,
            "verification_outcome": verification_outcome,
            "advisory_only": True,
        })
        planner_call_count = int(
            retrieval_metadata.get("semantic_planner_call_count", 0)
        )
        return answer, q_vec, {
            "answer_check_retry": False,
            "answer_check_issues": list(integrity),
            "answer_check_post_retry_issues": [],
            "answer_check_safety_fallback": False,
            "answer_integrity_findings": list(integrity),
            "answer_integrity_advisory_only": True,
            "final_answer_origin": "llm",
            "llm_generation_count": 1,
            "llm_call_count": 1 + planner_call_count,
            "semantic_planner_call_count": planner_call_count,
            "semantic_verifier_call_count": 0,
            "llm_generation_limit": 1,
            "generation_outcome": generation_outcome,
            "turn_status": turn_status,
            "semantic_verifier": semantic_verifier,
            "verification_outcome": verification_outcome,
            "history_turn_ids_used": history_turn_ids,
            "prompt_sha256": prompt_sha256,
            "generation_latency_ms": generation_latency_ms,
        }

    @staticmethod
    def _timing_breakdown(
        events: list[dict],
        *,
        retrieval_latency_ms: int,
        total_latency_ms: int,
    ) -> dict:
        """Aggregate non-overlapping provider timings from trace events."""
        external_scopes = {
            "query_embeddings", "reranker", "llm_completion"
        }
        external_events = [
            event for event in events
            if event.get("scope") in external_scopes
        ]

        def event_ms(event: dict) -> int:
            value = event.get("latency_ms")
            return int(value) if isinstance(value, (int, float)) else 0

        def by_phase(values: list[dict]) -> dict[str, int]:
            result: dict[str, int] = {}
            for event in values:
                phase = str(event.get("phase") or "unattributed")
                result[phase] = result.get(phase, 0) + event_ms(event)
            return result

        embedding_events = [
            event for event in events
            if event.get("scope") == "query_embeddings"
        ]
        reranker_events = [
            event for event in events
            if event.get("scope") == "reranker"
        ]
        llm_events = [
            event for event in events
            if event.get("scope") == "llm_completion"
        ]
        mongo_events = [
            event for event in events
            if event.get("scope") == "mongo_governance_cache"
        ]
        llm_components: dict[str, dict] = {}
        for event in llm_events:
            component = str(event.get("component") or "unspecified")
            item = llm_components.setdefault(component, {
                "calls": 0,
                "total_ms": 0,
                "error_count": 0,
                "statuses": [],
                "models": [],
            })
            item["calls"] += 1
            item["total_ms"] += event_ms(event)
            item["error_count"] += int(event.get("status") == "error")
            if event.get("status") not in item["statuses"]:
                item["statuses"].append(event.get("status"))
            if event.get("model") not in item["models"]:
                item["models"].append(event.get("model"))
        for item in llm_components.values():
            item["status"] = (
                item["statuses"][0] if len(item["statuses"]) == 1 else "mixed"
            )
            item["model"] = (
                item["models"][0] if len(item["models"]) == 1 else "mixed"
            )

        phase_external = by_phase(external_events)
        retrieval_external_ms = phase_external.get("retrieval", 0)
        answer_external_ms = phase_external.get("answer_pipeline", 0)
        answer_pipeline_ms = max(0, total_latency_ms - retrieval_latency_ms)
        external_total_ms = sum(event_ms(event) for event in external_events)
        embedding_provider_calls = sum(
            int(event.get("provider_call_count") or 0)
            for event in embedding_events
        )
        embedding_query_count = sum(
            int(event.get("query_count") or 0)
            for event in embedding_events
        )
        embedding_cache_hits = sum(
            int(event.get("cache_hit_count") or 0)
            for event in embedding_events
        )
        embedding_cache_misses = sum(
            int(event.get("cache_miss_count") or 0)
            for event in embedding_events
        )
        embedding_error_count = sum(
            int(event.get("status") == "error")
            for event in embedding_events
        )
        embedding_by_phase = by_phase(embedding_events)
        return {
            "total_ms": total_latency_ms,
            # Flat compatibility fields make the trace directly consumable by
            # the failure-triage timing schema; the richer nested form remains
            # below for dashboards.
            "embeddingprovider_calls": embedding_provider_calls,
            "query_count": embedding_query_count,
            "cache_hits": embedding_cache_hits,
            "cache_misses": embedding_cache_misses,
            "by_phase_ms": embedding_by_phase,
            "error_count": embedding_error_count,
            "phases": {
                "retrieval": {
                    "wall_ms": retrieval_latency_ms,
                    "external_services_ms": retrieval_external_ms,
                    "local_and_uninstrumented_ms": max(
                        0, retrieval_latency_ms - retrieval_external_ms
                    ),
                },
                "answer_pipeline": {
                    "wall_ms": answer_pipeline_ms,
                    "external_services_ms": answer_external_ms,
                    "local_and_uninstrumented_ms": max(
                        0, answer_pipeline_ms - answer_external_ms
                    ),
                },
            },
            "embedding": {
                "events": len(embedding_events),
                "provider_calls": embedding_provider_calls,
                "query_count": embedding_query_count,
                "cache_hits": embedding_cache_hits,
                "cache_misses": embedding_cache_misses,
                "total_ms": sum(event_ms(event) for event in embedding_events),
                "by_phase_ms": embedding_by_phase,
                "error_count": embedding_error_count,
            },
            "reranker": {
                "calls": sum(
                    int(isinstance(event.get("latency_ms"), (int, float)))
                    for event in reranker_events
                ),
                "total_ms": sum(event_ms(event) for event in reranker_events),
                "by_phase_ms": by_phase(reranker_events),
                "error_count": sum(
                    int(event.get("status") in {
                        "error_fallback", "empty_fallback"
                    })
                    for event in reranker_events
                ),
            },
            "llm": {
                "calls": len(llm_events),
                "total_ms": sum(event_ms(event) for event in llm_events),
                "by_phase_ms": by_phase(llm_events),
                "components": llm_components,
                "error_count": sum(
                    int(event.get("status") == "error")
                    for event in llm_events
                ),
            },
            "mongo_governance": {
                "lookups": len(mongo_events),
                "lookup_total_ms": sum(
                    event_ms(event) for event in mongo_events
                ),
                "by_phase_ms": by_phase(mongo_events),
                "cache_hits": sum(
                    int(bool(event.get("cache_hit")))
                    for event in mongo_events
                ),
                "statuses": [
                    event.get("status") for event in mongo_events
                ],
                "last_refresh_ms": max(
                    (
                        int(event.get("last_refresh_ms") or 0)
                        for event in mongo_events
                    ),
                    default=0,
                ),
                "last_error": next(
                    (
                        event.get("last_error")
                        for event in reversed(mongo_events)
                        if event.get("last_error")
                    ),
                    None,
                ),
            },
            "external_services_total_ms": external_total_ms,
            "local_and_uninstrumented_total_ms": max(
                0, total_latency_ms - external_total_ms
            ),
            "trace_event_count": len(events),
        }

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

    def _build_trace_summary_base(
        self,
        *,
        trace_id: str,
        question: str,
        session_id: str,
        allowed_collections: set[str] | None,
        prepared: dict | None,
        validation_metadata: dict | None,
        events: list[dict],
        retrieval_latency_ms: int,
        total_latency_ms: int,
        error_type: str | None = None,
    ) -> dict:
        """Collapse detailed request-local events into one safe audit record."""
        prepared_metadata = (prepared or {}).get("retrieval_metadata", {})
        query_plan = dict(prepared_metadata.get("query_plan", {}))
        contract = (
            prepared_metadata.get("evidence_map")
            or prepared_metadata.get("evidence_contract", {})
        )
        validation = validation_metadata or {}

        before_rerank: list[str] = []
        after_rerank: list[str] = []
        reranker_events = []
        for event in events:
            for candidate in event.get("candidates", []):
                candidate_id = candidate.get("candidate_id") or candidate.get(
                    "chunk_sha256"
                )
                if candidate_id and candidate_id not in before_rerank:
                    before_rerank.append(candidate_id)
            if event.get("scope") == "reranker":
                reranker_events.append({
                    "status": event.get("status"),
                    "latency_ms": event.get("latency_ms"),
                    "error_type": event.get("error_type"),
                })
                for candidate in event.get("selected", []):
                    candidate_id = candidate.get("chunk_sha256")
                    if candidate_id and candidate_id not in after_rerank:
                        after_rerank.append(candidate_id)

        evidence_ids = [
            hashlib.sha256(chunk.encode("utf-8")).hexdigest()
            for chunk in (prepared or {}).get("chunks", [])
        ]
        retry_reasons = []
        if prepared_metadata.get("coverage_retry_query"):
            retry_reasons.append("evidence_coverage")
        if validation.get("answer_check_retry"):
            retry_reasons.append("answer_validation")
        if any(
            item.get("status") not in {None, "applied"}
            for item in reranker_events
        ):
            retry_reasons.append("reranker_fallback")

        privacy_trace = query_plan.get("intent") == "privacy"
        standalone_query = query_plan.get("standalone_query")
        standalone_query_hash = (
            _trace_pseudonym(standalone_query, purpose="standalone-query")
            if standalone_query else None
        )
        if standalone_query and (
            privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT
        ):
            standalone_query = (
                "[redacted:privacy]" if privacy_trace else "[redacted:config]"
            )
            for key in (
                "original_question", "standalone_query", "retrieval_question"
            ):
                if key in query_plan:
                    query_plan[key] = standalone_query
            if privacy_trace:
                query_plan["entities"] = {}
        if privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT:
            query_plan = _redact_trace_payload(
                query_plan,
                "[redacted:privacy]" if privacy_trace else "[redacted:config]",
            )
        scope_value = (
            "*" if allowed_collections is None
            else "\x00".join(sorted(allowed_collections))
        )
        timing_breakdown = self._timing_breakdown(
            events,
            retrieval_latency_ms=retrieval_latency_ms,
            total_latency_ms=total_latency_ms,
        )
        return {
            "trace_id": trace_id,
            "pipeline_version": config.RAG_PIPELINE_VERSION,
            "index_version": prepared_metadata.get(
                "index_version", self.index_version
            ),
            "session_id_hash": _trace_pseudonym(
                session_id, purpose="session", length=16
            ),
            "question_hash": _trace_pseudonym(
                question, purpose="question"
            ),
            "access_scope_hash": _trace_pseudonym(
                scope_value, purpose="access-scope", length=16
            ),
            "context_mode": query_plan.get("context_mode"),
            "standalone_query": standalone_query,
            "standalone_query_hash": standalone_query_hash,
            "query_plan": query_plan,
            "retrieval_cache_hit": False,
            "candidate_ids_before_rerank": before_rerank,
            "candidate_ids_after_rerank": after_rerank,
            "selected_evidence_ids": evidence_ids,
            "structured_fields": contract.get("resolved_fields", []),
            "eligibility_evaluation": _redact_trace_payload(
                prepared_metadata.get("eligibility_evaluation"),
                "[redacted:privacy]" if privacy_trace else "[redacted:config]",
            ) if prepared_metadata.get("eligibility_evaluation") else None,
            "claim_coverage": _redact_trace_payload(
                contract.get("claim_coverage", {}),
                "[redacted:privacy]" if privacy_trace else "[redacted:config]",
            ) if (privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT) else contract.get(
                "claim_coverage", {}
            ),
            "evidence_coverage_complete": contract.get(
                "coverage_complete", contract.get("sufficient", False)
            ),
            # Legacy alias; coverage is advisory in v6.
            "evidence_sufficient": contract.get(
                "coverage_complete", contract.get("sufficient", False)
            ),
            "reranker_status": prepared_metadata.get("rerank_status"),
            "reranker_events": reranker_events,
            "history_turn_ids_used": validation.get(
                "history_turn_ids_used", []
            ),
            "prompt_sha256": validation.get("prompt_sha256"),
            "llm_model": (
                config.SEMANTIC_PLANNER_MODEL
                if validation.get("final_answer_origin")
                == "semantic_planner_direct"
                else config.CHAT_API_MODEL
            ),
            "semantic_planner_model": prepared_metadata.get(
                "semantic_planner", {}
            ).get("model"),
            "semantic_planner_mode": prepared_metadata.get(
                "semantic_planner_mode"
            ),
            "semantic_planner_comparison": _redact_trace_payload(
                prepared_metadata.get("semantic_planner_comparison", {}),
                "[redacted:privacy]" if privacy_trace else "[redacted:config]",
            ) if (privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT) else prepared_metadata.get(
                "semantic_planner_comparison", {}
            ),
            "direct_answer_route": _redact_trace_payload(
                prepared_metadata.get("direct_answer", {}),
                "[redacted:privacy]" if privacy_trace else "[redacted:config]",
            ) if (privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT) else prepared_metadata.get(
                "direct_answer", {}
            ),
            "answer_validation": {
                "initial_issues": validation.get("answer_check_issues", []),
                "final_issues": validation.get(
                    "answer_check_post_retry_issues", []
                ),
                "turn_status": validation.get("turn_status"),
                "generation_outcome": validation.get("generation_outcome"),
                "generation_count": validation.get("llm_generation_count", 0),
                "llm_call_count": validation.get("llm_call_count", 0),
                "final_answer_origin": validation.get("final_answer_origin"),
                "semantic_verifier": validation.get("semantic_verifier"),
                "verification_outcome": validation.get(
                    "verification_outcome"
                ),
                "integrity_findings": validation.get(
                    "answer_integrity_findings", []
                ),
                "advisory_only": validation.get(
                    "answer_integrity_advisory_only", True
                ),
                "structured_answer_integrity": validation.get(
                    "structured_answer_integrity"
                ),
            },
            "retry_reason": retry_reasons or None,
            "latency_ms": {
                "retrieval": retrieval_latency_ms,
                "generation": validation.get("generation_latency_ms", 0),
                "total": total_latency_ms,
            },
            "timing_breakdown": timing_breakdown,
            "error_type": error_type,
        }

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
        """
        Same idea as chat_with_file(), but searches across ALL currently
        uploaded files merged into a single global ranking — the LLM only
        ever sees the best top-K chunks overall.

        retrieval_question normally replaces the literal question for search
        only (e.g. «رئيس قسمي» expanded with the student's major). The narrow
        guest form «معدلي N» is the exception: its implied programme-options
        wording also becomes the current conversation question seen by the
        LLM, while history still records what the user actually typed.
        """
        trace_id = trace_id or uuid4().hex
        # زلّةُ مفتاحٍ في كلمةٍ بنيويّة تُفسد الدور كلَّه لا جزءاً منه: تعطّل
        # مميِّزَ المؤسسات، وتعطّل البحث اللفظيّ، ثم تصل النموذجَ كلمةً غير
        # عربيةٍ فيخترع لها معنى.  إصلاحُها عند الباب — بالقاعدة المُثبَتة على
        # المدوّنة وحدها — يجعل كلَّ طبقةٍ بعدها تقرأ الكلمة نفسها.
        question = repair_structural_typos(question)
        if retrieval_question:
            retrieval_question = repair_structural_typos(retrieval_question)
        trace_token = retrieval.begin_trace()
        turn_started = time.perf_counter()
        retrieval_started = time.perf_counter()
        retrieval_latency_ms: int | None = None
        prepared = None
        validation_metadata = None
        try:
            # A publication can complete while retrieval is in progress.  If
            # the generation changed, discard the mixed preparation and retry
            # once before any LLM call; a second change yields a clean 503.
            with retrieval.trace_phase("retrieval"):
                for preparation_attempt in range(2):
                    version_before = self.index_version
                    prepared = self._prepare_all_files(
                        question, session_id, top_k,
                        private_context=private_context,
                        allowed_collections=allowed_collections,
                        role_prompt=role_prompt,
                        retrieval_question=retrieval_question,
                        client_history=client_history,
                        safety_directive=safety_directive,
                        authoritative_evidence=authoritative_evidence,
                    )
                    version_after = self.index_version
                    if prepared.get("kind") == "direct_llm":
                        # No university evidence was read, so a concurrent
                        # index publication cannot invalidate this answer and
                        # must not trigger a second planner/answer call.
                        prepared["retrieval_metadata"][
                            "index_version"
                        ] = version_after
                        prepared["retrieval_metadata"][
                            "index_refresh_retry"
                        ] = False
                        break
                    if version_before == version_after:
                        prepared["retrieval_metadata"][
                            "index_version"
                        ] = version_after
                        prepared["retrieval_metadata"][
                            "index_refresh_retry"
                        ] = bool(preparation_attempt)
                        break
                    retrieval.record_trace({
                        "scope": "index_consistency",
                        "status": "version_changed_retry",
                        "attempt": preparation_attempt + 1,
                    })
                else:
                    raise ServiceNotReadyError(
                        "تزامن السؤال مع تحديث متكرر للفهرس؛ "
                        "أعد المحاولة بعد لحظة."
                    )
            retrieval_latency_ms = round(
                (time.perf_counter() - retrieval_started) * 1000
            )
            with retrieval.trace_phase("answer_pipeline"):
                if prepared.get("kind") == "direct_llm":
                    answer, q_vec, validation_metadata = (
                        self._accept_direct_planner_answer(
                            prepared,
                            question,
                        )
                    )
                else:
                    generation_kwargs = {"client_history": client_history}
                    if delta_callback is not None:
                        generation_kwargs["delta_callback"] = delta_callback
                    if reset_callback is not None:
                        generation_kwargs["reset_callback"] = reset_callback
                    answer, q_vec, validation_metadata = (
                        self._generate_validated_answer(
                            prepared,
                            question,
                            session_id,
                            **generation_kwargs,
                        )
                    )
        except Exception as exc:
            events = retrieval.end_trace(trace_token)
            trace_summary = self._build_trace_summary(
                trace_id=trace_id,
                question=question,
                session_id=session_id,
                allowed_collections=allowed_collections,
                prepared=prepared,
                validation_metadata=validation_metadata,
                events=events,
                retrieval_latency_ms=(
                    retrieval_latency_ms
                    if retrieval_latency_ms is not None
                    else round(
                        (time.perf_counter() - retrieval_started) * 1000
                    )
                ),
                total_latency_ms=round(
                    (time.perf_counter() - turn_started) * 1000
                ),
                error_type=type(exc).__name__,
            )
            log.info("RAG_TRACE %s", json.dumps(
                trace_summary, ensure_ascii=False, sort_keys=True
            ))
            details = getattr(exc, "details", None)
            if isinstance(details, dict):
                details.setdefault("trace_id", trace_id)
                details.setdefault(
                    "timing_breakdown",
                    trace_summary["timing_breakdown"],
                )
                # Rejected answers need the same safe, redacted retrieval
                # diagnostics as accepted answers; otherwise a benchmark can
                # report only "ERROR" and cannot identify the earliest layer.
                details.setdefault("diagnostic_trace", trace_summary)
                prepared_metadata = (
                    (prepared or {}).get("retrieval_metadata", {})
                )
                safe_retrieval_metadata = {
                    key: prepared_metadata.get(key)
                    for key in (
                        "registration_stage",
                        "registration_stage_filter_applied",
                        "list_scope_followup",
                        "exact_resources_removed",
                        "query_plan",
                        "conversation_frame",
                        "evidence_map",
                        "evidence_contract",
                        "claim_coverage",
                        "retrieval_attempts",
                        "semantic_planner",
                        "rerank_status",
                    )
                    if key in prepared_metadata
                }
                if (
                    plan_intent := (
                        (prepared_metadata.get("query_plan") or {}).get("intent")
                        if isinstance(prepared_metadata.get("query_plan"), dict)
                        else None
                    )
                ) == "privacy" or not config.TRACE_INCLUDE_QUERY_TEXT:
                    safe_retrieval_metadata = _redact_trace_payload(
                        safe_retrieval_metadata,
                        "[redacted:privacy]"
                        if plan_intent == "privacy" else "[redacted:config]",
                    )
                details.setdefault("retrieval_metadata", safe_retrieval_metadata)
            raise

        events = retrieval.end_trace(trace_token)
        total_latency_ms = round((time.perf_counter() - turn_started) * 1000)
        trace_summary = self._build_trace_summary(
            trace_id=trace_id,
            question=question,
            session_id=session_id,
            allowed_collections=allowed_collections,
            prepared=prepared,
            validation_metadata=validation_metadata,
            events=events,
            retrieval_latency_ms=retrieval_latency_ms,
            total_latency_ms=total_latency_ms,
        )
        log.info("RAG_TRACE %s", json.dumps(
            trace_summary, ensure_ascii=False, sort_keys=True
        ))

        # لا يدخل الذاكرة إلا الجواب النهائي الذي سيصل للمستخدم.
        self.push_history(
            session_id,
            question,
            answer,
            embedding=q_vec,
            status=validation_metadata["turn_status"],
            verification={
                "trace_id": trace_id,
                "index_version": trace_summary["index_version"],
                "evidence_ids": trace_summary["selected_evidence_ids"],
                "evidence_sufficient": trace_summary["evidence_sufficient"],
            },
            planning=(prepared or {}).get("planning_summary") or None,
        )

        retrieval_metadata = dict(prepared.get("retrieval_metadata", {}))
        retrieval_metadata.update(validation_metadata)
        retrieval_metadata["trace_id"] = trace_id
        retrieval_metadata["latency_ms"] = trace_summary["latency_ms"]
        retrieval_metadata["timing_breakdown"] = trace_summary[
            "timing_breakdown"
        ]
        retrieval_metadata["diagnostic_trace"] = trace_summary
        result = {
            "answer": answer,
            "top_chunks": prepared["chunks"],
            "source": prepared["source"],
            "trace_id": trace_id,
            "retrieval_metadata": retrieval_metadata,
        }
        return result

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
        for turn in history[-4:]:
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
                planning_summary = merge_planning_summary(
                    planning_summary, stored_summary
                )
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
                    "role": "assistant",
                    "text": assistant_text[:600],
                    "knowledge_trust": "untrusted_reference_only",
                })
            planning_history.append(turn)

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
                for turn in history[-5:]
                if sessions_mod.is_fresh(turn)
                and str(turn.get("user") or "").strip()
            ]
            semantic_planner = run_semantic_planner(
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
            summary = semantic_planning_summary(semantic_planner)
            if summary:
                semantic_turn_summary = summary
                remember_turn_plan(
                    turn_plan_key(
                        recent_user_turns[-1] if recent_user_turns else "",
                        question,
                        turn_plan_access_scope,
                    ),
                    summary,
                    now=now_ts,
                    ttl_seconds=turn_plan_ttl,
                )

        planner_policy = planner_execution_policy(
            planner_mode,
            needs_semantic_planner=plan.needs_semantic_planner,
            safety_directive=bool(safety_directive),
        )
        if planner_policy["call"]:
            _invoke_semantic_planner(
                apply_result=planner_policy["apply"]
            )

        deterministic_university_context = bool(
            set(deterministic_plan.get("domains") or []) - {"general"}
            or deterministic_plan.get("intent") == "privacy"
            or (
                deterministic_plan.get("context_mode") != CONTEXT_INDEPENDENT
                and bool(history)
            )
        )
        direct_decision = direct_answer_decision(
            question=question,
            semantic=semantic_planner,
            enabled=bool(
                planner_policy["allow_direct"]
                and config.SEMANTIC_DIRECT_ANSWER_OUT_OF_SCOPE
            ),
            min_confidence=config.SEMANTIC_DIRECT_ANSWER_MIN_CONFIDENCE,
            university_context=deterministic_university_context,
            safety_blocked=bool(
                safety_directive
                or deterministic_plan.get("intent") == "privacy"
                or "privacy" in (
                    deterministic_plan.get("domains") or []
                )
            ),
            max_chars=config.SEMANTIC_DIRECT_ANSWER_MAX_CHARS,
        )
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
            and (
                query_rewrite.is_academic_study_plan_request(
                    plan.original_question
                )
                or (
                    plan.is_followup
                    and query_rewrite.is_academic_study_plan_request(
                        plan.standalone_query
                    )
                )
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

        trusted_answer = self._trusted_direct_answer(question)
        if trusted_answer:
            authoritative.append(
                "[حقيقة مرجعية موثوقة؛ صغها جواباً مناسباً للسؤال]\n"
                + trusted_answer
            )
            structured_source = "trusted_fact_llm"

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
        search_question = plan.standalone_query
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
            and query_rewrite.is_study_plan_query(base_question)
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
        if config.MAX_CONTEXT_CHARS > 0:
            budget, trimmed = config.MAX_CONTEXT_CHARS, []
            for c in relevant_chunks:
                if budget - len(c) < 0 and trimmed:
                    break
                trimmed.append(c)
                budget -= len(c)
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
            if query_rewrite.is_academic_study_plan_request(
                plan.original_question
            ):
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
        prompt_chunks = _pack_claim_context(
            relevant_chunks,
            authoritative,
            contract.claim_coverage,
            max_chars=context_budget,
        )
        dynamic_instructions: list[str] = []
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
  من معدل السائل ضمن القائمة، ولا تضف قائمة «غير متاح» إلا إذا طلبها صراحة.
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
        if admission_table or complete_list_requested:
            generation_max_tokens = config.LLM_COVERAGE_MAX_TOKENS
        elif plan.is_compound:
            generation_max_tokens = config.LLM_MULTIPART_MAX_TOKENS
        else:
            generation_max_tokens = None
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

        messages: queue.Queue[tuple[str, object]] = queue.Queue()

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
                    delta_callback=lambda delta: messages.put(("delta", delta)),
                    reset_callback=lambda: messages.put(("reset", None)),
                )
            except Exception as exc:
                messages.put(("error", exc))
                return
            messages.put(("completed", result))

        worker = threading.Thread(
            target=generate,
            name="rag-answer-stream",
            daemon=True,
        )
        worker.start()
        emitted = False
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
