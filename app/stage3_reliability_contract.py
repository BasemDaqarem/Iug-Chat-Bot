"""Stage-3 reliability invariants for result sets and degree-scoped evidence.

This module is intentionally narrow. Semantic still owns language meaning;
these wrappers only enforce state/evidence invariants after that meaning has
been selected:

* an incomplete verified result set may never be verbalized as complete;
* degree-scoped factual claims may only consume evidence that proves the same
  degree level (metadata first, explicit evidence wording second);
* a requested admission-cutoff field does not grow an unrelated fee answer.

No extra LLM call, retrieval wave, reranker, or question-specific phrase rule
is introduced here.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

from app import retrieval
from app import semantic_runtime_contract as runtime_contract
from app.text_norm import normalize_arabic
from app.uploaded_files import UploadedFilesStore


_STRICT_DEGREE_FIELDS = {
    "admission_cutoff",
    "branch",
    "fee",
    "requirements",
    "programs",
}

_DEGREE_ALIASES = {
    "bachelor": ("بكالوريوس", "بكلوريوس", "bachelor"),
    "masters": ("ماجستير", "دراسات عليا", "دراسات العليا", "masters", "master"),
    "phd": ("دكتوراه", "phd", "doctorate"),
    "diploma": ("دبلوم", "diploma"),
}

_COMPLETE_MARKERS = tuple(
    normalize_arabic(value)
    for value in (
        "لا توجد برامج أخرى",
        "لا يوجد برامج أخرى",
        "لا توجد تخصصات أخرى",
        "لا يوجد تخصصات أخرى",
        "هذه كل البرامج",
        "هذه كل التخصصات",
        "فقط هذه البرامج",
        "فقط هذه التخصصات",
        "القائمة كاملة",
        "المجموعة مكتملة",
    )
)

_FEE_MARKERS = tuple(
    normalize_arabic(value)
    for value in (
        "سعر الساعة",
        "رسوم الساعة",
        "الساعة الدراسية",
        "دينار",
        "رسوم الدراسة",
    )
)

_ADMISSION_MARKERS = tuple(
    normalize_arabic(value)
    for value in (
        "مفتاح القبول",
        "الحد الأدنى",
        "حد أدنى",
        "معدل القبول",
        "القبول",
    )
)


def _query_plan(prepared: Any) -> dict[str, Any]:
    if not isinstance(prepared, dict):
        return {}
    metadata = prepared.get("retrieval_metadata")
    if not isinstance(metadata, dict):
        return {}
    plan = metadata.get("query_plan")
    return dict(plan) if isinstance(plan, dict) else {}


def _plan_fields(plan: dict[str, Any]) -> set[str]:
    return {
        str(item.get("canonical_field") or "")
        for item in (plan.get("claims") or [])
        if isinstance(item, dict) and str(item.get("canonical_field") or "")
    }


def _normalized_degree(value: Any) -> str:
    raw = normalize_arabic(str(value or "")).casefold()
    if not raw:
        return ""
    for canonical, aliases in _DEGREE_ALIASES.items():
        if canonical == raw or any(normalize_arabic(alias).casefold() == raw for alias in aliases):
            return canonical
    return raw


def _degrees_in_text(text: Any, *, field: str = "") -> set[str]:
    normalized = normalize_arabic(str(text or "")).casefold()
    found = {
        canonical
        for canonical, aliases in _DEGREE_ALIASES.items()
        if any(normalize_arabic(alias).casefold() in normalized for alias in aliases)
    }
    # An admission threshold explicitly tied to secondary-school average is an
    # undergraduate admission fact, even when the legacy row omitted a
    # degree_level metadata field. This is evidence classification, not user
    # language interpretation.
    if field == "admission_cutoff" and any(
        normalize_arabic(marker).casefold() in normalized
        for marker in ("الثانوية العامة", "الثانويه العامه", "التوجيهي")
    ):
        found.add("bachelor")
    return found


def _candidate_supports_degree(
    metadata: dict[str, Any],
    text: str,
    *,
    requested_degree: str,
    field: str,
) -> bool:
    candidates = [metadata]
    candidates.extend(
        item for item in (metadata.get("constituents") or [])
        if isinstance(item, dict)
    )
    explicit = {
        _normalized_degree(item.get("degree_level"))
        for item in candidates
        if str(item.get("degree_level") or "").strip()
    }
    explicit.discard("")
    if explicit:
        return requested_degree in explicit
    detected = _degrees_in_text(text, field=field)
    if detected:
        return requested_degree in detected
    # A strict degree-scoped fact needs positive stage evidence. Missing stage
    # metadata/text is indeterminate, never permission to inherit another
    # degree's fact.
    return False


def _incomplete_initial_result_set(prepared: Any) -> dict[str, Any] | None:
    if not isinstance(prepared, dict):
        return None
    exact = runtime_contract._verified_set(prepared)
    if not isinstance(exact, dict):
        return None
    if exact.get("field") != "programs" or exact.get("kind") != "eligible_programs":
        return None
    if bool(exact.get("completeness_verified")):
        return None
    plan = _query_plan(prepared)
    referenced = plan.get("referenced_result_set")
    if isinstance(referenced, dict) and referenced:
        # Existing result-set operation integrity is already enforced by the
        # runtime contract. This guard closes the missing *initial list* case.
        return None
    expected = str(plan.get("expected_answer_type") or "")
    if not (bool(plan.get("is_list_question")) or expected in {"list", "eligibility_or_list"}):
        return None
    return exact


def _initial_set_instruction(exact: dict[str, Any]) -> str:
    return (
        "[عقد اكتمال قائمة أهلية مهيكلة]\n"
        f"عدد البرامج المؤهلة المؤكدة: {int(exact.get('count') or 0)}. "
        f"غير المحسومة: {int(exact.get('indeterminate_program_count') or 0)}. "
        f"بلا قاعدة كافية: {int(exact.get('unevaluated_program_count') or 0)}.\n"
        "completeness_verified=false. اعرض البرامج المؤكدة المطلوبة، لكن لا "
        "تقل أو توحي بأن القائمة كاملة، ولا تقل إنه لا توجد برامج/تخصصات أخرى. "
        "اذكر بوضوح أن وجود نتائج إضافية لا يمكن نفيه حتى تُحسم البرامج غير "
        "المقيمة/غير المحسومة."
    )


def _overstates_completeness(answer: str) -> bool:
    normalized = normalize_arabic(str(answer or "")).casefold()
    return any(marker.casefold() in normalized for marker in _COMPLETE_MARKERS)


def _render_incomplete_set(exact: dict[str, Any]) -> str:
    members = list(exact.get("members") or [])
    count = int(exact.get("count") or len(members))
    lines = [f"البرامج التي تأكد انطباق الشروط عليها ({count}):"]
    for member in members:
        if isinstance(member, dict):
            program = str(member.get("program") or "").strip()
            faculty = str(member.get("faculty") or "").strip()
            threshold = member.get("min_percentage")
            suffix = []
            if faculty:
                suffix.append(faculty)
            if threshold not in (None, ""):
                try:
                    suffix.append(f"الحد الأدنى {float(threshold):g}%")
                except (TypeError, ValueError):
                    pass
            if program:
                lines.append("- " + program + (" — " + " | ".join(suffix) if suffix else ""))
        else:
            value = str(member or "").strip()
            if value:
                lines.append(f"- {value}")
    indeterminate = int(exact.get("indeterminate_program_count") or 0)
    unevaluated = int(exact.get("unevaluated_program_count") or 0)
    lines.append(
        "القائمة ليست نهائية: توجد "
        f"{indeterminate} برامج غير محسومة و{unevaluated} برامج بلا قاعدة "
        "قبول مهيكلة كافية، لذلك لا يمكن نفي وجود برامج إضافية مطابقة."
    )
    return "\n".join(lines)


def _strip_unrequested_fee_lines(answer: str, plan: dict[str, Any]) -> tuple[str, bool]:
    fields = _plan_fields(plan)
    if fields != {"admission_cutoff"}:
        return answer, False
    entities = plan.get("entities") or {}
    degree = _normalized_degree(
        entities.get("degree_level") if isinstance(entities, dict) else None
    )
    if degree not in {"masters", "phd", "diploma"}:
        return answer, False
    kept = []
    removed = False
    for line in str(answer or "").splitlines():
        normalized = normalize_arabic(line).casefold()
        has_fee = any(marker.casefold() in normalized for marker in _FEE_MARKERS)
        has_admission = any(marker.casefold() in normalized for marker in _ADMISSION_MARKERS)
        if has_fee and not has_admission:
            removed = True
            continue
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    return (cleaned if cleaned else answer), removed


def install_stage3_reliability_contract(chatbot_module: Any) -> None:
    """Install Stage-3 forward fixes exactly once."""
    if getattr(chatbot_module, "_stage3_reliability_contract_installed", False):
        return

    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is not None:
        original_filter = getattr(chatbot_class, "_metadata_filter_for_claim", None)
        if callable(original_filter):
            @wraps(original_filter)
            def metadata_filter_wrapped(plan, claim=None):
                result = dict(original_filter(plan, claim) or {})
                field = str(getattr(claim, "canonical_field", "") or "")
                entities = getattr(plan, "entities", {}) or {}
                degree = (
                    entities.get("degree_level")
                    if isinstance(entities, dict) else None
                )
                if degree and field in _STRICT_DEGREE_FIELDS:
                    result["degree_level"] = degree
                    result["strict_degree_level"] = True
                    result["strict_degree_field"] = field
                return result
            chatbot_class._metadata_filter_for_claim = staticmethod(metadata_filter_wrapped)

        original_prepare = getattr(chatbot_class, "_prepare_all_files", None)
        if callable(original_prepare):
            @wraps(original_prepare)
            def prepare_wrapped(self, question, session_id, *args, **kwargs):
                prepared = original_prepare(self, question, session_id, *args, **kwargs)
                if not isinstance(prepared, dict):
                    return prepared
                exact = _incomplete_initial_result_set(prepared)
                if exact:
                    instruction = _initial_set_instruction(exact)
                    system = str(prepared.get("system") or "")
                    if "[عقد اكتمال قائمة أهلية مهيكلة]" not in system:
                        prepared["system"] = system + "\n\n" + instruction
                    metadata = prepared.setdefault("retrieval_metadata", {})
                    metadata["initial_result_set_integrity"] = {
                        "checked": True,
                        "completeness_verified": False,
                        "unique_count": int(exact.get("count") or 0),
                        "indeterminate_program_count": int(
                            exact.get("indeterminate_program_count") or 0
                        ),
                        "unevaluated_program_count": int(
                            exact.get("unevaluated_program_count") or 0
                        ),
                    }
                plan = _query_plan(prepared)
                fields = _plan_fields(plan)
                entities = plan.get("entities") or {}
                degree = _normalized_degree(
                    entities.get("degree_level") if isinstance(entities, dict) else None
                )
                if degree and fields == {"admission_cutoff"}:
                    prepared["system"] = str(prepared.get("system") or "") + (
                        "\n\n[عزل الحقل والمرحلة] المطلوب الحالي هو مفتاح/شرط "
                        f"القبول فقط لمرحلة {degree}. لا تضف سعر الساعة أو الرسوم، "
                        "ولا تستخدم شرط قبول من مرحلة أكاديمية أخرى. إذا لم توجد "
                        "أدلة تثبت مفتاح القبول لنفس المرحلة، صرّح بعدم توفره في "
                        "الأدلة الحالية بدل توريث قيمة البكالوريوس."
                    )
                return prepared
            chatbot_class._prepare_all_files = prepare_wrapped

        original_generate = getattr(chatbot_class, "_generate_validated_answer", None)
        if callable(original_generate):
            @wraps(original_generate)
            def generate_wrapped(self, prepared, question, session_id, *args, **kwargs):
                answer, q_vec, metadata = original_generate(
                    self, prepared, question, session_id, *args, **kwargs
                )
                if not isinstance(metadata, dict):
                    metadata = {}
                exact = _incomplete_initial_result_set(prepared)
                if exact and _overstates_completeness(answer):
                    answer = _render_incomplete_set(exact)
                    integrity = dict(metadata.get("structured_answer_integrity") or {})
                    integrity.update({
                        "checked": True,
                        "matched": False,
                        "operation": "initial_list",
                        "mismatch_reasons": ["unverified_initial_set_completeness_overstated"],
                        "handling": "deterministic_incomplete_set_fallback",
                    })
                    metadata["structured_answer_integrity"] = integrity
                    metadata["final_answer_origin"] = "deterministic_structured_answer_fallback"
                    metadata["generation_outcome"] = "structured_answer_mismatch_fallback"
                    metadata["verification_outcome"] = "initial_result_set_integrity_repaired"
                    retrieval.record_trace({
                        "scope": "initial_result_set_integrity",
                        "status": "repaired",
                        "unique_count": int(exact.get("count") or 0),
                        "completeness_verified": False,
                    })
                plan = _query_plan(prepared)
                answer, removed_fee = _strip_unrequested_fee_lines(answer, plan)
                if removed_fee:
                    metadata["field_isolation_repair"] = {
                        "applied": True,
                        "removed_field": "fee",
                        "requested_fields": sorted(_plan_fields(plan)),
                    }
                    retrieval.record_trace({
                        "scope": "field_isolation_integrity",
                        "status": "repaired",
                        "removed_field": "fee",
                    })
                return answer, q_vec, metadata
            chatbot_class._generate_validated_answer = generate_wrapped

    original_store_search = getattr(UploadedFilesStore, "search_all_candidates", None)
    if callable(original_store_search):
        @wraps(original_store_search)
        def strict_degree_search(
            self,
            question,
            top_k=5,
            threshold=0.0,
            allowed_collections=None,
            metadata_filter=None,
            query_vector=None,
        ):
            strict = bool(
                isinstance(metadata_filter, dict)
                and metadata_filter.get("strict_degree_level")
                and metadata_filter.get("degree_level")
            )
            if not strict:
                return original_store_search(
                    self,
                    question,
                    top_k,
                    threshold,
                    allowed_collections,
                    metadata_filter,
                    query_vector,
                )
            requested = _normalized_degree(metadata_filter.get("degree_level"))
            field = str(metadata_filter.get("strict_degree_field") or "")
            base_filter = dict(metadata_filter)
            base_filter.pop("strict_degree_level", None)
            base_filter.pop("strict_degree_field", None)
            expanded_k = max(int(top_k), min(40, int(top_k) * 4))
            values = original_store_search(
                self,
                question,
                expanded_k,
                threshold,
                allowed_collections,
                base_filter,
                query_vector,
            )
            metadata = self.candidate_metadata_for_chunks(
                [candidate.text for candidate in values]
            )
            kept = [
                candidate
                for position, candidate in enumerate(values)
                if _candidate_supports_degree(
                    metadata[position] if position < len(metadata) else {},
                    candidate.text,
                    requested_degree=requested,
                    field=field,
                )
            ]
            retrieval.record_trace({
                "scope": "strict_degree_evidence",
                "requested_degree": requested,
                "field": field,
                "candidates_before": len(values),
                "candidates_after": len(kept),
                "unscoped_fallback_blocked": True,
            })
            return kept[: int(top_k)]
        UploadedFilesStore.search_all_candidates = strict_degree_search

    chatbot_module._stage3_reliability_contract_installed = True


__all__ = [
    "install_stage3_reliability_contract",
    "_candidate_supports_degree",
    "_incomplete_initial_result_set",
]
