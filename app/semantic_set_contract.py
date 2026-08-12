"""Set-level semantic reconciliation for follow-ups and complete lists.

This module builds on :mod:`app.semantic_contract` without adding another LLM
call.  The semantic model still owns language interpretation; this layer owns
three deterministic invariants that are not language-generation tasks:

* a more specific semantic claim supersedes a generic deterministic claim for
  the same current turn (``كم عددهم`` must not remain ``general/عددهم``),
* references to a previously discussed set inherit that set's field/entity and
  degree scope, and
* complete programme list/count requests enumerate the structured corpus by
  metadata instead of treating a top-K similarity slice as a complete set.

It also propagates corpus-backed name aliases to answer evidence.  Exact sets
remain evidence for the single Answer LLM call; the runtime result-set contract
may deterministically replace only a mechanically contradictory count/list/set
answer, without adding a verifier or retry model call.
"""

from __future__ import annotations

from functools import wraps
import re
from typing import Any, Iterable

from app import config, name_vocabulary, query_rewrite, retrieval
from app.text_norm import normalize_arabic, tokenize


_TEXTUAL_ENTITY_KEYS = ("faculty", "program", "department", "person_role")
_SET_FIELDS = {"programs", "faculties"}
_FIELD_DOMAINS = {
    "programs": "programs",
    "faculties": "faculties",
    "admission_cutoff": "admissions",
    "branch": "admissions",
    "requirements": "admissions",
    "documents": "documents",
    "fee": "fees",
    "procedures": "procedures",
    "date": "deadlines",
    "link": "contacts",
    "contact": "contacts",
    "people": "people",
    "scholarships": "scholarships",
}
_COMPLETE_PROGRAM_HEADER = "[مجموعة مهيكلة كاملة|programs]"
_ALIAS_HEADER = "[توحيد اسم موثق من قاموس corpus]"
_SET_REFERENCE_RE = re.compile(
    r"^\s*(?:و?\s*)?(?:كم\s+)?(?:عدد(?:هم|ها)|"
    r"اذكر(?:هم|ها)|عد(?:هم|ها)|هما|هم|هن|"
    r"شو\s+(?:هما|هم)|ما\s+(?:هما|هم))\s*[؟?!!.]*\s*$",
    re.IGNORECASE,
)
_COUNT_WORD_RE = re.compile(r"(?:عدد|كم)", re.IGNORECASE)
_DECLARED_COUNT_RE = re.compile(
    r"(?:عدد[^\n:：]{0,55}?(?:هو|هي|:|：)?\s*\**\s*|"
    r"(?:يوجد|هناك)\s+)"
    r"([0-9٠-٩۰-۹]+)",
    re.IGNORECASE,
)
_DIGIT_TRANS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)


def _bounded(value: Any, limit: int = 1200) -> str:
    return str(value or "").strip()[:limit]


def _normalized(value: Any) -> str:
    return normalize_arabic(str(value or "")).strip()


def _canonical_official(value: Any) -> tuple[str, str | None] | None:
    text = _bounded(value, 240)
    if not text:
        return None
    vocabulary = name_vocabulary.installed()
    canonical = vocabulary.resolve(text) or vocabulary.longest_name_in(text)
    if not canonical:
        return None
    spellings = vocabulary.spellings_of(canonical)
    official = spellings[0] if spellings else str(canonical)
    return official, vocabulary.kind_of(canonical)


def _same_name(left: Any, right: Any) -> bool:
    if _normalized(left) == _normalized(right):
        return True
    vocabulary = name_vocabulary.installed()
    left_key = vocabulary.resolve(left) or vocabulary.longest_name_in(left)
    right_key = vocabulary.resolve(right) or vocabulary.longest_name_in(right)
    return bool(left_key and right_key and left_key == right_key)


def _degree_from_text(text: str) -> str | None:
    norm = _normalized(text)
    if any(value in norm for value in ("دكتوراه", "doctorate", "phd")):
        return "phd"
    if any(value in norm for value in ("ماجستير", "دراسات عليا", "master")):
        return "masters"
    if any(value in norm for value in ("بكالوريوس", "بكلوريوس", "bachelor")):
        return "bachelor"
    return None


def _is_set_reference(question: str) -> bool:
    text = _bounded(question, 300)
    if not text:
        return False
    if _SET_REFERENCE_RE.match(text):
        return True
    try:
        if query_rewrite.is_pure_reference(text):
            tokens = {_normalized(token) for token in tokenize(text)}
            return bool(tokens & {"هم", "هن", "عددهم", "عددها"})
    except Exception:
        pass
    return False


def _reference_operation(question: str, fallback: str = "lookup") -> str:
    norm = _normalized(question)
    if _COUNT_WORD_RE.search(norm):
        return "count"
    if any(value in norm for value in ("اذكر", "اعطني", "شو هم", "شو هما", "ما هم")):
        return "list"
    return fallback


def _subject_from_semantic(semantic: dict[str, Any]) -> tuple[str, str | None] | None:
    entities = semantic.get("entities") or {}
    if isinstance(entities, dict):
        for key in _TEXTUAL_ENTITY_KEYS:
            value = entities.get(key)
            if value:
                canonical = _canonical_official(value)
                if canonical:
                    return canonical
                return str(value).strip(), key
    for claim in semantic.get("claims") or []:
        if not isinstance(claim, dict) or not claim.get("entity"):
            continue
        canonical = _canonical_official(claim.get("entity"))
        if canonical:
            return canonical
        return str(claim.get("entity")).strip(), None
    return None


def _active_set_from_summary(summary: Any) -> dict[str, Any] | None:
    if not isinstance(summary, dict):
        return None
    active = summary.get("active_set")
    if isinstance(active, dict):
        field = str(active.get("field") or "")
        entity = str(active.get("entity") or "").strip()
        if field in _SET_FIELDS and entity:
            result = dict(active)
            canonical = _canonical_official(entity)
            if canonical:
                result["entity"] = canonical[0]
                result.setdefault("entity_kind", canonical[1])
            return result

    claims = [
        item for item in (summary.get("claims") or [])
        if isinstance(item, dict)
        and str(item.get("canonical_field") or "") in _SET_FIELDS
        and str(item.get("entity") or "").strip()
    ]
    if len(claims) != 1:
        return None
    claim = claims[0]
    field = str(claim.get("canonical_field"))
    entity = str(claim.get("entity")).strip()
    canonical = _canonical_official(entity)
    if canonical:
        entity, kind = canonical
    else:
        kind = None
    return {
        "field": field,
        "entity": entity,
        "entity_kind": kind,
        "degree_level": (
            summary.get("degree_level")
            or ("bachelor" if field == "programs" else None)
        ),
        "collection_semantics": "complete_set",
        "source": "planning_summary",
    }


def _latest_referenced_set(recent_dialogue: Any) -> dict[str, Any] | None:
    for item in reversed(recent_dialogue or []):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        active = _active_set_from_summary(item.get("planning_summary") or {})
        if active:
            return active
        # A substantive user topic switch is a barrier.  A pure reference can
        # be skipped because it may itself have inherited the same active set.
        text = _bounded(item.get("text"), 500)
        if text and not _is_set_reference(text):
            break
    return None


def _safe_query(field: str, operation: str, entity: str, degree: str | None) -> str:
    degree_text = {
        "bachelor": " للبكالوريوس",
        "masters": " للماجستير",
        "phd": " للدكتوراه",
    }.get(degree or "", "")
    if field == "programs":
        if operation == "count":
            return f"عدد التخصصات في {entity}{degree_text}"
        return f"تخصصات {entity}{degree_text}"
    if field == "faculties":
        if operation == "count":
            return "عدد كليات الجامعة"
        return "كليات الجامعة"
    return entity


def _canonicalize_comparison(semantic: dict[str, Any]) -> None:
    if str(semantic.get("operation") or "") != "compare":
        return
    originals: list[str] = []
    canonicals: list[str] = []
    for claim in semantic.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        entity = str(claim.get("entity") or "").strip()
        if not entity:
            continue
        originals.append(entity)
        canonical = _canonical_official(entity)
        if not canonical:
            continue
        official, _kind = canonical
        claim["entity"] = official
        canonicals.append(official)
        refined = _bounded(claim.get("refined_query"), 600)
        if official and _normalized(official) not in _normalized(refined):
            claim["refined_query"] = _bounded(f"{refined or entity} — {official}", 600)

    comparison_entities = []
    for value in semantic.get("comparison_entities") or []:
        canonical = _canonical_official(value)
        comparison_entities.append(canonical[0] if canonical else value)
    if comparison_entities:
        semantic["comparison_entities"] = comparison_entities

    if len(originals) >= 2 and canonicals and len({_normalized(v) for v in canonicals}) == 1:
        semantic.setdefault("semantic_set_contract", {})[
            "comparison_collapsed_to_same_entity"
        ] = True
        semantic["standalone_query"] = (
            f"هل الاسمان يشيران إلى نفس الكيان: {canonicals[0]}؟"
        )


def _guard_standalone_query(semantic: dict[str, Any], question: str) -> None:
    query = str(semantic.get("standalone_query") or "").strip()
    if not query:
        return
    vocabulary = name_vocabulary.installed()
    current_foreign = {
        _normalized(value) for value in vocabulary.foreign_institutions_in(question)
    }
    leaked = [
        value for value in vocabulary.foreign_institutions_in(query)
        if _normalized(value) not in current_foreign
    ]
    if not leaked:
        return
    subject = _subject_from_semantic(semantic)
    if not subject:
        semantic["standalone_query"] = question
        semantic.setdefault("semantic_set_contract", {})[
            "standalone_query_history_leak_removed"
        ] = True
        return
    fields = [
        str(value) for value in (semantic.get("requested_fields") or [])
        if str(value)
    ]
    field = fields[0] if len(fields) == 1 else "general"
    entities = semantic.get("entities") or {}
    degree = entities.get("degree_level") if isinstance(entities, dict) else None
    semantic["standalone_query"] = _safe_query(
        field,
        str(semantic.get("operation") or "lookup"),
        subject[0],
        str(degree) if degree else None,
    )
    semantic.setdefault("semantic_set_contract", {})[
        "standalone_query_history_leak_removed"
    ] = True


def _apply_referenced_set(
    semantic: dict[str, Any],
    *,
    question: str,
    recent_dialogue: Any,
) -> None:
    fields = {
        str(value) for value in (semantic.get("requested_fields") or [])
        if str(value)
    }
    fields.update(
        str(item.get("canonical_field") or "")
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
    )
    claim_scores = [
        float(item.get("confidence") or 0.0)
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
        and isinstance(item.get("confidence"), (int, float))
    ]
    try:
        confidence = float(
            semantic.get("reference_confidence")
            or semantic.get("confidence")
            or (min(claim_scores) if claim_scores else 0.0)
        )
    except (TypeError, ValueError):
        confidence = 0.0
    coherent_semantic_reference = bool(
        str(semantic.get("context_mode") or "") in {
            "followup", "correction", "assistant_reference",
        }
        and str(semantic.get("operation") or "") in {
            "count", "list", "exhaustiveness",
        }
        and fields & _SET_FIELDS
        and confidence >= config.SEMANTIC_PLANNER_MIN_CONFIDENCE
    )
    if coherent_semantic_reference:
        # The newer slot/result-set contract consumes this normalized Semantic
        # decision and validates the structured referent. This legacy lexical
        # bridge must not reinterpret a coherent high-confidence operation.
        return
    if not _is_set_reference(question):
        return
    referenced = _latest_referenced_set(recent_dialogue)
    if not referenced:
        return

    field = str(referenced["field"])
    entity = str(referenced["entity"])
    kind = str(referenced.get("entity_kind") or "") or None
    degree = referenced.get("degree_level")
    operation = _reference_operation(
        question, str(semantic.get("operation") or "lookup")
    )
    semantic["context_mode"] = "followup"
    semantic["operation"] = operation
    semantic["requested_fields"] = [field]
    semantic["needs_clarification"] = False
    semantic["decision"] = "planned"

    entities = dict(semantic.get("entities") or {})
    for key in _TEXTUAL_ENTITY_KEYS:
        entities.pop(key, None)
    entity_key = kind if kind in {"faculty", "program"} else (
        "faculty" if field == "programs" else "program"
    )
    entities[entity_key] = entity
    if degree:
        entities["degree_level"] = degree
    semantic["entities"] = entities

    semantic["claims"] = [{
        "surface_text": question,
        "canonical_field": field,
        "entity": entity,
        "answer_type": "count" if operation == "count" else "list",
        "refined_query": _safe_query(field, operation, entity, degree),
        "confidence": 1.0,
    }]
    semantic["standalone_query"] = _safe_query(
        field, operation, entity, degree
    )
    semantic.setdefault("semantic_set_contract", {})["referenced_set"] = {
        **referenced,
        "source": "history_active_set",
    }


def _annotate_active_set(semantic: dict[str, Any]) -> None:
    operation = str(semantic.get("operation") or "")
    if operation not in {"list", "count"}:
        return
    fields = [
        str(value) for value in (semantic.get("requested_fields") or [])
        if str(value) in _SET_FIELDS
    ]
    if len(fields) != 1:
        return
    subject = _subject_from_semantic(semantic)
    if not subject:
        return
    entities = semantic.get("entities") or {}
    degree = (
        entities.get("degree_level")
        if isinstance(entities, dict) else None
    )
    if fields[0] == "programs" and not degree:
        degree = "bachelor"
        if isinstance(entities, dict):
            entities["degree_level"] = degree
            semantic["entities"] = entities
    semantic.setdefault("semantic_set_contract", {})["active_set"] = {
        "field": fields[0],
        "entity": subject[0],
        "entity_kind": subject[1],
        "degree_level": degree,
        "collection_semantics": "complete_set",
        "source": "current_turn",
    }


def _reconcile_semantic_result(
    semantic: dict[str, Any],
    *,
    question: str,
    recent_dialogue: Any,
) -> dict[str, Any]:
    if not isinstance(semantic, dict) or semantic.get("status") != "applied":
        return semantic
    _canonicalize_comparison(semantic)
    _apply_referenced_set(
        semantic,
        question=question,
        recent_dialogue=recent_dialogue,
    )
    _annotate_active_set(semantic)
    _guard_standalone_query(semantic, question)
    semantic.setdefault("semantic_set_contract", {})["version"] = (
        "semantic-set-contract-v2"
    )
    return semantic


def _semantic_fields(semantic: dict[str, Any]) -> set[str]:
    fields = {
        str(value) for value in (semantic.get("requested_fields") or [])
        if str(value) and str(value) != "general"
    }
    fields.update(
        str(item.get("canonical_field"))
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
        and str(item.get("canonical_field") or "")
        and str(item.get("canonical_field")) != "general"
    )
    return fields


def _claim_entity_key(value: Any) -> str:
    canonical = _canonical_official(value)
    if canonical:
        return _normalized(canonical[0])
    return _normalized(value)


def _reconcile_plan(plan: Any, frame: Any, semantic: dict[str, Any]) -> None:
    if not isinstance(semantic, dict) or semantic.get("status") != "applied":
        return
    fields = _semantic_fields(semantic)
    operation = str(semantic.get("operation") or "")
    current_norm = _normalized(getattr(plan, "original_question", ""))
    referenced = (
        (semantic.get("semantic_set_contract") or {}).get("referenced_set")
        if isinstance(semantic.get("semantic_set_contract"), dict)
        else None
    )

    claims = list(getattr(plan, "claims", []) or [])
    if fields and operation != "compare":
        cleaned = []
        for claim in claims:
            field = str(getattr(claim, "canonical_field", "") or "")
            surface = _normalized(getattr(claim, "surface_text", ""))
            same_turn = bool(
                current_norm and surface
                and (surface == current_norm or surface in current_norm or current_norm in surface)
            )
            if field == "general" and same_turn:
                continue
            if (
                same_turn
                and field not in fields
                and _is_set_reference(getattr(plan, "original_question", ""))
            ):
                continue
            cleaned.append(claim)
        claims = cleaned

    # Canonicalize every surviving claim and collapse duplicate semantic claims
    # such as «كلية التجارة» vs «كلية الاقتصاد» when both resolve to one ID.
    deduped = []
    seen: set[tuple[str, str]] = set()
    for claim in claims:
        entity = getattr(claim, "entity", None)
        canonical = _canonical_official(entity) if entity else None
        if canonical:
            official, _kind = canonical
            if _normalized(official) != _normalized(entity):
                claim.entity = official
                if hasattr(claim, "resolution_source"):
                    claim.resolution_source = "semantic_set_contract"
            entity = official
        key = (
            str(getattr(claim, "canonical_field", "") or ""),
            _claim_entity_key(entity),
        )
        if key in seen and key[0] != "general":
            continue
        seen.add(key)
        deduped.append(claim)
    claims = deduped

    degree = None
    if isinstance(referenced, dict):
        degree = referenced.get("degree_level")
    if not degree:
        entities = getattr(plan, "entities", {}) or {}
        if isinstance(entities, dict):
            degree = entities.get("degree_level")
    if not degree:
        degree = _degree_from_text(getattr(plan, "original_question", ""))
    if not degree and "programs" in fields and operation in {"list", "count"}:
        # Existing query_rewrite policy already treats an unqualified request
        # for academic programmes as undergraduate.  Persist that same scope
        # before retrieval so a count cannot widen into masters/phd.
        degree = "bachelor"

    if degree and "programs" in fields:
        entities = dict(getattr(plan, "entities", {}) or {})
        entities["degree_level"] = degree
        plan.entities = entities
        if frame is not None and hasattr(frame, "degree_level"):
            frame.degree_level = degree
        for claim in claims:
            if str(getattr(claim, "canonical_field", "")) != "programs":
                continue
            scope = dict(getattr(claim, "scope", {}) or {})
            scope["degree_level"] = degree
            claim.scope = scope

    # Re-number after supersession so evidence diagnostics stay compact and do
    # not expose a phantom claim_1 that no longer exists.
    for index, claim in enumerate(claims, 1):
        if hasattr(claim, "claim_id"):
            claim.claim_id = f"claim_{index}"
    plan.claims = claims

    claim_fields = {
        str(getattr(claim, "canonical_field", "") or "")
        for claim in claims
        if str(getattr(claim, "canonical_field", "") or "") not in {
            "", "general", "account_access"
        }
    }
    # Claims are retrieval units, while the applied Semantic fields describe
    # the closed request as a whole.  A list request may legitimately be
    # retrieved through a cutoff claim, so do not let the narrower QueryPlan
    # claim shape erase another requested field (for example programs).
    effective_fields = fields or claim_fields
    domains = list(dict.fromkeys(
        _FIELD_DOMAINS[field]
        for field in effective_fields
        if field in _FIELD_DOMAINS
    ))
    if domains:
        plan.domains = domains
        plan.intent = domains[0] if len(domains) == 1 else "compound"
        if frame is not None:
            if hasattr(frame, "domains"):
                frame.domains = list(domains)
            if hasattr(frame, "intent"):
                frame.intent = plan.intent
            if hasattr(frame, "requested_fields"):
                frame.requested_fields = list(effective_fields)

    plan.is_compound = len(effective_fields) > 1
    if operation == "count":
        plan.expected_answer_type = "number"
        # count is a complete-set operation, not a request to render the whole
        # list.  The complete-set retriever still enumerates every row first.
        plan.is_list_question = False
    elif operation == "list":
        plan.expected_answer_type = "list"
        plan.is_list_question = True

    if "programs" in effective_fields and operation in {"list", "count"}:
        plan.needs_reranking = False
        plan.needs_query_expansion = False
        plan.preferred_record_types = list(dict.fromkeys([
            "academic_program", "program_catalog",
            *(getattr(plan, "preferred_record_types", []) or []),
        ]))


def _metadata_name_matches(expected: str, actual: str) -> bool:
    if not expected or not actual:
        return False
    return _same_name(expected, actual)


def _complete_program_set(
    bot: Any,
    plan: Any,
    allowed_collections: set[str] | None,
) -> str | None:
    claims = [
        claim for claim in (getattr(plan, "claims", []) or [])
        if str(getattr(claim, "canonical_field", "")) == "programs"
    ]
    if len(claims) != 1:
        return None
    claim = claims[0]
    expected_type = str(getattr(plan, "expected_answer_type", "") or "")
    claim_answer_type = str(getattr(claim, "answer_type", "") or "")
    if (
        expected_type not in {"number", "list"}
        and claim_answer_type not in {"number", "count", "list"}
    ):
        return None
    entities = getattr(plan, "entities", {}) or {}
    faculty = ""
    if isinstance(entities, dict):
        faculty = str(entities.get("faculty") or "").strip()
    explicit_degree = _degree_from_text(
        str(getattr(plan, "original_question", "") or "")
    )
    if not faculty and not explicit_degree:
        # Keep unscoped programme discovery on the ordinary retrieval path.
        # A named faculty or an explicit academic degree is required before
        # this resolver may claim that its structured catalogue is complete.
        return None
    scope = dict(getattr(claim, "scope", {}) or {})
    degree = (
        (explicit_degree if not faculty else None)
        or scope.get("degree_level")
        or (entities.get("degree_level") if isinstance(entities, dict) else None)
        or explicit_degree
        or "bachelor"
    )

    entries: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    sources: list[str] = []
    store = bot._uploaded
    for file_info in store.list_files():
        collection = str(file_info.get("collection") or "")
        if not collection:
            continue
        if allowed_collections is not None and collection not in allowed_collections:
            continue
        chunks = store.chunks_of(collection)
        if not chunks:
            continue
        metadata = store.candidate_metadata_for_chunks(chunks)
        for chunk, item in zip(chunks, metadata):
            if not isinstance(item, dict):
                continue
            if str(item.get("record_type") or "") != "academic_program":
                continue
            actual_faculty = str(item.get("faculty") or "").strip()
            if faculty and not _metadata_name_matches(faculty, actual_faculty):
                continue
            actual_degree = str(item.get("degree_level") or "").strip()
            if degree and actual_degree and _normalized(actual_degree) != _normalized(degree):
                continue
            program = str(item.get("program") or "").strip()
            if not program:
                continue
            identity = str(item.get("canonical_id") or "").strip()
            key = identity or _normalized(program)
            if not key or key in seen:
                continue
            seen.add(key)
            entries.append((program, actual_faculty, collection))
            if collection not in sources:
                sources.append(collection)

    if not entries:
        return None

    state = {
        "field": "programs",
        "kind": "program_catalog",
        "state_authority": "validated_structured_result_set",
        "entity": faculty or None,
        "entity_kind": "faculty" if faculty else None,
        "filters": {
            **({"faculty": faculty} if faculty else {}),
            "degree_level": degree,
        },
        "members": [
            {
                "faculty": actual_faculty,
                "program": program,
                "sources": [source],
            }
            for program, actual_faculty, source in entries
        ],
        "unique_count": len(entries),
        "completeness_verified": True,
        "collection_semantics": "complete_set",
        "strategy": "structured_metadata_enumeration",
        "source": "structured_metadata_catalog",
    }
    if hasattr(plan, "verified_result_set") or hasattr(plan, "__dict__"):
        plan.verified_result_set = state

    degree_label = {
        "bachelor": "بكالوريوس",
        "masters": "ماجستير",
        "phd": "دكتوراه",
    }.get(str(degree), str(degree or "غير محدد"))
    lines = [
        _COMPLETE_PROGRAM_HEADER,
        *([f"الكلية: {faculty}"] if faculty else ["النطاق: جميع الكليات"]),
        f"المرحلة: {degree_label}",
        f"عدد البرامج الفريدة: {len(entries)}",
        "البرامج:",
        *(f"- {program}" for program, _faculty, _source in entries),
    ]
    if sources:
        lines.append("المصادر المهيكلة: " + "، ".join(sources))
    retrieval.record_trace({
        "scope": "complete_set_retrieval",
        "strategy": "structured_metadata_enumeration",
        "field": "programs",
        "entity": faculty,
        "degree_level": degree,
        "unique_count": len(entries),
        "source_count": len(sources),
    })
    return "\n".join(lines)


def _surface_aliases(question: str, official: str) -> list[str]:
    vocabulary = name_vocabulary.installed()
    canonical = vocabulary.resolve(official) or vocabulary.longest_name_in(official)
    if not canonical:
        return []
    qnorm = _normalized(question)
    aliases = []
    for spelling in vocabulary.spellings_of(canonical):
        if not spelling:
            continue
        norm = _normalized(spelling)
        if norm and norm in qnorm and norm != _normalized(official):
            aliases.append(spelling)
    return list(dict.fromkeys(aliases))


def _name_resolution_chunks(plan: Any) -> list[str]:
    question = str(getattr(plan, "original_question", "") or "")
    entities = getattr(plan, "entities", {}) or {}
    if not isinstance(entities, dict):
        return []
    result = []
    for key in ("faculty", "program"):
        value = str(entities.get(key) or "").strip()
        if not value:
            continue
        canonical = _canonical_official(value)
        official = canonical[0] if canonical else value
        # If the canonical form already occurs in the user's text, no bridge is
        # needed; the answer model can see the identity itself.
        if _normalized(official) and _normalized(official) in _normalized(question):
            continue
        aliases = _surface_aliases(question, official)
        if not aliases:
            continue
        result.append(
            _ALIAS_HEADER + "\n"
            + "الاسم/الأسماء التي استخدمها المستخدم: " + "، ".join(aliases) + "\n"
            + f"الاسم الرسمي في السجلات: {official}\n"
            + "هذه تسميات للكيان نفسه بحسب قاموس الأسماء المبني من corpus؛ "
              "لا تعاملها ككليات/برامج مختلفة."
        )
    return result


def _parse_complete_program_chunk(chunks: Iterable[str]) -> dict[str, Any] | None:
    for chunk in chunks:
        if not str(chunk).startswith(_COMPLETE_PROGRAM_HEADER):
            continue
        faculty = ""
        degree = ""
        declared = None
        programs: list[str] = []
        in_programs = False
        for raw in str(chunk).splitlines()[1:]:
            line = raw.strip()
            if line.startswith("الكلية:"):
                faculty = line.split(":", 1)[1].strip()
            elif line.startswith("المرحلة:"):
                degree = line.split(":", 1)[1].strip()
            elif line.startswith("عدد البرامج الفريدة:"):
                try:
                    declared = int(line.split(":", 1)[1].strip().translate(_DIGIT_TRANS))
                except ValueError:
                    declared = None
            elif line == "البرامج:":
                in_programs = True
            elif in_programs and line.startswith("- "):
                programs.append(line[2:].strip())
            elif in_programs and line.startswith("المصادر المهيكلة:"):
                break
        if programs and (declared is None or declared == len(programs)):
            return {
                "faculty": faculty,
                "degree": degree,
                "count": len(programs),
                "programs": programs,
            }
    return None


def _declared_counts(answer: str) -> list[int]:
    values = []
    translated = answer.translate(_DIGIT_TRANS)
    for match in _DECLARED_COUNT_RE.finditer(translated):
        try:
            values.append(int(match.group(1)))
        except ValueError:
            continue
    return values


def _repair_complete_set_answer(
    answer: str,
    *,
    prepared: dict[str, Any],
) -> tuple[str, bool]:
    complete = _parse_complete_program_chunk(prepared.get("chunks", []))
    if not complete:
        return answer, False
    plan = (prepared.get("retrieval_metadata") or {}).get("query_plan") or {}
    claim_fields = {
        str(claim.get("canonical_field") or "")
        for claim in (plan.get("claims") or [])
        if isinstance(claim, dict) and str(claim.get("canonical_field") or "")
    }
    if claim_fields - {"programs"}:
        # A deterministic programme-set repair must not erase separately
        # generated fields such as fees, requirements, or links.
        return answer, False
    expected_type = str(plan.get("expected_answer_type") or "")
    if expected_type not in {"number", "list"}:
        return answer, False

    expected_count = int(complete["count"])
    counts = _declared_counts(answer)
    normalized_answer = _normalized(answer)
    listed_expected = sum(
        1 for value in complete["programs"]
        if _normalized(value) in normalized_answer
    )
    bullet_count = sum(
        1 for line in answer.splitlines()
        if line.strip().startswith(("- ", "• "))
    )

    mismatch = any(value != expected_count for value in counts)
    if expected_type == "list":
        mismatch = mismatch or listed_expected != expected_count
    elif bullet_count:
        # A count answer may choose to show the list, but a partial list is more
        # misleading than no list at all.
        mismatch = mismatch or listed_expected != expected_count
    else:
        mismatch = mismatch or expected_count not in counts
    if not mismatch:
        return answer, False

    faculty = str(complete.get("faculty") or "").strip()
    faculty_label = faculty if "كلية" in faculty else f"كلية {faculty}"
    degree = str(complete.get("degree") or "").strip()
    if expected_type == "number":
        repaired = (
            f"عدد تخصصات {degree + ' ' if degree else ''}في {faculty_label} "
            f"هو **{expected_count}** تخصصًا."
        )
    else:
        repaired = (
            f"تخصصات {degree + ' ' if degree else ''}في {faculty_label} "
            f"({expected_count} تخصصًا):\n\n"
            + "\n".join(f"- {value}" for value in complete["programs"])
        )
    return repaired, True


def install_semantic_set_contract(chatbot_module: Any) -> None:
    """Install set/claim/list invariants exactly once."""
    if getattr(chatbot_module, "_semantic_set_contract_installed", False):
        return

    # 1) Enrich the already contract-validated semantic result with set-level
    # context, comparison canonicalization and standalone-query leak guards.
    original_planner = getattr(chatbot_module, "run_semantic_planner", None)
    if callable(original_planner):
        @wraps(original_planner)
        def planner_wrapped(*args, **kwargs):
            result = original_planner(*args, **kwargs)
            if isinstance(result, dict):
                _reconcile_semantic_result(
                    result,
                    question=str(kwargs.get("question") or ""),
                    recent_dialogue=kwargs.get("recent_dialogue") or [],
                )
            return result
        chatbot_module.run_semantic_planner = planner_wrapped

    # 2) Persist an active set in the turn summary and preserve it when the
    # semantic summary overlays deterministic history.
    original_summary = getattr(chatbot_module, "semantic_planning_summary", None)
    if callable(original_summary):
        @wraps(original_summary)
        def summary_wrapped(semantic):
            summary = original_summary(semantic)
            if not isinstance(summary, dict) or not summary:
                return summary
            contract = (
                semantic.get("semantic_set_contract")
                if isinstance(semantic, dict) else None
            ) or {}
            active = contract.get("active_set")
            if isinstance(active, dict):
                summary["active_set"] = dict(active)
                if active.get("degree_level"):
                    summary["degree_level"] = active.get("degree_level")
            return summary
        chatbot_module.semantic_planning_summary = summary_wrapped

    original_merge = getattr(chatbot_module, "merge_planning_summary", None)
    if callable(original_merge):
        @wraps(original_merge)
        def merge_wrapped(deterministic, semantic):
            merged = original_merge(deterministic, semantic)
            if not isinstance(merged, dict):
                return merged
            for source in (semantic, deterministic):
                if not isinstance(source, dict):
                    continue
                active = source.get("active_set")
                if isinstance(active, dict) and active:
                    merged["active_set"] = dict(active)
                    if source.get("degree_level"):
                        merged["degree_level"] = source.get("degree_level")
                    break
            return merged
        chatbot_module.merge_planning_summary = merge_wrapped

    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is None:
        chatbot_module._semantic_set_contract_installed = True
        return

    # 3) Run after the existing semantic-plan bridge: canonical subject first,
    # then supersede/dedupe claims and attach set scope.
    original_apply = getattr(chatbot_class, "_apply_semantic_plan", None)
    if callable(original_apply):
        @wraps(original_apply)
        def apply_wrapped(plan, frame, semantic, *, min_confidence=0.82):
            applied = original_apply(
                plan, frame, semantic, min_confidence=min_confidence
            )
            if applied and isinstance(semantic, dict):
                _reconcile_plan(plan, frame, semantic)
            return applied
        chatbot_class._apply_semantic_plan = staticmethod(apply_wrapped)

    # 4) Complete programme sets use exact structured metadata enumeration;
    # ordinary factual questions continue through the original hybrid search.
    original_search = getattr(chatbot_class, "_search_claims_for_plan", None)
    if callable(original_search):
        @wraps(original_search)
        def search_wrapped(self, plan, top_k, allowed_collections=None):
            alias_chunks = _name_resolution_chunks(plan)
            complete = _complete_program_set(self, plan, allowed_collections)
            if complete:
                fields = {
                    str(getattr(claim, "canonical_field", "") or "")
                    for claim in (getattr(plan, "claims", []) or [])
                    if str(getattr(claim, "canonical_field", "") or "")
                }
                if fields == {"programs"}:
                    return list(dict.fromkeys([*alias_chunks, complete]))
                values = original_search(
                    self, plan, top_k, allowed_collections
                )
                return list(dict.fromkeys([
                    *alias_chunks, complete, *values,
                ]))
            values = original_search(self, plan, top_k, allowed_collections)
            return list(dict.fromkeys([*alias_chunks, *values]))
        chatbot_class._search_claims_for_plan = search_wrapped

    chatbot_module._semantic_set_contract_installed = True


__all__ = [
    "install_semantic_set_contract",
    "_active_set_from_summary",
    "_reconcile_plan",
    "_complete_program_set",
    "_repair_complete_set_answer",
]
