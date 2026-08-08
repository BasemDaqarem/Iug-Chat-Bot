"""Slot-level context inheritance and soft academic entity typing.

The semantic model may correctly understand the current words while the legacy
conversation frame still carries unrelated scalar state (rate, branch, topic)
from older turns.  It can also encounter one surface name that is meaningful as
both a faculty and a programme (for example a programme having the same words
as its faculty).  Treating the whole turn as merely ``followup`` or
``independent`` is too coarse for both cases.

This contract therefore works at slot level:

* explicit information in the current user turn owns its slot;
* history may fill only a slot that the current request genuinely depends on;
* ``faculty`` / ``program`` is a soft role selected from the wording of the
  current request, not permanently baked into the canonical name; and
* when the current turn is self-contained, standalone/retrieval queries are
  rebuilt from that turn instead of concatenating unrelated history.

No additional LLM call is introduced.
"""

from __future__ import annotations

from functools import wraps
import re
from typing import Any

from app import name_vocabulary
from app.text_norm import normalize_arabic, tokenize


_TEXTUAL_ENTITY_KEYS = ("faculty", "program", "department", "person_role")
_REFERENCE_WORDS = {
    normalize_arabic(value)
    for value in {
        "هذا", "هذه", "هذي", "هادي", "هاي", "ذلك", "تلك", "هو", "هي",
        "هم", "هن", "فيه", "فيها", "فيهم", "منه", "منها", "منهم",
        "عنده", "عندها", "عندهم", "نفسه", "نفسها", "نفسهم", "جوابك",
        "عددهم", "عددها", "المذكور", "المذكورة", "السابق", "السابقة",
    }
}
_ADMISSION_FIELDS = {
    "admission_cutoff", "branch", "requirements", "documents",
}
_PROGRAM_WORD_RE = re.compile(r"(?:^|\s)(?:تخصص|برنامج)(?:\s|$)")
_PROGRAMS_WORD_RE = re.compile(r"(?:^|\s)(?:تخصصات|برامج)(?:\s|$)")
_FACULTY_WORD_RE = re.compile(r"(?:^|\s)(?:كلية|كليه)(?:\s|$)")
_NUMBER_RE = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%?")


def _bounded(value: Any, limit: int = 1200) -> str:
    return str(value or "").strip()[:limit]


def _norm(value: Any) -> str:
    return normalize_arabic(str(value or "")).strip()


def _requested_fields(semantic: dict[str, Any]) -> set[str]:
    fields = {
        str(value) for value in (semantic.get("requested_fields") or [])
        if str(value)
    }
    fields.update(
        str(item.get("canonical_field"))
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict) and str(item.get("canonical_field") or "")
    )
    fields.discard("general")
    return fields


def _current_subject(question: str) -> str | None:
    vocabulary = name_vocabulary.installed()
    official = vocabulary.official_name_in(question)
    if official:
        return str(official).strip()
    canonical = vocabulary.longest_name_in(question)
    if not canonical:
        return None
    spellings = vocabulary.spellings_of(canonical)
    return (spellings[0] if spellings else str(canonical)).strip()


def _role_hint(question: str) -> tuple[str | None, str]:
    """Return a soft academic role and why it was selected.

    The wording of the *current request* is authoritative only when it gives a
    useful grammatical cue.  Conflicting cues deliberately return ``None`` so
    retrieval can stay broad instead of interrogating the user about a harmless
    category-word mistake.
    """
    text = _norm(question)
    has_faculty = bool(_FACULTY_WORD_RE.search(text))
    has_program = bool(_PROGRAM_WORD_RE.search(text))
    has_programs = bool(_PROGRAMS_WORD_RE.search(text))

    # «تخصصات كلية X» / «برامج كلية X» names X as a container faculty.
    if has_faculty and has_programs:
        return "faculty", "current_plural_programs_in_faculty"
    # «شو تخصص X» / «برنامج X» names X as the programme being discussed.
    if has_program and not has_faculty:
        return "program", "current_program_word"
    if has_faculty and not has_program:
        return "faculty", "current_faculty_word"
    if has_program and has_faculty:
        return None, "conflicting_category_words"
    return None, "no_category_cue"


def _has_reference_expression(question: str) -> bool:
    tokens = {_norm(token) for token in tokenize(question)}
    return bool(tokens & _REFERENCE_WORDS)


def _has_explicit_rate(question: str) -> bool:
    text = _norm(question)
    if "%" in str(question):
        return True
    if "معدل" not in text and "نسب" not in text:
        return False
    return any(
        0 <= float(match.group(1)) <= 100
        for match in _NUMBER_RE.finditer(text)
    )


def _semantic_entities(semantic: dict[str, Any]) -> dict[str, Any]:
    entities = semantic.get("entities")
    return dict(entities) if isinstance(entities, dict) else {}


def _history_dependencies(
    semantic: dict[str, Any],
    *,
    question: str,
    explicit_subject: str | None,
) -> dict[str, bool]:
    fields = _requested_fields(semantic)
    entities = _semantic_entities(semantic)
    operation = str(semantic.get("operation") or "lookup")
    reference = _has_reference_expression(question)
    semantic_followup = str(semantic.get("context_mode") or "") in {
        "followup", "correction", "assistant_reference"
    }

    # Entity history is only needed when the current turn does not name its own
    # academic subject and actually contains a reference expression.
    entity = not explicit_subject and reference

    # A previous applicant rate may validly carry into «يعني بنقبل؟» or
    # «طيب بهالتخصص بنقبل؟».  It must not leak into plain programme/faculty
    # lookup turns merely because the conversation is marked follow-up.
    rate = (
        operation == "eligibility"
        and not _has_explicit_rate(question)
        and semantic_followup
    )
    branch = (
        bool(fields & _ADMISSION_FIELDS)
        and not entities.get("branch")
        and semantic_followup
        and (reference or operation == "eligibility")
    )
    degree = (
        not entities.get("degree_level")
        and semantic_followup
        and reference
        and bool(fields & {"programs", "fee", "admission_cutoff"})
    )
    referenced_set = entity and bool(fields & {"programs", "faculties"})
    return {
        "entity": entity,
        "rate": rate,
        "branch": branch,
        "degree_level": degree,
        "referenced_set": referenced_set,
    }


def _safe_current_query(
    question: str,
    *,
    subject: str,
    role: str | None,
    semantic: dict[str, Any],
) -> str:
    fields = _requested_fields(semantic)
    operation = str(semantic.get("operation") or "lookup")
    entities = _semantic_entities(semantic)
    degree = str(entities.get("degree_level") or "").strip()
    degree_text = {
        "bachelor": " للبكالوريوس",
        "masters": " للماجستير",
        "phd": " للدكتوراه",
    }.get(degree, "")

    if fields == {"programs"}:
        if role == "program" and operation == "lookup":
            return f"معلومات عن برنامج {subject}"
        if role == "faculty" and operation == "count":
            return f"عدد تخصصات {subject}{degree_text}"
        if role == "faculty" and operation == "list":
            return f"تخصصات {subject}{degree_text}"
    return _bounded(f"{question} — {subject}", 1200)


def _set_subject_role(
    semantic: dict[str, Any],
    *,
    subject: str,
    role: str | None,
) -> None:
    entities = _semantic_entities(semantic)
    if role in {"faculty", "program"}:
        for key in ("faculty", "program"):
            entities.pop(key, None)
        entities[role] = subject
        semantic["entities"] = entities

        filters = dict(semantic.get("metadata_filters") or {})
        for key in ("faculty", "program"):
            filters.pop(key, None)
        filters[role] = subject
        semantic["metadata_filters"] = filters
    else:
        # No strong current wording: preserve the semantic model's role rather
        # than guessing from a corpus name that can legally have two roles.
        for key in ("faculty", "program"):
            if entities.get(key):
                entities[key] = subject
                semantic["entities"] = entities
                break

    for claim in semantic.get("claims") or []:
        if isinstance(claim, dict) and claim.get("entity"):
            claim["entity"] = subject


def reconcile_semantic_slots(
    semantic: dict[str, Any],
    *,
    question: str,
) -> dict[str, Any]:
    if not isinstance(semantic, dict) or semantic.get("status") != "applied":
        return semantic

    subject = _current_subject(question)
    role, role_source = _role_hint(question)
    dependencies = _history_dependencies(
        semantic,
        question=question,
        explicit_subject=subject,
    )

    if subject:
        _set_subject_role(semantic, subject=subject, role=role)

    self_contained = not any(dependencies.values())
    if subject and self_contained:
        # Conversational words such as «طيب» do not make a fully specified
        # academic lookup depend on previous facts.
        semantic["context_mode"] = "independent"
        semantic["standalone_query"] = _safe_current_query(
            question,
            subject=subject,
            role=role,
            semantic=semantic,
        )
        for claim in semantic.get("claims") or []:
            if not isinstance(claim, dict):
                continue
            claim["refined_query"] = semantic["standalone_query"]

    semantic["semantic_slot_contract"] = {
        "version": "semantic-slot-contract-v1",
        "explicit_current_subject": bool(subject),
        "subject": subject,
        "role_hint": role,
        "role_source": role_source,
        "history_dependency": dependencies,
        "self_contained": self_contained,
    }
    return semantic


def _semantic_role(semantic: dict[str, Any]) -> tuple[str | None, str | None]:
    contract = semantic.get("semantic_slot_contract")
    if isinstance(contract, dict):
        subject = str(contract.get("subject") or "").strip() or None
        role = str(contract.get("role_hint") or "").strip() or None
        return role, subject
    return None, None


def _dependencies(semantic: dict[str, Any]) -> dict[str, bool]:
    contract = semantic.get("semantic_slot_contract")
    if not isinstance(contract, dict):
        return {}
    value = contract.get("history_dependency")
    return dict(value) if isinstance(value, dict) else {}


def _clear_stale_plan_slots(plan: Any, frame: Any, semantic: dict[str, Any]) -> None:
    role, subject = _semantic_role(semantic)
    dependencies = _dependencies(semantic)
    current_entities = _semantic_entities(semantic)
    fields = _requested_fields(semantic)
    operation = str(semantic.get("operation") or "lookup")

    entities = dict(getattr(plan, "entities", {}) or {})
    if subject and role in {"faculty", "program"}:
        for key in ("faculty", "program"):
            entities.pop(key, None)
        entities[role] = subject

    scalar_slots = (
        ("rate", "rate"),
        ("branch", "branch"),
        ("degree_level", "degree_level"),
        ("transfer_scope", "transfer_scope"),
    )
    for slot, dependency_key in scalar_slots:
        current_value = current_entities.get(slot)
        if current_value not in (None, ""):
            entities[slot] = current_value
            continue
        if not dependencies.get(dependency_key, False):
            entities[slot] = None

    # ``rate_type`` and old topical labels are deterministic frame state, not
    # semantic facts.  Keep them only for an admission request that can use
    # them; otherwise they make a new programme lookup look like admissions.
    if not (fields & _ADMISSION_FIELDS) and operation != "eligibility":
        entities["rate_type"] = None
    if fields == {"programs"}:
        entities["topic"] = "تخصصات"
    elif fields == {"fee"}:
        entities["topic"] = "رسوم"
    elif fields & _ADMISSION_FIELDS:
        entities["topic"] = "قبول"
    plan.entities = entities

    if frame is not None:
        for slot in ("rate", "branch", "degree_level", "transfer_scope"):
            if hasattr(frame, slot):
                setattr(frame, slot, entities.get(slot))
        if subject:
            if hasattr(frame, "reference"):
                frame.reference = subject
            if hasattr(frame, "active_topic"):
                frame.active_topic = subject

    # Claim scope is another common place where a prior 79% survived even after
    # the semantic entity itself had changed.
    for claim in getattr(plan, "claims", []) or []:
        scope = dict(getattr(claim, "scope", {}) or {})
        for slot, dependency_key in scalar_slots:
            current_value = current_entities.get(slot)
            if current_value not in (None, ""):
                scope[slot] = current_value
            elif not dependencies.get(dependency_key, False):
                scope[slot] = None
        claim.scope = scope
        if subject:
            claim.entity = subject
        if hasattr(claim, "resolution_source"):
            claim.resolution_source = "semantic_slot_contract"

    if subject and role in {"faculty", "program"}:
        filters = dict(getattr(plan, "semantic_metadata_filters", {}) or {})
        for key in ("faculty", "program"):
            filters.pop(key, None)
        filters[role] = subject
        plan.semantic_metadata_filters = filters

    contract = semantic.get("semantic_slot_contract") or {}
    if subject and contract.get("self_contained"):
        safe_query = _safe_current_query(
            str(getattr(plan, "original_question", "") or ""),
            subject=subject,
            role=role,
            semantic=semantic,
        )
        plan.standalone_query = safe_query
        for claim in getattr(plan, "claims", []) or []:
            if hasattr(claim, "retrieval_query"):
                claim.retrieval_query = safe_query[:600]
        if hasattr(plan, "context_mode"):
            plan.context_mode = "independent"
        if hasattr(plan, "is_followup"):
            plan.is_followup = False
        if frame is not None and hasattr(frame, "context_mode"):
            frame.context_mode = "independent"

    # Answer-shape state must come from the current semantic operation, not from
    # an older deterministic list turn.
    if hasattr(plan, "is_list_question"):
        plan.is_list_question = operation == "list"
    semantic_claims = [
        item for item in (semantic.get("claims") or []) if isinstance(item, dict)
    ]
    if len(semantic_claims) == 1 and semantic_claims[0].get("answer_type"):
        plan.expected_answer_type = str(semantic_claims[0]["answer_type"])


def install_semantic_slot_contract(chatbot_module: Any) -> None:
    """Install slot-level reconciliation after entity/set contracts."""
    if getattr(chatbot_module, "_semantic_slot_contract_installed", False):
        return

    original_planner = getattr(chatbot_module, "run_semantic_planner", None)
    if callable(original_planner):
        @wraps(original_planner)
        def planner_wrapped(*args, **kwargs):
            result = original_planner(*args, **kwargs)
            if isinstance(result, dict):
                reconcile_semantic_slots(
                    result,
                    question=str(kwargs.get("question") or ""),
                )
            return result
        chatbot_module.run_semantic_planner = planner_wrapped

    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is not None:
        original_apply = getattr(chatbot_class, "_apply_semantic_plan", None)
        if callable(original_apply):
            @wraps(original_apply)
            def apply_wrapped(plan, frame, semantic, *, min_confidence=0.82):
                applied = original_apply(
                    plan, frame, semantic, min_confidence=min_confidence
                )
                if applied and isinstance(semantic, dict):
                    _clear_stale_plan_slots(plan, frame, semantic)
                return applied
            chatbot_class._apply_semantic_plan = staticmethod(apply_wrapped)

    chatbot_module._semantic_slot_contract_installed = True


__all__ = [
    "install_semantic_slot_contract",
    "reconcile_semantic_slots",
    "_clear_stale_plan_slots",
    "_role_hint",
]
