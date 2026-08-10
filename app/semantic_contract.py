"""Semantic contract between the 120B interpreter and deterministic RAG code.

The semantic LLM owns language understanding.  Deterministic code validates that
understanding against user-authored context and the corpus-derived name
vocabulary, but it must not replace a valid semantic subject with a stale
historical anchor.

This layer is intentionally installed as a narrow wrapper around
``run_semantic_planner`` so it can be evaluated on the diagnostic branch without
rewriting the retrieval pipeline.  It adds no LLM calls.
"""

from __future__ import annotations

from functools import wraps
import json
from typing import Any

from app import name_vocabulary, query_rewrite
from app.entity_mentions import explicit_corpus_entities
from app.text_norm import normalize_arabic, tokenize


_TEXTUAL_ENTITY_KEYS = ("faculty", "program", "department", "person_role")
_ALLOWED_CONTEXT_MODES = {
    "independent", "followup", "correction", "assistant_reference", "ambiguous",
}
_REFERENCE_TOKENS = {
    normalize_arabic(value)
    for value in {
        "هذا", "هذه", "هذي", "هادي", "هاي", "ذلك", "تلك",
        "هؤلاء", "هذول", "هدول", "هو", "هي", "هم", "هن",
        "فيه", "فيها", "فيهم", "منه", "منها", "منهم",
        "عنده", "عندها", "عندهم", "نفسه", "نفسها", "نفسهم",
        "اللي", "يلي", "السابق", "السابقة", "المذكور", "المذكورة",
        "جوابك", "جوابه", "جوابها", "جوابي", "عددهم", "عددها",
    }
}
_CATEGORY_TOKENS = {
    normalize_arabic(value)
    for value in {
        "كلية", "الكلية", "كليه", "جامعة", "الجامعة", "جامعه",
        "قسم", "القسم", "برنامج", "البرنامج", "تخصص", "التخصص",
        "مسار", "المسار", "جواب", "الجواب", "عدد", "العدد",
    }
}
_CONVERSATIONAL_TOKENS = _REFERENCE_TOKENS | _CATEGORY_TOKENS | {
    normalize_arabic(value)
    for value in {
        "وضح", "وضحلي", "وضحها", "اشرح", "اشرحلي", "كمل", "اكمل",
        "غلط", "صح", "طيب", "تمام", "ليش", "كيف", "شو", "ايش", "ما", "كم",
        "قصدي", "يعني", "زيادة", "بزيادة",
        "بصراحة", "صراحة", "عندي", "عنا", "سؤال", "استفسار",
        "حاب", "حابة", "بدي", "اسأل", "اسالك", "سؤالي",
    }
}
_STRICT_ACADEMIC_CLAIM_FIELDS = {
    "programs", "faculties", "fee", "admission_cutoff", "branch",
}
_PROMPT_ADDENDUM = """
عقد Semantic إلزامي:
- deterministic_plan مرجع مساعد فقط لفهم الطلب، وليس مصدراً أعلى من قراءة
  اللغة والسياق. لا تنسخ منه entity أو context_mode إذا خالف الحوار بوضوح.
- فرّق بين reference expression والكيان المحلول. كلمات مثل «هذه/هادي/هاي»،
  «فيها»، «منهم»، «جوابك»، «كم عددهم» ليست أسماء faculty/program/department.
- إذا احتاج السؤال للسياق، حل المرجع إلى كيان صريح من
  semantic_context_contract.valid_history_anchors. لا تضع عبارة الإحالة نفسها
  داخل entities أو claims[].entity.
- semantic_context_contract.current_canonical_subjects قائمة مرشحين لهويات
  أكاديمية تعرّف عليها corpus vocabulary صراحةً في الدور الحالي وبترتيب ظهورها.
  هي دليل هوية وليست قراراً بأن كل عنصر فيها طرف للطلب. عند operation=compare
  حدّد أطراف المقارنة من معنى السؤال نفسه، ثم حافظ على كل الأطراف الفعلية ولا
  تختزلها إلى طرف واحد. الكلية الأب أو كيان سياقي مذكور مع التخصص لا يصبح طرفاً
  للمقارنة لمجرد وجوده في هذه القائمة.
- إذا وفر semantic_context_contract.current_canonical_subject كياناً مفرداً، فهو
  اسم canonical مستخرج من vocabulary مبني من corpus ويجب تفضيله على alias السطحي.
  هذا المفتاح المفرد يكون null عندما يحتوي الدور الحالي أكثر من كيان صريح.
- إذا تعذر حل مرجع واحد بثقة، اترك textual entity فارغاً واطلب clarification
  بدلاً من اختراع اسم.
- يمكنك إضافة المفتاح الاختياري reference_resolution:
  {"expression":"...", "resolved_entity":"...", "source":"current|history|null"}
  مع إبقاء بقية JSON حسب الـschema الأصلي.
""".strip()


def _bounded(value: Any, limit: int = 1200) -> str:
    return str(value or "").strip()[:limit]


def _extract_json(text: Any) -> dict[str, Any]:
    value = str(text or "").strip()
    if value.startswith("```"):
        first_newline = value.find("\n")
        if first_newline >= 0:
            value = value[first_newline + 1:]
        if value.rstrip().endswith("```"):
            value = value.rstrip()[:-3].rstrip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(value):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(value[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def _vocabulary_subject(surface: Any) -> tuple[str, str | None] | None:
    value = _bounded(surface, 200)
    if not value:
        return None
    vocabulary = name_vocabulary.installed()
    canonical = vocabulary.resolve(value)
    if not canonical:
        return None
    official = vocabulary.official_name(value) or value
    return official, vocabulary.kind_of(canonical)


def _invalid_reference_surface(value: Any) -> bool:
    text = _bounded(value, 200)
    if not text:
        return True
    if _vocabulary_subject(text):
        return False
    tokens = [normalize_arabic(token) for token in tokenize(text)]
    if not tokens:
        return True
    token_set = set(tokens)
    if token_set & _REFERENCE_TOKENS:
        informative = token_set - _REFERENCE_TOKENS - _CATEGORY_TOKENS
        if not informative:
            return True
    return all(token in _CONVERSATIONAL_TOKENS for token in tokens)


def _grounded_subject(
    value: Any,
    *,
    reference_texts: list[str],
) -> tuple[str, str | None] | None:
    text = _bounded(value, 200)
    if not text or _invalid_reference_surface(text):
        return None
    canonical = _vocabulary_subject(text)
    if canonical:
        vocabulary = name_vocabulary.installed()
        candidate_key = vocabulary.resolve(text)
        for reference in reference_texts:
            if not str(reference or "").strip():
                continue
            if normalize_arabic(text) in normalize_arabic(reference):
                return canonical
            if candidate_key and vocabulary.longest_name_in(reference) == candidate_key:
                return canonical
    # Literal occurrence in a question/history is not academic grounding: a
    # provider can copy any conversational span and call it an entity.  Only a
    # corpus-backed vocabulary subject may enter faculty/program authority.
    return None


def _subject_from_question(question: str) -> tuple[str, str | None] | None:
    vocabulary = name_vocabulary.installed()
    canonical = vocabulary.official_name_in(question)
    if not canonical:
        return None
    resolved = vocabulary.resolve(canonical)
    return canonical, vocabulary.kind_of(resolved) if resolved else None


def _summary_subjects(
    summary: Any,
    *,
    user_text: str,
) -> list[tuple[str, str | None]]:
    if not isinstance(summary, dict):
        return []
    found: list[tuple[str, str | None]] = []

    for item in summary.get("claims") or []:
        if not isinstance(item, dict):
            continue
        entity = item.get("entity")
        candidate = _grounded_subject(entity, reference_texts=[user_text])
        if candidate and candidate not in found:
            found.append(candidate)

    for entity in summary.get("entity_candidates") or []:
        candidate = _grounded_subject(entity, reference_texts=[user_text])
        if candidate and candidate not in found:
            found.append(candidate)

    # Preserve the pre-existing history-anchor behavior. Multi-entity current
    # candidates are supplied to the semantic model separately in _context_pack;
    # they must not silently change how historical anchors are selected.
    explicit = _subject_from_question(user_text)
    if explicit and explicit not in found:
        found.append(explicit)
    return found


def _valid_history_anchors(
    recent_dialogue: Any,
    *,
    max_items: int = 4,
) -> list[dict[str, Any]]:
    """Newest safe user-authored subjects, never poisoned reference surfaces."""
    result: list[dict[str, Any]] = []
    distance = 0
    for item in reversed(recent_dialogue or []):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        distance += 1
        user_text = _bounded(item.get("text"), 600)
        subjects = _summary_subjects(
            item.get("planning_summary") or {},
            user_text=user_text,
        )
        if len(subjects) == 1:
            value, kind = subjects[0]
            if not any(existing["value"] == value for existing in result):
                result.append({
                    "value": value,
                    "kind": kind,
                    "turn_distance": distance,
                })
                if len(result) >= max_items:
                    break
            continue
        if len(subjects) > 1:
            # A genuinely multi-entity recent turn is an ambiguity barrier.
            break

        # A reference-only/conversational turn may have produced no safe
        # subject; skip it so it cannot hide the last real subject.  A
        # substantive independent turn with no resolved subject is a barrier:
        # never resurrect an older topic through it.
        if (
            user_text
            and not _question_needs_reference(user_text)
            and not _invalid_reference_surface(user_text)
        ):
            break
    return result


def _question_needs_reference(question: str) -> bool:
    try:
        if query_rewrite.needs_history_context(question):
            return True
    except Exception:
        pass
    tokens = {normalize_arabic(token) for token in tokenize(question)}
    return bool(tokens & _REFERENCE_TOKENS)


def _model_subject(
    parsed: dict[str, Any],
    *,
    question: str,
    history_texts: list[str],
) -> tuple[str, str | None, str] | None:
    """A model subject must be current-grounded, or history-grounded on a reference."""
    allow_history = _question_needs_reference(question) or str(
        parsed.get("context_mode") or ""
    ) in {"followup", "correction", "assistant_reference"}

    def validate(value: Any) -> tuple[str, str | None, str] | None:
        current = _grounded_subject(value, reference_texts=[question])
        if current:
            return current[0], current[1], "current"
        if allow_history:
            history = _grounded_subject(value, reference_texts=history_texts)
            if history:
                return history[0], history[1], "history"
        return None

    resolution = parsed.get("reference_resolution")
    if isinstance(resolution, dict):
        candidate = validate(resolution.get("resolved_entity"))
        if candidate:
            return candidate

    entities = parsed.get("entities")
    if isinstance(entities, dict):
        for key in _TEXTUAL_ENTITY_KEYS:
            candidate = validate(entities.get(key))
            if candidate:
                value, kind, grounding_source = candidate
                return (
                    value,
                    kind or (key if key in {"faculty", "program"} else None),
                    grounding_source,
                )

    for item in parsed.get("claims") or []:
        if not isinstance(item, dict):
            continue
        candidate = validate(item.get("entity"))
        if candidate:
            return candidate
    return None


def _entity_key(
    subject: str,
    kind: str | None,
    *,
    result: dict[str, Any],
    parsed: dict[str, Any],
    question: str,
) -> str:
    if kind in {"faculty", "program"}:
        return kind
    for source in (parsed.get("entities"), result.get("entities")):
        if not isinstance(source, dict):
            continue
        for key in _TEXTUAL_ENTITY_KEYS:
            if source.get(key) not in (None, ""):
                return key
    normalized = normalize_arabic(f"{subject} {question}")
    return "faculty" if "كليه" in normalized else "program"


def _canonicalize_filter(
    filters: Any,
    *,
    subject: str,
    entity_key: str,
) -> dict[str, Any]:
    result = dict(filters) if isinstance(filters, dict) else {}
    for key in ("faculty", "program"):
        value = result.get(key)
        if value and _invalid_reference_surface(value):
            result.pop(key, None)
    if entity_key in {"faculty", "program"}:
        result[entity_key] = subject
    return result


def _apply_subject(
    result: dict[str, Any],
    *,
    subject: str,
    kind: str | None,
    source: str,
    question: str,
    parsed: dict[str, Any],
) -> None:
    if str(result.get("operation") or parsed.get("operation") or "") == "compare":
        return

    entity_key = _entity_key(
        subject,
        kind,
        result=result,
        parsed=parsed,
        question=question,
    )
    entities = dict(result.get("entities") or {})
    for key in _TEXTUAL_ENTITY_KEYS:
        entities.pop(key, None)
    entities[entity_key] = subject
    result["entities"] = entities

    for item in result.get("claims") or []:
        if not isinstance(item, dict):
            continue
        field_name = str(item.get("canonical_field") or "")
        if field_name in {
            "scholarships", "scholarship_rate", "scholarship_retention",
        }:
            continue
        item["entity"] = subject
        refined = _bounded(item.get("refined_query"), 600)
        if normalize_arabic(subject) not in normalize_arabic(refined):
            item["refined_query"] = _bounded(f"{question} — {subject}", 600)

    result["metadata_filters"] = _canonicalize_filter(
        result.get("metadata_filters"),
        subject=subject,
        entity_key=entity_key,
    )

    raw_query = _bounded(parsed.get("standalone_query"), 1200)
    if source == "model" and raw_query:
        result["standalone_query"] = raw_query
    else:
        current = _bounded(result.get("standalone_query") or question, 1200)
        if normalize_arabic(subject) not in normalize_arabic(current):
            current = _bounded(f"{question} — {subject}", 1200)
        result["standalone_query"] = current

    raw_context = str(parsed.get("context_mode") or "").strip()
    if source == "history":
        result["context_mode"] = (
            raw_context
            if raw_context in {"followup", "correction", "assistant_reference"}
            else "followup"
        )
    elif raw_context in _ALLOWED_CONTEXT_MODES:
        # A valid, grounded semantic subject is allowed to preserve the
        # semantic model's context reading instead of being overwritten by a
        # stale deterministic anchor.
        result["context_mode"] = raw_context

    if source in {"model", "history", "current_canonical"}:
        if str(parsed.get("decision") or result.get("decision") or "") == "planned":
            result["decision"] = "planned"
            result["needs_clarification"] = False


def _strip_invalid_entities(result: dict[str, Any]) -> None:
    entities = dict(result.get("entities") or {})
    for key in _TEXTUAL_ENTITY_KEYS:
        value = entities.get(key)
        strict_academic = key in {"faculty", "program"}
        if value and (
            _invalid_reference_surface(value)
            or (strict_academic and not _vocabulary_subject(value))
        ):
            entities.pop(key, None)
    result["entities"] = entities

    for item in result.get("claims") or []:
        if not isinstance(item, dict):
            continue
        value = item.get("entity")
        field = str(item.get("canonical_field") or "")
        if value and (
            _invalid_reference_surface(value)
            or (
                field in _STRICT_ACADEMIC_CLAIM_FIELDS
                and not _vocabulary_subject(value)
            )
        ):
            item["entity"] = None
            # Do not keep the rejected pseudo-entity hidden in the query.
            item["refined_query"] = None

    filters = dict(result.get("metadata_filters") or {})
    for key in ("faculty", "program"):
        value = filters.get(key)
        if value and (
            _invalid_reference_surface(value)
            or not _vocabulary_subject(value)
        ):
            filters.pop(key, None)
    if filters or "metadata_filters" in result:
        result["metadata_filters"] = filters


def _context_pack(
    question: str,
    recent_dialogue: Any,
) -> dict[str, Any]:
    current_entities = explicit_corpus_entities(question)
    current = (
        (str(current_entities[0]["value"]), current_entities[0].get("kind"))
        if len(current_entities) == 1 else None
    )
    anchors = _valid_history_anchors(recent_dialogue)
    return {
        "current_canonical_subject": (
            {"value": current[0], "kind": current[1]} if current else None
        ),
        "current_canonical_subjects": [
            {"value": str(item["value"]), "kind": item.get("kind")}
            for item in current_entities
        ],
        "current_canonical_subject_count": len(current_entities),
        "valid_history_anchors": anchors,
        "reference_required": _question_needs_reference(question),
        "contract_version": "semantic-contract-v2-multi-entity-current-turn",
    }


def _augment_completion(
    completion: Any,
    *,
    question: str,
    recent_dialogue: Any,
    raw_holder: dict[str, str],
):
    if not callable(completion):
        return completion

    @wraps(completion)
    def wrapped(system: str, user_message: str, *args, **kwargs):
        try:
            payload = json.loads(user_message)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            payload["semantic_context_contract"] = _context_pack(
                question, recent_dialogue
            )
            user_message = json.dumps(
                payload, ensure_ascii=False, sort_keys=True
            )
        system = f"{system.rstrip()}\n\n{_PROMPT_ADDENDUM}"
        raw = completion(system, user_message, *args, **kwargs)
        raw_holder["raw"] = str(raw or "")
        return raw

    return wrapped


def _reconcile(
    result: dict[str, Any],
    *,
    parsed: dict[str, Any],
    question: str,
    recent_user_turns: Any,
    recent_dialogue: Any,
) -> dict[str, Any]:
    _strip_invalid_entities(result)

    reference_texts = [question]
    reference_texts.extend(
        str(value or "")
        for value in (recent_user_turns or [])[-4:]
        if str(value or "").strip()
    )
    for item in (recent_dialogue or [])[-8:]:
        if isinstance(item, dict) and item.get("role") == "user":
            text = str(item.get("text") or "").strip()
            if text:
                reference_texts.append(text)

    current = _subject_from_question(question)
    model = _model_subject(
        parsed,
        question=question,
        history_texts=reference_texts[1:],
    )
    anchors = _valid_history_anchors(recent_dialogue)
    history = (
        (anchors[0]["value"], anchors[0].get("kind"))
        if anchors and _question_needs_reference(question)
        else None
    )

    subject: tuple[str, str | None] | None = None
    source = "none"
    model_grounding_source = model[2] if model else None
    if current:
        subject, source = current, "current_canonical"
    elif model:
        subject, source = (model[0], model[1]), "model"
    elif history:
        subject, source = history, "history"

    if subject:
        _apply_subject(
            result,
            subject=subject[0],
            kind=subject[1],
            source=source,
            question=question,
            parsed=parsed,
        )

    current_entity_count = len(explicit_corpus_entities(question))
    result["semantic_contract"] = {
        "version": "semantic-contract-v2-multi-entity-current-turn",
        "action": source,
        "reference_required": _question_needs_reference(question),
        "current_canonical_subject": bool(current),
        "current_canonical_subject_count": current_entity_count,
        "model_subject_valid": bool(model),
        "model_grounding_source": model_grounding_source,
        "valid_history_anchor_count": len(anchors),
        "subject_kind": subject[1] if subject else None,
    }
    return result


def install_semantic_contract(chatbot_module: Any) -> None:
    """Install the semantic contract once; no extra LLM calls are introduced."""
    if getattr(chatbot_module, "_semantic_contract_installed", False):
        return
    original = getattr(chatbot_module, "run_semantic_planner", None)
    if not callable(original):
        return

    @wraps(original)
    def wrapped(*args, **kwargs):
        question = str(kwargs.get("question") or "")
        recent_dialogue = kwargs.get("recent_dialogue") or []
        recent_user_turns = kwargs.get("recent_user_turns") or []
        raw_holder: dict[str, str] = {}

        call_kwargs = dict(kwargs)
        call_kwargs["completion"] = _augment_completion(
            kwargs.get("completion"),
            question=question,
            recent_dialogue=recent_dialogue,
            raw_holder=raw_holder,
        )
        result = original(*args, **call_kwargs)
        if not isinstance(result, dict):
            return result

        parsed = _extract_json(raw_holder.get("raw", ""))
        return _reconcile(
            result,
            parsed=parsed,
            question=question,
            recent_user_turns=recent_user_turns,
            recent_dialogue=recent_dialogue,
        )

    chatbot_module.run_semantic_planner = wrapped
    chatbot_module._semantic_contract_installed = True


__all__ = [
    "install_semantic_contract",
    "_valid_history_anchors",
    "_invalid_reference_surface",
]
