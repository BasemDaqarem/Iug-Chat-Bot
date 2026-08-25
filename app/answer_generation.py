"""Single-call Answer-LLM generation and advisory validation."""

from __future__ import annotations

import hashlib
import time
from typing import Callable

import numpy as np

from app import answer_check, config, embeddings, retrieval
from app import sessions as sessions_mod


def _memory_similarity_text(prepared: dict, fallback: str) -> str:
    """النص الذي يُقاس عليه تشابه الذاكرة.

    كان القياس على السؤال الخام: «كم عددهم؟» تشابهه مع «ما التخصصات في
    كلية التجارة» يقارب الصفر فيُرفض الدور السابق ويُحقن دور واحد فقط.
    الاستعلام المستقل (بعد حلّ الإحالة) هو التمثيل الصحيح للموضوع، وهو
    أيضاً ما يُخزَّن مع الدور فيستفيد منه كل دور لاحق.
    """
    if not config.MEMORY_SIMILARITY_USES_STANDALONE_QUERY:
        return fallback
    metadata = prepared.get("retrieval_metadata") or {}
    plan = metadata.get("query_plan") or {}
    standalone = str(plan.get("standalone_query") or "").strip()
    return standalone or fallback


def _evidence_entities(sources) -> list[str]:
    """أسماء المدونة الحاضرة فعلاً في أدلة هذا الدور."""
    if not config.SELF_CONSISTENCY_GUARD_ENABLED:
        return []
    from app import name_vocabulary

    vocabulary = name_vocabulary.installed()
    found: list[str] = []
    for source in sources:
        for canonical in vocabulary.names_in(source):
            if canonical not in found:
                found.append(canonical)
    return found


def _prior_asserted_entities(bot, session_id: str, client_history) -> list[str]:
    """ما أكّده البوت في الأدوار السابقة من هذه الجلسة.

    مخزّن مع الدور نفسه (``asserted_entities``)، فلا يحتاج إعادة استرجاع
    ولا استدعاء نموذج — وهو بالضبط ما كان مفقوداً: نص الأدلة يُتلَف في
    نهاية الدور ولا يبقى إلا ``evidence_ids`` بلا مسار لإعادة الترطيب.
    """
    if not config.SELF_CONSISTENCY_GUARD_ENABLED:
        return []
    turns = client_history
    if turns is None:
        try:
            turns = bot.get_history(session_id)
        except Exception:
            # واجهة اختبارية أو بوت بلا مخزن جلسات: الحارس يصمت ولا يعطّل.
            turns = []
    found: list[str] = []
    for turn in (turns or [])[-config.MAX_HISTORY:]:
        if not isinstance(turn, dict):
            continue
        for name in turn.get("asserted_entities") or []:
            if name not in found:
                found.append(str(name))
    return found


def generate_validated_answer(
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
        # prompt context.
        user_message = "السؤال الحالي:\n" + conversation_question
        history_turn_ids = []
        # المتجه كان يُصفَّر هنا أيضاً، فيُحفَظ الدور بلا متجه ويصير
        # غير مرئي لانتقاء التشابه إلى الأبد (sessions.py: `if not
        # stored: continue`) — دورٌ بنيوي واحد كان يقطع الذاكرة لما بعده.
        # التضمين مُكاش، فحسابه هنا شبه مجاني ولا يدخل البرومت.
        try:
            q_vec = embeddings.embed_query(
                _memory_similarity_text(prepared, conversation_question)
            )
        except Exception:
            q_vec = None
    else:
        user_message, q_vec, history_turn_ids = self._build_user_message(
            conversation_question,
            session_id,
            client_history,
            similarity_question=_memory_similarity_text(
                prepared, conversation_question
            ),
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
    # الفحوص عالية الدقة التي كانت خلف `problems()` بلا مستدعٍ. تعمل دائماً
    # كتشخيص؛ وفي الوضع المُلزِم وحده تُطلق محاولة توليد مصححة واحدة.
    # ── حارس التناقض الذاتي (T6) ────────────────────────────────────────
    # الكيانات التي تسندها أدلة هذا الدور، والكيانات التي أكّدها البوت
    # نفسه في أدوارٍ سابقة من الجلسة نفسها. إنكارُ توثيقِ أيٍّ منها تناقضٌ.
    known_entities = _evidence_entities(validation_sources)
    prior_entities = _prior_asserted_entities(
        self, session_id, client_history
    )
    grounding_kwargs = {
        "sources": validation_sources,
        "question": question,
        "asked_level": prepared.get("asked_level"),
        "evidence_sufficient": evidence_map.get(
            "coverage_complete", evidence_map.get("sufficient")
        ),
        "retrieval_degraded": not prepared.get("chunks"),
        "known_entities": known_entities,
        "prior_entities": prior_entities,
    }
    grounding = answer_check.grounding_findings(answer, **grounding_kwargs)
    from app.advantage_continuity_contract import (
        advantage_evidence_denial,
        advantage_evidence_denial_correction,
    )

    if advantage_evidence_denial(answer, prepared):
        grounding.append(
            "advantage_evidence_denial: أنكر وجود مميزات رغم وجود دفعة أدلة"
        )
    from app.chatbot import last_generation_truncated

    answer_truncated = last_generation_truncated()
    enforcing = config.EVIDENCE_GATE_MODE == "enforcing"
    # التناقض الذاتي بوابةٌ بذاته: هو أشدّ أعطال هذا السجل هدماً للثقة،
    # ولا يجوز أن ينتظر تفعيل الوضع المُلزِم كله كي يُعالَج.
    self_contradictions = [
        item for item in grounding if item.startswith("self_contradiction:")
    ]
    advantage_denials = [
        item
        for item in grounding
        if item.startswith("advantage_evidence_denial:")
    ]
    unknown_branch_rejections = [
        item
        for item in grounding
        if item.startswith("unknown_branch_rejection:")
    ]
    contradiction_gating = bool(
        self_contradictions and config.SELF_CONTRADICTION_IS_GATING
    )
    advantage_denial_gating = bool(advantage_denials)
    # المبلغ المالي غير المسند فئةٌ بوّابة بذاتها (بصيغة تناقض الذاتي): رقم
    # لا تسنده الأدلة قد يدفع طالباً قراراً مالياً. يُطلق محاولة تصحيح واحدة
    # حتى في الوضع الاستشاري، ويُوسم الدور إن بقي الرقم بعد التصحيح.
    first_pass_money_findings = [
        item for item in integrity if item.startswith("unsupported_money")
    ]
    money_gating = bool(
        first_pass_money_findings and config.UNSUPPORTED_MONEY_IS_GATING
    )
    # إنكارُ حاضرٍ في الأدلة (false_absence مع تغطية كاملة) بوّابةٌ كالمبالغ:
    # ثبت حياً أن وضع assistant_reference قد يقلب التوليد للنفي رغم أن
    # المقاطع المختارة تحوي المعلومة المنكَرة.
    first_pass_absence_findings = [
        item for item in grounding if item.startswith("false_absence")
    ]
    absence_gating = bool(
        first_pass_absence_findings and config.FALSE_ABSENCE_IS_GATING
    )
    regeneration_allowed = (
        enforcing
        or config.ANSWER_REGENERATION_ENABLED
        or contradiction_gating
        or advantage_denial_gating
        or bool(unknown_branch_rejections)
        or money_gating
        or absence_gating
    )
    generation_count = 1
    regenerated = False
    grounding_before = list(grounding)
    integrity_before = list(integrity)
    if (grounding or money_gating) and regeneration_allowed:
        # لا يُصاغ أي جواب نهائي من بايثون (LLM_ALWAYS_ANSWER)، فالإلزام
        # يعني إعادة توليد واحدة بتعليمات تصحيحية — لا استبدال نص.
        corrections = answer_check.problems(
            answer,
            sources=validation_sources,
            excluded=prepared.get("excluded", []),
            asked_level=prepared.get("asked_level"),
            question=question,
            entity_terms=evidence_map.get("entity_terms", []),
            evidence_sufficient=grounding_kwargs["evidence_sufficient"],
            retrieval_degraded=grounding_kwargs["retrieval_degraded"],
        )
        if self_contradictions:
            corrections = list(corrections) + [
                "أنكرتَ توثيق كيانٍ تسنده أدلة هذا الدور أو سبق أن أكّدته في "
                "هذه المحادثة: "
                + "، ".join(
                    item.split(":", 1)[1].strip()
                    for item in self_contradictions
                )
                + " — لا تقل إنه غير موثّق. اقرأ سطره في الأدلة وأجب منه، "
                "وإن كان الناقص حقلاً بعينه فسمِّ الحقل الناقص وحده."
            ]
        if advantage_denials:
            corrections = list(corrections) + [
                advantage_evidence_denial_correction()
            ]
        if corrections:
            if reset_callback is not None:
                reset_callback()
            retry_message = (
                user_message
                + "\n\nتصحيح إلزامي قبل الإجابة مجدداً:\n"
                + "\n".join(f"- {item}" for item in corrections)
            )
            try:
                answer = self._complete_llm(
                    prepared["system"],
                    retry_message,
                    **completion_kwargs,
                )
                regenerated = True
                generation_count = 2
            except Exception:
                # فشل المحاولة الثانية لا يجوز أن يُسقط جواباً موجوداً.
                regenerated = False
            if regenerated:
                integrity = answer_check.integrity_findings(
                    answer,
                    sources=validation_sources,
                    excluded=prepared.get("excluded", []),
                    question=question,
                    entity_terms=evidence_map.get("entity_terms", []),
                )
                grounding = answer_check.grounding_findings(
                    answer, **grounding_kwargs
                )
                if advantage_evidence_denial(answer, prepared):
                    grounding.append(
                        "advantage_evidence_denial: أنكر وجود مميزات رغم "
                        "وجود دفعة أدلة"
                    )
                # أُعيد التوليد: التناقضات الباقية هي وحدها ما يُبوَّب.
                self_contradictions = [
                    item for item in grounding
                    if item.startswith("self_contradiction:")
                ]
                advantage_denials = [
                    item
                    for item in grounding
                    if item.startswith("advantage_evidence_denial:")
                ]
                unknown_branch_rejections = [
                    item
                    for item in grounding
                    if item.startswith("unknown_branch_rejection:")
                ]
    persisted_money_findings = [
        item for item in integrity if item.startswith("unsupported_money")
    ]
    persisted_absence_findings = [
        item for item in grounding if item.startswith("false_absence")
    ]
    resolved_fields = list(evidence_map.get("resolved_fields", []))
    missing_fields = list(evidence_map.get("missing_fields", []))
    plan_metadata = retrieval_metadata.get("query_plan", {})
    if (
        (self_contradictions and contradiction_gating)
        or advantage_denials
        or unknown_branch_rejections
    ):
        turn_status = sessions_mod.TurnStatus.VALIDATION_FAILURE
    elif answer_truncated:
        # إجابة مبتورة ليست إجابة موثقة: كانت تُسلَّم بحالة VERIFIED.
        turn_status = sessions_mod.TurnStatus.VERIFICATION_DEGRADED
    elif enforcing and grounding:
        # الوضع المُلزِم: ادعاء واقعي غير مسند بقي بعد محاولة التصحيح.
        # الجواب يُسلَّم (لا نص من بايثون) لكنه موسوم صراحةً ولا يُعدّ موثقاً.
        turn_status = sessions_mod.TurnStatus.VALIDATION_FAILURE
    elif (persisted_money_findings and money_gating) or (
        persisted_absence_findings and absence_gating
    ):
        # مبلغٌ أو إنكارٌ بقي غير مسند حتى بعد محاولة التصحيح: يُسلَّم الجواب
        # لكنه موسوم بفشل التحقق ولا يزرع حالةً في الدور التالي.
        turn_status = sessions_mod.TurnStatus.VALIDATION_FAILURE
    elif (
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

    all_findings = list(dict.fromkeys([*integrity, *grounding]))
    generation_outcome = (
        "regenerated_after_grounding_findings" if regenerated
        else "first_pass_with_advisories" if all_findings
        else "first_pass"
    )
    verification_outcome = (
        "enforcing_unsupported_claim" if (enforcing and grounding)
        else "grounding_findings" if grounding
        else "advisory_integrity_findings" if integrity
        else "advisory_integrity_clear"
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
        "strategy": (
            "enforcing_grounding_gate" if enforcing
            else "single_pass_advisory_integrity"
        ),
        "evidence_gate_mode": config.EVIDENCE_GATE_MODE,
        "initial_issue_count": len(grounding_before) + len(integrity),
        "final_issue_count": len(all_findings),
        "grounding_findings_before": list(grounding_before),
        "grounding_findings_after": list(grounding),
        "generation_count": generation_count,
        "regenerated": regenerated,
        "answer_truncated": answer_truncated,
        "turn_status": turn_status,
        "generation_outcome": generation_outcome,
        "final_answer_origin": "llm",
        "semantic_verifier": semantic_verifier,
        "verification_outcome": verification_outcome,
        "advisory_only": not enforcing,
    })
    planner_call_count = int(
        retrieval_metadata.get("semantic_planner_call_count", 0)
    )
    return answer, q_vec, {
        "answer_check_retry": regenerated,
        # اكتشافات المرور الأول قبل أي تصحيح — «initial» الصادقة.
        "answer_check_initial_issues": [*grounding_before, *integrity_before],
        "answer_check_issues": list(all_findings),
        "answer_check_post_retry_issues": (
            list(grounding) if regenerated else []
        ),
        "answer_unsupported_money_findings": list(persisted_money_findings),
        "answer_check_safety_fallback": False,
        "answer_integrity_findings": list(integrity),
        "answer_grounding_findings": list(grounding),
        "answer_integrity_advisory_only": not enforcing,
        "evidence_gate_mode": config.EVIDENCE_GATE_MODE,
        "answer_truncated": answer_truncated,
        # يُخزَّن مع الدور فيصير حارسُ التناقض الذاتي قادراً على مقارنة
        # جوابٍ لاحق بما أكّده هذا الدور، بلا إعادة استرجاع ولا نموذج.
        "asserted_entities": answer_check.asserted_entities(
            answer, validation_sources
        ) if config.SELF_CONSISTENCY_GUARD_ENABLED else [],
        "self_contradiction_checked_against": len(prior_entities),
        "final_answer_origin": "llm",
        "llm_generation_count": generation_count,
        "llm_call_count": generation_count + planner_call_count,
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

__all__ = ["generate_validated_answer"]
