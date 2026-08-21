"""Single-owner orchestration for semantic planning and QueryPlan projection.

Historically each semantic feature monkey-patched ``run_semantic_planner`` and
``_apply_semantic_plan`` independently.  The resulting behavior depended on
installer order and allowed a later feature to reinterpret a decision that an
earlier feature had already validated.  This module is the only lifecycle
wrapper for those two functions.  Feature modules register named, pure stages;
the stage order below is fixed and independent of import/installer order.

The migration deliberately reuses the existing validators.  It changes their
ownership and sequencing first, so behavior can be characterized before the
old compatibility installers are removed completely.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from types import SimpleNamespace
from typing import Any, Callable


_COMPONENT_ORDER = (
    "contract",
    "set",
    "clarification_continuity",
    "clarification_calibration",
    "comparison",
    "slot",
    "runtime",
    "advantage",
    "diagnostics",
)

_DECISION_KEYS = (
    "status",
    "decision",
    "scope",
    "answer_mode",
    "context_mode",
    "operation",
    "reference_target",
    "reference_confidence",
    "program_granularity",
    "domains",
    "requested_fields",
    "entities",
    "context_only_entities",
    "comparison_entities",
    "claims",
    "standalone_query",
    "metadata_filters",
    "preferred_collections",
    "preferred_record_types",
    "expected_answer_type",
    "needs_clarification",
    "unresolved_clauses",
    "clarification_question",
    "semantic_contract",
    "semantic_set_contract",
    "semantic_slot_contract",
    "semantic_runtime_contract",
    "clarification_calibration",
)


def _capture_completion(
    completion: Any, raw_holder: dict[str, str],
) -> Any:
    if not callable(completion):
        return completion

    def captured(*args, **kwargs):
        raw = completion(*args, **kwargs)
        raw_holder["raw"] = str(raw or "")
        return raw

    return captured


def _parse_raw(value: Any) -> dict[str, Any]:
    from app.semantic_slot_contract import _extract_json

    return _extract_json(value)


def _prepare_completion(
    completion: Any,
    *,
    question: str,
    recent_dialogue: Any,
    raw_holder: dict[str, str],
    components: set[str],
) -> Any:
    if "contract" in components:
        from app.semantic_contract import _augment_completion

        return _augment_completion(
            completion,
            question=question,
            recent_dialogue=recent_dialogue,
            raw_holder=raw_holder,
        )
    return _capture_completion(completion, raw_holder)


def _run_stages(
    semantic: dict[str, Any],
    *,
    raw_model: dict[str, Any],
    question: str,
    recent_user_turns: Any,
    recent_dialogue: Any,
    deterministic_plan: Any,
    components: set[str],
    planner_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Run every semantic stage once, in one documented order."""
    if "contract" in components:
        from app.semantic_contract import _reconcile

        _reconcile(
            semantic,
            parsed=raw_model,
            question=question,
            recent_user_turns=recent_user_turns,
            recent_dialogue=recent_dialogue,
        )

    if "set" in components:
        from app.semantic_set_contract import _reconcile_semantic_result

        _reconcile_semantic_result(
            semantic,
            question=question,
            recent_dialogue=recent_dialogue,
        )

    if "clarification_calibration" in components:
        from app.semantic_clarification_calibration import _calibrate

        calibrated = _calibrate(
            semantic,
            question=question,
            deterministic_plan=deterministic_plan or {},
            recent_dialogue=recent_dialogue or [],
        )
        if calibrated is not semantic:
            semantic.clear()
            semantic.update(calibrated)

    if "comparison" in components:
        from app.semantic_plan_bridge import _prepare_comparison_semantic

        plan_stub = SimpleNamespace(original_question=question)
        # Complete the provider decision before field closure.  Slot closure
        # may validate or reject a side, but it must never see a one-claim
        # representation of a valid two-entity comparison.
        _prepare_comparison_semantic(plan_stub, raw_model)
        _prepare_comparison_semantic(plan_stub, semantic)

    if "slot" in components:
        from app.semantic_slot_contract import reconcile_semantic_slots

        reconcile_semantic_slots(
            semantic,
            question=question,
            raw_model=raw_model,
            recent_dialogue=recent_dialogue,
            deterministic_plan=deterministic_plan,
        )

    if "comparison" in components:
        from app.semantic_plan_bridge import _prepare_comparison_semantic

        previous = dict(
            semantic.get("comparison_projection_diagnostics") or {}
        )
        diagnostics = _prepare_comparison_semantic(
            SimpleNamespace(original_question=question), semantic
        )
        if isinstance(diagnostics, dict):
            for key in (
                "semantic_claim_count_before",
                "semantic_claim_count_after",
            ):
                if key in previous:
                    diagnostics[key] = previous[key]
            diagnostics.pop("prepared_after_semantic_slot_contract", None)
            diagnostics["prepared_before_semantic_closure"] = True

    if "runtime" in components:
        from app.semantic_runtime_contract import reconcile_runtime_semantics

        reconcile_runtime_semantics(
            semantic,
            question=question,
            recent_dialogue=recent_dialogue,
            deterministic_plan=deterministic_plan,
        )

    if "advantage" in components:
        from app.advantage_continuity_contract import (
            _calibrate_initial_advantage_semantic,
        )

        calibrated = _calibrate_initial_advantage_semantic(semantic)
        if calibrated is not semantic:
            semantic.clear()
            semantic.update(calibrated)

    if "diagnostics" in components:
        from app.semantic_diagnostics import annotate_semantic_diagnostics

        annotate_semantic_diagnostics(
            semantic,
            raw_model=raw_model,
            deterministic_plan=deterministic_plan,
            planner_kwargs=planner_kwargs,
        )

    return semantic


def _decision_snapshot(semantic: dict[str, Any]) -> dict[str, Any]:
    snapshot = {
        key: copy.deepcopy(semantic.get(key))
        for key in _DECISION_KEYS
        if key in semantic
    }
    canonical = json.dumps(
        snapshot, ensure_ascii=False, sort_keys=True, default=str,
    )
    return {
        "version": "final-semantic-decision-v1",
        "locked": True,
        "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "decision": snapshot,
    }


def final_semantic_view(semantic: Any) -> dict[str, Any]:
    """Return the immutable decision used for QueryPlan projection."""
    if not isinstance(semantic, dict):
        return {}
    envelope = semantic.get("final_semantic_decision")
    if not isinstance(envelope, dict) or envelope.get("locked") is not True:
        return semantic
    decision = envelope.get("decision")
    if not isinstance(decision, dict):
        return semantic
    canonical = json.dumps(
        decision, ensure_ascii=False, sort_keys=True, default=str,
    )
    actual = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    expected = str(envelope.get("sha256") or "")
    if not expected or actual != expected:
        raise ValueError("final_semantic_decision was modified after locking")
    view = dict(semantic)
    for key in _DECISION_KEYS:
        if key in decision:
            view[key] = copy.deepcopy(decision[key])
        else:
            view.pop(key, None)
    return view


def _sync_projection_diagnostics(
    target: dict[str, Any], source: dict[str, Any],
) -> None:
    for key in (
        "comparison_projection_diagnostics",
        "semantic_overrides",
    ):
        if key in source:
            target[key] = source[key]


def _semantic_summary(
    base: Callable[[Any], Any],
    semantic: Any,
    components: set[str],
) -> Any:
    summary = base(semantic)
    if not isinstance(summary, dict) or not isinstance(semantic, dict):
        return summary

    if "set" in components:
        contract = semantic.get("semantic_set_contract")
        active = (
            contract.get("active_set")
            if isinstance(contract, dict) else None
        )
        if isinstance(active, dict):
            summary["active_set"] = copy.deepcopy(active)
            if active.get("degree_level"):
                summary["degree_level"] = active.get("degree_level")

    if "slot" in components:
        contract = semantic.get("semantic_slot_contract")
        if isinstance(contract, dict):
            active = contract.get("active_result_set")
            if isinstance(active, dict):
                summary["active_result_set"] = copy.deepcopy(active)
            elif not (
                {
                    str(value)
                    for value in (semantic.get("requested_fields") or [])
                }
                & {"programs", "faculties"}
            ):
                # كان `pop`: دور واحد لا يطلب برامج/كليات يمحو المجموعة
                # النشطة نهائياً، فتنقطع الإحالة «كم عددهم؟» بعده. الحالة
                # تُوسَم محمولةً/بائتة بدل حذفها، والتحقق يبقى هو الحكم.
                carried = summary.get("active_result_set")
                if isinstance(carried, dict):
                    carried = copy.deepcopy(carried)
                    carried["carried_through_unrelated_turn"] = True
                    carried["source"] = (
                        carried.get("source") or "previous_turn"
                    )
                    summary["active_result_set"] = carried
                summary.pop("active_set", None)
            binding = contract.get("result_set_binding")
            if isinstance(binding, dict):
                summary["result_set_diagnostics"] = copy.deepcopy(binding)

    if "comparison" in components:
        from app.semantic_plan_bridge import _attach_comparison_summary

        summary = _attach_comparison_summary(summary, semantic)

    if "runtime" in components:
        runtime = semantic.get("semantic_runtime_contract")
        active = (
            runtime.get("active_concept")
            if isinstance(runtime, dict) else None
        )
        if isinstance(active, dict):
            summary["active_concept"] = copy.deepcopy(active)
        referenced_list = (
            runtime.get("referenced_presented_list")
            if isinstance(runtime, dict) else None
        )
        if isinstance(referenced_list, dict):
            summary["referenced_presented_list"] = copy.deepcopy(
                referenced_list
            )

    if "clarification_calibration" in components:
        if isinstance(semantic.get("request_scope"), dict):
            summary["request_scope"] = copy.deepcopy(
                semantic["request_scope"]
            )
        if isinstance(semantic.get("clarification_calibration"), dict):
            summary["clarification_calibration"] = copy.deepcopy(
                semantic["clarification_calibration"]
            )

    if "clarification_continuity" in components:
        from app.clarification_continuity_contract import _summary_with_pending

        summary = _summary_with_pending(lambda _semantic: summary, semantic)

    return summary


def _merge_summary_state(
    base: Callable[[Any, Any], Any],
    deterministic: Any,
    semantic: Any,
    components: set[str],
) -> Any:
    merged = base(deterministic, semantic)
    if not isinstance(merged, dict):
        return merged
    sources = [
        value for value in (semantic, deterministic)
        if isinstance(value, dict)
    ]

    if "set" in components:
        for source in sources:
            active = source.get("active_set")
            if isinstance(active, dict) and active:
                merged["active_set"] = copy.deepcopy(active)
                if source.get("degree_level"):
                    merged["degree_level"] = source.get("degree_level")
                break

    if "slot" in components:
        for source in sources:
            active = source.get("active_result_set")
            if isinstance(active, dict):
                merged["active_result_set"] = copy.deepcopy(active)
                break
        for source in sources:
            diagnostics = source.get("result_set_diagnostics")
            if isinstance(diagnostics, dict):
                merged["result_set_diagnostics"] = copy.deepcopy(diagnostics)
                break

    if "runtime" in components:
        for source in sources:
            active = source.get("active_concept")
            if isinstance(active, dict):
                merged["active_concept"] = copy.deepcopy(active)
                break
        for key in ("presented_list_state", "referenced_presented_list"):
            for source in sources:
                state = source.get(key)
                if isinstance(state, dict):
                    merged[key] = copy.deepcopy(state)
                    break

    if "advantage" in components:
        from app.advantage_continuity_contract import _concept_state

        for source in sources:
            state = _concept_state(source)
            if state:
                merged["concept_result_set"] = state
                break

    return merged


def _project_calibrated_reference(
    plan: Any, frame: Any, semantic: dict[str, Any],
) -> None:
    calibration = semantic.get("clarification_calibration") or {}
    if not calibration.get("validated_reference_applied"):
        return
    key = str(calibration.get("anchor_key") or "")
    entities = semantic.get("entities") or {}
    anchor = (
        str(entities.get(key) or "").strip()
        if isinstance(entities, dict) else ""
    )
    if not anchor:
        return
    plan.context_mode = "followup"
    plan.is_followup = True
    plan.is_ambiguous = False
    frame.context_mode = "followup"
    frame.followup = True
    frame.ambiguous = False
    frame.reference = anchor
    frame.active_topic = anchor
    if calibration.get("clarification_cleared"):
        plan.requires_clarification = False
    if not isinstance(plan.entities, dict):
        plan.entities = {}
    plan.entities[key] = anchor
    for claim in plan.claims:
        if claim.canonical_field not in {
            "scholarships", "scholarship_rate", "scholarship_retention",
        }:
            claim.entity = anchor


def _apply_registered_projection(
    base: Callable[..., Any],
    components: frozenset[str],
    plan: Any,
    frame: Any,
    semantic: dict[str, Any],
    *,
    min_confidence: float,
) -> Any:
    decision = final_semantic_view(semantic)

    comparison_diagnostics = None
    if "comparison" in components:
        from app.semantic_plan_bridge import _prepare_comparison_semantic

        comparison_diagnostics = _prepare_comparison_semantic(plan, decision)
        if isinstance(comparison_diagnostics, dict):
            comparison_diagnostics["plan_claim_count_before"] = len(
                getattr(plan, "claims", None) or []
            )

    applied = base(
        plan, frame, decision, min_confidence=min_confidence,
    )
    if isinstance(comparison_diagnostics, dict):
        comparison_diagnostics["plan_claim_count_after_original"] = len(
            getattr(plan, "claims", None) or []
        )

    if applied and "set" in components:
        from app.semantic_set_contract import _reconcile_plan

        _reconcile_plan(plan, frame, decision)

    if applied and "slot" in components:
        from app.semantic_slot_contract import _clear_stale_plan_slots

        _clear_stale_plan_slots(plan, frame, decision)

    if "comparison" in components:
        from app.semantic_plan_bridge import (
            _finalize_comparison_projection,
            _project_subject,
        )

        if not _finalize_comparison_projection(plan, frame, decision):
            _project_subject(plan, frame, decision)
        if isinstance(comparison_diagnostics, dict):
            comparison_diagnostics["plan_claim_count_after"] = len(
                getattr(plan, "claims", None) or []
            )

    if "runtime" in components:
        from app.semantic_runtime_contract import _propagate_clarification

        # كان الاستيضاح يُطبَّق خارج حارس `applied`، فيُفرض حتى حين رفض
        # `_apply_semantic_plan_base` القراءة الدلالية كلها. قراءةٌ مرفوضة
        # لا يجوز أن يبقى منها أقوى قرار فيها.
        if applied:
            _propagate_clarification(plan, frame, decision)
        else:
            runtime = decision.get("semantic_runtime_contract")
            if isinstance(runtime, dict):
                runtime["clarification_not_propagated"] = {
                    "reason": "semantic_reading_not_applied",
                }
        slot_contract = decision.get("semantic_slot_contract")
        referenced = (
            slot_contract.get("referenced_result_set")
            if isinstance(slot_contract, dict) else None
        )
        diagnostics = (
            slot_contract.get("result_set_binding")
            if isinstance(slot_contract, dict) else None
        )
        if hasattr(plan, "referenced_result_set"):
            plan.referenced_result_set = (
                dict(referenced) if isinstance(referenced, dict) else {}
            )
        if hasattr(plan, "result_set_diagnostics"):
            plan.result_set_diagnostics = (
                dict(diagnostics) if isinstance(diagnostics, dict) else {}
            )

    if "clarification_calibration" in components:
        _project_calibrated_reference(plan, frame, decision)

    _sync_projection_diagnostics(semantic, decision)
    return applied


@dataclass(frozen=True, slots=True)
class SemanticPipeline:
    """Explicit, immutable semantic composition.

    Production calls this object directly.  It never rewrites module or class
    attributes, so behavior cannot depend on import or installer order.
    """

    components: frozenset[str]
    version: str = "explicit-semantic-pipeline-v2"

    @classmethod
    def complete(cls) -> "SemanticPipeline":
        return cls(frozenset(_COMPONENT_ORDER))

    @property
    def stages(self) -> tuple[str, ...]:
        return tuple(
            name for name in _COMPONENT_ORDER if name in self.components
        )

    def with_component(self, component: str) -> "SemanticPipeline":
        if component not in _COMPONENT_ORDER:
            raise ValueError(
                f"unknown semantic pipeline component: {component}"
            )
        return SemanticPipeline(self.components | {component}, self.version)

    def run(self, base: Callable[..., Any], *args, **kwargs) -> Any:
        question = str(kwargs.get("question") or "")
        recent_dialogue = kwargs.get("recent_dialogue") or []
        recent_user_turns = kwargs.get("recent_user_turns") or []
        raw_holder: dict[str, str] = {}
        call_kwargs = dict(kwargs)
        call_kwargs["completion"] = _prepare_completion(
            kwargs.get("completion"),
            question=question,
            recent_dialogue=recent_dialogue,
            raw_holder=raw_holder,
            components=set(self.components),
        )
        result = base(*args, **call_kwargs)
        if not isinstance(result, dict):
            return result
        raw_model = _parse_raw(raw_holder.get("raw", ""))
        _run_stages(
            result,
            raw_model=raw_model,
            question=question,
            recent_user_turns=recent_user_turns,
            recent_dialogue=recent_dialogue,
            deterministic_plan=kwargs.get("deterministic_plan") or {},
            components=set(self.components),
            planner_kwargs=kwargs,
        )
        result["semantic_pipeline"] = {
            "version": self.version,
            "stages": list(self.stages),
        }
        result["final_semantic_decision"] = _decision_snapshot(result)
        return result

    def project(
        self,
        base: Callable[..., Any],
        plan: Any,
        frame: Any,
        semantic: dict[str, Any],
        *,
        min_confidence: float = 0.82,
    ) -> Any:
        return _apply_registered_projection(
            base,
            self.components,
            plan,
            frame,
            semantic,
            min_confidence=min_confidence,
        )

    def summarize(
        self, base: Callable[[Any], Any], semantic: Any,
    ) -> Any:
        return _semantic_summary(base, semantic, set(self.components))

    def merge_summary(
        self,
        base: Callable[[Any, Any], Any],
        deterministic: Any,
        semantic: Any,
    ) -> Any:
        return _merge_summary_state(
            base,
            deterministic,
            semantic,
            set(self.components),
        )


DEFAULT_SEMANTIC_PIPELINE = SemanticPipeline.complete()


@dataclass(slots=True)
class _CompatibilityAdapter:
    """Legacy installer state for isolated external/test modules only."""

    pipeline: SemanticPipeline
    planner_base: Callable[..., Any] | None = None
    projection_base: Callable[..., Any] | None = None
    summary_base: Callable[..., Any] | None = None
    merge_base: Callable[..., Any] | None = None


def _install_compatibility(
    module: Any, pipeline: SemanticPipeline,
) -> _CompatibilityAdapter:
    state = getattr(module, "_semantic_pipeline_compatibility", None)
    if isinstance(state, _CompatibilityAdapter):
        state.pipeline = pipeline
        return state

    chatbot_class = getattr(module, "IUGChatbot", None)
    explicit_chatbot = bool(
        chatbot_class is not None
        and hasattr(chatbot_class, "_rag_architecture")
    )
    state = _CompatibilityAdapter(
        pipeline=pipeline,
        planner_base=getattr(module, "run_semantic_planner", None),
        projection_base=(
            None
            if explicit_chatbot
            else getattr(chatbot_class, "_apply_semantic_plan", None)
        ),
        summary_base=getattr(module, "semantic_planning_summary", None),
        merge_base=getattr(module, "merge_planning_summary", None),
    )
    module._semantic_pipeline_compatibility = state

    if callable(state.planner_base):
        def planned(*args, **kwargs):
            return state.pipeline.run(state.planner_base, *args, **kwargs)

        module.run_semantic_planner = planned

    if chatbot_class is not None and callable(state.projection_base):
        def projected(plan, frame, semantic, *, min_confidence=0.82):
            return state.pipeline.project(
                state.projection_base,
                plan,
                frame,
                semantic,
                min_confidence=min_confidence,
            )

        chatbot_class._apply_semantic_plan = staticmethod(projected)

    if callable(state.summary_base):
        def summarized(semantic):
            return state.pipeline.summarize(state.summary_base, semantic)

        module.semantic_planning_summary = summarized

    if callable(state.merge_base):
        def merged(deterministic, semantic):
            return state.pipeline.merge_summary(
                state.merge_base, deterministic, semantic
            )

        module.merge_planning_summary = merged
    return state


def register_semantic_component(module: Any, component: str) -> None:
    state = getattr(module, "_semantic_pipeline_compatibility", None)
    pipeline = (
        state.pipeline
        if isinstance(state, _CompatibilityAdapter)
        else SemanticPipeline(frozenset())
    ).with_component(component)
    _install_compatibility(module, pipeline)


def install_semantic_pipeline(module: Any) -> None:
    """Compatibility adapter; production uses ``DEFAULT_SEMANTIC_PIPELINE``."""
    _install_compatibility(module, DEFAULT_SEMANTIC_PIPELINE)


__all__ = [
    "install_semantic_pipeline",
    "register_semantic_component",
    "final_semantic_view",
    "SemanticPipeline",
    "DEFAULT_SEMANTIC_PIPELINE",
]
