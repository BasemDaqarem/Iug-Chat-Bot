"""Single-owner orchestration for retrieval and answer lifecycle methods.

Feature contracts used to monkey-patch the same chatbot methods.  That made
behavior depend on installation order and made one local fix capable of
silently bypassing another.  This module owns each shared lifecycle method
exactly once and invokes small, named contract hooks in a fixed order.

Semantic interpretation remains in :mod:`app.semantic_pipeline`; this module
starts only after a QueryPlan exists.  It does not add retrieval or LLM calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


_COMPONENT_ORDER = (
    "set",
    "runtime",
    "conversation_history",
    "stage3",
    "clarification_continuity",
    "advantage",
    "conversation_state",
    "diagnostics",
)


def _dedupe(values: list[Any]) -> list[Any]:
    result: list[Any] = []
    seen: set[Any] = set()
    for value in values:
        try:
            marker = value
            if marker in seen:
                continue
            seen.add(marker)
        except TypeError:
            marker = repr(value)
            if marker in seen:
                continue
            seen.add(marker)
        result.append(value)
    return result


def _prepare(
    base,
    module: Any,
    components: set[str],
    bot: Any,
    question: str,
    session_id: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    effective_question = question
    effective_kwargs = dict(kwargs)
    resume = None

    if "clarification_continuity" in components:
        from app.clarification_continuity_contract import prepare_request

        effective_question, effective_kwargs, resume = prepare_request(
            bot,
            question=question,
            session_id=session_id,
            kwargs=effective_kwargs,
        )

    prepared = base(
        bot,
        effective_question,
        session_id,
        *args,
        **effective_kwargs,
    )
    if not isinstance(prepared, dict):
        return prepared

    # These are post-prepare policies.  Their order is the former effective
    # wrapper order, now explicit and independent of installer order.
    if "runtime" in components:
        from app.semantic_runtime_contract import postprocess_prepared

        prepared = postprocess_prepared(
            bot,
            prepared,
            question=effective_question,
            session_id=session_id,
            kwargs=effective_kwargs,
        )

    if "conversation_history" in components:
        from app.conversation_history_contract import postprocess_prepared

        prepared = postprocess_prepared(
            bot,
            prepared,
            question=effective_question,
            session_id=session_id,
            kwargs=effective_kwargs,
        )

    if "stage3" in components:
        from app.stage3_reliability_contract import postprocess_prepared

        prepared = postprocess_prepared(prepared)

    if "clarification_continuity" in components and resume:
        from app.clarification_continuity_contract import (
            postprocess_resumed_prepared,
        )

        prepared = postprocess_resumed_prepared(prepared, resume)

    if "advantage" in components:
        from app.advantage_continuity_contract import postprocess_prepared

        prepared = postprocess_prepared(
            bot,
            prepared,
            question=question,
            session_id=session_id,
            kwargs=kwargs,
        )

    if "conversation_state" in components:
        from app.conversation_state import postprocess_prepared

        prepared = postprocess_prepared(
            bot,
            prepared,
            question=question,
            session_id=session_id,
            kwargs=kwargs,
        )

    return prepared


def _search(
    base,
    components: set[str],
    bot: Any,
    plan: Any,
    top_k: int,
    allowed_collections: Any,
) -> list[Any]:
    prefix: list[Any] = []

    if "runtime" in components:
        from app.semantic_runtime_contract import structured_eligibility_result

        exact, exclusive = structured_eligibility_result(
            bot, plan, allowed_collections
        )
        if exact is not None:
            if exclusive:
                return [exact]
            prefix.append(exact)

    if "set" in components:
        from app.semantic_set_contract import structured_program_set_evidence

        evidence, exclusive = structured_program_set_evidence(
            bot, plan, allowed_collections
        )
        if exclusive:
            return _dedupe([*prefix, *evidence])
        prefix.extend(evidence)

    values = base(bot, plan, top_k, allowed_collections)
    return _dedupe([*prefix, *list(values or [])])


def _generate(
    base,
    components: set[str],
    bot: Any,
    prepared: Any,
    question: str,
    session_id: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    runtime_contract = None
    if "runtime" in components:
        from app.semantic_runtime_contract import before_generation

        runtime_contract = before_generation(prepared)

    answer, q_vec, metadata = base(
        bot, prepared, question, session_id, *args, **kwargs
    )
    streamed_answer = answer

    if "runtime" in components:
        from app.semantic_runtime_contract import postprocess_generated

        answer, q_vec, metadata = postprocess_generated(
            answer, q_vec, metadata, contract=runtime_contract
        )

    if "stage3" in components:
        from app.stage3_reliability_contract import postprocess_generated

        answer, q_vec, metadata = postprocess_generated(
            prepared, answer, q_vec, metadata
        )

    if "advantage" in components:
        from app.advantage_continuity_contract import postprocess_generated

        answer, q_vec, metadata = postprocess_generated(
            prepared, answer, q_vec, metadata
        )

    if answer != streamed_answer:
        reset_callback = kwargs.get("reset_callback")
        delta_callback = kwargs.get("delta_callback")
        if callable(reset_callback):
            reset_callback()
        if callable(delta_callback):
            delta_callback(str(answer))

    return answer, q_vec, metadata


def _trace(base, components: set[str], bot: Any, args, kwargs):
    summary = base(bot, *args, **kwargs)
    if not isinstance(summary, dict):
        return summary

    if "runtime" in components:
        from app.semantic_runtime_contract import augment_trace_summary

        summary = augment_trace_summary(
            summary,
            prepared=kwargs.get("prepared"),
            validation_metadata=kwargs.get("validation_metadata"),
        )

    if "advantage" in components:
        from app.advantage_continuity_contract import augment_trace_summary

        summary = augment_trace_summary(
            summary, prepared=kwargs.get("prepared")
        )

    if "diagnostics" in components:
        from app.semantic_diagnostics import augment_trace_summary

        summary = augment_trace_summary(
            summary, prepared=kwargs.get("prepared")
        )

    return summary


@dataclass(frozen=True, slots=True)
class RAGLifecycle:
    """Explicit post-semantic pipeline with a fixed policy order."""

    components: frozenset[str]
    version: str = "explicit-rag-lifecycle-v2"

    @classmethod
    def complete(cls) -> "RAGLifecycle":
        return cls(frozenset(_COMPONENT_ORDER))

    @property
    def stages(self) -> tuple[str, ...]:
        return tuple(
            name for name in _COMPONENT_ORDER if name in self.components
        )

    def with_component(self, component: str) -> "RAGLifecycle":
        if component not in _COMPONENT_ORDER:
            raise ValueError(f"unknown RAG lifecycle component: {component}")
        return RAGLifecycle(self.components | {component}, self.version)

    def prepare(
        self,
        base,
        module: Any,
        bot: Any,
        question: str,
        session_id: str,
        *args,
        **kwargs,
    ) -> Any:
        return _prepare(
            base,
            module,
            set(self.components),
            bot,
            question,
            session_id,
            args,
            kwargs,
        )

    def search(
        self,
        base,
        bot: Any,
        plan: Any,
        top_k: int,
        allowed_collections: Any = None,
    ) -> list[Any]:
        return _search(
            base,
            set(self.components),
            bot,
            plan,
            top_k,
            allowed_collections,
        )

    def generate(
        self,
        base,
        bot: Any,
        prepared: Any,
        question: str,
        session_id: str,
        *args,
        **kwargs,
    ) -> Any:
        return _generate(
            base,
            set(self.components),
            bot,
            prepared,
            question,
            session_id,
            args,
            kwargs,
        )

    def trace(self, base, bot: Any, *args, **kwargs) -> Any:
        return _trace(base, set(self.components), bot, args, kwargs)


DEFAULT_RAG_LIFECYCLE = RAGLifecycle.complete()


@dataclass(slots=True)
class _CompatibilityAdapter:
    """Legacy installer state; never used by production composition."""

    lifecycle: RAGLifecycle
    module: Any
    prepare_base: Any = None
    search_base: Any = None
    generate_base: Any = None
    trace_base: Any = None
    prepare_installed: bool = False
    search_installed: bool = False
    generate_installed: bool = False
    trace_installed: bool = False


def _install_compatibility(
    module: Any, lifecycle: RAGLifecycle,
) -> _CompatibilityAdapter | None:
    chatbot_class = getattr(module, "IUGChatbot", None)
    if chatbot_class is None:
        return None
    # A real IUGChatbot subclass already executes this lifecycle explicitly.
    # Legacy installers must not compose a second pass around inherited stage
    # methods merely because a focused test or external adapter calls them.
    if hasattr(chatbot_class, "_rag_architecture"):
        return None
    state = getattr(module, "_rag_lifecycle_compatibility", None)
    if not isinstance(state, _CompatibilityAdapter):
        state = _CompatibilityAdapter(
            lifecycle=lifecycle,
            module=module,
            prepare_base=getattr(chatbot_class, "_prepare_all_files", None),
            search_base=getattr(chatbot_class, "_search_claims_for_plan", None),
            generate_base=getattr(
                chatbot_class, "_generate_validated_answer", None
            ),
            trace_base=getattr(chatbot_class, "_build_trace_summary", None),
        )
        module._rag_lifecycle_compatibility = state
    else:
        state.lifecycle = lifecycle

    components = lifecycle.components
    if (
        not state.prepare_installed
        and callable(state.prepare_base)
        and components & {
            "runtime", "conversation_history", "stage3",
            "clarification_continuity", "advantage", "conversation_state",
        }
    ):
        def prepared(bot, question, session_id, *args, **kwargs):
            return state.lifecycle.prepare(
                state.prepare_base,
                state.module,
                bot,
                question,
                session_id,
                *args,
                **kwargs,
            )

        chatbot_class._prepare_all_files = prepared
        state.prepare_installed = True

    if (
        not state.search_installed
        and callable(state.search_base)
        and components & {"set", "runtime"}
    ):
        def searched(bot, plan, top_k, allowed_collections=None):
            return state.lifecycle.search(
                state.search_base,
                bot,
                plan,
                top_k,
                allowed_collections,
            )

        chatbot_class._search_claims_for_plan = searched
        state.search_installed = True

    if (
        not state.generate_installed
        and callable(state.generate_base)
        and components & {
            "runtime", "conversation_history", "stage3", "advantage",
        }
    ):
        def generated(bot, prepared, question, session_id, *args, **kwargs):
            return state.lifecycle.generate(
                state.generate_base,
                bot,
                prepared,
                question,
                session_id,
                *args,
                **kwargs,
            )

        chatbot_class._generate_validated_answer = generated
        state.generate_installed = True

    if (
        not state.trace_installed
        and callable(state.trace_base)
        and components & {"runtime", "advantage", "diagnostics"}
    ):
        def traced(bot, *args, **kwargs):
            return state.lifecycle.trace(
                state.trace_base, bot, *args, **kwargs
            )

        chatbot_class._build_trace_summary = traced
        state.trace_installed = True
    return state


def register_rag_component(module: Any, component: str) -> None:
    state = getattr(module, "_rag_lifecycle_compatibility", None)
    lifecycle = (
        state.lifecycle
        if isinstance(state, _CompatibilityAdapter)
        else RAGLifecycle(frozenset())
    ).with_component(component)
    _install_compatibility(module, lifecycle)


def install_rag_lifecycle(module: Any) -> None:
    """Compatibility adapter; production calls ``DEFAULT_RAG_LIFECYCLE``."""
    _install_compatibility(module, DEFAULT_RAG_LIFECYCLE)


__all__ = [
    "RAGLifecycle",
    "DEFAULT_RAG_LIFECYCLE",
    "install_rag_lifecycle",
    "register_rag_component",
]
