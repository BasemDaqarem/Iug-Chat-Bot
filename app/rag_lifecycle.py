"""Single-owner orchestration for retrieval and answer lifecycle methods.

Feature contracts used to monkey-patch the same chatbot methods.  That made
behavior depend on installation order and made one local fix capable of
silently bypassing another.  This module owns each shared lifecycle method
exactly once and invokes small, named contract hooks in a fixed order.

Semantic interpretation remains in :mod:`app.semantic_pipeline`; this module
starts only after a QueryPlan exists.  It does not add retrieval or LLM calls.
"""

from __future__ import annotations

from functools import wraps
from typing import Any


_COMPONENTS = {
    "set",
    "runtime",
    "conversation_history",
    "stage3",
    "clarification_continuity",
    "advantage",
    "diagnostics",
}


def _registry(module: Any) -> dict[str, Any]:
    registry = getattr(module, "_rag_lifecycle_registry", None)
    if isinstance(registry, dict):
        return registry
    registry = {"components": set()}
    module._rag_lifecycle_registry = registry
    return registry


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
            module,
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
    exact = None
    if "conversation_history" in components:
        from app.conversation_history_contract import generate_exact_recall

        exact = generate_exact_recall(prepared)
    if exact is not None:
        answer, q_vec, metadata = exact
    else:
        runtime_contract = None
        if "runtime" in components:
            from app.semantic_runtime_contract import before_generation

            runtime_contract = before_generation(prepared)

        answer, q_vec, metadata = base(
            bot, prepared, question, session_id, *args, **kwargs
        )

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


def _install_once(module: Any, registry: dict[str, Any]) -> None:
    chatbot_class = getattr(module, "IUGChatbot", None)
    if chatbot_class is None:
        return
    components = set(registry["components"])

    prepare = getattr(chatbot_class, "_prepare_all_files", None)
    if getattr(prepare, "_rag_lifecycle_stage", None) == "prepare":
        if "_prepare_all_files" in chatbot_class.__dict__:
            registry["prepare_installed"] = True
        else:
            prepare = getattr(prepare, "_rag_lifecycle_base", prepare)
    if (
        not registry.get("prepare_installed")
        and callable(prepare)
        and components & {
            "runtime", "conversation_history", "stage3",
            "clarification_continuity", "advantage",
        }
    ):
        registry["prepare_base"] = prepare

        @wraps(prepare)
        def prepared(bot, question, session_id, *args, **kwargs):
            return _prepare(
                prepare,
                module,
                set(registry["components"]),
                bot,
                question,
                session_id,
                args,
                kwargs,
            )

        prepared._rag_lifecycle_stage = "prepare"
        prepared._rag_lifecycle_base = prepare
        chatbot_class._prepare_all_files = prepared
        registry["prepare_installed"] = True

    search = getattr(chatbot_class, "_search_claims_for_plan", None)
    if getattr(search, "_rag_lifecycle_stage", None) == "search":
        if "_search_claims_for_plan" in chatbot_class.__dict__:
            registry["search_installed"] = True
        else:
            search = getattr(search, "_rag_lifecycle_base", search)
    if (
        not registry.get("search_installed")
        and callable(search)
        and components & {"set", "runtime"}
    ):
        registry["search_base"] = search

        @wraps(search)
        def searched(bot, plan, top_k, allowed_collections=None):
            return _search(
                search,
                set(registry["components"]),
                bot,
                plan,
                top_k,
                allowed_collections,
            )

        searched._rag_lifecycle_stage = "search"
        searched._rag_lifecycle_base = search
        chatbot_class._search_claims_for_plan = searched
        registry["search_installed"] = True

    generate = getattr(chatbot_class, "_generate_validated_answer", None)
    if getattr(generate, "_rag_lifecycle_stage", None) == "generate":
        if "_generate_validated_answer" in chatbot_class.__dict__:
            registry["generate_installed"] = True
        else:
            generate = getattr(generate, "_rag_lifecycle_base", generate)
    if (
        not registry.get("generate_installed")
        and callable(generate)
        and components & {
            "runtime", "conversation_history", "stage3", "advantage",
        }
    ):
        registry["generate_base"] = generate

        @wraps(generate)
        def generated(bot, prepared, question, session_id, *args, **kwargs):
            return _generate(
                generate,
                set(registry["components"]),
                bot,
                prepared,
                question,
                session_id,
                args,
                kwargs,
            )

        generated._rag_lifecycle_stage = "generate"
        generated._rag_lifecycle_base = generate
        chatbot_class._generate_validated_answer = generated
        registry["generate_installed"] = True

    trace = getattr(chatbot_class, "_build_trace_summary", None)
    if getattr(trace, "_rag_lifecycle_stage", None) == "trace":
        if "_build_trace_summary" in chatbot_class.__dict__:
            registry["trace_installed"] = True
        else:
            trace = getattr(trace, "_rag_lifecycle_base", trace)
    if (
        not registry.get("trace_installed")
        and callable(trace)
        and components & {"runtime", "advantage", "diagnostics"}
    ):
        registry["trace_base"] = trace

        @wraps(trace)
        def traced(bot, *args, **kwargs):
            return _trace(
                trace, set(registry["components"]), bot, args, kwargs
            )

        traced._rag_lifecycle_stage = "trace"
        traced._rag_lifecycle_base = trace
        chatbot_class._build_trace_summary = traced
        registry["trace_installed"] = True


def register_rag_component(module: Any, component: str) -> None:
    if component not in _COMPONENTS:
        raise ValueError(f"unknown RAG lifecycle component: {component}")
    registry = _registry(module)
    registry["components"].add(component)
    _install_once(module, registry)


def install_rag_lifecycle(module: Any) -> None:
    registry = _registry(module)
    registry["components"].update(_COMPONENTS)
    _install_once(module, registry)


__all__ = ["install_rag_lifecycle", "register_rag_component"]
