"""
Embeddings client (Jina-compatible endpoint) + semantic-index construction.

An "index" here is a float32 matrix of L2-normalized row vectors, so
cosine similarity against a normalized query reduces to a dot product.
"""

import hashlib
import time
from contextvars import ContextVar
from typing import Any, List

import numpy as np
import requests

from app import config
from app.cache import TTLCache
from app.errors import ConfigurationError, UpstreamServiceError
from app.http_util import error_detail, provider_label, status_hint
from app.log import get_logger

log = get_logger("embeddings")
# Test and retry hook scoped to this module; patching ``time.sleep`` mutates
# the shared stdlib module and makes concurrent tests count unrelated sleeps.
_sleep = time.sleep


def _provider() -> str:
    return provider_label(config.EMBED_API_URL, "خدمة التضمين")

# question text → its L2-normalized query vector. Deterministic for a fixed
# embedding model, and the value is a vector (never an answer or a record), so
# this is safe to reuse across users. Keyed by a hash so raw text is not stored.
_query_cache = TTLCache("query_embeddings", config.CACHE_EMBED_MAXSIZE, config.CACHE_EMBED_TTL)
_timeout_override: ContextVar[float | None] = ContextVar(
    "embedding_timeout_override", default=None
)
# Some OpenAI-compatible hosts expose v5 but do not accept Jina's ``task``
# field.  Detect that once and fall back to the model-card Query:/Document:
# prefixes for the rest of the process.
_task_parameter_supported: bool | None = None


def task_parameter_mode() -> str:
    """Which request shape this process is currently embedding with.

    ``task``     — the provider accepts Jina's ``task`` field (v5 asymmetric).
    ``prefix``   — it rejected the field once, so the process fell back to the
                   Query:/Document: prefixes for the rest of its lifetime.
                   That fallback is a *different vector space*, and no index
                   fingerprint distinguishes it, so readiness is the only
                   place the downgrade can become visible.
    ``unprobed`` — no embedding call has been made yet.

    Read-only: never mutates the probe, so exposing it cannot change
    retrieval behaviour.
    """
    if _task_parameter_supported is None:
        return "unprobed"
    return "task" if _task_parameter_supported else "prefix"


def query_cache_stats() -> dict:
    return _query_cache.stats()


def reset_query_cache() -> None:
    _query_cache.clear()


def _task_prefixed_inputs(texts: List[str], task: str | None) -> List[str]:
    if task == "retrieval.query":
        prefix = "Query: "
    elif task == "retrieval.passage":
        prefix = "Document: "
    else:
        prefix = ""
    return [
        value if not prefix or value.startswith(prefix) else prefix + value
        for value in texts
    ]


def _embedding_payload(
    texts: List[str],
    *,
    task: str | None,
    use_task_parameter: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": config.EMBED_MODEL,
        "input": (
            texts
            if use_task_parameter
            else _task_prefixed_inputs(texts, task)
        ),
    }
    if task and use_task_parameter:
        payload["task"] = task
    if config.EMBED_DIMENSIONS:
        payload["dimensions"] = config.EMBED_DIMENSIONS
    # Jina can normalize server-side; local normalization remains in place as
    # a provider-independent guard.
    payload["normalized"] = True
    return payload


def _task_parameter_error(resp: requests.Response) -> bool:
    if resp.status_code not in {400, 404, 422}:
        return False
    try:
        body = resp.text.lower()
    except Exception:
        body = ""
    return "task" in body and any(
        marker in body
        for marker in (
            "unknown", "unsupported", "unrecognized", "unexpected",
            "extra", "not permitted", "invalid",
        )
    )


def embed_texts(
    texts: List[str],
    *,
    task: str | None = None,
    timeout: float | None = None,
) -> np.ndarray:
    """Embed texts in the requested semantic role.

    Jina v5 retrieval is asymmetric: corpus chunks use
    ``retrieval.passage`` while user/search queries use
    ``retrieval.query``.  A bounded compatibility fallback adds the official
    Query:/Document: prefixes when a third-party OpenAI-compatible endpoint
    does not implement Jina's ``task`` request field.
    """
    global _task_parameter_supported
    provider = _provider()
    if not config.EMBED_API_KEY:
        raise ConfigurationError("❌ EMBED_API_KEY غير موجود في ملف .env — أضف مفتاح خدمة التضمين (embeddings).")
    if not config.EMBED_API_URL:
        raise ConfigurationError("❌ EMBED_API_URL غير موجود في ملف .env — أضف رابط خدمة التضمين.")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.EMBED_API_KEY}",
    }
    selected_timeout = (
        config.EMBED_INDEX_TIMEOUT_SECONDS
        if timeout is None and _timeout_override.get() is None
        else (_timeout_override.get() if timeout is None else timeout)
    )
    use_task_parameter = _task_parameter_supported is not False
    attempts = [use_task_parameter]
    if task and use_task_parameter:
        attempts.append(False)

    resp = None
    for index, with_task in enumerate(attempts):
        data = _embedding_payload(
            texts,
            task=task,
            use_task_parameter=with_task,
        )
        try:
            resp = requests.post(
                config.EMBED_API_URL,
                headers=headers,
                json=data,
                timeout=selected_timeout,
                allow_redirects=False,
            )
        except requests.exceptions.ConnectionError:
            raise UpstreamServiceError(
                f"❌ تعذّر الاتصال بـ {provider} — تحقّق من الإنترنت ومن EMBED_API_URL في .env."
            )
        except requests.exceptions.Timeout:
            raise UpstreamServiceError(f"❌ {provider} استغرق وقتاً طويلاً في التضمين — حاول مرة أخرى.")

        if resp.status_code < 400:
            if task and with_task:
                _task_parameter_supported = True
            elif task and index > 0:
                _task_parameter_supported = False
                log.error(
                    "❌ فضاء متجهات مختلف: المزوّد رفض حقل task فسقطنا إلى "
                    "بادئات Query:/Document:. الفهرس المحفوظ بُني بـ task=%s "
                    "— الاسترجاع من هذا الفضاء ضجيج. أعد بناء الفهرس أو "
                    "أصلح المزوّد (تفصح عنه /health عبر "
                    "embedding_vector_space_degraded).",
                    config.EMBED_PASSAGE_TASK,
                )
            break
        if (
            task
            and with_task
            and index + 1 < len(attempts)
            and _task_parameter_error(resp)
        ):
            continue
        raise UpstreamServiceError(
            f"❌ {provider} رفض طلب التضمين (HTTP {resp.status_code}): "
            f"{error_detail(resp)}{status_hint(resp.status_code)}",
            details={"provider": provider, "status": resp.status_code},
        )

    if resp is None or resp.status_code >= 400:
        raise UpstreamServiceError(f"❌ تعذّر الحصول على متجهات من {provider}.")
    try:
        vectors = [item["embedding"] for item in resp.json()["data"]]
    except (KeyError, ValueError, TypeError) as exc:
        raise UpstreamServiceError(f"❌ رد غير متوقّع من {provider} (لا يحتوي متجهات صالحة): {exc}")
    matrix = np.array(vectors, dtype=np.float32)
    if (
        config.EMBED_DIMENSIONS
        and matrix.ndim == 2
        and matrix.shape[1] != config.EMBED_DIMENSIONS
    ):
        raise UpstreamServiceError(
            "❌ أبعاد متجهات التضمين لا تطابق EMBED_DIMENSIONS: "
            f"المتوقع {config.EMBED_DIMENSIONS}، المستلم {matrix.shape[1]}."
        )
    return matrix


def _estimated_tokens(texts: List[str]) -> int:
    """تقدير توكنات Jina للنص العربي — مقيس حياً: 177 ألف حرف ≈ 135 ألف توكن."""
    return int(sum(len(t) for t in texts) * 0.8)


def _is_rate_limited(exc: UpstreamServiceError) -> bool:
    details = getattr(exc, "details", None) or {}
    return details.get("status") == 429


def build_index(chunks: List[str]) -> np.ndarray:
    """Embed all chunks in batches and L2-normalize each row.

    الملفات الكبيرة (مئات المقاطع) كانت تنفجر على حدّ Jina المجاني
    (100 ألف توكن/دقيقة → HTTP 429 حتمي، ثبت حياً مع 520 مقطعاً): نكبح
    الإرسال تحت ميزانية `EMBED_TPM_BUDGET` توكن/دقيقة، وعند 429 رغم ذلك
    ننتظر نافذة كاملة ونعيد الدفعة بدل إفشال الفهرسة كلها.
    """
    if not chunks:
        return np.array([], dtype=np.float32)
    batch_size = config.EMBED_BATCH_SIZE
    budget = config.EMBED_TPM_BUDGET
    window_start = time.monotonic()
    window_tokens = 0
    all_embeddings = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        estimated = _estimated_tokens(batch)
        if budget and window_tokens and window_tokens + estimated > budget:
            wait = 62 - (time.monotonic() - window_start)
            if wait > 0:
                log.info(
                    "⏳ كبح التضمين: بلغنا ~%d توكن في النافذة — انتظار %.0f ثانية "
                    "(دفعة %d/%d).",
                    window_tokens, wait, i // batch_size + 1,
                    (len(chunks) + batch_size - 1) // batch_size,
                )
            _sleep(wait)
            window_start = time.monotonic()
            window_tokens = 0
        window_tokens += estimated
        log.debug("Embedding batch %d (%d chunks) …", i // batch_size + 1, len(batch))
        for attempt in range(3):
            try:
                all_embeddings.append(embed_texts(
                    batch, task=config.EMBED_PASSAGE_TASK
                ))
                break
            except UpstreamServiceError as exc:
                if attempt < 2 and _is_rate_limited(exc):
                    log.warning(
                        "⚠️ حدّ معدل التضمين (429) — انتظار 65 ثانية ثم إعادة "
                        "الدفعة (محاولة %d/3).", attempt + 2,
                    )
                    _sleep(65)
                    window_start = time.monotonic()
                    window_tokens = estimated
                else:
                    raise
    result = np.vstack(all_embeddings) if all_embeddings else np.array([], dtype=np.float32)
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return result / norms


def embed_query(question: str) -> np.ndarray:
    """Embed a single query and L2-normalize it into a column vector.
    Result is cached per (model, question) so repeated questions skip the
    Jina API call entirely."""
    return embed_queries([question])[0]


def _query_cache_key(question: str) -> str:
    return hashlib.sha256(
        f"{config.embedding_profile(query=True)}\x00{question}".encode("utf-8")
    ).hexdigest()


def embed_queries(questions: List[str]) -> List[np.ndarray]:
    """Embed distinct query variants in one provider request.

    Claim-aware retrieval used to call the remote embedding endpoint once per
    claim and once again for a retry.  This preserves the public column-vector
    contract while batching cache misses into a single network round trip.
    """
    if not questions:
        return []
    unique = list(dict.fromkeys(str(value) for value in questions))
    resolved: dict[str, np.ndarray] = {}
    missing: List[str] = []
    for question in unique:
        cached = (
            _query_cache.get(_query_cache_key(question))
            if config.CACHE_ENABLED else None
        )
        if cached is not None:
            resolved[question] = cached
        else:
            missing.append(question)

    provider_latency_ms = 0
    provider_call_count = 0
    event_status = "cache_hit"
    if missing:
        started = time.perf_counter()
        timeout_token = _timeout_override.set(config.EMBED_QUERY_TIMEOUT_SECONDS)
        try:
            matrix = embed_texts(
                missing, task=config.EMBED_QUERY_TASK
            )
            event_status = "applied"
            provider_call_count = 1
        except Exception as exc:
            provider_latency_ms = round(
                (time.perf_counter() - started) * 1000
            )
            try:
                from app.retrieval import record_trace
                record_trace({
                    "scope": "query_embeddings",
                    "status": "error",
                    "query_count": len(questions),
                    "distinct_count": len(unique),
                    "cache_hit_count": len(unique) - len(missing),
                    "cache_miss_count": len(missing),
                    "provider_call_count": 1,
                    "latency_ms": provider_latency_ms,
                    "error_type": type(exc).__name__,
                })
            except Exception:
                pass
            raise
        finally:
            _timeout_override.reset(timeout_token)
        provider_latency_ms = round(
            (time.perf_counter() - started) * 1000
        )
        if len(matrix) != len(missing):
            raise UpstreamServiceError(
                "❌ خدمة التضمين أعادت عدداً غير مطابق من المتجهات."
            )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        normalized = matrix / np.where(norms == 0, 1, norms)
        for question, row in zip(missing, normalized):
            vector = row.reshape(-1, 1)
            resolved[question] = vector
            if config.CACHE_ENABLED:
                _query_cache.set(_query_cache_key(question), vector)

    try:
        # Record cache hits too, otherwise a zero-provider-call turn is
        # indistinguishable from missing instrumentation.
        from app.retrieval import record_trace
        record_trace({
            "scope": "query_embeddings",
            "status": event_status,
            "query_count": len(questions),
            "distinct_count": len(unique),
            "cache_hit_count": len(unique) - len(missing),
            "cache_miss_count": len(missing),
            "provider_call_count": provider_call_count,
            "latency_ms": provider_latency_ms,
        })
    except Exception:
        pass

    return [resolved[str(question)] for question in questions]
