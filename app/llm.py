"""
Chat-completion client for any OpenAI-compatible endpoint (OpenRouter, Groq,
NVIDIA, … — whatever CHAT_API_URL points to): payload building, retry policy,
and error mapping in ONE place. Error messages name the real provider (from
the URL) and surface the provider's own reason, so failures are actionable.
"""

import json
import math
import queue
import threading
import time
from typing import Callable, Iterator

import requests

from app import config
from app.errors import ChatbotError, ConfigurationError, UpstreamServiceError
from app.http_util import error_detail, provider_label, status_hint
from app.log import get_logger

log = get_logger("llm")
# Keep retry sleeping injectable without monkey-patching the process-wide
# ``time.sleep`` object (which also affects background index-refresh threads).
_sleep = time.sleep


UsageCallback = Callable[[dict], None]


class StreamTruncatedError(Exception):
    """The provider ended a streamed draft because its token budget ran out."""


class _HardRequestDeadlineExceeded(Exception):
    """The whole HTTP call exceeded its wall-clock budget (including DNS)."""


def _post_with_hard_deadline(**kwargs):
    """Run requests.post behind a wall-clock guard.

    ``requests`` connect/read timeouts do not reliably bound DNS resolution or
    a peer that keeps the response technically alive.  A daemon worker lets the
    answer path fail closed after the configured budget; the ordinary requests
    timeout still handles and retries normal socket timeouts.
    """
    outcome: queue.Queue = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            outcome.put_nowait((True, requests.post(**kwargs)))
        except Exception as exc:
            outcome.put_nowait((False, exc))

    thread = threading.Thread(
        target=worker,
        name="llm-http-deadline",
        daemon=True,
    )
    thread.start()
    # Give requests a small grace to surface its own richer Timeout error.
    configured = max(0.01, float(config.LLM_REQUEST_TIMEOUT_SECONDS))
    grace = min(2.0, max(0.05, configured * 0.1))
    hard_seconds = configured + grace
    thread.join(hard_seconds)
    if thread.is_alive():
        raise _HardRequestDeadlineExceeded(
            f"HTTP call exceeded {hard_seconds:.1f}s wall-clock deadline"
        )
    succeeded, value = outcome.get_nowait()
    if not succeeded:
        raise value
    return value


def _provider(url: str | None = None) -> str:
    return provider_label(url or config.CHAT_API_URL, "خدمة المحادثة")


def _require_config(*, url: str | None = None, api_key: str | None = None) -> None:
    selected_key = api_key if api_key is not None else config.CHAT_API_KEY
    selected_url = url if url is not None else config.CHAT_API_URL
    if not selected_key:
        raise ConfigurationError("❌ CHAT_API_KEY غير موجود في ملف .env — أضف مفتاح مزوّد المحادثة.")
    if not selected_url:
        raise ConfigurationError("❌ CHAT_API_URL غير موجود في ملف .env — أضف رابط مزوّد المحادثة.")


def _headers(api_key: str | None = None) -> dict:
    return {
        "Authorization": f"Bearer {api_key or config.CHAT_API_KEY}",
        "Content-Type":  "application/json",
    }


def _dump_wire_payload(payload: dict) -> None:
    """Write the exact serialized request body to disk — development only.

    «وصلت تسع وحدات إلى البرومت» ليست الدعوى نفسها التي تقول «وصلت تسع
    وحدات إلى الـ API». هذا المسار يجعل الثانية قابلةً للفحص حرفياً:
    نفس مصفوفة ``messages`` التي ستُرسَل، بلا مفاتيح ولا ترويسات.
    مغلقٌ افتراضياً (المسار فارغ)، فلا يُكتب نصّ مستخدم في الإنتاج أبداً.
    """
    directory = str(getattr(config, "PROMPT_WIRE_DUMP_DIR", "") or "").strip()
    if not directory:
        return
    try:
        import hashlib
        import os

        os.makedirs(directory, exist_ok=True)
        messages = payload.get("messages") or []
        serialized = json.dumps(messages, ensure_ascii=False)
        name = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:20]
        with open(
            os.path.join(directory, f"wire_{int(time.time() * 1000)}_{name}.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                {
                    "model": payload.get("model"),
                    "max_tokens": payload.get("max_tokens"),
                    "reasoning_effort": payload.get("reasoning_effort"),
                    "messages": messages,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
    except Exception:  # pragma: no cover - أداة تشخيص لا تعطّل داءً دوراً
        return


def _base_payload(
    system: str,
    user_message: str,
    max_tokens: int | None = None,
    *,
    model: str | None = None,
    provider_url: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    payload = {
        "model":            model or config.CHAT_API_MODEL,
        "messages":         [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_message},
        ],
        "temperature":      config.LLM_TEMPERATURE,
        "top_p":            config.LLM_TOP_P,
        "max_tokens":       max_tokens or config.LLM_MAX_TOKENS,
        "reasoning_effort": reasoning_effort or config.LLM_REASONING_EFFORT,
    }
    _dump_wire_payload(payload)
    if config.LLM_SEED is not None:
        payload["seed"] = config.LLM_SEED
    if config.CHAT_PROVIDER_SORT and "openrouter.ai" in (
        provider_url or config.CHAT_API_URL
    ):
        payload["provider"] = {"sort": config.CHAT_PROVIDER_SORT}
    # OpenRouter can return token and cost accounting with the completion.
    # Requesting it here lets the caller monitor cost without logging either
    # prompt text or answer text.  Other OpenAI-compatible providers do not
    # receive this provider-specific option.
    if "openrouter.ai" in (provider_url or config.CHAT_API_URL):
        payload["usage"] = {"include": True}
    return payload


def _safe_usage_metadata(
    response_payload: dict,
    *,
    provider: str,
    model: str,
    attempt: int,
    finish_reason: str | None,
) -> dict:
    """Return numeric accounting only; never copy request/response content."""
    raw = response_payload.get("usage") or {}
    if not isinstance(raw, dict):
        raw = {}

    def numeric(key: str, *, integer: bool = False):
        value = raw.get(key)
        if isinstance(value, bool):
            return None
        try:
            parsed = int(value) if integer else float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(float(parsed)) or parsed < 0:
            return None
        return parsed

    result = {
        "provider": provider,
        "model": model,
        "attempt": attempt,
        "finish_reason": finish_reason,
    }
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = numeric(key, integer=True)
        if value is not None:
            result[key] = value
    cost = numeric("cost")
    if cost is not None:
        result["cost"] = cost
    completion_details = raw.get("completion_tokens_details") or {}
    if isinstance(completion_details, dict):
        reasoning = completion_details.get("reasoning_tokens")
        try:
            reasoning = int(reasoning)
        except (TypeError, ValueError):
            reasoning = None
        if reasoning is not None and reasoning >= 0:
            result["reasoning_tokens"] = reasoning
    return result


def _emit_usage(
    callback: UsageCallback | None,
    response_payload: dict,
    *,
    provider: str,
    model: str,
    attempt: int,
    finish_reason: str | None,
) -> None:
    if callback is None:
        return
    try:
        callback(_safe_usage_metadata(
            response_payload,
            provider=provider,
            model=model,
            attempt=attempt,
            finish_reason=finish_reason,
        ))
    except Exception as exc:  # monitoring must never break the answer path
        log.warning("LLM usage callback failed: %s", type(exc).__name__)


def chat_completion(
    system: str,
    user_message: str,
    *,
    max_tokens: int | None = None,
    model: str | None = None,
    url: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
    usage_callback: UsageCallback | None = None,
) -> str:
    """One RAG-style completion: Arabic system prompt (context already
    inlined) + the user's message (history already folded in).

    عند فشل المزوّد الأساسي بخطأ مزوّد (تجاوز حد/429/5xx) وتوفّر مزوّد
    احتياطي في .env، يُعاد الطلب عليه مرة واحدة تلقائياً — كي لا يسقط سؤال
    بسبب سقف مفتاح مجاني مؤقت."""
    selected_url = url or config.CHAT_API_URL
    selected_key = api_key or config.CHAT_API_KEY
    _require_config(url=selected_url, api_key=selected_key)
    try:
        return _post_with_retry(
            _headers(selected_key),
            _base_payload(
                system,
                user_message,
                max_tokens,
                model=model,
                provider_url=selected_url,
                reasoning_effort=reasoning_effort,
            ),
            url=selected_url,
            usage_callback=usage_callback,
        )
    except UpstreamServiceError:
        if not (config.CHAT_FALLBACK_URL and config.CHAT_FALLBACK_KEY):
            raise
        log.warning("🔁 فشل المزوّد الأساسي — تحويل الطلب للمزوّد الاحتياطي (%s).",
                    provider_label(config.CHAT_FALLBACK_URL, "الاحتياطي"))
        headers = {"Authorization": f"Bearer {config.CHAT_FALLBACK_KEY}",
                   "Content-Type": "application/json"}
        payload = {**_base_payload(
            system,
            user_message,
            max_tokens,
            model=model,
            provider_url=config.CHAT_FALLBACK_URL,
            reasoning_effort=reasoning_effort,
        ), "model": config.CHAT_FALLBACK_MODEL or model or config.CHAT_API_MODEL}
        return _post_with_retry(
            headers,
            payload,
            url=config.CHAT_FALLBACK_URL,
            usage_callback=usage_callback,
        )


def _stream_completion_once(
    system: str,
    user_message: str,
    *,
    max_tokens: int | None = None,
    model: str | None = None,
    url: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
    usage_callback: UsageCallback | None = None,
    attempt: int = 1,
) -> Iterator[str]:
    """Stream the answer token-by-token from an OpenAI-compatible SSE endpoint.

    Yields visible-content deltas only. Hidden-reasoning events with empty
    content are skipped, and SSE framing is decoded only after iter_lines has
    assembled a complete byte line so split Arabic UTF-8 stays intact.
    """
    selected_url = url or config.CHAT_API_URL
    selected_key = api_key or config.CHAT_API_KEY
    _require_config(url=selected_url, api_key=selected_key)
    provider = _provider(selected_url)
    payload = {
        **_base_payload(
            system,
            user_message,
            max_tokens,
            model=model,
            provider_url=selected_url,
            reasoning_effort=reasoning_effort,
        ),
        "stream": True,
    }
    try:
        resp = _post_with_hard_deadline(
            url=selected_url,
            headers=_headers(selected_key),
            json=payload,
            stream=True,
            timeout=config.LLM_REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.exceptions.ConnectionError:
        raise UpstreamServiceError(
            f"❌ تعذّر الاتصال بـ {provider} — تحقّق من الاتصال بالإنترنت ومن CHAT_API_URL في .env."
        )
    except requests.exceptions.Timeout:
        raise UpstreamServiceError(f"❌ {provider} استغرق وقتاً طويلاً ولم يستجب — حاول مرة أخرى.")
    except _HardRequestDeadlineExceeded:
        raise UpstreamServiceError(
            f"❌ {provider} تجاوز المهلة الكلية للاتصال — حاول مرة أخرى."
        )

    if resp.status_code >= 400:
        raise UpstreamServiceError(
            f"❌ {provider} رفض الطلب (HTTP {resp.status_code}): "
            f"{error_detail(resp)}{status_hint(resp.status_code)}",
            details={"provider": provider, "status": resp.status_code},
        )

    usage_payload = {}
    finish_reason = None
    emitted = False
    with resp:
        # SSE is line-framed. iter_lines releases each complete event as soon
        # as it arrives while safely joining arbitrary network packet splits.
        for raw in resp.iter_lines(chunk_size=64, decode_unicode=False):
            if not raw:
                continue
            line = raw.decode("utf-8", errors="strict").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("error"):
                detail = event["error"]
                if isinstance(detail, dict):
                    detail = detail.get("message") or detail.get("code") or detail
                raise UpstreamServiceError(
                    f"❌ {provider} أوقف البث: {detail}",
                    details={"provider": provider},
                )

            # Official Responses API events carry a semantic type and delta.
            # OpenAI-compatible Chat Completions carry choices[0].delta.content.
            if event.get("type") == "response.output_text.delta":
                content = event.get("delta")
            elif event.get("type") == "response.completed":
                response = event.get("response") or {}
                if isinstance(response, dict) and isinstance(response.get("usage"), dict):
                    usage_payload = {"usage": response["usage"]}
                content = None
            elif event.get("type") == "error":
                raise UpstreamServiceError(
                    f"❌ {provider} أوقف البث قبل اكتمال الإجابة.",
                    details={"provider": provider},
                )
            else:
                choices = event.get("choices") or []
                choice = choices[0] if choices and isinstance(choices[0], dict) else {}
                delta = choice.get("delta") or {}
                content = delta.get("content") if isinstance(delta, dict) else None
                if choice.get("finish_reason") is not None:
                    finish_reason = choice.get("finish_reason")
                if isinstance(event.get("usage"), dict):
                    usage_payload = event
            if isinstance(content, str) and content:
                emitted = True
                yield content

    _emit_usage(
        usage_callback,
        usage_payload,
        provider=provider,
        model=str(payload.get("model") or ""),
        attempt=attempt,
        finish_reason=finish_reason,
    )
    if finish_reason == "length":
        raise StreamTruncatedError
    if not emitted:
        raise UpstreamServiceError(
            f"❌ {provider} لم يُرجع نصاً للإجابة — حاول مرة أخرى."
        )


def stream_completion(
    system: str,
    user_message: str,
    *,
    max_tokens: int | None = None,
    model: str | None = None,
    url: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
    usage_callback: UsageCallback | None = None,
) -> Iterator[str]:
    """Stream through the configured provider, falling back only pre-output.

    Once any visible delta has reached the caller, another provider must not be
    tried because it would repeat or replace text the user has already seen.
    """
    selected_url = url or config.CHAT_API_URL
    selected_key = api_key or config.CHAT_API_KEY
    _require_config(url=selected_url, api_key=selected_key)
    providers = [(selected_url, selected_key, model or config.CHAT_API_MODEL)]
    if config.CHAT_FALLBACK_URL and config.CHAT_FALLBACK_KEY:
        providers.append((
            config.CHAT_FALLBACK_URL,
            config.CHAT_FALLBACK_KEY,
            config.CHAT_FALLBACK_MODEL or model or config.CHAT_API_MODEL,
        ))

    for attempt, (target_url, target_key, target_model) in enumerate(
        providers, start=1
    ):
        emitted = False
        try:
            for delta in _stream_completion_once(
                system,
                user_message,
                max_tokens=max_tokens,
                model=target_model,
                url=target_url,
                api_key=target_key,
                reasoning_effort=reasoning_effort,
                usage_callback=usage_callback,
                attempt=attempt,
            ):
                emitted = True
                yield delta
            return
        except UpstreamServiceError:
            if emitted or attempt >= len(providers):
                raise
            log.warning(
                "Streaming provider failed before visible output — switching to %s.",
                provider_label(providers[attempt][0], "الاحتياطي"),
            )


def _post_with_retry(headers: dict, payload: dict, max_retries: int | None = None,
                     url: str | None = None,
                     usage_callback: UsageCallback | None = None) -> str:
    max_retries = max_retries or config.LLM_MAX_RETRIES
    target = url or config.CHAT_API_URL
    provider = provider_label(target, "خدمة المحادثة")
    for attempt in range(1, max_retries + 1):
        try:
            resp = _post_with_hard_deadline(
                url=target,
                headers=headers,
                json=payload,
                timeout=config.LLM_REQUEST_TIMEOUT_SECONDS,
                allow_redirects=False,
            )

            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait = min(
                    float(retry_after) if retry_after else (2 ** attempt),
                    config.LLM_MAX_RETRY_WAIT_SECONDS,
                )
                log.warning("⚠️  %s 429 (طلبات كثيرة) — محاولة %d/%d، انتظار %.1fs …",
                            provider, attempt, max_retries, wait)
                _sleep(wait)
                continue

            if resp.status_code >= 400:
                # Surface the provider's OWN reason + an actionable hint,
                # instead of a bare status code.
                raise UpstreamServiceError(
                    f"❌ {provider} رفض الطلب (HTTP {resp.status_code}): "
                    f"{error_detail(resp)}{status_hint(resp.status_code)}",
                    details={
                        "provider": provider,
                        "status": resp.status_code,
                        "category": "http_status",
                    },
                )

            response_payload = resp.json()
            choice = response_payload["choices"][0]
            content = (choice.get("message") or {}).get("content")
            truncated = choice.get("finish_reason") == "length"
            _emit_usage(
                usage_callback,
                response_payload,
                provider=provider,
                model=str(payload.get("model") or ""),
                attempt=attempt,
                finish_reason=choice.get("finish_reason"),
            )
            if content and not truncated:
                return content.strip()

            # finish_reason == "length" مع محتوى موجود = إجابة مبتورة تنقطع
            # منتصف كلمة (وصلت الطلابَ فعلاً هكذا) — أعد المحاولة بميزانية
            # أكبر بدل تسليم نص ناقص. ومع محتوى فارغ = التفكير الخفي التهم
            # الميزانية كلها؛ نفس العلاج.
            if truncated and attempt < max_retries:
                payload = {**payload, "max_tokens": payload.get("max_tokens", 450) * 2}
                continue
            if content:
                # مبتورة لكن نفدت المحاولات. كانت تُسلَّم بلا أي علامة،
                # فيصل الطالبَ نصٌّ ينقطع في منتصف جملة ويُسجَّل «موثقاً».
                # العلامة تسري إلى retrieval_metadata و turn_status.
                log.warning(
                    "⚠️ %s سلّم إجابة مبتورة (finish_reason=length) بعد %d "
                    "محاولات — max_tokens=%s.",
                    provider, max_retries, payload.get("max_tokens"),
                )
                _emit_usage(
                    usage_callback,
                    {},
                    provider=provider,
                    model=str(payload.get("model") or ""),
                    attempt=attempt,
                    finish_reason="length_exhausted",
                )
                return content.strip()
            raise UpstreamServiceError(
                f"❌ {provider} لم يُرجع نصاً للإجابة (استُهلكت ميزانية التوليد على التفكير) "
                "— جرّب صياغة أبسط أو أقصر للسؤال.",
                details={
                    "provider": provider,
                    "category": "reasoning_budget_exhausted",
                },
            )

        except requests.exceptions.ConnectionError:
            raise UpstreamServiceError(
                f"❌ تعذّر الاتصال بـ {provider} — تحقّق من الاتصال بالإنترنت ومن CHAT_API_URL في .env.",
                details={
                    "provider": provider,
                    "category": "connection_error",
                },
            )
        except requests.exceptions.Timeout:
            if attempt < max_retries:
                wait = min(2 ** attempt, config.LLM_MAX_RETRY_WAIT_SECONDS)
                log.warning("⏱️  %s Timeout — محاولة %d/%d، انتظار %ds …",
                            provider, attempt, max_retries, wait)
                _sleep(wait)
                continue
            raise UpstreamServiceError(
                f"❌ {provider} استغرق وقتاً طويلاً ولم يستجب — حاول مرة أخرى.",
                details={"provider": provider, "category": "timeout"},
            )
        except _HardRequestDeadlineExceeded:
            # A DNS/total-wall-clock hang is unlikely to heal through another
            # immediate attempt and would leave another worker behind.
            raise UpstreamServiceError(
                f"❌ {provider} تجاوز المهلة الكلية للاتصال — حاول مرة أخرى.",
                details={"provider": provider, "category": "hard_deadline"},
            )
        except ChatbotError:
            raise  # our own already-clean domain errors — don't re-wrap
        except Exception as exc:
            raise UpstreamServiceError(
                f"❌ خطأ غير متوقّع أثناء مخاطبة {provider}: {exc}",
                details={
                    "provider": provider,
                    "category": "unexpected_exception",
                },
            )

    raise UpstreamServiceError(
        f"❌ {provider}: تجاوزنا حدّ الطلبات المسموح (429) بعد {max_retries} محاولات. "
        "انتظر لحظات أو تحقّق من خطة/رصيد مزوّد المحادثة.",
        details={
            "provider": provider,
            "status": 429,
            "category": "rate_limit_exhausted",
        },
    )
