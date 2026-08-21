import pytest

from app import llm
from app.errors import UpstreamServiceError


class _Response:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = {}

    def json(self):
        return self._payload


def test_empty_reasoning_response_has_stable_safe_category(monkeypatch):
    response = _Response(200, {
        "choices": [{
            "message": {"content": None},
            "finish_reason": "stop",
        }],
    })
    monkeypatch.setattr(llm, "_post_with_hard_deadline", lambda **_: response)

    with pytest.raises(UpstreamServiceError) as captured:
        llm._post_with_retry(
            {}, {"model": "planner", "max_tokens": 1400}, max_retries=1
        )

    assert captured.value.details["category"] == "reasoning_budget_exhausted"
    assert "message" not in captured.value.details


def test_rate_limit_exhaustion_has_status_and_safe_category(monkeypatch):
    response = _Response(429)
    monkeypatch.setattr(llm, "_post_with_hard_deadline", lambda **_: response)
    monkeypatch.setattr(llm, "_sleep", lambda _: None)

    with pytest.raises(UpstreamServiceError) as captured:
        llm._post_with_retry({}, {"model": "planner"}, max_retries=1)

    assert captured.value.details == {
        "provider": captured.value.details["provider"],
        "status": 429,
        "category": "rate_limit_exhausted",
    }
