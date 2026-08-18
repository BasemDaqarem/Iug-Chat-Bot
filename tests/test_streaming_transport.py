import asyncio
import json
import threading

import pytest

from app import llm
from app.api.routers.chat import _answer_sse, chat_guest_stream
from app.api.schemas import StudentChatRequest
from app.chatbot import IUGChatbot
from app.rbac import Principal


class _FakeStreamingResponse:
    status_code = 200

    def __init__(self, events):
        self._events = events

    def iter_lines(self, **_kwargs):
        for event in self._events:
            yield event

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _data(payload):
    return ("data: " + json.dumps(payload, ensure_ascii=False)).encode("utf-8")


def test_provider_stream_yields_chat_completion_deltas_and_requests_usage(monkeypatch):
    events = [
        _data({"choices": [{"delta": {"content": "مر"}}]}),
        _data({"choices": [{"delta": {"content": "حباً"}}]}),
        _data({
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            },
        }),
        b"data: [DONE]",
    ]
    captured = {}

    def fake_post(**kwargs):
        captured.update(kwargs)
        return _FakeStreamingResponse(events)

    monkeypatch.setattr(llm, "_post_with_hard_deadline", fake_post)
    usage = []

    result = list(llm.stream_completion(
        "system",
        "question",
        url="https://provider.invalid/chat/completions",
        api_key="test-key",
        model="test-model",
        usage_callback=usage.append,
    ))

    assert result == ["مر", "حباً"]
    assert captured["stream"] is True
    assert captured["json"]["stream"] is True
    assert usage[0]["completion_tokens"] == 2
    assert usage[0]["finish_reason"] == "stop"


def test_provider_stream_understands_responses_api_delta_events(monkeypatch):
    events = [
        _data({"type": "response.created"}),
        _data({"type": "response.output_text.delta", "delta": "أهلاً"}),
        _data({
            "type": "response.completed",
            "response": {"usage": {"input_tokens": 3, "output_tokens": 1}},
        }),
    ]
    monkeypatch.setattr(
        llm,
        "_post_with_hard_deadline",
        lambda **_kwargs: _FakeStreamingResponse(events),
    )

    assert list(llm.stream_completion(
        "system",
        "question",
        url="https://provider.invalid/responses",
        api_key="test-key",
    )) == ["أهلاً"]


def test_provider_stream_reports_a_length_truncated_draft(monkeypatch):
    events = [
        _data({"choices": [{"delta": {"content": "جواب مبتور"}}]}),
        _data({"choices": [{"delta": {}, "finish_reason": "length"}]}),
        b"data: [DONE]",
    ]
    monkeypatch.setattr(
        llm,
        "_post_with_hard_deadline",
        lambda **_kwargs: _FakeStreamingResponse(events),
    )

    stream = llm.stream_completion(
        "system",
        "question",
        url="https://provider.invalid/chat/completions",
        api_key="test-key",
    )
    assert next(stream) == "جواب مبتور"
    with pytest.raises(llm.StreamTruncatedError):
        next(stream)


def test_answer_stream_restarts_with_a_larger_budget_after_truncation(monkeypatch):
    bot = IUGChatbot.__new__(IUGChatbot)
    budgets = []
    visible_events = []

    def fake_stream(_system, _question, **kwargs):
        budgets.append(kwargs["max_tokens"])
        if len(budgets) == 1:
            yield "مسودة مبتورة"
            raise llm.StreamTruncatedError
        yield "الإجابة المكتملة"

    monkeypatch.setattr("app.chatbot.stream_completion", fake_stream)

    answer = bot._complete_llm(
        "system",
        "question",
        max_tokens=10,
        delta_callback=lambda delta: visible_events.append(("delta", delta)),
        reset_callback=lambda: visible_events.append(("reset", None)),
    )

    assert answer == "الإجابة المكتملة"
    assert budgets == [10, 20]
    assert visible_events == [
        ("delta", "مسودة مبتورة"),
        ("reset", None),
        ("delta", "الإجابة المكتملة"),
    ]


def test_rag_stream_releases_first_delta_before_generation_finishes(monkeypatch):
    bot = IUGChatbot.__new__(IUGChatbot)
    release = threading.Event()
    finished = threading.Event()
    captured = {}

    def fake_chat(question, session_id, **kwargs):
        captured.update(question=question, session_id=session_id, **kwargs)
        kwargs["delta_callback"]("الجزء الأول")
        assert release.wait(2)
        kwargs["delta_callback"](" ثم الثاني")
        finished.set()
        return {"answer": "الجزء الأول ثم الثاني"}

    monkeypatch.setattr(bot, "chat_with_all_files", fake_chat)
    stream = bot.stream_answer(
        "سؤال",
        Principal.guest("guest:test"),
        allowed_collections={"public"},
        client_history=[{"user": "سابق", "assistant": "جواب"}],
    )

    assert next(stream) == "الجزء الأول"
    assert not finished.is_set()
    release.set()
    assert "".join(stream) == " ثم الثاني"
    assert finished.is_set()
    assert captured["client_history"][0]["user"] == "سابق"


def test_application_sse_uses_semantic_event_lifecycle():
    frames = list(_answer_sse(
        ["أ", "ب"],
        trace_id="trace-1",
        conversation_id="conversation-1",
    ))

    assert frames[0].startswith("event: response.created\n")
    assert '"conversation_id":"conversation-1"' in frames[0]
    assert "event: response.output_text.delta\n" in frames[1]
    assert '"delta":"أ"' in frames[1]
    assert "event: response.output_text.delta\n" in frames[2]
    assert frames[-1].startswith("event: response.completed\n")


def test_completed_event_carries_the_final_postprocessed_answer(monkeypatch):
    bot = IUGChatbot.__new__(IUGChatbot)

    def fake_chat(_question, _session_id, **kwargs):
        kwargs["delta_callback"]("نص خام")
        return {"answer": "نص نهائي"}

    monkeypatch.setattr(bot, "chat_with_all_files", fake_chat)
    chunks = bot.stream_answer(
        "سؤال",
        Principal.guest("guest:test"),
        allowed_collections={"public"},
        include_final_answer=True,
    )
    frames = list(_answer_sse(chunks, trace_id="trace-1"))

    assert '"delta":"نص خام"' in frames[1]
    assert '"output_text":"نص نهائي"' in frames[-1]


def test_guest_endpoint_is_sse_and_carries_the_conversation_id():
    class FakeBot:
        @staticmethod
        def stream_answer(_question, _session_id):
            yield "جواب"

    response = chat_guest_stream(
        StudentChatRequest(
            question="سؤال",
            conversation_id="conversation-1234",
        ),
        FakeBot(),
    )

    async def collect_body():
        return [chunk async for chunk in response.body_iterator]

    frames = asyncio.run(collect_body())
    assert response.media_type == "text/event-stream"
    assert '"conversation_id":"conversation-1234"' in frames[0]
    assert '"delta":"جواب"' in frames[1]
    assert frames[-1].startswith("event: response.completed\n")
