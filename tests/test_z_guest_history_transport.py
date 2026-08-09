import subprocess
import sys
import textwrap


def test_guest_can_replay_a_complete_long_list_without_expanding_model_context():
    script = textwrap.dedent(
        """
        from app.api.schemas import (
            GuestTurn,
            StudentChatRequest,
            guest_history_for_prompt,
        )

        prior_answer = "قائمة موثقة\\n" + ("تخصص هندسي، " * 700)
        request = StudentChatRequest(
            question="كم عددهم؟",
            history=[{
                "user": "معدلي 75 وفرعي علمي، شو التخصصات المناسبة؟",
                "assistant": prior_answer,
            }],
        )

        [turn] = request.history
        assert len(turn.assistant) > 6000
        assert isinstance(turn, GuestTurn)
        [bounded] = guest_history_for_prompt(request.history, now=123.0)
        assert len(bounded["assistant"]) == 1200
        assert bounded["user"] == turn.user
        assert bounded["at"] == 123.0
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_guest_route_keeps_one_conversation_namespace_and_marks_first_turn_guest():
    script = textwrap.dedent(
        """
        import importlib

        from app.api.schemas import StudentChatRequest

        chat_router = importlib.import_module("app.api.routers.chat")
        captured = {}

        class FakeBot:
            def get_uploaded_files_list(self):
                return [{"collection": "academic_programs"}]

            def chat_as_principal(
                self, question, principal, *, allowed_collections,
                client_history,
            ):
                captured.update(
                    question=question,
                    subject=principal.subject,
                    role=principal.role.value,
                    allowed=allowed_collections,
                    client_history=client_history,
                )
                return {"answer": "ok"}

        chat_router.file_catalog.allowed_collections = (
            lambda principal, available: set(available)
        )
        conversation_id = "12345678-1234-4234-8234-123456789abc"
        response = chat_router.chat_guest(
            StudentChatRequest(
                question="ما البرامج المناسبة؟",
                history=[],
                conversation_id=conversation_id,
            ),
            FakeBot(),
        )

        assert response.conversation_id == conversation_id
        assert captured["subject"] == f"guest-chain:{conversation_id}"
        assert captured["role"] == "guest"
        assert captured["client_history"] == []
        assert captured["allowed"] == {"academic_programs"}

        generated = chat_router.chat_guest(
            StudentChatRequest(question="سؤال أول"), FakeBot()
        )
        assert generated.conversation_id
        assert len(generated.conversation_id) >= 16
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
