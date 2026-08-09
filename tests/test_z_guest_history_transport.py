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
