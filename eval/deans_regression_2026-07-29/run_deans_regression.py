# -*- coding: utf-8 -*-
"""Deans & official-email regression — runs through the production chat path.

Judging is automatic and therefore honest about what it can prove:

  * ``expected_person``  — the person's name must appear (matched on
    normalized Arabic, first two name parts, so «أنور إبراهيم محمد الشيخ
    خليل» passes when the answer says «أنور إبراهيم الشيخ خليل»).
  * ``expected_email``   — the exact address must appear.
  * ``forbidden_substrings`` — must NOT appear (honesty traps: a faculty that
    does not exist, or personal data that is not published).

A case with none of the three is reported as ``manual`` and printed for a
human read instead of being silently counted as a pass.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")
logging.getLogger().setLevel(logging.WARNING)

from app import file_catalog                      # noqa: E402
from app.chatbot import IUGChatbot                # noqa: E402
from app.rbac import Principal                    # noqa: E402
from app.sessions import SessionStore             # noqa: E402
from app.text_norm import normalize_arabic        # noqa: E402
from eval.iug_rag_240.run_iug_rag_240 import (    # noqa: E402
    execute_case,
    load_completed,
)


def _name_parts(value: str) -> list[str]:
    """First two meaningful parts of an Arabic full name."""
    parts = [p for p in normalize_arabic(str(value)).split() if len(p) > 2]
    return parts[:2]


def judge(case: dict[str, Any], answer: str) -> tuple[str, str]:
    """Return (verdict, reason) — verdict ∈ pass | fail | manual."""
    norm_answer = normalize_arabic(answer or "")
    reasons: list[str] = []

    forbidden = [
        value for value in case.get("forbidden_substrings", [])
        if normalize_arabic(value) in norm_answer
    ]
    if forbidden:
        return "fail", "ورد المحظور: " + "، ".join(forbidden)

    checked = False
    person = case.get("expected_person")
    if person:
        checked = True
        # An "أ/ب" alternative in the source counts as satisfied by either.
        candidates = [part.strip() for part in str(person).split("/") if part.strip()]
        if not any(
            all(token in norm_answer for token in _name_parts(candidate))
            for candidate in candidates
        ):
            reasons.append(f"لم يرد الاسم: {person}")

    email = case.get("expected_email")
    if email:
        checked = True
        if email.lower() not in (answer or "").lower():
            reasons.append(f"لم يرد البريد: {email}")

    if not checked:
        return "manual", "يحتاج قراءة بشرية (قائمة/صدق)"
    return ("fail", "؛ ".join(reasons)) if reasons else ("pass", "")


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=here / "deans_questions.json")
    parser.add_argument("--output-dir", type=Path, default=here / "run_local")
    parser.add_argument("--rerun-id", action="append", default=[])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    suite = json.loads(args.questions.read_text(encoding="utf-8"))
    cases = suite["cases"]
    rerun = set(args.rerun_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = args.output_dir / "responses.jsonl"
    done = load_completed(responses_path)

    print("تهيئة البوت والفهارس…", flush=True)
    bot = IUGChatbot(sessions=SessionStore())
    bot.initialize()
    available = {item["collection"] for item in bot.get_uploaded_files_list()}
    allowed = file_catalog.allowed_collections(Principal.guest(), available)
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps({
            "started_at": datetime.now(timezone.utc).isoformat(),
            "suite_id": suite["suite_id"],
            "case_count": len(cases),
            "readiness": bot.readiness(),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    executed = 0
    with responses_path.open("a", encoding="utf-8", buffering=1) as output:
        for number, case in enumerate(cases, 1):
            qid = case["id"]
            if rerun and qid not in rerun:
                continue
            if qid in done and qid not in rerun:
                continue
            if args.limit is not None and executed >= args.limit:
                break
            row = execute_case(bot, {
                "qid": qid,
                "title": case.get("kind", ""),
                "difficulty": case.get("kind", ""),
                "role": "زائر",
                "context_mode": "مستقل",
                "question": case["question"],
                "context_fixture": {"setup_turns": [], "intentional_empty_context": True},
            }, allowed)
            verdict, reason = (
                ("error", str(row["error"])) if row["error"]
                else judge(case, row.get("answer", ""))
            )
            row["verdict"] = verdict
            row["verdict_reason"] = reason
            row["expected"] = {
                key: case[key] for key in
                ("expected_person", "expected_email", "forbidden_substrings")
                if key in case
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            executed += 1
            mark = {"pass": "✅", "fail": "❌", "manual": "👁", "error": "💥"}[verdict]
            print(
                f"{number:02d}/{len(cases)} {qid} {mark} "
                f"{row['latency_ms'] / 1000:.1f}s {reason[:70]}",
                flush=True,
            )

    rows = [json.loads(line) for line in responses_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.get("verdict", "?")] = counts.get(row.get("verdict", "?"), 0) + 1
    print("\nالخلاصة: " + " | ".join(f"{k}={v}" for k, v in sorted(counts.items())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
