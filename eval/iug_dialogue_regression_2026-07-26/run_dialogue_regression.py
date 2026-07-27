# -*- coding: utf-8 -*-
"""Run the focused dialogue and new-admissions regression suite."""

from __future__ import annotations

import argparse
import json
import logging
import re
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

from app import file_catalog  # noqa: E402
from app.chatbot import IUGChatbot  # noqa: E402
from app.rbac import Principal  # noqa: E402
from app.sessions import SessionStore  # noqa: E402
from eval.iug_rag_240.run_iug_rag_240 import (  # noqa: E402
    execute_case,
    load_completed,
    load_context_fixtures,
)


CASE_RE = re.compile(r"^### (?P<qid>T\d{3}) — (?P<title>.+)$", re.MULTILINE)
FIELD_RE = re.compile(r"^- \*\*(?P<name>[^*]+):\*\* (?P<value>.+)$", re.MULTILINE)


def parse_cases(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    matches = list(CASE_RE.finditer(text))
    cases: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        fields = {
            item.group("name"): item.group("value")
            for item in FIELD_RE.finditer(text[match.end():end])
        }
        if fields.get("السؤال"):
            cases.append(
                {
                    "qid": match.group("qid"),
                    "title": match.group("title"),
                    "difficulty": fields.get("الصعوبة", ""),
                    "role": fields.get("الدور", "زائر"),
                    "context_mode": fields.get("وضع السياق", "مستقل"),
                    "question": fields["السؤال"],
                }
            )
    # The suite grows over time; require a contiguous ordered T-range starting
    # at T001 instead of a hardcoded count, so additions stay append-only and
    # a gap or reordering still fails loudly.
    expected = [f"T{number:03d}" for number in range(1, len(cases) + 1)]
    if not cases or [case["qid"] for case in cases] != expected:
        raise ValueError(
            f"Expected contiguous T001..T{len(cases):03d}; found "
            + ", ".join(case["qid"] for case in cases[:5])
            + "…"
        )
    return cases


def attach_fixtures(
    cases: list[dict[str, Any]], fixtures: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    known = {case["qid"] for case in cases}
    unknown = sorted(set(fixtures) - known)
    if unknown:
        raise ValueError("Fixtures reference unknown QIDs: " + ", ".join(unknown))
    for case in cases:
        fixture = fixtures.get(case["qid"])
        follows_context = case["context_mode"] == "تابع"
        if follows_context and not (fixture and fixture.get("setup_turns")):
            raise ValueError(f"{case['qid']}: follow-up case has no setup_turns")
        case["context_fixture"] = fixture or {
            "setup_turns": [],
            "intentional_empty_context": True,
        }
    return cases


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions",
        type=Path,
        default=here / "أسئلة_اختبار_السياق_والتسجيل_فقط.md",
    )
    parser.add_argument("--fixtures", type=Path, default=here / "context_fixtures.json")
    parser.add_argument("--output-dir", type=Path, default=here / "run_local")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-qid")
    parser.add_argument("--rerun-qid", action="append", default=[])
    args = parser.parse_args()

    cases = attach_fixtures(
        parse_cases(args.questions), load_context_fixtures(args.fixtures)
    )
    total = len(cases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = args.output_dir / "responses.jsonl"
    done = load_completed(responses_path)
    rerun = set(args.rerun_qid)
    unknown = sorted(rerun - {case["qid"] for case in cases})
    if unknown:
        raise ValueError("Unknown --rerun-qid values: " + ", ".join(unknown))

    print("تهيئة البوت المحلي والفهارس…", flush=True)
    bot = IUGChatbot(sessions=SessionStore())
    bot.initialize()
    available = {item["collection"] for item in bot.get_uploaded_files_list()}
    allowed = file_catalog.allowed_collections(Principal.guest(), available)
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "questions_file": str(args.questions),
                "context_fixtures_file": str(args.fixtures),
                "case_count": len(cases),
                "readiness": bot.readiness(),
                "public_collection_count": len(allowed),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"جاهز: {len(allowed)} مجموعة عامة؛ المكتمل سابقاً "
        f"{len(done)}/{total}.",
        flush=True,
    )

    running = args.start_qid is None
    executed = 0
    with responses_path.open("a", encoding="utf-8", buffering=1) as output:
        for number, case in enumerate(cases, 1):
            if rerun and case["qid"] not in rerun:
                continue
            if not running:
                running = case["qid"] == args.start_qid
                if not running:
                    continue
            if case["qid"] in done and case["qid"] not in rerun:
                continue
            if args.limit is not None and executed >= args.limit:
                break
            row = execute_case(bot, case, allowed)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            executed += 1
            state = "ERROR" if row["error"] else "OK"
            print(
                f"{number:02d}/{total} {case['qid']} {state} "
                f"{row['latency_ms'] / 1000:.2f}s",
                flush=True,
            )
    print(
        f"اكتمل: {len(load_completed(responses_path))}/{total} إجابة ناجحة.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
