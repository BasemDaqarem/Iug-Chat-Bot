# -*- coding: utf-8 -*-
"""Stability probe: run the first N dialogue-regression cases R times each
inside ONE warm process, mirroring how the production server answers repeat
questions. Every attempt is a full production-path execution with complete
metadata, tagged with its round number so attempts can be diffed.

Usage:
    python run_stability_probe.py --cases 10 --rounds 3 \
        --output-dir run_stability_baseline
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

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
    load_context_fixtures,
)


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions",
        type=Path,
        default=here / "أسئلة_اختبار_السياق_والتسجيل_فقط.md",
    )
    parser.add_argument("--fixtures", type=Path, default=here / "context_fixtures.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--qid", action="append", default=[],
                        help="Probe only these QIDs (overrides --cases).")
    args = parser.parse_args()

    # Local import so the probe reuses the exact production parser.
    from run_dialogue_regression import attach_fixtures, parse_cases

    cases = attach_fixtures(
        parse_cases(args.questions), load_context_fixtures(args.fixtures)
    )
    if args.qid:
        wanted = set(args.qid)
        cases = [case for case in cases if case["qid"] in wanted]
    else:
        cases = cases[: args.cases]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = args.output_dir / "responses.jsonl"

    print("تهيئة البوت المحلي والفهارس…", flush=True)
    bot = IUGChatbot(sessions=SessionStore())
    bot.initialize()
    available = {item["collection"] for item in bot.get_uploaded_files_list()}
    allowed = file_catalog.allowed_collections(Principal.guest(), available)
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "kind": "stability_probe",
                "case_count": len(cases),
                "rounds": args.rounds,
                "readiness": bot.readiness(),
                "public_collection_count": len(allowed),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    total = len(cases) * args.rounds
    print(f"جاهز: {len(allowed)} مجموعة عامة؛ {len(cases)} حالة × {args.rounds} جولات.", flush=True)

    done = 0
    with responses_path.open("a", encoding="utf-8", buffering=1) as output:
        for round_number in range(1, args.rounds + 1):
            for case in cases:
                row = execute_case(bot, dict(case), allowed)
                row["round"] = round_number
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                done += 1
                state = "ERROR" if row["error"] else "OK"
                print(
                    f"{done:03d}/{total} r{round_number} {case['qid']} {state} "
                    f"{row['latency_ms'] / 1000:.2f}s",
                    flush=True,
                )
    print("اكتمل المسبار.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
