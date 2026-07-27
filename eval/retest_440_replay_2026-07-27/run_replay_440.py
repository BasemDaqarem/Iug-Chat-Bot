# -*- coding: utf-8 -*-
"""Replay the 440-question benchmark from the recorded 2026-07-21 run.

The original source DOCX is not on this machine; the prior run's
``after_results.jsonl`` preserves every question, its scenario, turn order and
the exact ``client_history_snapshot`` it was asked with — which makes a
deterministic replay possible without re-deriving scenario state.

Each replayed row captures the full production metadata (retrieval metadata,
timing_breakdown, and error.details.timing_breakdown on rejections) as
required by the rag-failure-triage skill.

Usage:
    python run_replay_440.py --start Q001 --count 50 --output-dir batch_01
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")
logging.getLogger().setLevel(logging.WARNING)

from app import file_catalog, retrieval  # noqa: E402
from app.chatbot import IUGChatbot  # noqa: E402
from app.rbac import Principal  # noqa: E402
from app.sessions import SessionStore  # noqa: E402

SOURCE = (
    ROOT
    / "eval"
    / "retest_440_adaptive_rag_v2_2026-07-21"
    / "after_results.jsonl"
)


def load_cases() -> list[dict]:
    cases = []
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cases.append({
            "qid": row["qid"],
            "scenario_id": row.get("scenario_id"),
            "scenario_title": row.get("scenario_title"),
            "difficulty": row.get("difficulty"),
            "question": row["question"],
            "client_history_snapshot": row.get("client_history_snapshot") or [],
        })
    by_qid = {case["qid"]: case for case in cases}
    ordered = sorted(by_qid.values(), key=lambda c: c["qid"])
    if len(ordered) != len(cases):
        print(f"تحذير: {len(cases) - len(ordered)} صفاً مكرراً أُسقط.", flush=True)
    return ordered


def as_client_history(snapshot: list) -> list[dict] | None:
    turns = []
    for turn in snapshot[-5:]:
        user = str(turn.get("user") or turn.get("question") or "").strip()
        assistant = str(
            turn.get("assistant") or turn.get("answer") or ""
        ).strip()
        if user:
            turns.append({
                "user": user,
                "assistant": assistant,
                "at": time.time(),
            })
    return turns or None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="Q001")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    out_dir = args.output_dir
    if not out_dir.is_absolute():
        out_dir = here / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = out_dir / "responses.jsonl"
    done = set()
    if responses_path.exists():
        for line in responses_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["qid"])

    cases = load_cases()
    start_index = next(
        (i for i, c in enumerate(cases) if c["qid"] >= args.start), 0
    )
    batch = cases[start_index: start_index + args.count]

    print("تهيئة البوت المحلي والفهارس…", flush=True)
    bot = IUGChatbot(sessions=SessionStore())
    bot.initialize()
    available = {item["collection"] for item in bot.get_uploaded_files_list()}
    allowed = file_catalog.allowed_collections(Principal.guest(), available)
    (out_dir / "run_metadata.json").write_text(
        json.dumps({
            "started_at": datetime.now(timezone.utc).isoformat(),
            "source": str(SOURCE),
            "start": args.start,
            "count": len(batch),
            "readiness": bot.readiness(),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"جاهز: {len(allowed)} مجموعة؛ دفعة {len(batch)} سؤالاً من {args.start}.", flush=True)

    executed = 0
    with responses_path.open("a", encoding="utf-8", buffering=1) as output:
        for case in batch:
            if case["qid"] in done:
                continue
            principal = Principal.guest(f"guest:replay440:{case['qid']}:{uuid4().hex}")
            history = as_client_history(case["client_history_snapshot"])
            token = retrieval.begin_trace()
            started = time.perf_counter()
            result, error = None, None
            try:
                result = bot.chat_as_principal(
                    case["question"],
                    principal,
                    allowed_collections=allowed,
                    client_history=history,
                )
                if not str(result.get("answer", "")).strip():
                    raise ValueError("Empty answer")
            except Exception as exc:
                error = {"type": type(exc).__name__, "message": str(exc)}
                details = getattr(exc, "details", None)
                if isinstance(details, dict) and details:
                    error["details"] = details
            finally:
                trace = retrieval.end_trace(token)
            result = result or {}
            output.write(json.dumps({
                **{k: case[k] for k in (
                    "qid", "scenario_id", "scenario_title", "difficulty",
                    "question",
                )},
                "history_turns": len(case["client_history_snapshot"]),
                "answer": result.get("answer", ""),
                "source": result.get("source", ""),
                "top_chunks": result.get("top_chunks", []),
                "retrieval_metadata": result.get("retrieval_metadata", {}),
                "retrieval_trace": trace,
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "error": error,
            }, ensure_ascii=False) + "\n")
            executed += 1
            state = "ERROR" if error else "OK"
            print(
                f"{case['qid']} {state} {round((time.perf_counter() - started), 2)}s",
                flush=True,
            )
    print(f"اكتملت الدفعة: {executed} سؤالاً.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
