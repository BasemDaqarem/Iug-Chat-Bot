# -*- coding: utf-8 -*-
"""Compact judging cards for a responses.jsonl run: everything a human judge
needs per case — question, full answer, verdict axes, claims, evidence
sources, and error details — without wading through raw traces."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def one_line(text: str, limit: int = 0) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text[:limit] + "…" if limit and len(text) > limit else text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--qid", action="append", default=[])
    parser.add_argument("--answer-chars", type=int, default=700)
    args = parser.parse_args()

    for line in args.responses.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if args.qid and row["qid"] not in args.qid:
            continue
        meta = row.get("retrieval_metadata") or {}
        err = row.get("error") or {}
        contract = meta.get("evidence_contract") or {}
        print("=" * 78)
        print(f"{row['qid']} — {row.get('title', '')}  [{row.get('context_mode', '')}]")
        print(f"س: {one_line(row.get('sent_question'))}")
        if row.get("setup_turns"):
            for turn in row["setup_turns"]:
                print(f"   (سياق: {one_line(turn['question'], 70)})")
        if err:
            print(f"✖ خطأ {err.get('type')}: {one_line(err.get('message'), 200)}")
            details = err.get("details") or {}
            for issue in (details.get("issues") or [])[:4]:
                print(f"   - {one_line(issue, 160)}")
            continue
        print(f"ج: {one_line(row.get('answer'), args.answer_chars)}")
        claims = [
            f"{c.get('canonical_field')}({one_line(c.get('entity'), 30)})"
            for c in (meta.get("claim_plan") or [])
        ]
        sources = []
        for chunk in row.get("top_chunks") or []:
            m = re.match(r"\[ملف: ([^\]]+)\]", chunk)
            src = m.group(1) if m else "?"
            if src not in sources:
                sources.append(src)
        print(
            f"· status={meta.get('turn_status')} verify={meta.get('verification_outcome')} "
            f"gen={meta.get('generation_outcome')} llm={meta.get('llm_call_count')} "
            f"chunks={meta.get('context_chunk_count')} {row.get('latency_ms', 0) / 1000:.1f}s"
        )
        print(f"· claims: {', '.join(claims) if claims else '-'}")
        if contract.get("missing_fields"):
            print(f"· ناقص: {contract['missing_fields']}")
        print(f"· مصادر: {', '.join(sources[:6])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
