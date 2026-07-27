# -*- coding: utf-8 -*-
"""Flag replay rows that need manual judging, so human attention goes to the
suspicious minority instead of reading all ~50 answers per batch.

Flags: hard errors, absence/denial answers, empty evidence, rejected repairs,
clarification requests, live-policy caveats, and slow outliers. Everything
else is listed one-line for quick scan.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

_DENIAL_RE = re.compile(
    "|".join([
        "غير موثق", "غير وارد", "لا يوجد", "لا توجد", "غير مذكور",
        "غير متوفر", "لم أجد", "لا يمكن تأكيد", "لا تحتوي", "غير موجود",
    ])
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--slow-ms", type=int, default=20000)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.responses.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    flagged, clean = [], []
    for row in rows:
        meta = row.get("retrieval_metadata") or {}
        answer = str(row.get("answer") or "")
        reasons = []
        if row.get("error"):
            reasons.append("ERROR:" + row["error"].get("type", ""))
        if _DENIAL_RE.search(answer):
            reasons.append("denial")
        if meta.get("turn_status") in (
            "insufficient_evidence", "retrieval_failure",
        ):
            reasons.append(str(meta.get("turn_status")))
        if meta.get("turn_status") == "needs_clarification":
            reasons.append("clarify")
        if meta.get("generation_outcome") in (
            "conservative_partial", "safe_llm_fallback",
        ):
            reasons.append(str(meta.get("generation_outcome")))
        if (row.get("latency_ms") or 0) >= args.slow_ms:
            reasons.append(f"slow:{row['latency_ms']}ms")
        if not row.get("top_chunks") and not row.get("error"):
            reasons.append("no_evidence")
        target = flagged if reasons else clean
        target.append((row, reasons))

    print(f"المجموع: {len(rows)} · مُعلَّم: {len(flagged)} · نظيف: {len(clean)}\n")
    print("=" * 78)
    print("### المُعلَّمة (تحتاج تحكيماً)")
    for row, reasons in flagged:
        meta = row.get("retrieval_metadata") or {}
        print("-" * 78)
        print(f"{row['qid']} [{','.join(reasons)}] ({row.get('scenario_id')} د{row.get('history_turns')})")
        print(f"  س: {row['question'][:110]}")
        if row.get("error"):
            print(f"  خطأ: {row['error'].get('message', '')[:130]}")
            issues = (row["error"].get("details") or {}).get("issues") or []
            for issue in issues[:2]:
                print(f"    · {str(issue)[:120]}")
        else:
            print(f"  ج: {str(row.get('answer'))[:200]}")
        print(
            f"  status={meta.get('turn_status')} gen={meta.get('generation_outcome')} "
            f"llm={meta.get('llm_call_count')} chunks={meta.get('context_chunk_count')} "
            f"{round((row.get('latency_ms') or 0)/1000,1)}s"
        )
    print()
    print("### النظيفة (سطر لكل جواب — مسح سريع)")
    for row, _ in clean:
        print(f"{row['qid']}  {row['question'][:60]}  ←  {str(row.get('answer'))[:90]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
