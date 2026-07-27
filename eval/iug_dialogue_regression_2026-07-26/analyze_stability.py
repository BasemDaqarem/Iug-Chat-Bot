# -*- coding: utf-8 -*-
"""Diff the attempts of a stability-probe run per question.

For each qid, compares across rounds: final outcome, answer presence and
digest, retrieval queries, retrieved chunk identities and order, cache hits,
rerank status, planner/verifier decisions, LLM call counts, and timing —
the exact axes of the instability decision tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def norm_answer(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def digest(text: str) -> str:
    return hashlib.sha256(norm_answer(text).encode("utf-8")).hexdigest()[:10]


def chunk_ids(row: dict) -> list[str]:
    meta = row.get("retrieval_metadata") or {}
    cand = meta.get("candidate_metadata") or []
    ids = [str(item.get("chunk_id") or item.get("id") or "?") for item in cand]
    if ids:
        return ids
    return [
        hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:8]
        for chunk in (row.get("top_chunks") or [])
    ]


def signature(row: dict) -> dict:
    meta = row.get("retrieval_metadata") or {}
    verifier = meta.get("semantic_verifier") or {}
    planner = meta.get("semantic_planner") or {}
    err = row.get("error") or {}
    plan = meta.get("query_plan") or {}
    return {
        "outcome": "ERROR:" + err.get("type", "") if err else "OK",
        "error_msg": (err.get("message") or "")[:120],
        "turn_status": meta.get("turn_status"),
        "verification": meta.get("verification_outcome"),
        "generation_outcome": meta.get("generation_outcome"),
        "answer_digest": digest(row.get("answer", "")) if row.get("answer") else "-",
        "answer_head": norm_answer(row.get("answer", ""))[:160],
        "base_query": meta.get("base_query"),
        "search_query": meta.get("search_query"),
        "standalone": plan.get("standalone_query"),
        "claims": [
            (c.get("canonical_field"), c.get("entity"))
            for c in (meta.get("claim_plan") or [])
        ],
        "chunks": chunk_ids(row),
        "chunk_count": meta.get("context_chunk_count"),
        "cache_hit": meta.get("cache_hit"),
        "retrieval_cache_hit": meta.get("retrieval_cache_hit"),
        "rerank": meta.get("rerank_status"),
        "planner_status": planner.get("status"),
        "planner_decision": planner.get("decision"),
        "verifier_status": verifier.get("status"),
        "verifier_decision": verifier.get("decision"),
        "llm_calls": meta.get("llm_call_count"),
        "generations": meta.get("llm_generation_count"),
        "check_issues": meta.get("answer_check_issues") or [],
        "post_retry_issues": meta.get("answer_check_post_retry_issues") or [],
        "latency_s": round((row.get("latency_ms") or 0) / 1000, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--qid", action="append", default=[])
    args = parser.parse_args()

    rows = defaultdict(list)
    for line in args.responses.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["qid"]].append(row)

    for qid in sorted(rows):
        if args.qid and qid not in args.qid:
            continue
        attempts = rows[qid]
        sigs = [signature(row) for row in attempts]
        outcomes = {s["outcome"] for s in sigs}
        digests = {s["answer_digest"] for s in sigs}
        chunk_sets = {tuple(s["chunks"]) for s in sigs}
        statuses = {str(s["turn_status"]) for s in sigs}
        stable_outcome = len(outcomes) == 1 and len(statuses) == 1
        stable_chunks = len(chunk_sets) == 1
        stable_text = len(digests) == 1
        flag = "STABLE" if (stable_outcome and stable_chunks) else "UNSTABLE"
        print("=" * 78)
        print(f"{qid}  [{flag}]  نص ثابت: {stable_text} · مقاطع ثابتة: {stable_chunks} · حكم ثابت: {stable_outcome}")
        print(f"  السؤال: {attempts[0].get('sent_question', '')[:100]}")
        for n, s in enumerate(sigs, 1):
            print(
                f"  ─ محاولة {n}: {s['outcome']} status={s['turn_status']} "
                f"verify={s['verification']} gen={s['generation_outcome']} "
                f"llm={s['llm_calls']} chunks={s['chunk_count']} "
                f"rerank={s['rerank']} cache={s['cache_hit']}/{s['retrieval_cache_hit']} "
                f"{s['latency_s']}s"
            )
            if s["error_msg"]:
                print(f"      خطأ: {s['error_msg']}")
            if s["answer_head"]:
                print(f"      جواب[{s['answer_digest']}]: {s['answer_head']}")
            if s["check_issues"]:
                print(f"      فاحص أولي: {s['check_issues'][:2]}")
            if s["post_retry_issues"]:
                print(f"      فاحص نهائي: {s['post_retry_issues'][:2]}")
        base = sigs[0]
        for n, s in enumerate(sigs[1:], 2):
            diffs = []
            for key in ("standalone", "search_query", "claims"):
                if s[key] != base[key]:
                    diffs.append(f"{key}: {base[key]!r} → {s[key]!r}")
            if tuple(s["chunks"]) != tuple(base["chunks"]):
                only_base = [c for c in base["chunks"] if c not in s["chunks"]]
                only_this = [c for c in s["chunks"] if c not in base["chunks"]]
                diffs.append(
                    f"chunks: فقط في م1={only_base[:4]} فقط في م{n}={only_this[:4]}"
                )
            if diffs:
                print(f"  ⚡ فروق م1↔م{n}:")
                for d in diffs:
                    print(f"      {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
