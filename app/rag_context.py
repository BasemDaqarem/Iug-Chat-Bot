"""Claim-aware context projection for the Answer LLM.

This layer receives already-selected evidence. It only orders whole evidence
units and enforces the configured character budget; it never searches,
changes a QueryPlan, or validates the generated answer.
"""

from __future__ import annotations

import hashlib


def pack_claim_context(
    chunks: list[str],
    authoritative: list[str],
    claim_coverage: dict,
    *,
    max_chars: int,
) -> list[str]:
    """Pack whole evidence units, prioritizing every claim before filler."""
    if max_chars <= 0:
        return list(dict.fromkeys(chunks))
    wanted_ids: list[str] = []
    for coverage in claim_coverage.values():
        if not isinstance(coverage, dict):
            continue
        for evidence_id in coverage.get("evidence_ids") or []:
            evidence_id = str(evidence_id)
            if evidence_id not in wanted_ids:
                wanted_ids.append(evidence_id)
    by_id = {
        hashlib.sha256(chunk.encode("utf-8")).hexdigest(): chunk
        for chunk in chunks
    }
    ordered = list(dict.fromkeys([
        *authoritative,
        *(by_id[evidence_id] for evidence_id in wanted_ids if evidence_id in by_id),
        *chunks,
    ]))
    result: list[str] = []
    used = 0
    for chunk in ordered:
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            if not result:
                lines = []
                for line in chunk.splitlines():
                    if lines and len("\n".join([*lines, line])) > remaining:
                        break
                    lines.append(line[:remaining])
                if lines:
                    result.append("\n".join(lines))
                break
            # A smaller evidence unit for another claim may still fit.
            continue
        result.append(chunk)
        used += len(chunk) + 7
    return result


__all__ = ["pack_claim_context"]
