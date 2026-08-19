"""Claim-aware context projection for the Answer LLM.

This layer receives already-selected evidence. It only orders whole evidence
units and enforces the configured character budget; it never searches,
changes a QueryPlan, or validates the generated answer.
"""

from __future__ import annotations

import hashlib

from app import config


def _truncate_to_lines(chunk: str, allowance: int) -> str:
    """أكبر بادئة من الوحدة تنتهي عند حدّ سطر ضمن المسموح.

    القصّ على حدود الأسطر يحافظ على ترويسة `[ملف: …]` وعلى أزواج
    `مفتاح: قيمة` كاملة، فلا يصل الموديل نصفُ قيمة يقرأها رقماً آخر.
    """
    lines: list[str] = []
    for line in chunk.splitlines():
        candidate = "\n".join([*lines, line])
        if lines and len(candidate) > allowance:
            break
        lines.append(line[:allowance])
    return "\n".join(lines)


def pack_claim_context(
    chunks: list[str],
    authoritative: list[str],
    claim_coverage: dict,
    *,
    max_chars: int,
) -> list[str]:
    """Pack whole evidence units, prioritizing every claim before filler.

    التعبئة عادلة: لا يُسمح لوحدة واحدة بابتلاع الميزانية كلها ما دامت
    وحدات أخرى تنتظر (``CONTEXT_UNIT_MAX_SHARE``)، والوحدة التي لا تتسع
    لا تُنهي التعبئة بل تُتخطّى فقد تتسع وحدة أصغر بعدها. كانت الحالتان
    معاً تُخرجان مقطعاً واحداً مقصوصاً من 15–26 مرشحاً مسترجعاً.
    """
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
    share = max(0.0, min(1.0, config.CONTEXT_UNIT_MAX_SHARE))
    min_unit = max(1, config.CONTEXT_UNIT_MIN_CHARS)
    unit_cap = int(max_chars * share) if share else 0
    # وحدة موثوقة **وحيدة** تُعفى من السقف ما دام أخذُها كاملةً يُبقي
    # مساحة صالحة لغيرها: سجل دقيق واحد (خطة دراسية ورابطها في آخره)
    # يجب أن يصل كاملاً لا مقصوصاً قبل قيمته. أما وحدة وحيدة تلتهم
    # الميزانية كلها فهي بالضبط الكتلة المدموجة التي كانت تُفرغ السياق
    # مما بعدها — تلك تخضع للسقف.
    authoritative_set = set(authoritative)
    authoritative_units = [
        unit for unit in ordered if unit in authoritative_set
    ]
    exempt = None
    if len(authoritative_units) == 1:
        only = authoritative_units[0]
        if len(only) + 7 <= max_chars - min_unit:
            exempt = only

    result: list[str] = []
    used = 0
    truncated_units = 0
    dropped_units = 0
    dropped_chars = 0
    for position, chunk in enumerate(ordered):
        remaining = max_chars - used
        if remaining <= 0:
            dropped_units += 1
            dropped_chars += len(chunk)
            continue
        others_waiting = position + 1 < len(ordered)
        allowance = remaining
        if unit_cap and others_waiting and chunk is not exempt:
            allowance = min(remaining, max(unit_cap, min_unit))
        if len(chunk) <= allowance:
            result.append(chunk)
            used += len(chunk) + 7
            continue
        # لا تتسع كاملةً: اقصصها على حدّ سطر إن بقي منها ما يُفيد، وإلا
        # تخطّها — الكسر القديم (`break`) كان يُسقط كل ما بعدها للأبد.
        trimmed = _truncate_to_lines(chunk, allowance)
        if len(trimmed) >= min_unit:
            result.append(trimmed)
            used += len(trimmed) + 7
            truncated_units += 1
        else:
            dropped_units += 1
            dropped_chars += len(chunk)
    _record_packing_trace(
        candidate_units=len(ordered),
        packed_units=len(result),
        truncated_units=truncated_units,
        dropped_units=dropped_units,
        dropped_chars=dropped_chars,
        max_chars=max_chars,
        unit_cap=unit_cap,
        unit_cap_exempted=exempt is not None,
        used_chars=used,
    )
    return result


def _record_packing_trace(**fields) -> None:
    """أي وحدة دليل تُقصّ أو تُسقط تُعلن عن نفسها — لا إسقاط صامت."""
    try:
        from app.retrieval import record_trace
    except Exception:  # pragma: no cover - trace must never break packing
        return
    record_trace({"scope": "claim_context_packing", **fields})


__all__ = ["pack_claim_context"]
