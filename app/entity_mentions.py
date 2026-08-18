"""Corpus-backed recognition of every academic entity named in one user turn.

This module owns identity recognition only. It never infers intent, operation,
comparison semantics, or answer content. Callers decide *why* they need the
entities; this utility only proves which known faculty/program names the current
user text explicitly contains.
"""

from __future__ import annotations

from typing import Any

from app import name_vocabulary
from app.text_norm import tokenize


_ARTICLE_CLITICS = ("وال", "فال", "بال", "كال", "لل")
_BARE_CLITICS = ("و", "ف", "ب", "ك", "ل")


def _head_forms(token: str) -> tuple[str, ...]:
    """One token plus corpus-matchable forms after a single Arabic clitic."""
    forms = [token]
    for clitic in _ARTICLE_CLITICS:
        if token.startswith(clitic):
            rest = token[len(clitic):]
            if len(rest) >= 3:
                forms.extend((f"ال{rest}", rest))
            return tuple(dict.fromkeys(forms))
    for clitic in _BARE_CLITICS:
        if token.startswith(clitic):
            rest = token[len(clitic):]
            if len(rest) >= 3:
                forms.append(rest)
            break
    if token.startswith("ال") and len(token) > 4:
        forms.append(token[2:])
    return tuple(dict.fromkeys(forms))


def explicit_corpus_entities(text: Any, *, limit: int = 6) -> list[dict[str, Any]]:
    """Return non-overlapping known names in current-text order.

    Longest match wins independently at every token position, so a shorter
    faculty/program surface cannot shadow a longer programme name containing
    it. Returned values are display spellings backed by the installed corpus;
    aliases may resolve to those names, but an unknown surface can never create
    a new entity.
    """
    vocabulary = name_vocabulary.installed()
    mapping = getattr(vocabulary, "canonical_by_surface", {}) or {}
    tokens = tokenize(str(text or ""))
    if not tokens or not mapping or limit <= 0:
        return []

    max_tokens = max(1, int(getattr(vocabulary, "_max_tokens", 1) or 1))
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    start = 0
    while start < len(tokens) and len(result) < limit:
        matched: tuple[str, int] | None = None
        stop = min(len(tokens), start + max_tokens)
        for end in range(stop, start, -1):
            tail = tokens[start + 1:end]
            for head in _head_forms(tokens[start]):
                canonical = mapping.get(" ".join([head, *tail]))
                if canonical:
                    matched = (canonical, end)
                    break
            if matched:
                break
        if not matched:
            start += 1
            continue

        canonical, end = matched
        if canonical not in seen:
            official = vocabulary.official_name(canonical) or canonical
            result.append({
                "value": official,
                "canonical": canonical,
                "kind": vocabulary.kind_of(canonical),
            })
            seen.add(canonical)
        start = end
    return result


__all__ = ["explicit_corpus_entities"]
