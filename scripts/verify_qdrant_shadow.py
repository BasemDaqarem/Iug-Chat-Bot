"""Verify Qdrant score parity without changing any user-visible answer.

Run after ``scripts/migrate_qdrant.py`` with ``VECTOR_BACKEND=shadow``.
The script uses representative vectors from every real cached namespace as
queries and prints only aggregate, content-free diagnostics.  It calls neither
the embedding API nor the answer LLM, so it is deterministic and offline.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.chatbot import IUGChatbot  # noqa: E402
from app.vector_store import get_vector_store  # noqa: E402


def _probe_positions(count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    return tuple(sorted({0, count // 2, count - 1}))


def main() -> int:
    if config.VECTOR_BACKEND != "shadow":
        print(
            "VECTOR_BACKEND must be shadow; this verifier must never cut over.",
            file=sys.stderr,
        )
        return 2

    bot = IUGChatbot()
    try:
        bot.initialize()
        store = get_vector_store()
        checks = []
        main_index = bot._kb._index  # noqa: SLF001
        main_generation = bot._kb._vector_generation  # noqa: SLF001
        if main_generation is not None:
            for position in _probe_positions(len(main_index)):
                query_vector = main_index[position]
                store.select_scores(
                    namespace="main",
                    generation=main_generation.generation,
                    query_vector=query_vector,
                    legacy_scores=(main_index @ query_vector).flatten(),
                )
            checks.append({
                "namespace": "main",
                "points": len(main_index),
                "probes": len(_probe_positions(len(main_index))),
            })

        uploaded_store = bot._uploaded  # noqa: SLF001
        for name, index in sorted(uploaded_store._indexes.items()):  # noqa: SLF001
            generation = uploaded_store._vector_generations.get(name)  # noqa: SLF001
            if generation is None:
                continue
            for position in _probe_positions(len(index)):
                query_vector = index[position]
                store.select_scores(
                    namespace=f"uploaded::{name}",
                    generation=generation.generation,
                    query_vector=query_vector,
                    legacy_scores=(index @ query_vector).flatten(),
                )
            checks.append({
                "namespace": f"uploaded::{name}",
                "points": len(index),
                "probes": len(_probe_positions(len(index))),
            })
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error_category": type(exc).__name__,
            "qdrant": get_vector_store().diagnostics(),
        }, ensure_ascii=False, indent=2, default=str), file=sys.stderr)
        return 1

    diagnostics = get_vector_store().diagnostics()
    ok = bool(
        checks
        and int(diagnostics.get("shadow_comparisons") or 0) > 0
        and int(diagnostics.get("shadow_mismatches") or 0) == 0
        and int(diagnostics.get("fallbacks") or 0) == 0
        and not diagnostics.get("last_error_category")
    )
    print(json.dumps({
        "ok": ok,
        "checks": checks,
        "qdrant": diagnostics,
    }, ensure_ascii=False, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
