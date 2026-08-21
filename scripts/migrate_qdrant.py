"""Backfill the current byte-identical RAG generations into Qdrant.

Usage on the university server (first run):

    VECTOR_BACKEND=shadow python scripts/migrate_qdrant.py

The normal index cache is read first, so existing Jina vectors are reused.
No source JSON, collection name, chunk text, or embedding profile is changed.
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


def main() -> int:
    if config.VECTOR_BACKEND not in {"shadow", "qdrant"}:
        print(
            "VECTOR_BACKEND must be shadow (first run) or qdrant; "
            "legacy intentionally performs no Qdrant writes.",
            file=sys.stderr,
        )
        return 2
    config.assert_secure_for_production()
    bot = IUGChatbot()
    try:
        bot.initialize()
    except Exception as exc:
        print(
            json.dumps({
                "ok": False,
                "error_category": type(exc).__name__,
                "readiness": bot.readiness(),
            }, ensure_ascii=False, indent=2, default=str),
            file=sys.stderr,
        )
        return 1

    diagnostics = get_vector_store().diagnostics()
    ok = bool(
        diagnostics.get("collection_ready")
        and not diagnostics.get("last_error_category")
        and int(diagnostics.get("staged_generations") or 0) > 0
    )
    print(json.dumps({
        "ok": ok,
        "index_version": bot.index_version,
        "knowledge_chunks": len(bot.chunks or []),
        "uploaded_files": len(bot.get_uploaded_files_list()),
        "qdrant": diagnostics,
        "next_step": (
            "run representative questions while VECTOR_BACKEND=shadow"
            if config.VECTOR_BACKEND == "shadow"
            else "Qdrant is the active dense backend with legacy failover"
        ),
    }, ensure_ascii=False, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
