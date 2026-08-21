"""Health & AI status — the frontend's readiness probe."""

import hashlib

from fastapi import APIRouter, Depends, Response, status

from app import config
from app.api.deps import get_bot
from app.api.schemas import HealthResponse
from app.chatbot import IUGChatbot

router = APIRouter(tags=["Health"])


@router.get("/live", summary="فحص حياة عملية HTTP")
def live() -> dict[str, str]:
    """Liveness never depends on Mongo, model providers, or RAG indexes."""
    return {"status": "alive"}


def _readiness_payload(bot: IUGChatbot) -> HealthResponse:
    if hasattr(bot, "readiness"):
        state = bot.readiness()
    else:
        data = bot.data or {}
        files = bot.get_uploaded_files_list()
        state = {
            "status": "ready",
            "index_ready": True,
            "document_count": sum(len(items) for items in data.values()),
            "chunk_count": len(bot.chunks or []),
            "uploaded_chunk_count": sum(
                int(item.get("chunks_count", 0)) for item in files
            ),
            "index_version": "injected-test-double",
            "failed_sources": [],
            "failed_refresh_sources": [],
            "initialization_error": None,
            "mongo_governance": {},
            "vector_backend": "legacy",
            "qdrant": {},
        }
    source_hash = lambda value: hashlib.sha256(
        str(value).encode("utf-8")
    ).hexdigest()[:12]
    mongo_governance = state.get("mongo_governance") or {}
    mongo_error = mongo_governance.get("last_error") or {}
    # ``.get`` throughout: the injected test double above builds its own state
    # dict and must keep working without these keys.
    dense_index = state.get("dense_index") or {}
    qdrant = state.get("qdrant") or {}
    return HealthResponse(
        status=state["status"],
        index_ready=state["index_ready"],
        environment=config.API_ENV,
        collections=len(bot.data or {}),
        document_count=state["document_count"],
        knowledge_chunks=state["chunk_count"],
        uploaded_files=len(bot.get_uploaded_files_list()),
        uploaded_chunks=state["uploaded_chunk_count"],
        index_version=state["index_version"],
        failed_sources=[source_hash(item) for item in state["failed_sources"]],
        failed_refresh_sources=[
            source_hash(item) for item in state["failed_refresh_sources"]
        ],
        initialization_error=state["initialization_error"],
        mongo_governance_status=mongo_governance.get("status"),
        mongo_governance_cache_age_ms=mongo_governance.get(
            "cache_age_ms"
        ),
        mongo_governance_last_refresh_ms=int(
            mongo_governance.get("last_refresh_ms") or 0
        ),
        mongo_governance_last_error_category=mongo_error.get("category"),
        model=config.CHAT_API_MODEL,
        embed_model=config.EMBED_MODEL,
        embedding_passage_profile=state.get("embedding_passage_profile"),
        embedding_query_profile=state.get("embedding_query_profile"),
        embedding_task_mode=state.get("embedding_task_mode"),
        index_backend=state.get("index_backend"),
        vector_backend=state.get("vector_backend"),
        qdrant_configured=qdrant.get("configured"),
        qdrant_collection_ready=qdrant.get("collection_ready"),
        qdrant_alias_active=qdrant.get("alias_active"),
        qdrant_exact_search=qdrant.get("exact_search"),
        qdrant_queries=int(qdrant.get("queries") or 0),
        qdrant_fallbacks=int(qdrant.get("fallbacks") or 0),
        qdrant_shadow_comparisons=int(
            qdrant.get("shadow_comparisons") or 0
        ),
        qdrant_shadow_mismatches=int(
            qdrant.get("shadow_mismatches") or 0
        ),
        qdrant_last_error_category=qdrant.get("last_error_category"),
        dense_index_collections=dense_index.get("collections"),
        dense_index_collections_ready=dense_index.get(
            "collections_with_dense_index"
        ),
        dense_index_chunks=dense_index.get("chunks"),
        dense_index_chunks_ready=dense_index.get("chunks_with_dense_index"),
    )


def _readiness_response(response: Response, bot: IUGChatbot) -> HealthResponse:
    payload = _readiness_payload(bot)
    if not payload.index_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return payload


@router.get(
    "/ready",
    response_model=HealthResponse,
    summary="فحص جاهزية RAG",
    description=(
        "يرجع 200 فقط بعد نشر فهارس dense وBM25 كاملة، و503 أثناء التهيئة "
        "أو بعد فشلها مع إبقاء جسم التشخيص متاحاً."
    ),
)
def ready(
    response: Response,
    bot: IUGChatbot = Depends(get_bot),
) -> HealthResponse:
    return _readiness_response(response, bot)


@router.get(
    "/health",
    response_model=HealthResponse,
    deprecated=True,
    summary="اسم متوافق لفحص الجاهزية",
)
def health(
    response: Response,
    bot: IUGChatbot = Depends(get_bot),
) -> HealthResponse:
    """Backward-compatible alias; new infrastructure must use /ready."""
    return _readiness_response(response, bot)
