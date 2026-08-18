"""Explicit composition root for the RAG request lifecycle.

The object graph is built once from immutable pipeline objects.  Importing an
API dependency no longer installs behavior or rewrites chatbot methods.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.rag_lifecycle import DEFAULT_RAG_LIFECYCLE, RAGLifecycle
from app.semantic_pipeline import (
    DEFAULT_SEMANTIC_PIPELINE,
    SemanticPipeline,
)


@dataclass(frozen=True, slots=True)
class RAGArchitecture:
    semantic: SemanticPipeline
    lifecycle: RAGLifecycle
    version: str = "rag-architecture-v2"

    def describe(self) -> dict[str, object]:
        return {
            "version": self.version,
            "semantic_pipeline": {
                "version": self.semantic.version,
                "stages": list(self.semantic.stages),
            },
            "rag_lifecycle": {
                "version": self.lifecycle.version,
                "stages": list(self.lifecycle.stages),
            },
        }


def build_rag_architecture() -> RAGArchitecture:
    return RAGArchitecture(
        semantic=DEFAULT_SEMANTIC_PIPELINE,
        lifecycle=DEFAULT_RAG_LIFECYCLE,
    )


DEFAULT_RAG_ARCHITECTURE = build_rag_architecture()


__all__ = [
    "RAGArchitecture",
    "DEFAULT_RAG_ARCHITECTURE",
    "build_rag_architecture",
]
