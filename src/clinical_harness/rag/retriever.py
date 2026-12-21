from __future__ import annotations

from typing import Protocol

from clinical_harness.config import Settings, get_settings
from clinical_harness.db.connection import get_connection
from clinical_harness.domain.models import RankedArticle
from clinical_harness.rag.embedder import BedrockEmbedder


class Embedder(Protocol):
    def embed_text(self, text: str) -> list[float]: ...


class MedicalLiteratureRetriever:
    """Search pgvector medical articles by cosine similarity and rank results."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embedder = embedder or BedrockEmbedder(self._settings)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RankedArticle]:
        limit = top_k if top_k is not None else self._settings.rag_top_k
        threshold = min_score if min_score is not None else self._settings.rag_min_score
        query_vector = self._embedder.embed_text(query)

        sql = """
            SELECT
                source_id,
                title,
                abstract,
                journal,
                pub_year,
                1 - (embedding <=> %s::vector) AS score
            FROM medical_articles
            WHERE 1 - (embedding <=> %s::vector) >= %s
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        """
        with get_connection(self._settings) as conn:
            rows = conn.execute(
                sql,
                (query_vector, query_vector, threshold, query_vector, limit),
            ).fetchall()

        return [
            RankedArticle(
                source_id=str(row["source_id"]),
                title=str(row["title"]),
                abstract=str(row["abstract"]),
                journal=str(row["journal"]),
                pub_year=int(row["pub_year"]),
                score=round(float(row["score"]), 4),
            )
            for row in rows
        ]
