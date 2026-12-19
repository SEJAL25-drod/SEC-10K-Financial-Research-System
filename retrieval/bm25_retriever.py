from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from schemas.embedding_metadata_record import (
    EmbeddingMetadataRecord,
)


class BM25Retriever:
    """Lexical retrieval over persisted embedding metadata."""

    def __init__(
        self,
        metadata: Sequence[EmbeddingMetadataRecord],
    ) -> None:
        if not metadata:
            raise ValueError("BM25 metadata cannot be empty.")

        self._metadata = list(metadata)

        self._tokenized_corpus = [
            self._tokenize(
                " ".join(
                    [
                        record.ticker,
                        record.company_name,
                        record.title,
                        record.section_name,
                        record.chunk_type,
                        record.content,
                    ]
                )
            )
            for record in self._metadata
        ]

        self._bm25 = BM25Okapi(
            self._tokenized_corpus
        )

    @staticmethod
    def _tokenize(
        text: str,
    ) -> list[str]:
        return re.findall(
            r"[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)?",
            text.lower(),
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 100,
        allowed_rows: frozenset[int] | None = None,
    ) -> list[tuple[EmbeddingMetadataRecord, float]]:
        """Search indexed metadata using BM25.

        Args:
            query: Natural-language retrieval query.
            top_k: Maximum number of matches to return.
            allowed_rows: Optional set of permitted FAISS row
                numbers. None means unrestricted retrieval.
                An empty set means no rows are eligible.

        Returns:
            Metadata and BM25-score pairs ordered by descending
            score.

        Raises:
            ValueError: If query or top_k is invalid.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "BM25 query cannot be blank."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
        ):
            raise ValueError(
                "BM25 top_k must be an integer."
            )

        if top_k <= 0:
            raise ValueError(
                "BM25 top_k must be positive."
            )

        tokens = self._tokenize(query)

        if not tokens:
            return []

        if allowed_rows is not None and not allowed_rows:
            return []

        scores = self._bm25.get_scores(tokens)

        if allowed_rows is None:
            candidate_indices = list(
                range(len(self._metadata))
            )
        else:
            candidate_indices = [
                index
                for index, record in enumerate(
                    self._metadata
                )
                if record.faiss_row in allowed_rows
            ]

        ranked_indices = sorted(
            candidate_indices,
            key=lambda index: (
                -float(scores[index]),
                self._metadata[index].faiss_row,
            ),
        )[:top_k]

        return [
            (
                self._metadata[index],
                float(scores[index]),
            )
            for index in ranked_indices
            if float(scores[index]) > 0.0
        ]