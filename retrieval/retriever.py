from __future__ import annotations

from typing import Final

import faiss
import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from config.logger import get_logger
from exceptions.base import RetrievalError
from embeddings.embedder import EmbeddingModel
from schemas.chunk_metadata import ChunkMetadata
from schemas.chunk import (
    AnyChunk,
    NarrativeChunk,
    TableOverviewChunk,
    TableFullChunk,
    TableRowChunk,
    FinancialChunk,
)
from schemas.common import Position, Provenance
from schemas.embedding_metadata_record import EmbeddingMetadataRecord
from schemas.enums import ChunkType, FilingType
from schemas.loaded_index import LoadedIndex
from schemas.retrieval_config import RetrievalConfig
from schemas.retrieval_result import RetrievalResult
from retrieval.bm25_retriever import BM25Retriever
from schemas.metadata_filter import MetadataFilter


logger = get_logger(__name__)


class RetrieverError(RetrievalError):
    """Raised when semantic retrieval fails."""


class RetrieverValidationError(RetrieverError):
    """Raised when semantic retrieval validation fails."""


class Retriever:
    """Perform semantic search over a loaded FAISS index."""

    SCORE_MINIMUM: Final[float] = -1.0
    SCORE_MAXIMUM: Final[float] = 1.0
    RRF_RANK_CONSTANT: Final[int] = 60

    def __init__(
        self,
        loaded_index: LoadedIndex,
        config: RetrievalConfig,
        embedding_model: EmbeddingModel,
    ) -> None:
        """Initialize the semantic retriever.

        Args:
            loaded_index: Loaded FAISS index and associated metadata.
            config: Semantic retrieval configuration.
            embedding_model: Model used to encode natural-language queries.

        Raises:
            RetrieverValidationError: If an initialization argument or
                configuration value is invalid.
        """
        self._loaded_index = self._validate_loaded_index(loaded_index)
        self._config = self._validate_config(config)
        self._embedding_model = self._validate_embedding_model(
            embedding_model
        )
        self._metadata_by_row = self._build_metadata_lookup()
        self._bm25_retriever = BM25Retriever(
            self._loaded_index.embedding_metadata
        )
        self._last_rrf_scores: dict[str, float] = {}
        


    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_results: int | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve relevant chunks using hybrid retrieval.

        Metadata constraints are applied before FAISS and BM25 candidate
        selection. When metadata_filter is None, retrieval is unrestricted.
        """
        logger.info("Incoming retrieval query: %s", query)
        self._validate_query(query)
        effective_top_k = self._resolve_limit(
            value=top_k, default=self._top_k, name="top_k"
        )
        effective_max_results = self._resolve_limit(
            value=max_results,
            default=self._max_results,
            name="max_results",
        )
        if effective_max_results > effective_top_k:
            raise RetrieverValidationError(
                "max_results cannot exceed top_k."
            )

        allowed_rows = self._resolve_allowed_rows(metadata_filter)
        if metadata_filter is not None:
            logger.info(
                "Applying retrieval-time metadata constraints: "
                "ticker=%s, fiscal_year=%s, chunk_type=%s, "
                "section_key=%s, section_name=%s.",
                metadata_filter.ticker,
                metadata_filter.fiscal_year,
                metadata_filter.chunk_type,
                metadata_filter.section_key,
                metadata_filter.section_name,
            )
            logger.info(
                "Metadata-constrained candidate universe contains "
                "%d/%d indexed row(s).",
                len(allowed_rows or ()),
                self._loaded_index.vector_count,
            )
        if allowed_rows == frozenset():
            logger.info(
                "No indexed metadata rows matched the retrieval-time "
                "metadata constraints."
            )
            self._last_rrf_scores = {}
            return []

        logger.info("Generating query embedding.")
        query_embedding = self._encode_query(query)
        self._validate_embedding(query_embedding)
        if allowed_rows is None:
            logger.info(
                "Searching complete FAISS index with top_k=%d.",
                effective_top_k,
            )
            scores, indices = self._search(
                query_embedding, top_k=effective_top_k
            )
        else:
            logger.info(
                "Searching metadata-constrained FAISS rows with top_k=%d.",
                effective_top_k,
            )
            scores, indices = self._search_faiss_within_rows(
                query_embedding,
                allowed_rows,
                top_k=effective_top_k,
            )

        self._validate_search_results(scores=scores, indices=indices)
        logger.info(
            "Retrieved %d candidate vector(s) from FAISS.", len(indices)
        )
        metadata_records = self._lookup_metadata(indices)
        faiss_results = self._create_results(
            metadata_records=metadata_records, scores=scores
        )
        bm25_results = self._retrieve_bm25_candidates(
            query=query,
            top_k=effective_top_k,
            allowed_rows=allowed_rows,
        )
        results = self._merge_retrieval_candidates(
            faiss_results=faiss_results,
            bm25_results=bm25_results,
        )
        before_deduplication = len(results)
        results = self._remove_duplicates(results)
        logger.info(
            "Duplicate removal reduced results from %d to %d.",
            before_deduplication,
            len(results),
        )
        before_filtering = len(results)
        results = self._filter_scores(results)
        logger.info(
            "Score filtering reduced results from %d to %d.",
            before_filtering,
            len(results),
        )
        results = sorted(
            results,
            key=lambda result: (
                -self._last_rrf_scores.get(result.chunk.chunk_id, 0.0),
                -result.score,
                result.chunk.chunk_id,
            ),
        )
        results = self._rebuild_ranks(results[:effective_max_results])
        self._validate_final_results(
            results, max_results=effective_max_results
        )
        logger.info("Returned %d hybrid retrieval results.", len(results))
        return results

    def _search_faiss_within_rows(
        self,
        query_embedding: NDArray[np.float32],
        allowed_rows: frozenset[int],
        *,
        top_k: int,
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Score a query only against permitted FAISS rows."""
        if not allowed_rows:
            return (
                np.asarray([], dtype=np.float32),
                np.asarray([], dtype=np.int64),
            )
        ordered_rows = np.asarray(sorted(allowed_rows), dtype=np.int64)
        try:
            vectors = np.vstack(
                [
                    self._loaded_index.index.reconstruct(int(row))
                    for row in ordered_rows
                ]
            ).astype(np.float32, copy=False)
        except Exception as exc:
            logger.exception(
                "Failed to reconstruct metadata-constrained FAISS vectors."
            )
            raise RetrieverError(
                "Failed to reconstruct metadata-constrained FAISS vectors."
            ) from exc
        if vectors.ndim != 2:
            raise RetrieverValidationError(
                "Metadata-constrained FAISS matrix must be two-dimensional."
            )
        query_vector = np.asarray(
            query_embedding, dtype=np.float32
        ).reshape(-1)
        if query_vector.shape[0] != vectors.shape[1]:
            raise RetrieverValidationError(
                "Query embedding dimension does not match "
                "metadata-constrained FAISS vectors."
            )
        scores = vectors @ query_vector
        candidate_count = min(top_k, len(ordered_rows))
        ranked_positions = np.argsort(
            -scores, kind="stable"
        )[:candidate_count]
        return (
            np.asarray(scores[ranked_positions], dtype=np.float32),
            np.asarray(ordered_rows[ranked_positions], dtype=np.int64),
        )

    def _resolve_allowed_rows(
        self,
        metadata_filter: MetadataFilter | None,
    ) -> frozenset[int] | None:
        """Resolve FAISS rows satisfying all metadata constraints.

        None means that retrieval is unrestricted. An empty frozenset means
        that a valid filter was supplied but no indexed records matched it.
        """
        if metadata_filter is None:
            return None

        allowed_rows: set[int] = set()

        for record in self._loaded_index.embedding_metadata:
            if not self._metadata_record_matches_filter(
                record,
                metadata_filter,
            ):
                continue

            allowed_rows.add(record.faiss_row)

        return frozenset(allowed_rows)

    
    @staticmethod
    def _metadata_record_matches_filter(
        record: EmbeddingMetadataRecord,
        metadata_filter: MetadataFilter,
    ) -> bool:
        """Return whether one persisted metadata row satisfies the filter."""
        if (
            metadata_filter.ticker is not None
            and record.ticker.upper() != metadata_filter.ticker.upper()
        ):
            return False

        if (
            metadata_filter.fiscal_year is not None
            and record.fiscal_year != metadata_filter.fiscal_year
        ):
            return False

        if (
            metadata_filter.chunk_type is not None
            and record.chunk_type != metadata_filter.chunk_type.value
        ):
            return False

        if metadata_filter.section_key is not None:
            actual_section_key = (
                record.section_key.strip().casefold()
                if record.section_key
                else ""
            )
            expected_section_key = (
                metadata_filter.section_key.strip().casefold()
            )

            if actual_section_key != expected_section_key:
                return False

        if metadata_filter.section_name is not None:
            actual_section_name = (
                record.section_name.strip().casefold()
                if record.section_name
                else ""
            )
            expected_section_name = (
                metadata_filter.section_name.strip().casefold()
            )

            if actual_section_name != expected_section_name:
                return False

        return True


    def _retrieve_bm25_candidates(
        self,
        *,
        query: str,
        top_k: int,
        allowed_rows: frozenset[int] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve lexical candidates using BM25."""
        matches = self._bm25_retriever.search(
            query, top_k=top_k, allowed_rows=allowed_rows
        )
        results: list[RetrievalResult] = []
        for rank, (metadata, _bm25_score) in enumerate(matches, start=1):
            try:
                results.append(
                    RetrievalResult(
                        chunk=self._create_chunk(metadata),
                        embedding_id=metadata.embedding_id,
                        score=0.30,
                        distance=0.0,
                        rank=rank,
                    )
                )
            except ValidationError as exc:
                raise RetrieverValidationError(
                    "Failed to create RetrievalResult for BM25 candidate "
                    f"'{metadata.chunk_id}'."
                ) from exc
        return results

    def _merge_retrieval_candidates(
        self,
        *,
        faiss_results: list[RetrievalResult],
        bm25_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Fuse FAISS and BM25 rankings using Reciprocal Rank Fusion."""

        merged: dict[str, RetrievalResult] = {}
        rrf_scores: dict[str, float] = {}

        # Add FAISS contribution.
        for result in faiss_results:
            chunk_id = result.chunk.chunk_id

            merged[chunk_id] = result

            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0.0)
                + 1.0 / (self.RRF_RANK_CONSTANT + result.rank)
            )

        # Add BM25 contribution.
        for result in bm25_results:
            chunk_id = result.chunk.chunk_id

            if chunk_id not in merged:
                merged[chunk_id] = result

            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0.0)
                + 1.0 / (self.RRF_RANK_CONSTANT + result.rank)
            )
            
        self._last_rrf_scores = rrf_scores.copy()

        # Rank the unified candidate pool by RRF score.
        ranked_chunk_ids = sorted(
            rrf_scores,
            key=lambda chunk_id: (
                rrf_scores[chunk_id],
                merged[chunk_id].score,
            ),
            reverse=True,
        )

        results = [merged[chunk_id] for chunk_id in ranked_chunk_ids]

        logger.info(
            "RRF fusion combined %d FAISS and %d BM25 candidates "
            "into %d unique candidates.",
            len(faiss_results),
            len(bm25_results),
            len(results),
        )

        return results

    def _validate_query(self, query: str) -> None:
        """Validate a natural-language retrieval query.

        Args:
            query: Query value to validate.

        Raises:
            RetrieverValidationError: If the query is None, is not a string,
                or is blank.
        """
        if query is None:
            raise RetrieverValidationError(
                "Retrieval query cannot be None."
            )

        if not isinstance(query, str):
            raise RetrieverValidationError(
                "Retrieval query must be a string."
            )

        if not query.strip():
            raise RetrieverValidationError(
                "Retrieval query cannot be blank."
            )

    def _encode_query(
        self,
        query: str,
    ) -> NDArray[np.float32]:
        """Encode a query into a normalized embedding.

        Args:
            query: Validated natural-language query.

        Returns:
            Contiguous float32 query embedding.

        Raises:
            RetrieverError: If query encoding fails.
        """
        try:
            embedding = self._embedding_model.encode(query.strip())
            return np.ascontiguousarray(
                embedding,
                dtype=np.float32,
            )
        except Exception as exc:
            logger.exception(
                "Failed to generate an embedding for the retrieval query."
            )
            raise RetrieverError(
                "Failed to generate an embedding for the retrieval query."
            ) from exc

    def _validate_embedding(
        self,
        embedding: NDArray[np.float32],
    ) -> None:
        """Validate a query embedding against the loaded index.

        Args:
            embedding: Query embedding to validate.

        Raises:
            RetrieverValidationError: If the embedding is invalid or its
                dimension does not match the loaded FAISS index.
        """
        if not isinstance(embedding, np.ndarray):
            raise RetrieverValidationError(
                "Query embedding must be a NumPy array."
            )

        if embedding.dtype != np.float32:
            raise RetrieverValidationError(
                "Query embedding must use float32 values."
            )

        if embedding.ndim != 1:
            raise RetrieverValidationError(
                "Query embedding must be one-dimensional."
            )

        expected_shape = (self._loaded_index.dimension,)

        if embedding.shape != expected_shape:
            raise RetrieverValidationError(
                "Query embedding shape does not match the loaded FAISS "
                f"dimension: received {embedding.shape}, "
                f"expected {expected_shape}."
            )

        if not embedding.flags.c_contiguous:
            raise RetrieverValidationError(
                "Query embedding must be C-contiguous."
            )

        if not bool(np.isfinite(embedding).all()):
            raise RetrieverValidationError(
                "Query embedding contains NaN or infinite values."
            )

        norm = float(np.linalg.norm(embedding))

        if not np.isclose(norm, 1.0, atol=1e-3):
            raise RetrieverValidationError(
                "Query embedding must be normalized: "
                f"received norm {norm}."
            )

        if self._embedding_model.dimension != self._loaded_index.dimension:
            raise RetrieverValidationError(
                "Embedding model dimension does not match the loaded FAISS "
                f"index: model={self._embedding_model.dimension}, "
                f"index={self._loaded_index.dimension}."
            )

    def _search(
        self,
        embedding: NDArray[np.float32],
        *,
        top_k: int,
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Search the complete FAISS index for nearest vectors."""
        search_count = min(top_k, self._loaded_index.vector_count)
        if search_count <= 0:
            raise RetrieverValidationError(
                "FAISS search count must be positive."
            )
        query_matrix = np.ascontiguousarray(
            embedding.reshape(1, -1), dtype=np.float32
        )
        try:
            scores, indices = self._loaded_index.index.search(
                query_matrix, search_count
            )
        except Exception as exc:
            logger.exception("FAISS semantic search failed.")
            raise RetrieverError("FAISS semantic search failed.") from exc
        return (
            np.asarray(scores[0], dtype=np.float32),
            np.asarray(indices[0], dtype=np.int64),
        )

    def _validate_search_results(
        self,
        *,
        scores: NDArray[np.float32],
        indices: NDArray[np.int64],
    ) -> None:
        """Validate raw FAISS search output.

        Args:
            scores: Similarity scores returned by FAISS.
            indices: FAISS row indices returned by search.

        Raises:
            RetrieverValidationError: If search output is malformed or
                references invalid FAISS rows.
        """
        if not isinstance(scores, np.ndarray):
            raise RetrieverValidationError(
                "FAISS scores must be a NumPy array."
            )

        if not isinstance(indices, np.ndarray):
            raise RetrieverValidationError(
                "FAISS indices must be a NumPy array."
            )

        if scores.ndim != 1:
            raise RetrieverValidationError(
                "FAISS scores must be one-dimensional."
            )

        if indices.ndim != 1:
            raise RetrieverValidationError(
                "FAISS indices must be one-dimensional."
            )

        if len(scores) != len(indices):
            raise RetrieverValidationError(
                "FAISS scores length does not match indices length: "
                f"scores={len(scores)}, indices={len(indices)}."
            )

        if not bool(np.isfinite(scores).all()):
            raise RetrieverValidationError(
                "FAISS search returned NaN or infinite scores."
            )

        for position, index_id in enumerate(indices):
            row = int(index_id)

            if row < 0 or row >= self._loaded_index.vector_count:
                raise RetrieverValidationError(
                    "FAISS search returned an invalid index ID at position "
                    f"{position}: {row}."
                )

    def _lookup_metadata(
        self,
        indices: NDArray[np.int64],
    ) -> list[EmbeddingMetadataRecord]:
        """Look up embedding metadata for FAISS row indices.

        Args:
            indices: Validated FAISS row indices.

        Returns:
            Metadata records preserving FAISS search order.

        Raises:
            RetrieverValidationError: If metadata lookup fails.
        """
        records: list[EmbeddingMetadataRecord] = []

        for position, index_id in enumerate(indices):
            row = int(index_id)
            record = self._metadata_by_row.get(row)

            if record is None:
                raise RetrieverValidationError(
                    "Embedding metadata lookup failed for FAISS row "
                    f"{row} at search position {position}."
                )

            if record.faiss_row != row:
                raise RetrieverValidationError(
                    "Embedding metadata row does not match the requested "
                    f"FAISS row: requested={row}, "
                    f"metadata={record.faiss_row}."
                )

            records.append(record)

        return records

    def _create_results(
        self,
        *,
        metadata_records: list[EmbeddingMetadataRecord],
        scores: NDArray[np.float32],
    ) -> list[RetrievalResult]:
        """Create retrieval results from metadata and similarity scores.

        Args:
            metadata_records: Metadata records in FAISS search order.
            scores: Similarity scores in matching search order.

        Returns:
            Validated retrieval results.

        Raises:
            RetrieverValidationError: If result creation fails.
        """
        if len(metadata_records) != len(scores):
            raise RetrieverValidationError(
                "Metadata record count does not match score count."
            )

        results: list[RetrievalResult] = []

        for position, (metadata, raw_score) in enumerate(
            zip(metadata_records, scores, strict=True)
        ):
            chunk = self._create_chunk(metadata)
            score = self._normalize_score(float(raw_score))

            try:
                result = RetrievalResult(
                    chunk=chunk,
                    embedding_id=metadata.embedding_id,
                    score=score,
                    distance=float(raw_score),
                    rank=position + 1,
                )
            except ValidationError as exc:
                raise RetrieverValidationError(
                    "Failed to create RetrievalResult for FAISS row "
                    f"{metadata.faiss_row}."
                ) from exc

            results.append(result)

        embedding_ids = [result.embedding_id for result in results]

        if len(embedding_ids) != len(set(embedding_ids)):
            raise RetrieverValidationError(
                "Duplicate embedding IDs detected in raw retrieval results."
            )

        return results

    def _remove_duplicates(
        self,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Remove duplicate chunks while preserving the best result.

        Args:
            results: Retrieval results in FAISS search order.

        Returns:
            Results containing at most one entry per chunk ID.
        """
        best_by_chunk_id: dict[str, RetrievalResult] = {}

        for result in results:
            chunk_id = result.chunk.chunk_id
            existing = best_by_chunk_id.get(chunk_id)

            if existing is None or result.score > existing.score:
                best_by_chunk_id[chunk_id] = result

        return list(best_by_chunk_id.values())

    def _filter_scores(
        self,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Filter retrieval results by the configured score threshold.

        Args:
            results: Deduplicated retrieval results.

        Returns:
            Results whose score meets or exceeds the configured threshold.
        """
        return [
            result
            for result in results
            if result.score >= self._score_threshold
        ]

    def _sort_results(
        self,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Sort results by descending score with deterministic tie-breaking.

        Args:
            results: Filtered retrieval results.

        Returns:
            Deterministically sorted retrieval results.
        """
        return sorted(
            results,
            key=lambda result: (
                -result.score,
                -result.distance,
                result.chunk.chunk_id,
                result.embedding_id,
            ),
        )

    def _create_chunk(
        self,
        metadata: EmbeddingMetadataRecord,
    ) -> AnyChunk:

        chunk_metadata = ChunkMetadata(
            ticker=metadata.ticker,
            company_name=metadata.company_name,
            fiscal_year=metadata.fiscal_year,
            filing_type=FilingType.TEN_K,
            chunk_type=self._resolve_chunk_type(metadata.chunk_type),
            parent_document=metadata.ticker,
            parent_id=None,
            section_key=metadata.section_key,
            section_name=metadata.section_name,
            subsection=None,
            page_number=None,
            source_type="faiss",
            source_file=str(
                self._loaded_index.index_metadata.project_name
            ),
            table_type=None,
            table_subtype=None,
            semantic_label=None,
            statement_type=None,
            word_count=len(metadata.content.split()),
            token_count=len(metadata.content.split()),
        )

        common_kwargs = {
            "chunk_id": metadata.chunk_id,
            "title": metadata.title,
            "content": metadata.content,
            "metadata": chunk_metadata,
            "provenance": Provenance(
                source_file=str(
                    self._loaded_index.index_metadata.project_name
                ),
                page_number=None,
                section=metadata.section_name,
                subsection=None,
            ),
            "position": Position(
                start_index=None,
                end_index=None,
            ),
            "embedding_id": metadata.embedding_id,
            "embedding_model": (
                self._loaded_index.index_metadata.model_name
            ),
            "score": None,
            "rerank_score": None,
        }

        chunk_type = self._resolve_chunk_type(metadata.chunk_type)

        if chunk_type == ChunkType.NARRATIVE:
            return NarrativeChunk(**common_kwargs)

        if chunk_type == ChunkType.TABLE_OVERVIEW:
            return TableOverviewChunk(**common_kwargs)

        if chunk_type == ChunkType.TABLE_FULL:
            return TableFullChunk(**common_kwargs)

        if chunk_type == ChunkType.TABLE_ROW:
            return NarrativeChunk(**common_kwargs)

        if chunk_type == ChunkType.FINANCIAL:
            return NarrativeChunk(**common_kwargs)

        raise RetrieverValidationError(
            f"Unsupported persisted chunk type '{metadata.chunk_type}'."
        )

    def _rebuild_ranks(
        self,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Rebuild consecutive ranks after filtering and limiting.

        Args:
            results: Final sorted and limited retrieval results.

        Returns:
            Results with consecutive one-based ranks.

        Raises:
            RetrieverValidationError: If result rebuilding fails.
        """
        ranked_results: list[RetrievalResult] = []

        for rank, result in enumerate(results, start=1):
            try:
                ranked_result = result.model_copy(
                    update={"rank": rank},
                )
                ranked_result = RetrievalResult.model_validate(
                    ranked_result
                )
            except ValidationError as exc:
                raise RetrieverValidationError(
                    f"Failed to assign retrieval rank {rank}."
                ) from exc

            ranked_results.append(ranked_result)

        return ranked_results

    def _validate_final_results(
        self,
        results: list[RetrievalResult],
        *,
        max_results: int,
    ) -> None:
        """Validate final retrieval result invariants.

        Args:
            results: Final results returned to the caller.

        Raises:
            RetrieverValidationError: If any final invariant fails.
        """
        if len(results) > max_results:
            raise RetrieverValidationError(
                "Returned result count exceeds max_results."
            )

        embedding_ids = [result.embedding_id for result in results]
        chunk_ids = [result.chunk.chunk_id for result in results]
        ranks = [result.rank for result in results]
        scores = [result.score for result in results]

        if len(embedding_ids) != len(set(embedding_ids)):
            raise RetrieverValidationError(
                "Returned embedding IDs are not unique."
            )

        if len(chunk_ids) != len(set(chunk_ids)):
            raise RetrieverValidationError(
                "Returned chunk IDs are not unique after deduplication."
            )

        expected_ranks = list(range(1, len(results) + 1))

        if ranks != expected_ranks:
            raise RetrieverValidationError(
                "Returned result ranks are not consecutive."
            )

        rrf_scores = [
            self._last_rrf_scores.get(result.chunk.chunk_id, 0.0)
            for result in results
        ]

        if rrf_scores != sorted(rrf_scores, reverse=True):
            raise RetrieverValidationError(
                "Returned RRF scores are not sorted in descending order."
            )

        for result in results:
            if result.score < self._score_threshold:
                raise RetrieverValidationError(
                    "Returned result is below the configured score threshold."
                )

    def _build_metadata_lookup(
        self,
    ) -> dict[int, EmbeddingMetadataRecord]:
        """Create a validated FAISS-row metadata lookup.

        Returns:
            Mapping from FAISS row number to embedding metadata.

        Raises:
            RetrieverValidationError: If metadata rows or identifiers are
                invalid or duplicated.
        """
        lookup: dict[int, EmbeddingMetadataRecord] = {}
        embedding_ids: set[str] = set()

        for position, record in enumerate(
            self._loaded_index.embedding_metadata
        ):
            if not isinstance(record, EmbeddingMetadataRecord):
                raise RetrieverValidationError(
                    "Loaded embedding metadata item at position "
                    f"{position} is invalid."
                )

            if record.faiss_row in lookup:
                raise RetrieverValidationError(
                    "Duplicate FAISS metadata row detected: "
                    f"{record.faiss_row}."
                )

            if record.embedding_id in embedding_ids:
                raise RetrieverValidationError(
                    "Duplicate embedding ID detected in loaded metadata: "
                    f"'{record.embedding_id}'."
                )

            lookup[record.faiss_row] = record
            embedding_ids.add(record.embedding_id)

        expected_rows = set(range(self._loaded_index.vector_count))

        if set(lookup) != expected_rows:
            raise RetrieverValidationError(
                "Loaded embedding metadata rows do not cover all FAISS "
                "vector rows."
            )

        return lookup

    @staticmethod
    def _validate_loaded_index(
        loaded_index: LoadedIndex,
    ) -> LoadedIndex:
        """Validate the loaded index argument.

        Args:
            loaded_index: Loaded index to validate.

        Returns:
            Validated LoadedIndex.

        Raises:
            RetrieverValidationError: If loaded_index is invalid.
        """
        if not isinstance(loaded_index, LoadedIndex):
            raise RetrieverValidationError(
                "loaded_index must be a LoadedIndex instance."
            )

        if not isinstance(loaded_index.index, faiss.Index):
            raise RetrieverValidationError(
                "LoadedIndex must contain a FAISS index."
            )

        if loaded_index.dimension <= 0:
            raise RetrieverValidationError(
                "LoadedIndex dimension must be positive."
            )

        if loaded_index.vector_count <= 0:
            raise RetrieverValidationError(
                "LoadedIndex vector count must be positive."
            )

        if int(loaded_index.index.d) != loaded_index.dimension:
            raise RetrieverValidationError(
                "LoadedIndex dimension does not match its FAISS index."
            )

        if int(loaded_index.index.ntotal) != loaded_index.vector_count:
            raise RetrieverValidationError(
                "LoadedIndex vector count does not match its FAISS index."
            )

        if (
            len(loaded_index.embedding_metadata)
            != loaded_index.vector_count
        ):
            raise RetrieverValidationError(
                "LoadedIndex metadata count does not match vector count."
            )

        return loaded_index

    @staticmethod
    def _validate_config(
        config: RetrievalConfig,
    ) -> RetrievalConfig:
        """Validate retrieval configuration.

        Args:
            config: Retrieval configuration to validate.

        Returns:
            Validated RetrievalConfig.

        Raises:
            RetrieverValidationError: If the configuration is invalid.
        """
        if not isinstance(config, RetrievalConfig):
            raise RetrieverValidationError(
                "config must be a RetrievalConfig instance."
            )

        top_k = getattr(config, "top_k", None)
        max_results = getattr(config, "max_results", None)
        score_threshold = getattr(config, "score_threshold", None)

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise RetrieverValidationError(
                "RetrievalConfig top_k must be an integer."
            )

        if top_k <= 0:
            raise RetrieverValidationError(
                "RetrievalConfig top_k must be positive."
            )

        if (
            isinstance(max_results, bool)
            or not isinstance(max_results, int)
        ):
            raise RetrieverValidationError(
                "RetrievalConfig max_results must be an integer."
            )

        if max_results <= 0:
            raise RetrieverValidationError(
                "RetrievalConfig max_results must be positive."
            )

        if not isinstance(score_threshold, (int, float)):
            raise RetrieverValidationError(
                "RetrievalConfig score_threshold must be numeric."
            )

        threshold = float(score_threshold)

        if not np.isfinite(threshold):
            raise RetrieverValidationError(
                "RetrievalConfig score_threshold must be finite."
            )

        if threshold < -1.0 or threshold > 1.0:
            raise RetrieverValidationError(
                "RetrievalConfig score_threshold must be between -1 and 1."
            )

        return config

    @staticmethod
    def _validate_embedding_model(
        embedding_model: EmbeddingModel,
    ) -> EmbeddingModel:
        """Validate the embedding model argument.

        Args:
            embedding_model: Embedding model to validate.

        Returns:
            Validated EmbeddingModel.

        Raises:
            RetrieverValidationError: If the model is invalid.
        """
        if not isinstance(embedding_model, EmbeddingModel):
            raise RetrieverValidationError(
                "embedding_model must be an EmbeddingModel instance."
            )

        if embedding_model.dimension <= 0:
            raise RetrieverValidationError(
                "Embedding model dimension must be positive."
            )

        if not embedding_model.model_name.strip():
            raise RetrieverValidationError(
                "Embedding model name cannot be blank."
            )

        return embedding_model

    @staticmethod
    def _resolve_chunk_type(value: str) -> ChunkType:
        """Resolve a persisted chunk type value.

        Args:
            value: Persisted chunk type string.

        Returns:
            Matching ChunkType enum value.

        Raises:
            RetrieverValidationError: If the value is unsupported.
        """
        try:
            return ChunkType(value)
        except ValueError as exc:
            raise RetrieverValidationError(
                f"Unsupported persisted chunk type '{value}'."
            ) from exc

    @classmethod
    def _normalize_score(cls, score: float) -> float:
        """Normalize floating-point score precision for result validation.

        Args:
            score: Raw FAISS similarity score.

        Returns:
            Score constrained to the RetrievalResult supported range.

        Raises:
            RetrieverValidationError: If the score is not finite.
        """
        if not np.isfinite(score):
            raise RetrieverValidationError(
                "FAISS similarity score must be finite."
            )

        return float(
            np.clip(
                score,
                cls.SCORE_MINIMUM,
                cls.SCORE_MAXIMUM,
            )
        )


    @staticmethod
    def _resolve_limit(
        *,
        value: int | None,
        default: int,
        name: str,
    ) -> int:
        """Resolve and validate one optional retrieval limit."""
        resolved = default if value is None else value
        if isinstance(resolved, bool) or not isinstance(resolved, int):
            raise RetrieverValidationError(f"{name} must be an integer.")
        if resolved <= 0:
            raise RetrieverValidationError(f"{name} must be positive.")
        if resolved > 100:
            raise RetrieverValidationError(f"{name} cannot exceed 100.")
        return resolved

    @property
    def _top_k(self) -> int:
        """Return the validated top-k search count."""
        return int(self._config.top_k)

    @property
    def _max_results(self) -> int:
        """Return the validated maximum result count."""
        return int(self._config.max_results)

    @property
    def _score_threshold(self) -> float:
        """Return the validated minimum similarity score."""
        return float(self._config.score_threshold)
