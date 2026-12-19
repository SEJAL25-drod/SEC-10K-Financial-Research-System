from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Final

import numpy as np
from numpy.typing import NDArray

from config.logger import get_logger
from embeddings.embedder import EmbeddingModel
from exceptions.base import EmbeddingError
from schemas.embedding_record import EmbeddingRecord
from schemas.chunk import AnyChunk
from schemas.chunk import Chunk
from schemas.chunk import CrossReferenceChunk
from schemas.chunk import FinancialChunk
from schemas.chunk import NarrativeChunk
from schemas.chunk import SummaryChunk
from schemas.chunk import TableFullChunk
from schemas.chunk import TableOverviewChunk
from schemas.chunk import TableRowChunk


logger = get_logger(__name__)


class EmbeddingPipeline:
    """Orchestrate embedding generation for retrieval chunks.

    The pipeline validates retrieval chunks, groups them into deterministic
    batches, delegates embedding generation to an injected EmbeddingModel,
    validates generated vectors, and returns copies of successfully embedded
    chunks with embedding identifiers and model metadata attached.

    The generated vectors are intentionally not stored on the chunk models.
    Vector persistence is handled by a separate downstream component.
    """

    _EMBEDDING_ID_PREFIX: Final[str] = "EMB"
    _HASH_ALGORITHM: Final[str] = "sha1"
    _HASH_LENGTH: Final[int] = 20
    _NORMALIZATION_TARGET: Final[float] = 1.0
    _NORMALIZATION_TOLERANCE: Final[float] = 1e-3

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        batch_size: int | None = None,
    ) -> None:
        """Initialize the embedding pipeline.

        Args:
            embedding_model: Loaded embedding model used to generate vectors.
            batch_size: Optional pipeline batch size. When omitted, the
                configured batch size of the embedding model is used.

        Raises:
            EmbeddingError: If the embedding model or pipeline configuration
                is invalid.
        """
        self._embedding_model = self._validate_embedding_model(
            embedding_model
        )
        self._model_name = self._resolve_model_name()
        self._dimension = self._resolve_dimension()
        self._batch_size = self._resolve_batch_size(batch_size)

        logger.info(
            "Initialized embedding pipeline with model '%s'.",
            self._model_name,
        )
        logger.info(
            "Embedding pipeline dimension: %d.",
            self._dimension,
        )
        logger.info(
            "Embedding pipeline batch size: %d.",
            self._batch_size,
        )

    def build(
        self,
        chunks: list[AnyChunk],
    ) -> list[EmbeddingRecord]:
        """Generate embeddings and attach embedding metadata to chunks.

        Invalid chunks and recoverable batch failures are logged and skipped.
        The relative order of successfully embedded chunks is preserved.

        Args:
            chunks: Retrieval chunks to process.

        Returns:
            Successfully embedded chunks in their original relative order.

        Raises:
            EmbeddingError: If the pipeline input container is invalid, the
                embedding model configuration is invalid, or generated
                embeddings have inconsistent dimensions.
        """
        self._validate_input(chunks)

        if not chunks:
            logger.info(
                "Embedding pipeline received no chunks to process."
            )
            return []

        logger.info(
            "Starting embedding pipeline for %d chunks.",
            len(chunks),
        )

        valid_chunks = self._validate_chunks(chunks)

        if not valid_chunks:
            logger.warning(
                "Embedding pipeline found no valid chunks to process."
            )
            return []

        embedding_records: list[EmbeddingRecord] = []

        for batch_number, batch in enumerate(
            self._batch_chunks(valid_chunks),
            start=1,
        ):
            logger.info(
                "Processing embedding batch %d with %d chunks.",
                batch_number,
                len(batch),
            )

            batch_records = self._process_batch(
                batch=batch,
                batch_number=batch_number,
            )

            embedding_records.extend(batch_records)

        skipped_count = len(chunks) - len(embedding_records)

        logger.info(
            "Embedding pipeline completed: %d embedded, %d skipped.",
            len(embedding_records),
            skipped_count,
        )

        return embedding_records

    def _process_batch(
        self,
        *,
        batch: list[AnyChunk],
        batch_number: int,
    ) -> list[EmbeddingRecord]:
        """Process one embedding batch.

        A failed multi-chunk batch is divided recursively so recoverable
        failures affecting one chunk do not prevent other valid chunks from
        being embedded. All embedding generation continues to use
        EmbeddingModel.encode_batch().

        Args:
            batch: Ordered chunks in the current batch.
            batch_number: One-based batch number used for logging.

        Returns:
            Successfully embedded chunks in their original relative order.

        Raises:
            EmbeddingError: If generated embeddings have fatal structural or
                dimensional inconsistencies.
        """
        try:
            embeddings = self._embed_batch(
                batch=batch,
                batch_number=batch_number,
            )
            self._validate_embeddings(
                embeddings=embeddings,
                expected_count=len(batch),
            )
            return self._attach_embeddings(
                chunks=batch,
                embeddings=embeddings,
            )
        except EmbeddingError as exc:
            if self._is_fatal_embedding_error(exc):
                raise

            if len(batch) == 1:
                logger.error(
                    "Skipping chunk '%s' after embedding failure: %s",
                    batch[0].chunk_id,
                    exc,
                )
                return []

            split_index = len(batch) // 2
            left_batch = batch[:split_index]
            right_batch = batch[split_index:]

            logger.warning(
                "Embedding batch %d failed with a recoverable error. "
                "Retrying as batches of %d and %d chunks: %s",
                batch_number,
                len(left_batch),
                len(right_batch),
                exc,
            )

            embedding_records: list[EmbeddingRecord] = []
            embedding_records.extend(
                self._process_batch(
                    batch=left_batch,
                    batch_number=batch_number,
                )
            )
            embedding_records.extend(
                self._process_batch(
                    batch=right_batch,
                    batch_number=batch_number,
                )
            )
            return embedding_records

    def _validate_chunks(
        self,
        chunks: list[AnyChunk],
    ) -> list[AnyChunk]:
        """Validate chunks and exclude invalid entries.

        Args:
            chunks: Retrieval chunks to validate.

        Returns:
            Valid chunks in their original relative order.
        """
        valid_chunks: list[AnyChunk] = []

        for index, chunk in enumerate(chunks):
            validation_error = self._get_chunk_validation_error(chunk)

            if validation_error is not None:
                logger.warning(
                    "Skipping invalid chunk at index %d: %s",
                    index,
                    validation_error,
                )
                continue

            valid_chunks.append(chunk)

        logger.info(
            "Validated chunks: %d valid, %d invalid.",
            len(valid_chunks),
            len(chunks) - len(valid_chunks),
        )

        return valid_chunks

    def _get_chunk_validation_error(
        self,
        chunk: object,
    ) -> str | None:
        """Return a validation error for a chunk when one exists.

        Args:
            chunk: Candidate retrieval chunk.

        Returns:
            Validation error text, or None when the chunk is valid.
        """
        if chunk is None:
            return "Chunk cannot be None."

        if not isinstance(chunk, Chunk):
            return (
                "Unsupported chunk type "
                f"'{type(chunk).__name__}'."
            )

        if not isinstance(chunk.chunk_id, str):
            return "Chunk ID must be a string."

        if not chunk.chunk_id.strip():
            return "Chunk ID cannot be blank."

        if not isinstance(chunk.content, str):
            return (
                f"Chunk '{chunk.chunk_id}' content must be a string."
            )

        if not chunk.content.strip():
            return (
                f"Chunk '{chunk.chunk_id}' content cannot be blank."
            )

        if chunk.title is not None:
            if not isinstance(chunk.title, str):
                return (
                    f"Chunk '{chunk.chunk_id}' title must be a string "
                    "or None."
                )

            if not chunk.title.strip():
                return (
                    f"Chunk '{chunk.chunk_id}' title cannot be blank."
                )

        if chunk.metadata is None:
            return (
                f"Chunk '{chunk.chunk_id}' metadata cannot be None."
            )

        if chunk.provenance is None:
            return (
                f"Chunk '{chunk.chunk_id}' provenance cannot be None."
            )

        if chunk.position is None:
            return (
                f"Chunk '{chunk.chunk_id}' position cannot be None."
            )

        return None

    def _batch_chunks(
        self,
        chunks: list[AnyChunk],
    ) -> Iterator[list[AnyChunk]]:
        """Yield deterministic batches while preserving chunk order.

        Args:
            chunks: Valid retrieval chunks.

        Yields:
            Ordered lists containing at most the configured batch size.
        """
        for start_index in range(0, len(chunks), self._batch_size):
            end_index = start_index + self._batch_size
            yield chunks[start_index:end_index]

    def _embed_batch(
        self,
        *,
        batch: list[AnyChunk],
        batch_number: int,
    ) -> NDArray[np.float32]:
        """Generate embeddings for one batch.

        Args:
            batch: Ordered chunk batch.
            batch_number: One-based batch number used for logging.

        Returns:
            Generated embedding matrix.

        Raises:
            EmbeddingError: If embedding generation fails.
        """
        texts = [chunk.content for chunk in batch]

        try:
            embeddings = self._embedding_model.encode_batch(texts)
        except EmbeddingError:
            logger.exception(
                "Embedding model failed for batch %d containing %d chunks.",
                batch_number,
                len(batch),
            )
            raise
        except Exception as exc:
            logger.exception(
                "Unexpected embedding failure for batch %d containing "
                "%d chunks.",
                batch_number,
                len(batch),
            )
            raise EmbeddingError(
                "Unexpected failure while embedding batch "
                f"{batch_number} containing {len(batch)} chunks."
            ) from exc

        return np.asarray(
            embeddings,
            dtype=np.float32,
        )

    def _validate_embeddings(
        self,
        *,
        embeddings: NDArray[np.float32],
        expected_count: int,
    ) -> None:
        """Validate an embedding matrix.

        Args:
            embeddings: Matrix generated by the embedding model.
            expected_count: Number of vectors expected for the batch.

        Raises:
            EmbeddingError: If the matrix has an invalid structure,
                inconsistent dimensions, non-finite values, or unnormalized
                vectors.
        """
        if not isinstance(embeddings, np.ndarray):
            raise EmbeddingError(
                "Embedding model returned a non-NumPy result."
            )

        if embeddings.ndim != 2:
            raise EmbeddingError(
                "Embedding model returned an invalid matrix rank: "
                f"{embeddings.ndim}; expected 2."
            )

        actual_count, actual_dimension = embeddings.shape

        if actual_count != expected_count:
            raise EmbeddingError(
                "Embedding count mismatch: "
                f"received {actual_count}, expected {expected_count}."
            )

        if actual_dimension != self._dimension:
            raise EmbeddingError(
                "Embedding dimension mismatch: "
                f"received {actual_dimension}, "
                f"expected {self._dimension}."
            )

        if not np.isfinite(embeddings).all():
            raise EmbeddingError(
                "Embedding batch contains NaN or infinite values."
            )

        norms = np.linalg.norm(
            embeddings,
            axis=1,
        )

        if not np.allclose(
            norms,
            self._NORMALIZATION_TARGET,
            atol=self._NORMALIZATION_TOLERANCE,
        ):
            raise EmbeddingError(
                "One or more embedding vectors are not normalized."
            )

    def _attach_embeddings(
        self,
        *,
        chunks: list[AnyChunk],
        embeddings: NDArray[np.float32],
    ) -> list[EmbeddingRecord]:
        """Attach embedding metadata to successfully embedded chunks.

        Each EmbeddingRecord stores

        • original chunk

        • embedding vector

        • embedding identifier

        • embedding model

        • embedding dimension

        These records are consumed by the FAISS builder.

        Args:
            chunks: Ordered chunks represented by the embedding matrix.
            embeddings: Validated embedding matrix.

        Returns:
            New chunk instances containing embedding metadata.

        Raises:
            EmbeddingError: If chunk and vector counts are inconsistent.
        """
        if len(chunks) != embeddings.shape[0]:
            raise EmbeddingError(
                "Cannot attach embeddings because the chunk and vector "
                "counts are inconsistent."
            )

        embedding_records: list[EmbeddingRecord] = []

        for chunk, embedding in zip(chunks, embeddings):
            try:
                embedding_record = EmbeddingRecord(
                    chunk=chunk,
                    embedding=embedding,
                    embedding_id=self._build_embedding_id(
                        chunk.chunk_id
                    ),
                    model_name=self._model_name,
                    dimension=self._dimension,
                )
            except Exception:
                logger.exception(
                    "Failed to attach embedding metadata to chunk '%s'.",
                    chunk.chunk_id,
                )
                logger.warning(
                    "Skipping chunk '%s' because embedding metadata could "
                    "not be attached.",
                    chunk.chunk_id,
                )
                continue

            embedding_records.append(
                embedding_record
            )

            logger.debug(
                "Attached embedding metadata to chunk '%s' using model '%s'.",
                chunk.chunk_id,
                self._model_name,
            )

        return embedding_records

    def _build_embedding_id(
        self,
        chunk_id: str,
    ) -> str:
        """Build a deterministic embedding identifier.

        Args:
            chunk_id: Stable retrieval chunk identifier.

        Returns:
            Deterministic SHA-1-based embedding identifier.
        """
        hash_input = (
            f"{chunk_id}|"
            f"{self._model_name}"
        )
        digest = hashlib.new(
            self._HASH_ALGORITHM,
            hash_input.encode("utf-8"),
        ).hexdigest()[:self._HASH_LENGTH]

        return f"{self._EMBEDDING_ID_PREFIX}_{digest}"

    @staticmethod
    def _validate_input(
        chunks: list[AnyChunk],
    ) -> None:
        """Validate the pipeline input container.

        Args:
            chunks: Candidate retrieval chunk list.

        Raises:
            EmbeddingError: If chunks is None or is not a list.
        """
        if chunks is None:
            raise EmbeddingError(
                "Embedding pipeline chunks cannot be None."
            )

        if not isinstance(chunks, list):
            raise EmbeddingError(
                "Embedding pipeline input must be a list."
            )

    @staticmethod
    def _validate_embedding_model(
        embedding_model: EmbeddingModel,
    ) -> EmbeddingModel:
        """Validate the injected embedding model.

        Args:
            embedding_model: Candidate embedding model.

        Returns:
            Validated embedding model.

        Raises:
            EmbeddingError: If the embedding model is invalid.
        """
        if embedding_model is None:
            raise EmbeddingError(
                "Embedding model cannot be None."
            )

        if not isinstance(embedding_model, EmbeddingModel):
            raise EmbeddingError(
                "Embedding model must be an EmbeddingModel instance."
            )

        if not callable(
            getattr(embedding_model, "encode_batch", None)
        ):
            raise EmbeddingError(
                "Embedding model must provide encode_batch()."
            )

        return embedding_model

    def _resolve_model_name(self) -> str:
        """Resolve and validate the configured embedding model name.

        Returns:
            Non-blank embedding model name.

        Raises:
            EmbeddingError: If the model name is invalid.
        """
        try:
            model_name = self._embedding_model.model_name
        except Exception as exc:
            raise EmbeddingError(
                "Unable to read the embedding model name."
            ) from exc

        if not isinstance(model_name, str):
            raise EmbeddingError(
                "Embedding model name must be a string."
            )

        if not model_name.strip():
            raise EmbeddingError(
                "Embedding model name cannot be blank."
            )

        return model_name

    def _resolve_dimension(self) -> int:
        """Resolve and validate the embedding dimension.

        Returns:
            Positive embedding dimension.

        Raises:
            EmbeddingError: If the embedding dimension is invalid.
        """
        try:
            dimension = self._embedding_model.dimension
        except Exception as exc:
            raise EmbeddingError(
                "Unable to read the embedding model dimension."
            ) from exc

        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise EmbeddingError(
                "Embedding dimension must be an integer."
            )

        if dimension <= 0:
            raise EmbeddingError(
                "Embedding dimension must be positive."
            )

        return dimension

    def _resolve_batch_size(
        self,
        batch_size: int | None,
    ) -> int:
        """Resolve and validate the pipeline batch size.

        Args:
            batch_size: Optional explicit pipeline batch size.

        Returns:
            Positive pipeline batch size.

        Raises:
            EmbeddingError: If the batch size is invalid.
        """
        resolved_batch_size = batch_size

        if resolved_batch_size is None:
            try:
                resolved_batch_size = self._embedding_model.batch_size
            except Exception as exc:
                raise EmbeddingError(
                    "Unable to read the embedding model batch size."
                ) from exc

        if (
            isinstance(resolved_batch_size, bool)
            or not isinstance(resolved_batch_size, int)
        ):
            raise EmbeddingError(
                "Embedding pipeline batch size must be an integer."
            )

        if resolved_batch_size <= 0:
            raise EmbeddingError(
                "Embedding pipeline batch size must be positive."
            )

        return resolved_batch_size

    @staticmethod
    def _is_fatal_embedding_error(
        error: EmbeddingError,
    ) -> bool:
        """Return whether an embedding error is fatal for the pipeline.

        Args:
            error: Embedding error raised during batch processing.

        Returns:
            True for structural or dimensional model failures.
        """
        message = str(error).lower()

        fatal_indicators = (
            "dimension mismatch",
            "invalid matrix rank",
            "non-numpy result",
            "embedding count mismatch",
            "chunk and vector counts are inconsistent",
        )

        return any(
            indicator in message
            for indicator in fatal_indicators
        )
