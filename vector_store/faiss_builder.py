from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Final

import faiss
import numpy as np
from numpy.typing import NDArray

from config.logger import get_logger
from exceptions.base import RetrievalError
from schemas.embedding_metadata_record import EmbeddingMetadataRecord
from schemas.embedding_record import EmbeddingRecord
from schemas.index_metadata import IndexMetadata


logger = get_logger(__name__)


class FAISSBuilderError(RetrievalError):
    """Raised when FAISS index construction or persistence fails."""


class FAISSValidationError(FAISSBuilderError):
    """Raised when embedding records fail FAISS validation."""


class FAISSBuilder:
    """Build and persist a FAISS inner-product vector index."""

    PROJECT_NAME: Final[str] = "Financial Research Agent"
    SCHEMA_VERSION: Final[str] = "1.0.0"
    INDEX_TYPE: Final[str] = "IndexFlatIP"
    METRIC: Final[str] = "IP"
    DEFAULT_OUTPUT_DIRECTORY: Final[Path] = Path("vector_index")
    INDEX_FILE_NAME: Final[str] = "faiss_index.bin"
    EMBEDDING_METADATA_FILE_NAME: Final[str] = "embedding_metadata.json"
    INDEX_METADATA_FILE_NAME: Final[str] = "index_metadata.json"
    NORMALIZATION_TARGET: Final[float] = 1.0
    NORMALIZATION_TOLERANCE: Final[float] = 1e-3
    JSON_INDENT: Final[int] = 2

    def __init__(
        self,
        records: list[EmbeddingRecord],
        output_directory: Path | str = DEFAULT_OUTPUT_DIRECTORY,
    ) -> None:
        """Initialize the FAISS builder.

        Args:
            records: Ordered embedding records to index.
            output_directory: Directory for persisted index artifacts.

        Raises:
            FAISSValidationError: If the output directory is invalid.
        """
        self._records = records
        self._output_directory = self._validate_output_directory(
            output_directory
        )
        self._dimension: int | None = None
        self._model_name: str | None = None
        self._matrix: NDArray[np.float32] | None = None
        self._index: faiss.Index | None = None
        self._embedding_metadata: list[EmbeddingMetadataRecord] | None = None
        self._index_metadata: IndexMetadata | None = None

    def build(self) -> faiss.Index:
        """Build and return a populated FAISS IndexFlatIP index.

        Returns:
            Populated FAISS index.

        Raises:
            FAISSValidationError: If any record or embedding is invalid.
            FAISSBuilderError: If index construction fails.
        """
        logger.info(
            "Starting FAISS index build for %d embedding records.",
            self._safe_record_count(),
        )
        logger.info("Validating embedding records.")
        self._validate_records()
        logger.info("Creating embedding matrix.")
        matrix = self._create_matrix()
        logger.info("Creating FAISS IndexFlatIP index.")
        index = self._create_index(matrix)
        logger.info("Creating ordered embedding metadata.")
        embedding_metadata = self._create_embedding_metadata()
        logger.info("Creating index metadata.")
        index_metadata = self._create_index_metadata(
            index=index,
            matrix=matrix,
        )

        self._matrix = matrix
        self._index = index
        self._embedding_metadata = embedding_metadata
        self._index_metadata = index_metadata

        logger.info(
            "FAISS index build completed with %d vectors.",
            int(index.ntotal),
        )
        return index

    def save(self) -> None:
        """Build when necessary and save all three index artifacts.

        Raises:
            FAISSBuilderError: If an artifact cannot be created or saved.
        """
        logger.info(
            "Starting FAISS artifact save to '%s'.",
            self._output_directory,
        )
        if not self._is_built():
            logger.info("FAISS index is not built; building before save.")
            self.build()

        try:
            self._output_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.exception(
                "Failed to create output directory '%s'.",
                self._output_directory,
            )
            raise FAISSBuilderError(
                "Failed to create FAISS output directory "
                f"'{self._output_directory}'."
            ) from exc

        logger.info("Saving FAISS binary index.")
        self._save_index(self._require_index())
        logger.info("Saving embedding metadata.")
        self._save_embedding_metadata(
            self._require_embedding_metadata()
        )
        logger.info("Saving index metadata.")
        self._save_index_metadata(self._require_index_metadata())
        logger.info(
            "FAISS artifacts saved successfully to '%s'.",
            self._output_directory,
        )

    def _validate_records(self) -> None:
        """Validate records and all cross-record invariants."""
        if self._records is None:
            raise FAISSValidationError("Embedding records cannot be None.")
        if not isinstance(self._records, list):
            raise FAISSValidationError("Embedding records must be a list.")
        if not self._records:
            raise FAISSValidationError(
                "At least one EmbeddingRecord is required."
            )

        embedding_ids: set[str] = set()
        chunk_ids: set[str] = set()
        model_name: str | None = None
        dimension: int | None = None

        for row, record in enumerate(self._records):
            if not isinstance(record, EmbeddingRecord):
                raise FAISSValidationError(
                    f"Record at row {row} must be an EmbeddingRecord."
                )
            if record.chunk is None:
                raise FAISSValidationError(
                    f"EmbeddingRecord at row {row} has no chunk."
                )

            embedding_id = self._require_non_blank_string(
                record.embedding_id,
                f"EmbeddingRecord at row {row} embedding_id",
            )
            chunk_id = self._require_non_blank_string(
                record.chunk.chunk_id,
                f"EmbeddingRecord at row {row} chunk_id",
            )
            current_model = self._require_non_blank_string(
                record.model_name,
                f"EmbeddingRecord at row {row} model_name",
            )
            current_dimension = record.dimension

            if embedding_id in embedding_ids:
                raise FAISSValidationError(
                    f"Duplicate embedding_id detected: '{embedding_id}'."
                )
            if chunk_id in chunk_ids:
                raise FAISSValidationError(
                    f"Duplicate chunk_id detected: '{chunk_id}'."
                )
            embedding_ids.add(embedding_id)
            chunk_ids.add(chunk_id)

            if (
                isinstance(current_dimension, bool)
                or not isinstance(current_dimension, int)
                or current_dimension <= 0
            ):
                raise FAISSValidationError(
                    f"EmbeddingRecord at row {row} has invalid dimension."
                )

            if model_name is None:
                model_name = current_model
            elif current_model != model_name:
                raise FAISSValidationError(
                    f"Model mismatch at row {row}: received "
                    f"'{current_model}', expected '{model_name}'."
                )

            if dimension is None:
                dimension = current_dimension
            elif current_dimension != dimension:
                raise FAISSValidationError(
                    f"Dimension mismatch at row {row}: received "
                    f"{current_dimension}, expected {dimension}."
                )

            self._validate_embedding(
                embedding=record.embedding,
                expected_dimension=current_dimension,
                row=row,
            )

        if model_name is None or dimension is None:
            raise FAISSValidationError(
                "Unable to resolve embedding model configuration."
            )
        self._model_name = model_name
        self._dimension = dimension
        logger.info(
            "Validated %d records using model '%s' and dimension %d.",
            len(self._records),
            model_name,
            dimension,
        )

    def _validate_embedding(
        self,
        *,
        embedding: NDArray[np.float32],
        expected_dimension: int,
        row: int,
    ) -> None:
        """Validate one embedding vector."""
        if embedding is None:
            raise FAISSValidationError(
                f"EmbeddingRecord at row {row} has no embedding."
            )
        if not isinstance(embedding, np.ndarray):
            raise FAISSValidationError(
                f"Embedding at row {row} must be a NumPy array."
            )
        if embedding.dtype != np.float32:
            raise FAISSValidationError(
                f"Embedding at row {row} has dtype {embedding.dtype}; "
                "expected float32."
            )
        if embedding.ndim != 1:
            raise FAISSValidationError(
                f"Embedding at row {row} must be one-dimensional."
            )
        if embedding.shape != (expected_dimension,):
            raise FAISSValidationError(
                f"Embedding at row {row} has shape {embedding.shape}; "
                f"expected ({expected_dimension},)."
            )
        if not np.isfinite(embedding).all():
            raise FAISSValidationError(
                f"Embedding at row {row} contains NaN or infinite values."
            )
        norm = float(np.linalg.norm(embedding))
        if not np.isclose(
            norm,
            self.NORMALIZATION_TARGET,
            atol=self.NORMALIZATION_TOLERANCE,
        ):
            raise FAISSValidationError(
                f"Embedding at row {row} is not normalized (norm={norm})."
            )

    def _create_matrix(self) -> NDArray[np.float32]:
        """Create a contiguous float32 embedding matrix."""
        dimension = self._require_dimension()
        try:
            matrix = np.ascontiguousarray(
                np.stack(
                    [record.embedding for record in self._records],
                    axis=0,
                ),
                dtype=np.float32,
            )
        except (TypeError, ValueError, MemoryError) as exc:
            logger.exception("Failed to create embedding matrix.")
            raise FAISSBuilderError(
                "Failed to create the FAISS embedding matrix."
            ) from exc

        expected_shape = (len(self._records), dimension)
        if matrix.shape != expected_shape:
            raise FAISSValidationError(
                f"Matrix shape {matrix.shape} does not match "
                f"{expected_shape}."
            )
        if matrix.dtype != np.float32 or not matrix.flags.c_contiguous:
            raise FAISSValidationError(
                "Embedding matrix must be C-contiguous float32."
            )
        if not np.isfinite(matrix).all():
            raise FAISSValidationError(
                "Embedding matrix contains non-finite values."
            )
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(
            norms,
            self.NORMALIZATION_TARGET,
            atol=self.NORMALIZATION_TOLERANCE,
        ):
            raise FAISSValidationError(
                "One or more matrix rows are not normalized."
            )
        logger.info(
            "Created embedding matrix with shape %s.",
            matrix.shape,
        )
        return matrix

    def _create_index(
        self,
        matrix: NDArray[np.float32],
    ) -> faiss.Index:
        """Create and populate an IndexFlatIP index."""
        dimension = self._require_dimension()
        try:
            index = faiss.IndexFlatIP(dimension)
            index.add(matrix)
        except Exception as exc:
            logger.exception("Failed to create or populate FAISS index.")
            raise FAISSBuilderError(
                "Failed to create or populate FAISS IndexFlatIP."
            ) from exc
        if int(index.d) != dimension:
            raise FAISSValidationError("FAISS index dimension mismatch.")
        if int(index.ntotal) != len(self._records):
            raise FAISSValidationError("FAISS index vector count mismatch.")
        logger.info("Created index containing %d vectors.", int(index.ntotal))
        return index

    def _create_embedding_metadata(
        self,
    ) -> list[EmbeddingMetadataRecord]:
        """Create metadata in exact FAISS row order."""
        result: list[EmbeddingMetadataRecord] = []

        for row, record in enumerate(self._records):
            chunk = record.chunk
            metadata = chunk.metadata

            if metadata is None:
                raise FAISSValidationError(
                    f"Chunk '{chunk.chunk_id}' has no metadata."
                )

            chunk_type = getattr(
                metadata.chunk_type,
                "value",
                metadata.chunk_type,
            )

            company_name = metadata.company_name
            if not isinstance(company_name, str) or not company_name.strip():
                raise FAISSValidationError(
                    f"Chunk '{chunk.chunk_id}' has no valid company_name."
                )

            title = chunk.title
            if not isinstance(title, str) or not title.strip():
                raise FAISSValidationError(
                    f"Chunk '{chunk.chunk_id}' has no valid title."
                )

            try:
                EmbeddingMetadataRecord(
                    faiss_row=row,
                    embedding_id=record.embedding_id,
                    chunk_id=chunk.chunk_id,
                    ticker=metadata.ticker,
                    company_name=metadata.company_name,
                    fiscal_year=metadata.fiscal_year,
                    chunk_type=str(chunk_type),
                    section_key=metadata.section_key,
                    section_name=metadata.section_name,
                    title=chunk.title,
                    content=chunk.content,

                    row_index=metadata.row_index,
                    metric_name=metadata.metric_name,
                )
            except Exception as exc:
                raise FAISSValidationError(
                    "Failed to create embedding metadata for "
                    f"FAISS row {row} and chunk '{chunk.chunk_id}'."
                ) from exc

            result.append(metadata_record)

        if len(result) != len(self._records):
            raise FAISSValidationError(
                "Embedding metadata count does not match record count."
            )

        for expected_row, metadata_record in enumerate(result):
            if metadata_record.faiss_row != expected_row:
                raise FAISSValidationError(
                    "Embedding metadata row order is inconsistent."
                )

        logger.info("Created %d metadata rows.", len(result))
        return result

    def _create_index_metadata(
        self,
        *,
        index: faiss.Index,
        matrix: NDArray[np.float32],
    ) -> IndexMetadata:
        """Create validated metadata describing the index."""
        try:
            return IndexMetadata(
                project_name=self.PROJECT_NAME,
                schema_version=self.SCHEMA_VERSION,
                model_name=self._require_model_name(),
                index_type=self.INDEX_TYPE,
                metric=self.METRIC,
                dimension=self._require_dimension(),
                vector_count=int(index.ntotal),
                normalized=True,
                faiss_version=self._faiss_version(),
                matrix_checksum=self._matrix_checksum(matrix),
            )
        except Exception as exc:
            logger.exception("Failed to create index metadata.")
            raise FAISSBuilderError(
                "Failed to create FAISS index metadata."
            ) from exc

    def _save_index(self, index: faiss.Index) -> None:
        """Save and verify the FAISS binary index atomically."""
        destination = self._output_directory / self.INDEX_FILE_NAME
        temporary = destination.with_name(f".{destination.name}.tmp")

        try:
            faiss.write_index(index, str(temporary))
            loaded = faiss.read_index(str(temporary))

            if int(loaded.ntotal) != int(index.ntotal):
                raise FAISSBuilderError(
                    "Saved index verification failed: vector count mismatch."
                )
            if int(loaded.d) != int(index.d):
                raise FAISSBuilderError(
                    "Saved index verification failed: dimension mismatch."
                )
            if not isinstance(loaded, faiss.IndexFlatIP):
                raise FAISSBuilderError(
                    "Saved index verification failed: unexpected index type."
                )

            os.replace(temporary, destination)
        except Exception as exc:
            self._remove_temporary_file(temporary)
            logger.exception("Failed to save FAISS index.")
            if isinstance(exc, FAISSBuilderError):
                raise
            raise FAISSBuilderError(
                f"Failed to save FAISS index to '{destination}'."
            ) from exc

        logger.info("Saved FAISS index to '%s'.", destination)

    def _save_embedding_metadata(
        self,
        embedding_metadata: list[EmbeddingMetadataRecord],
    ) -> None:
        """Save ordered embedding metadata atomically."""
        destination = (
            self._output_directory / self.EMBEDDING_METADATA_FILE_NAME
        )
        try:
            content = json.dumps(
                [
                    record.model_dump(mode="json")
                    for record in embedding_metadata
                ],
                ensure_ascii=False,
                indent=self.JSON_INDENT,
            )
        except (TypeError, ValueError) as exc:
            raise FAISSBuilderError(
                "Failed to serialize embedding metadata."
            ) from exc
        self._write_text_atomically(destination, f"{content}\n")

    def _save_index_metadata(
        self,
        index_metadata: IndexMetadata,
    ) -> None:
        """Save index metadata atomically."""
        destination = self._output_directory / self.INDEX_METADATA_FILE_NAME
        try:
            content = index_metadata.model_dump_json(indent=self.JSON_INDENT)
        except Exception as exc:
            raise FAISSBuilderError(
                "Failed to serialize index metadata."
            ) from exc
        self._write_text_atomically(destination, f"{content}\n")

    def _write_text_atomically(
        self,
        destination: Path,
        content: str,
    ) -> None:
        """Write one UTF-8 text artifact atomically."""
        temporary = destination.with_name(f".{destination.name}.tmp")
        try:
            temporary.write_text(
                content,
                encoding="utf-8",
                newline="\n",
            )
            os.replace(temporary, destination)
        except OSError as exc:
            self._remove_temporary_file(temporary)
            logger.exception("Failed to save '%s'.", destination)
            raise FAISSBuilderError(
                f"Failed to save artifact '{destination}'."
            ) from exc

    @staticmethod
    def _validate_output_directory(
        output_directory: Path | str,
    ) -> Path:
        """Validate and normalize the output directory."""
        if output_directory is None:
            raise FAISSValidationError(
                "FAISS output directory cannot be None."
            )
        if not isinstance(output_directory, (Path, str)):
            raise FAISSValidationError(
                "FAISS output directory must be a Path or string."
            )
        if isinstance(output_directory, str):
            if not output_directory.strip():
                raise FAISSValidationError(
                    "FAISS output directory cannot be blank."
                )
            path = Path(output_directory.strip())
        else:
            path = output_directory
        if path.exists() and not path.is_dir():
            raise FAISSValidationError(
                f"FAISS output path is not a directory: '{path}'."
            )
        return path

    @staticmethod
    def _require_non_blank_string(value: object, name: str) -> str:
        """Return a stripped non-blank string."""
        if not isinstance(value, str) or not value.strip():
            raise FAISSValidationError(
                f"{name} must be a non-blank string."
            )
        return value.strip()

    def _require_dimension(self) -> int:
        """Return the validated embedding dimension."""
        if self._dimension is None or self._dimension <= 0:
            raise FAISSBuilderError(
                "Embedding dimension has not been initialized."
            )
        return self._dimension

    def _require_model_name(self) -> str:
        """Return the validated model name."""
        if self._model_name is None or not self._model_name.strip():
            raise FAISSBuilderError(
                "Embedding model name has not been initialized."
            )
        return self._model_name

    def _require_index(self) -> faiss.Index:
        """Return the built FAISS index."""
        if self._index is None:
            raise FAISSBuilderError("FAISS index has not been built.")
        return self._index

    def _require_embedding_metadata(self) -> list[dict[str, Any]]:
        """Return generated embedding metadata."""
        if self._embedding_metadata is None:
            raise FAISSBuilderError(
                "Embedding metadata has not been generated."
            )
        return self._embedding_metadata

    def _require_index_metadata(self) -> IndexMetadata:
        """Return generated index metadata."""
        if self._index_metadata is None:
            raise FAISSBuilderError(
                "Index metadata has not been generated."
            )
        return self._index_metadata

    def _is_built(self) -> bool:
        """Return whether all in-memory artifacts exist."""
        return (
            self._matrix is not None
            and self._index is not None
            and self._embedding_metadata is not None
            and self._index_metadata is not None
        )

    def _safe_record_count(self) -> int:
        """Return record count without raising."""
        return len(self._records) if isinstance(self._records, list) else 0

    @staticmethod
    def _matrix_checksum(
        matrix: NDArray[np.float32],
    ) -> str:
        """Calculate a deterministic SHA-256 matrix checksum."""
        if not isinstance(matrix, np.ndarray):
            raise FAISSValidationError(
                "Matrix checksum input must be a NumPy array."
            )
        if matrix.dtype != np.float32:
            raise FAISSValidationError(
                "Matrix checksum input must use float32 values."
            )
        if matrix.ndim != 2:
            raise FAISSValidationError(
                "Matrix checksum input must be two-dimensional."
            )

        contiguous_matrix = np.ascontiguousarray(
            matrix,
            dtype=np.float32,
        )
        return hashlib.sha256(
            contiguous_matrix.tobytes(order="C")
        ).hexdigest()

    @staticmethod
    def _faiss_version() -> str:
        """Return the installed FAISS version."""
        version = getattr(faiss, "__version__", None)
        if not isinstance(version, str) or not version.strip():
            raise FAISSBuilderError(
                "Unable to determine the installed FAISS version."
            )
        return version.strip()

    @staticmethod
    def _remove_temporary_file(path: Path) -> None:
        """Remove a temporary artifact when present."""
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                "Unable to remove temporary file '%s'.",
                path,
                exc_info=True,
            )
