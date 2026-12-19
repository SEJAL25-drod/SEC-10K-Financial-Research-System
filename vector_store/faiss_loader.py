from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import faiss

from config.logger import get_logger
from exceptions.base import RetrievalError
from schemas.embedding_metadata_record import EmbeddingMetadataRecord
from schemas.index_metadata import IndexMetadata
from schemas.loaded_index import LoadedIndex


logger = get_logger(__name__)


class FAISSLoaderError(RetrievalError):
    """Raised when FAISS index artifacts cannot be loaded."""


class FAISSValidationError(FAISSLoaderError):
    """Raised when loaded FAISS index artifacts fail validation."""


class FAISSLoader:
    """Load and validate persisted FAISS index artifacts."""

    DEFAULT_INPUT_DIRECTORY: Final[Path] = Path("vector_index")
    INDEX_FILE_NAME: Final[str] = "faiss_index.bin"
    EMBEDDING_METADATA_FILE_NAME: Final[str] = "embedding_metadata.json"
    INDEX_METADATA_FILE_NAME: Final[str] = "index_metadata.json"

    def __init__(
        self,
        input_directory: Path | str = DEFAULT_INPUT_DIRECTORY,
    ) -> None:
        """Initialize the FAISS loader.

        Args:
            input_directory: Directory containing the persisted FAISS index
                and metadata artifacts.

        Raises:
            FAISSValidationError: If the input directory argument is invalid.
        """
        self._input_directory = self._validate_input_directory(
            input_directory
        )

    def load(self) -> LoadedIndex:
        """Load and validate all persisted FAISS artifacts.

        Returns:
            Fully validated LoadedIndex containing the FAISS index,
            embedding metadata, index metadata, dimension, and vector count.

        Raises:
            FAISSLoaderError: If an artifact cannot be read or loaded.
            FAISSValidationError: If an artifact or cross-artifact invariant
                is invalid.
        """
        logger.info(
            "Loading directory '%s'.",
            self._input_directory,
        )
        self._validate_directory()

        logger.info(
            "Loading FAISS index from '%s'.",
            self._index_path,
        )
        index = self._load_index()

        logger.info(
            "Loading embedding metadata from '%s'.",
            self._embedding_metadata_path,
        )
        embedding_metadata = self._load_embedding_metadata()

        logger.info(
            "Loading index metadata from '%s'.",
            self._index_metadata_path,
        )
        index_metadata = self._load_index_metadata()

        logger.info("Validating loaded FAISS artifacts.")
        self._validate_loaded_data(
            index=index,
            embedding_metadata=embedding_metadata,
            index_metadata=index_metadata,
        )

        try:
            loaded_index = LoadedIndex(
                index=index,
                embedding_metadata=embedding_metadata,
                index_metadata=index_metadata,
                dimension=int(index.d),
                vector_count=int(index.ntotal),
            )
        except Exception as exc:
            logger.exception("LoadedIndex validation failed.")
            raise FAISSValidationError(
                "Failed to create a valid LoadedIndex from the loaded "
                "FAISS artifacts."
            ) from exc

        logger.info(
            "Successfully loaded index with %d vectors and dimension %d.",
            loaded_index.vector_count,
            loaded_index.dimension,
        )
        return loaded_index

    def _validate_directory(self) -> None:
        """Validate the input directory and required artifact files.

        Raises:
            FAISSValidationError: If the directory or a required artifact is
                missing, invalid, or empty.
            FAISSLoaderError: If artifact file information cannot be read.
        """
        if not self._input_directory.exists():
            raise FAISSValidationError(
                "FAISS input directory does not exist: "
                f"'{self._input_directory}'."
            )

        if not self._input_directory.is_dir():
            raise FAISSValidationError(
                "FAISS input path is not a directory: "
                f"'{self._input_directory}'."
            )

        required_files = (
            self._index_path,
            self._embedding_metadata_path,
            self._index_metadata_path,
        )

        for artifact_path in required_files:
            if not artifact_path.exists():
                raise FAISSValidationError(
                    f"Required FAISS artifact is missing: '{artifact_path}'."
                )

            if not artifact_path.is_file():
                raise FAISSValidationError(
                    f"FAISS artifact is not a file: '{artifact_path}'."
                )

            try:
                artifact_size = artifact_path.stat().st_size
            except OSError as exc:
                logger.exception(
                    "Failed to inspect FAISS artifact '%s'.",
                    artifact_path,
                )
                raise FAISSLoaderError(
                    f"Failed to inspect FAISS artifact '{artifact_path}'."
                ) from exc

            if artifact_size <= 0:
                raise FAISSValidationError(
                    f"FAISS artifact is empty: '{artifact_path}'."
                )

    def _load_index(self) -> faiss.Index:
        """Load the persisted FAISS binary index.

        Returns:
            Loaded FAISS index.

        Raises:
            FAISSLoaderError: If FAISS cannot load the binary index.
            FAISSValidationError: If the loaded object is not a valid FAISS
                index.
        """
        try:
            index = faiss.read_index(str(self._index_path))
        except Exception as exc:
            logger.exception(
                "Failed to load FAISS index from '%s'.",
                self._index_path,
            )
            raise FAISSLoaderError(
                f"Failed to load FAISS index from '{self._index_path}'."
            ) from exc

        if not isinstance(index, faiss.Index):
            raise FAISSValidationError(
                "The loaded FAISS artifact is not a FAISS index."
            )

        dimension = int(index.d)
        vector_count = int(index.ntotal)

        if dimension <= 0:
            raise FAISSValidationError(
                "Loaded FAISS index has an invalid dimension: "
                f"{dimension}."
            )

        if vector_count < 0:
            raise FAISSValidationError(
                "Loaded FAISS index has an invalid vector count: "
                f"{vector_count}."
            )

        return index

    def _load_embedding_metadata(
        self,
    ) -> list[EmbeddingMetadataRecord]:
        """Load and validate ordered embedding metadata records.

        Returns:
            Validated embedding metadata records in FAISS row order.

        Raises:
            FAISSLoaderError: If the metadata file cannot be read.
            FAISSValidationError: If the JSON or a metadata record is invalid.
        """
        payload = self._read_json(self._embedding_metadata_path)

        if not isinstance(payload, list):
            raise FAISSValidationError(
                "Embedding metadata must contain a JSON array."
            )

        records: list[EmbeddingMetadataRecord] = []

        for row, item in enumerate(payload):
            if not isinstance(item, dict):
                raise FAISSValidationError(
                    "Embedding metadata item at row "
                    f"{row} must be a JSON object."
                )

            try:
                record = EmbeddingMetadataRecord.model_validate(item)
            except Exception as exc:
                raise FAISSValidationError(
                    "Embedding metadata record at row "
                    f"{row} failed schema validation."
                ) from exc

            records.append(record)

        return records

    def _load_index_metadata(self) -> IndexMetadata:
        """Load and validate index metadata.

        Returns:
            Validated IndexMetadata instance.

        Raises:
            FAISSLoaderError: If the metadata file cannot be read.
            FAISSValidationError: If the JSON or schema is invalid.
        """
        payload = self._read_json(self._index_metadata_path)

        if not isinstance(payload, dict):
            raise FAISSValidationError(
                "Index metadata must contain a JSON object."
            )

        try:
            return IndexMetadata.model_validate(payload)
        except Exception as exc:
            raise FAISSValidationError(
                "Index metadata failed schema validation."
            ) from exc

    def _validate_loaded_data(
        self,
        *,
        index: faiss.Index,
        embedding_metadata: list[EmbeddingMetadataRecord],
        index_metadata: IndexMetadata,
    ) -> None:
        """Validate consistency across all loaded FAISS artifacts.

        Args:
            index: Loaded FAISS index.
            embedding_metadata: Loaded embedding metadata records.
            index_metadata: Loaded index metadata.

        Raises:
            FAISSValidationError: If a loaded artifact is inconsistent.
        """
        if not isinstance(index, faiss.Index):
            raise FAISSValidationError(
                "Loaded index must be a FAISS index."
            )

        if not isinstance(embedding_metadata, list):
            raise FAISSValidationError(
                "Embedding metadata must be a list."
            )

        if not isinstance(index_metadata, IndexMetadata):
            raise FAISSValidationError(
                "Index metadata must be an IndexMetadata instance."
            )

        faiss_dimension = int(index.d)
        faiss_vector_count = int(index.ntotal)
        embedding_metadata_count = len(embedding_metadata)

        if embedding_metadata_count != faiss_vector_count:
            raise FAISSValidationError(
                "Embedding metadata count does not match FAISS vector count: "
                f"metadata={embedding_metadata_count}, "
                f"faiss={faiss_vector_count}."
            )

        if index_metadata.dimension != faiss_dimension:
            raise FAISSValidationError(
                "Index metadata dimension does not match FAISS dimension: "
                f"metadata={index_metadata.dimension}, "
                f"faiss={faiss_dimension}."
            )

        if index_metadata.vector_count != faiss_vector_count:
            raise FAISSValidationError(
                "Index metadata vector count does not match FAISS vector "
                f"count: metadata={index_metadata.vector_count}, "
                f"faiss={faiss_vector_count}."
            )

        embedding_ids: set[str] = set()
        chunk_ids: set[str] = set()

        for expected_row, record in enumerate(embedding_metadata):
            if not isinstance(record, EmbeddingMetadataRecord):
                raise FAISSValidationError(
                    "Embedding metadata item at row "
                    f"{expected_row} is not an EmbeddingMetadataRecord."
                )

            if record.faiss_row != expected_row:
                raise FAISSValidationError(
                    "Embedding metadata FAISS row mismatch at position "
                    f"{expected_row}: received {record.faiss_row}."
                )

            if record.embedding_id in embedding_ids:
                raise FAISSValidationError(
                    "Duplicate embedding_id detected in embedding metadata: "
                    f"'{record.embedding_id}'."
                )

            if record.chunk_id in chunk_ids:
                raise FAISSValidationError(
                    "Duplicate chunk_id detected in embedding metadata: "
                    f"'{record.chunk_id}'."
                )

            embedding_ids.add(record.embedding_id)
            chunk_ids.add(record.chunk_id)

        try:
            LoadedIndex(
                index=index,
                embedding_metadata=embedding_metadata,
                index_metadata=index_metadata,
                dimension=faiss_dimension,
                vector_count=faiss_vector_count,
            )
        except Exception as exc:
            raise FAISSValidationError(
                "Loaded FAISS artifacts failed LoadedIndex validation."
            ) from exc

    @staticmethod
    def _validate_input_directory(
        input_directory: Path | str,
    ) -> Path:
        """Validate and normalize the input directory argument.

        Args:
            input_directory: Directory containing FAISS artifacts.

        Returns:
            Normalized pathlib Path.

        Raises:
            FAISSValidationError: If the argument is invalid.
        """
        if input_directory is None:
            raise FAISSValidationError(
                "FAISS input directory cannot be None."
            )

        if not isinstance(input_directory, (Path, str)):
            raise FAISSValidationError(
                "FAISS input directory must be a Path or string."
            )

        if isinstance(input_directory, str):
            normalized_value = input_directory.strip()

            if not normalized_value:
                raise FAISSValidationError(
                    "FAISS input directory cannot be blank."
                )

            return Path(normalized_value)

        return input_directory

    @staticmethod
    def _read_json(path: Path) -> Any:
        """Read and decode a UTF-8 JSON artifact.

        Args:
            path: JSON artifact path.

        Returns:
            Decoded JSON value.

        Raises:
            FAISSLoaderError: If the file cannot be read.
            FAISSValidationError: If the file contains invalid JSON.
        """
        try:
            with path.open("r", encoding="utf-8") as stream:
                return json.load(stream)
        except json.JSONDecodeError as exc:
            raise FAISSValidationError(
                f"Artifact contains invalid JSON: '{path}'."
            ) from exc
        except (OSError, UnicodeError) as exc:
            logger.exception(
                "Failed to read JSON artifact '%s'.",
                path,
            )
            raise FAISSLoaderError(
                f"Failed to read JSON artifact '{path}'."
            ) from exc

    @property
    def _index_path(self) -> Path:
        """Return the FAISS binary index path."""
        return self._input_directory / self.INDEX_FILE_NAME

    @property
    def _embedding_metadata_path(self) -> Path:
        """Return the embedding metadata path."""
        return (
            self._input_directory
            / self.EMBEDDING_METADATA_FILE_NAME
        )

    @property
    def _index_metadata_path(self) -> Path:
        """Return the index metadata path."""
        return self._input_directory / self.INDEX_METADATA_FILE_NAME
