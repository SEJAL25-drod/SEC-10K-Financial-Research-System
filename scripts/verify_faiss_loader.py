"""Production-grade verifier for the FAISSLoader pipeline.

The verifier independently inspects persisted FAISS artifacts, loads them
through FAISSLoader, validates every cross-artifact invariant, reloads the
index, and fails loudly when any loader invariant is violated.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from statistics import fmean
from typing import Any, Final, NoReturn

import faiss
import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from schemas.embedding_metadata_record import EmbeddingMetadataRecord
from schemas.index_metadata import IndexMetadata
from schemas.loaded_index import LoadedIndex
from vector_store.faiss_loader import FAISSLoader


LOGGER: Final[logging.Logger] = logging.getLogger(__name__)
INPUT_DIRECTORY: Final[Path] = Path("vector_index")
INDEX_FILE_NAME: Final[str] = "faiss_index.bin"
EMBEDDING_METADATA_FILE_NAME: Final[str] = "embedding_metadata.json"
INDEX_METADATA_FILE_NAME: Final[str] = "index_metadata.json"
EXPECTED_DTYPE: Final[np.dtype[np.float32]] = np.dtype(np.float32)
BANNER: Final[str] = "=" * 73
DIVIDER: Final[str] = "-" * 73


class VerificationError(AssertionError):
    """Raised when a FAISSLoader invariant is violated."""


class FAISSLoaderVerifier:
    """Execute all FAISSLoader verification stages."""

    def __init__(
        self,
        input_directory: Path = INPUT_DIRECTORY,
    ) -> None:
        """Initialize the verifier.

        Args:
            input_directory: Directory containing persisted FAISS artifacts.
        """
        self.input_directory = input_directory
        self.index: faiss.Index | None = None
        self.embedding_metadata: list[EmbeddingMetadataRecord] = []
        self.index_metadata: IndexMetadata | None = None
        self.loaded_index: LoadedIndex | None = None
        self.reloaded_index: faiss.Index | None = None
        self.average_vector: NDArray[np.float32] | None = None
        self.average_vector_norm: float | None = None

    def run(self) -> None:
        """Run the complete FAISSLoader verification workflow."""
        self._print_heading("FAISS LOADER VERIFICATION")
        self._stage_1_verify_directory_exists()
        self._stage_2_verify_required_files_exist()
        self._stage_3_load_faiss_index()
        self._stage_4_load_embedding_metadata()
        self._stage_5_load_index_metadata()
        self._stage_6_load_loaded_index()
        self._stage_7_verify_vector_count()
        self._stage_8_verify_embedding_dimension()
        self._stage_9_verify_embedding_metadata()
        self._stage_10_verify_index_metadata()
        self._stage_11_verify_loaded_index()
        self._stage_12_verify_consistency()
        self._stage_13_reload_index()
        self._stage_14_print_statistics()

    def _stage_1_verify_directory_exists(self) -> None:
        """Verify the configured artifact directory exists."""
        self._print_stage(1, "VERIFY DIRECTORY EXISTS")
        self._require(
            isinstance(self.input_directory, Path),
            "Input directory must be a pathlib.Path.",
        )
        self._require(
            self.input_directory.exists(),
            f"Input directory does not exist: '{self.input_directory}'.",
        )
        self._require(
            self.input_directory.is_dir(),
            f"Input path is not a directory: '{self.input_directory}'.",
        )
        LOGGER.info("Directory : %s", self.input_directory)

    def _stage_2_verify_required_files_exist(self) -> None:
        """Verify every required artifact exists and is non-empty."""
        self._print_stage(2, "VERIFY REQUIRED FILES EXIST")
        for path in self._required_paths():
            self._require(
                path.exists(),
                f"Required FAISS artifact is missing: '{path}'.",
            )
            self._require(
                path.is_file(),
                f"FAISS artifact is not a file: '{path}'.",
            )
            try:
                size = path.stat().st_size
            except OSError as exc:
                raise VerificationError(
                    f"Unable to inspect FAISS artifact '{path}'."
                ) from exc
            self._require(
                size > 0,
                f"FAISS artifact is empty: '{path}'.",
            )
            LOGGER.info("Verified file: %s (%d bytes)", path, size)

    def _stage_3_load_faiss_index(self) -> None:
        """Load and validate the persisted FAISS binary index."""
        self._print_stage(3, "LOAD FAISS INDEX")
        try:
            index = faiss.read_index(str(self._index_path))
        except Exception as exc:
            raise VerificationError(
                f"Unable to load FAISS index '{self._index_path}'."
            ) from exc
        self._require(
            isinstance(index, faiss.Index),
            "Loaded artifact is not a FAISS index.",
        )
        self._require(
            int(index.d) > 0,
            f"FAISS dimension must be positive; received {int(index.d)}.",
        )
        self._require(
            int(index.ntotal) > 0,
            "FAISS vector count must be positive; "
            f"received {int(index.ntotal)}.",
        )
        self.index = index
        LOGGER.info("FAISS vector count : %d", int(index.ntotal))
        LOGGER.info("FAISS dimension    : %d", int(index.d))

    def _stage_4_load_embedding_metadata(self) -> None:
        """Load and schema-validate embedding metadata records."""
        self._print_stage(4, "LOAD EMBEDDING METADATA")
        payload = self._read_json_array(self._embedding_metadata_path)
        self._require(
            bool(payload),
            "Embedding metadata list must not be empty.",
        )
        records: list[EmbeddingMetadataRecord] = []
        for row, item in enumerate(payload):
            try:
                record = EmbeddingMetadataRecord.model_validate(item)
            except ValidationError as exc:
                raise VerificationError(
                    f"Invalid embedding metadata at row {row}."
                ) from exc
            records.append(record)
        self.embedding_metadata = records
        LOGGER.info("Embedding metadata count : %d", len(records))

    def _stage_5_load_index_metadata(self) -> None:
        """Load and schema-validate index metadata."""
        self._print_stage(5, "LOAD INDEX METADATA")
        payload = self._read_json_object(self._index_metadata_path)
        try:
            metadata = IndexMetadata.model_validate(payload)
        except ValidationError as exc:
            raise VerificationError(
                "index_metadata.json does not satisfy IndexMetadata."
            ) from exc
        self.index_metadata = metadata
        LOGGER.info("Model name : %s", metadata.model_name)
        LOGGER.info("Metric     : %s", metadata.metric)

    def _stage_6_load_loaded_index(self) -> None:
        """Load all artifacts through FAISSLoader."""
        self._print_stage(6, "LOAD LOADEDINDEX")
        try:
            loaded_index = FAISSLoader(self.input_directory).load()
        except Exception as exc:
            raise VerificationError(
                "FAISSLoader failed to load the persisted artifacts."
            ) from exc
        self._require(
            isinstance(loaded_index, LoadedIndex),
            "FAISSLoader.load() did not return LoadedIndex.",
        )
        self.loaded_index = loaded_index
        LOGGER.info("LoadedIndex created successfully.")

    def _stage_7_verify_vector_count(self) -> None:
        """Verify vector counts across all loaded artifacts."""
        self._print_stage(7, "VERIFY VECTOR COUNT")
        index = self._get_index()
        metadata = self._get_index_metadata()
        loaded = self._get_loaded_index()
        vector_count = int(index.ntotal)
        self._require(vector_count > 0, "Vector count must be positive.")
        self._require(
            len(self.embedding_metadata) == vector_count,
            "Embedding metadata count does not match FAISS vector count: "
            f"metadata={len(self.embedding_metadata)}, faiss={vector_count}.",
        )
        self._require(
            metadata.vector_count == vector_count,
            "Index metadata vector count does not match FAISS vector count: "
            f"metadata={metadata.vector_count}, faiss={vector_count}.",
        )
        self._require(
            loaded.vector_count == vector_count,
            "LoadedIndex vector count does not match FAISS vector count: "
            f"loaded={loaded.vector_count}, faiss={vector_count}.",
        )
        LOGGER.info("Verified vector count : %d", vector_count)

    def _stage_8_verify_embedding_dimension(self) -> None:
        """Verify embedding dimensions across all loaded artifacts."""
        self._print_stage(8, "VERIFY EMBEDDING DIMENSION")
        index = self._get_index()
        metadata = self._get_index_metadata()
        loaded = self._get_loaded_index()
        dimension = int(index.d)
        self._require(dimension > 0, "Embedding dimension must be positive.")
        self._require(
            metadata.dimension == dimension,
            "Index metadata dimension does not match FAISS dimension: "
            f"metadata={metadata.dimension}, faiss={dimension}.",
        )
        self._require(
            loaded.dimension == dimension,
            "LoadedIndex dimension does not match FAISS dimension: "
            f"loaded={loaded.dimension}, faiss={dimension}.",
        )
        LOGGER.info("Verified embedding dimension : %d", dimension)

    def _stage_9_verify_embedding_metadata(self) -> None:
        """Verify embedding metadata identity and row invariants."""
        self._print_stage(9, "VERIFY EMBEDDING METADATA")
        index = self._get_index()
        self._require(
            bool(self.embedding_metadata),
            "Embedding metadata must not be empty.",
        )
        self._require(
            len(self.embedding_metadata) == int(index.ntotal),
            "Embedding metadata count must equal FAISS vector count.",
        )
        embedding_ids = [
            record.embedding_id for record in self.embedding_metadata
        ]
        chunk_ids = [record.chunk_id for record in self.embedding_metadata]
        faiss_rows = [record.faiss_row for record in self.embedding_metadata]
        self._require(
            len(embedding_ids) == len(set(embedding_ids)),
            "Duplicate embedding_id values detected.",
        )
        self._require(
            len(chunk_ids) == len(set(chunk_ids)),
            "Duplicate chunk_id values detected.",
        )
        self._require(
            len(faiss_rows) == len(set(faiss_rows)),
            "Duplicate FAISS row numbers detected.",
        )
        expected_rows = list(range(len(self.embedding_metadata)))
        self._require(
            faiss_rows == expected_rows,
            "FAISS row numbers must be ordered and consecutive from zero.",
        )
        for row, record in enumerate(self.embedding_metadata):
            self._require_non_blank(
                record.embedding_id,
                f"Embedding metadata row {row} embedding_id",
            )
            self._require_non_blank(
                record.chunk_id,
                f"Embedding metadata row {row} chunk_id",
            )
        LOGGER.info(
            "Verified %d ordered embedding metadata records.",
            len(self.embedding_metadata),
        )

    def _stage_10_verify_index_metadata(self) -> None:
        """Verify required index metadata and FAISS consistency."""
        self._print_stage(10, "VERIFY INDEX METADATA")
        index = self._get_index()
        metadata = self._get_index_metadata()
        self._require_non_blank(metadata.model_name, "Model name")
        self._require_non_blank(metadata.metric, "Metric")
        self._require(
            metadata.dimension == int(index.d),
            "Index metadata dimension does not match FAISS dimension.",
        )
        self._require(
            metadata.vector_count == int(index.ntotal),
            "Index metadata vector count does not match FAISS vector count.",
        )
        LOGGER.info("Index type : %s", metadata.index_type)
        LOGGER.info("Model name : %s", metadata.model_name)
        LOGGER.info("Metric     : %s", metadata.metric)

    def _stage_11_verify_loaded_index(self) -> None:
        """Revalidate the LoadedIndex schema and contained artifacts."""
        self._print_stage(11, "VERIFY LOADEDINDEX")
        loaded = self._get_loaded_index()
        try:
            validated = LoadedIndex.model_validate(loaded)
        except ValidationError as exc:
            raise VerificationError(
                "LoadedIndex failed Pydantic validation."
            ) from exc
        self._require(
            isinstance(validated.index, faiss.Index),
            "LoadedIndex does not contain a FAISS index.",
        )
        self._require(
            validated.dimension == int(validated.index.d),
            "LoadedIndex dimension does not match its FAISS index.",
        )
        self._require(
            validated.vector_count == int(validated.index.ntotal),
            "LoadedIndex vector count does not match its FAISS index.",
        )
        self._require(
            len(validated.embedding_metadata) == validated.vector_count,
            "LoadedIndex metadata count does not match its vector count.",
        )
        LOGGER.info("LoadedIndex validation succeeded.")

    def _stage_12_verify_consistency(self) -> None:
        """Verify independent loads equal FAISSLoader results."""
        self._print_stage(12, "VERIFY CONSISTENCY")
        index = self._get_index()
        metadata = self._get_index_metadata()
        loaded = self._get_loaded_index()
        self._require(
            int(loaded.index.d) == int(index.d),
            "Loader and independent FAISS dimensions differ.",
        )
        self._require(
            int(loaded.index.ntotal) == int(index.ntotal),
            "Loader and independent FAISS vector counts differ.",
        )
        self._require(
            loaded.index_metadata == metadata,
            "Loader and independently parsed index metadata differ.",
        )
        self._require(
            loaded.embedding_metadata == self.embedding_metadata,
            "Loader and independently parsed embedding metadata differ.",
        )
        self._verify_index_vectors_equal(index, loaded.index)
        LOGGER.info("All independently loaded artifacts are consistent.")

    def _stage_13_reload_index(self) -> None:
        """Reload FAISSLoader and verify deterministic artifact loading."""
        self._print_stage(13, "RELOAD INDEX")
        first = self._get_loaded_index()
        try:
            reloaded = FAISSLoader(self.input_directory).load()
        except Exception as exc:
            raise VerificationError(
                "FAISSLoader failed while reloading the index."
            ) from exc
        self._require(
            isinstance(reloaded, LoadedIndex),
            "Reload did not return LoadedIndex.",
        )
        self._require(
            reloaded.dimension == first.dimension,
            "Reloaded index dimension mismatch.",
        )
        self._require(
            reloaded.vector_count == first.vector_count,
            "Reloaded index vector count mismatch.",
        )
        self._require(
            reloaded.embedding_metadata == first.embedding_metadata,
            "Reloaded embedding metadata mismatch.",
        )
        self._require(
            reloaded.index_metadata == first.index_metadata,
            "Reloaded index metadata mismatch.",
        )
        self._verify_index_vectors_equal(first.index, reloaded.index)
        self.reloaded_index = reloaded.index
        LOGGER.info("FAISS index reloaded successfully.")

    def _stage_14_print_statistics(self) -> None:
        """Calculate, validate, and print final load statistics."""
        self._print_stage(14, "PRINT STATISTICS")
        loaded = self._get_loaded_index()
        metadata = self._get_index_metadata()
        matrix = self._reconstruct_matrix(loaded.index)
        average_vector = np.ascontiguousarray(
            np.mean(matrix, axis=0, dtype=np.float64).astype(np.float32)
        )
        average_vector_norm = float(np.linalg.norm(average_vector))
        average_source_norm = fmean(
            float(value) for value in np.linalg.norm(matrix, axis=1)
        )
        self._require(
            average_vector.shape == (loaded.dimension,),
            "Average vector has an unexpected shape.",
        )
        self._require(
            average_vector.dtype == EXPECTED_DTYPE,
            "Average vector must use float32 values.",
        )
        self._require(
            bool(np.isfinite(average_vector).all()),
            "Average vector contains NaN or infinite values.",
        )
        self._require(
            bool(np.isfinite(average_vector_norm)),
            "Average vector norm is not finite.",
        )
        self._require(
            bool(np.isfinite(average_source_norm)),
            "Average source vector norm is not finite.",
        )
        self.average_vector = average_vector
        self.average_vector_norm = average_vector_norm
        first_record = loaded.embedding_metadata[0]
        LOGGER.info("Directory                : %s", self.input_directory)
        LOGGER.info("Number of vectors        : %d", loaded.vector_count)
        LOGGER.info("Dimension                : %d", loaded.dimension)
        LOGGER.info("Model name               : %s", metadata.model_name)
        LOGGER.info("Metric                   : %s", metadata.metric)
        LOGGER.info(
            "Embedding metadata count : %d",
            len(loaded.embedding_metadata),
        )
        LOGGER.info("Average vector norm      : %.6f", average_vector_norm)
        LOGGER.info("Average source norm      : %.6f", average_source_norm)
        LOGGER.info(
            "Average vector           : %s",
            np.array2string(
                average_vector,
                precision=8,
                separator=", ",
                suppress_small=False,
            ),
        )
        LOGGER.info(
            "First metadata record    : %s",
            first_record.model_dump(mode="json"),
        )

    def _verify_index_vectors_equal(
        self,
        first: faiss.Index,
        second: faiss.Index,
    ) -> None:
        """Verify two FAISS indexes contain identical reconstructed vectors.

        Args:
            first: First FAISS index.
            second: Second FAISS index.
        """
        self._require(
            int(first.d) == int(second.d),
            "FAISS index dimensions differ.",
        )
        self._require(
            int(first.ntotal) == int(second.ntotal),
            "FAISS index vector counts differ.",
        )
        first_matrix = self._reconstruct_matrix(first)
        second_matrix = self._reconstruct_matrix(second)
        self._require(
            np.array_equal(first_matrix, second_matrix),
            "FAISS index vectors differ after loading.",
        )

    @staticmethod
    def _reconstruct_matrix(index: faiss.Index) -> NDArray[np.float32]:
        """Reconstruct all vectors from a FAISS index.

        Args:
            index: Populated FAISS index.

        Returns:
            Contiguous float32 matrix of reconstructed vectors.

        Raises:
            VerificationError: If reconstruction fails or is invalid.
        """
        vector_count = int(index.ntotal)
        dimension = int(index.d)
        if vector_count <= 0 or dimension <= 0:
            raise VerificationError(
                "Cannot reconstruct vectors from an empty or invalid index."
            )
        try:
            matrix = np.ascontiguousarray(
                index.reconstruct_n(0, vector_count),
                dtype=np.float32,
            )
        except Exception as exc:
            raise VerificationError(
                "Unable to reconstruct vectors from the FAISS index."
            ) from exc
        expected_shape = (vector_count, dimension)
        if matrix.shape != expected_shape:
            raise VerificationError(
                f"Reconstructed matrix shape {matrix.shape} does not match "
                f"{expected_shape}."
            )
        if matrix.dtype != EXPECTED_DTYPE:
            raise VerificationError(
                f"Reconstructed matrix dtype is {matrix.dtype}; expected "
                f"{EXPECTED_DTYPE}."
            )
        if not bool(np.isfinite(matrix).all()):
            raise VerificationError(
                "Reconstructed matrix contains NaN or infinite values."
            )
        return matrix

    def _required_paths(self) -> tuple[Path, Path, Path]:
        """Return all required artifact paths."""
        return (
            self._index_path,
            self._embedding_metadata_path,
            self._index_metadata_path,
        )

    @property
    def _index_path(self) -> Path:
        """Return the FAISS binary index path."""
        return self.input_directory / INDEX_FILE_NAME

    @property
    def _embedding_metadata_path(self) -> Path:
        """Return the embedding metadata path."""
        return self.input_directory / EMBEDDING_METADATA_FILE_NAME

    @property
    def _index_metadata_path(self) -> Path:
        """Return the index metadata path."""
        return self.input_directory / INDEX_METADATA_FILE_NAME

    @staticmethod
    def _read_json_object(path: Path) -> dict[str, Any]:
        """Read a JSON object from disk.

        Args:
            path: JSON artifact path.

        Returns:
            Decoded JSON object.
        """
        payload = FAISSLoaderVerifier._read_json(path)
        if not isinstance(payload, dict):
            raise VerificationError(
                f"Expected a JSON object in '{path}'."
            )
        return payload

    @staticmethod
    def _read_json_array(path: Path) -> list[dict[str, Any]]:
        """Read an array of JSON objects from disk.

        Args:
            path: JSON artifact path.

        Returns:
            Decoded JSON object array.
        """
        payload = FAISSLoaderVerifier._read_json(path)
        if not isinstance(payload, list):
            raise VerificationError(
                f"Expected a JSON array in '{path}'."
            )
        for row, item in enumerate(payload):
            if not isinstance(item, dict):
                raise VerificationError(
                    f"JSON array item at row {row} in '{path}' is not an "
                    "object."
                )
        return payload

    @staticmethod
    def _read_json(path: Path) -> Any:
        """Read and decode a UTF-8 JSON artifact.

        Args:
            path: JSON artifact path.

        Returns:
            Decoded JSON value.
        """
        try:
            with path.open("r", encoding="utf-8") as stream:
                return json.load(stream)
        except json.JSONDecodeError as exc:
            raise VerificationError(
                f"Artifact contains invalid JSON: '{path}'."
            ) from exc
        except (OSError, UnicodeError) as exc:
            raise VerificationError(
                f"Unable to read JSON artifact '{path}'."
            ) from exc

    def _get_index(self) -> faiss.Index:
        """Return the independently loaded FAISS index."""
        self._require(
            isinstance(self.index, faiss.Index),
            "FAISS index has not been loaded.",
        )
        return self.index

    def _get_index_metadata(self) -> IndexMetadata:
        """Return the independently loaded IndexMetadata."""
        self._require(
            isinstance(self.index_metadata, IndexMetadata),
            "IndexMetadata has not been loaded.",
        )
        return self.index_metadata

    def _get_loaded_index(self) -> LoadedIndex:
        """Return the LoadedIndex produced by FAISSLoader."""
        self._require(
            isinstance(self.loaded_index, LoadedIndex),
            "LoadedIndex has not been loaded.",
        )
        return self.loaded_index

    @staticmethod
    def _require(condition: bool, message: str) -> None:
        """Raise VerificationError when an invariant is false."""
        if not condition:
            raise VerificationError(message)

    @classmethod
    def _require_non_blank(
        cls,
        value: object,
        field_name: str,
    ) -> None:
        """Require a field to contain a non-blank string."""
        cls._require(
            isinstance(value, str) and bool(value.strip()),
            f"{field_name} must be a non-blank string.",
        )

    @staticmethod
    def _print_heading(text: str) -> None:
        """Print a top-level verification banner."""
        print(BANNER)
        print()
        print(text)
        print()
        print(BANNER)

    @staticmethod
    def _print_stage(number: int, title: str) -> None:
        """Print a stage banner."""
        print()
        print(DIVIDER)
        print(f"STAGE {number}")
        print(title)
        print(DIVIDER)


def _configure_logging() -> None:
    """Configure verifier logging when the application has no handlers."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def _fail(exc: BaseException) -> NoReturn:
    """Log a failure, print the failure banner, and terminate nonzero."""
    LOGGER.exception("FAISS loader verification failed: %s", exc)
    FAISSLoaderVerifier._print_heading("VERIFICATION FAILED")
    raise SystemExit(1) from exc


def main() -> int:
    """Run FAISSLoader verification and return a process exit code."""
    _configure_logging()
    try:
        FAISSLoaderVerifier(input_directory=INPUT_DIRECTORY).run()
    except Exception as exc:
        _fail(exc)

    FAISSLoaderVerifier._print_heading("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
