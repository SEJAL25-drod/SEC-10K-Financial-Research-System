"""Production-grade verifier for the FAISSBuilder pipeline.

The verifier loads a parsed SEC filing extraction, builds the canonical
Document, generates all retrieval chunks and embeddings, builds and saves the
FAISS index artifacts, reloads the saved artifacts, and fails loudly when any
vector indexing invariant is violated.
"""

from __future__ import annotations

import hashlib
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

from chunking.chunkers.financial_chunker import FinancialChunker
from chunking.chunkers.narrative_chunker import NarrativeChunker
from chunking.chunkers.table_chunker import TableChunker
from embeddings.embedder import EmbeddingModel
from embeddings.embedding_pipeline import EmbeddingPipeline
from ingestion.loader import FilingLoader
from ingestion.pipeline import FilingPipeline
from schemas.chunk import AnyChunk
from schemas.embedding_metadata_record import EmbeddingMetadataRecord
from schemas.embedding_record import EmbeddingRecord
from schemas.index_metadata import IndexMetadata
from schemas.sec_filing import Document
from vector_store.faiss_builder import FAISSBuilder


LOGGER: Final[logging.Logger] = logging.getLogger(__name__)
TICKER: Final[str] = "AAPL"
FISCAL_YEAR: Final[int] = 2021
EXPECTED_MODEL_NAME: Final[str] = "BAAI/bge-base-en-v1.5"
EXPECTED_INDEX_TYPE: Final[str] = "IndexFlatIP"
EXPECTED_METRIC: Final[str] = "IP"
EXPECTED_SCHEMA_VERSION: Final[str] = "1.0.0"
EXPECTED_DTYPE: Final[np.dtype[np.float32]] = np.dtype(np.float32)
NORMALIZATION_TARGET: Final[float] = 1.0
NORMALIZATION_TOLERANCE: Final[float] = 1e-3
OUTPUT_DIRECTORY: Final[Path] = Path("vector_index")
INDEX_FILE_NAME: Final[str] = "faiss_index.bin"
EMBEDDING_METADATA_FILE_NAME: Final[str] = "embedding_metadata.json"
INDEX_METADATA_FILE_NAME: Final[str] = "index_metadata.json"
BANNER: Final[str] = "=" * 73
DIVIDER: Final[str] = "-" * 73


class VerificationError(AssertionError):
    """Raised when a FAISSBuilder invariant is violated."""


class FAISSBuilderVerifier:
    """Execute all FAISSBuilder verification stages."""

    def __init__(
        self,
        ticker: str,
        fiscal_year: int,
        output_directory: Path = OUTPUT_DIRECTORY,
    ) -> None:
        """Initialize the verifier.

        Args:
            ticker: SEC filing ticker used by the extraction directory.
            fiscal_year: SEC filing year used by the extraction directory.
            output_directory: Directory used for generated FAISS artifacts.
        """
        self.ticker = ticker
        self.fiscal_year = fiscal_year
        self.output_directory = output_directory
        self.raw_filing: object | None = None
        self.document: Document | None = None
        self.narrative_chunks: list[AnyChunk] = []
        self.table_chunks: list[AnyChunk] = []
        self.financial_chunks: list[AnyChunk] = []
        self.chunks: list[AnyChunk] = []
        self.embedding_model: EmbeddingModel | None = None
        self.embedding_pipeline: EmbeddingPipeline | None = None
        self.embedding_records: list[EmbeddingRecord] = []
        self.matrix: NDArray[np.float32] | None = None
        self.builder: FAISSBuilder | None = None
        self.index: faiss.Index | None = None
        self.embedding_metadata: list[EmbeddingMetadataRecord] = []
        self.index_metadata: IndexMetadata | None = None
        self.loaded_index: faiss.Index | None = None

    def run(self) -> None:
        """Run the complete FAISSBuilder verification workflow."""
        self._print_heading("FAISS BUILDER VERIFICATION")
        self._stage_1_load_filing()
        self._stage_2_build_document()
        self._stage_3_build_retrieval_chunks()
        self._stage_4_build_embeddings()
        self._stage_5_build_faiss_index()
        self._stage_6_save_faiss_artifacts()
        self._stage_7_verify_embedding_count()
        self._stage_8_verify_matrix_shape()
        self._stage_9_verify_faiss_vector_count()
        self._stage_10_verify_index_dimension()
        self._stage_11_verify_index_metadata()
        self._stage_12_verify_embedding_metadata()
        self._stage_13_verify_saved_files()
        self._stage_14_reload_saved_index()
        self._stage_15_print_statistics()

    def _stage_1_load_filing(self) -> None:
        """Load the filing extraction from its canonical directory."""
        self._print_stage(1, "LOAD FILING")
        filing_directory = (
            Path("sec_data") / self.ticker / str(self.fiscal_year)
        )
        self.raw_filing = FilingLoader(filing_directory).load()
        self._require(
            self.raw_filing is not None,
            "FilingLoader returned None.",
        )
        LOGGER.info(
            "Filing loaded for %s %d.",
            self.ticker,
            self.fiscal_year,
        )

    def _stage_2_build_document(self) -> None:
        """Build the canonical Document through FilingPipeline."""
        self._print_stage(2, "BUILD DOCUMENT")
        self._require(
            self.raw_filing is not None,
            "Raw filing is unavailable.",
        )
        document = FilingPipeline(self.raw_filing).build()
        self._require(
            isinstance(document, Document),
            "FilingPipeline did not return Document.",
        )
        self._require(
            document.metadata.ticker == self.ticker,
            "Document ticker does not match the configured ticker.",
        )
        self._require(
            document.metadata.fiscal_year == self.fiscal_year,
            "Document fiscal year does not match the configured year.",
        )
        self.document = document
        LOGGER.info("Document built successfully.")

    def _stage_3_build_retrieval_chunks(self) -> None:
        """Build every supported retrieval chunk category."""
        self._print_stage(3, "BUILD RETRIEVAL CHUNKS")
        document = self._get_document()
        narrative_chunks = NarrativeChunker().build(document)
        table_chunks = TableChunker().build(document)
        financial_chunks = FinancialChunker().build(document)

        self._require(
            isinstance(narrative_chunks, list),
            "NarrativeChunker.build() must return a list.",
        )
        self._require(
            isinstance(table_chunks, list),
            "TableChunker.build() must return a list.",
        )
        self._require(
            isinstance(financial_chunks, list),
            "FinancialChunker.build() must return a list.",
        )

        self.narrative_chunks = list(narrative_chunks)
        self.table_chunks = list(table_chunks)
        self.financial_chunks = list(financial_chunks)
        self.chunks = [
            *self.narrative_chunks,
            *self.table_chunks,
            *self.financial_chunks,
        ]
        self._require(
            bool(self.chunks),
            "No retrieval chunks were generated.",
        )
        self._verify_chunk_ids()
        LOGGER.info("Narrative chunks : %d", len(self.narrative_chunks))
        LOGGER.info("Table chunks     : %d", len(self.table_chunks))
        LOGGER.info("Financial chunks : %d", len(self.financial_chunks))
        LOGGER.info("Total chunks     : %d", len(self.chunks))

    def _stage_4_build_embeddings(self) -> None:
        """Build ordered EmbeddingRecord objects."""
        self._print_stage(4, "BUILD EMBEDDINGS")
        try:
            self.embedding_model = EmbeddingModel()
            self.embedding_pipeline = EmbeddingPipeline(
                self.embedding_model
            )
            records = self.embedding_pipeline.build(self.chunks)
        except Exception as exc:
            raise VerificationError(
                "Embedding model or pipeline failed."
            ) from exc

        self._require(
            isinstance(records, list),
            "EmbeddingPipeline.build() must return a list.",
        )
        self.embedding_records = records
        self._require(
            len(self.embedding_records) == len(self.chunks),
            "Embedding count does not match chunk count.",
        )
        self._verify_embedding_records()
        self.matrix = self._build_expected_matrix()
        LOGGER.info(
            "EmbeddingPipeline returned %d records.",
            len(self.embedding_records),
        )

    def _stage_5_build_faiss_index(self) -> None:
        """Build the in-memory FAISS IndexFlatIP index."""
        self._print_stage(5, "BUILD FAISS INDEX")
        try:
            self.builder = FAISSBuilder(
                records=self.embedding_records,
                output_directory=self.output_directory,
            )
            index = self.builder.build()
        except Exception as exc:
            raise VerificationError(
                "FAISSBuilder failed while building the index."
            ) from exc

        self._require(
            isinstance(index, faiss.Index),
            "FAISSBuilder.build() did not return a FAISS index.",
        )
        self._require(
            isinstance(index, faiss.IndexFlatIP),
            "FAISSBuilder did not create IndexFlatIP.",
        )
        self.index = index
        LOGGER.info(
            "FAISS index built with %d vectors.",
            int(index.ntotal),
        )

    def _stage_6_save_faiss_artifacts(self) -> None:
        """Save the FAISS index and both metadata artifacts."""
        self._print_stage(6, "SAVE FAISS ARTIFACTS")
        builder = self._get_builder()
        try:
            builder.save()
        except Exception as exc:
            raise VerificationError(
                "FAISSBuilder failed while saving artifacts."
            ) from exc
        LOGGER.info(
            "FAISS artifacts saved to '%s'.",
            self.output_directory,
        )

    def _stage_7_verify_embedding_count(self) -> None:
        """Verify chunk, record, and matrix row counts."""
        self._print_stage(7, "VERIFY EMBEDDING COUNT")
        matrix = self._get_matrix()
        self._require(
            len(self.embedding_records) == len(self.chunks),
            "EmbeddingRecord count differs from chunk count.",
        )
        self._require(
            matrix.shape[0] == len(self.embedding_records),
            "Embedding matrix row count differs from record count.",
        )
        LOGGER.info("Number of chunks     : %d", len(self.chunks))
        LOGGER.info(
            "Number of embeddings : %d",
            len(self.embedding_records),
        )

    def _stage_8_verify_matrix_shape(self) -> None:
        """Verify matrix shape, dtype, finiteness, and normalization."""
        self._print_stage(8, "VERIFY MATRIX SHAPE")
        matrix = self._get_matrix()
        dimension = self._get_embedding_model().dimension
        expected_shape = (len(self.embedding_records), dimension)

        self._require(
            matrix.shape == expected_shape,
            f"Matrix shape mismatch: received {matrix.shape}, "
            f"expected {expected_shape}.",
        )
        self._require(
            matrix.dtype == EXPECTED_DTYPE,
            f"Matrix dtype is {matrix.dtype}; expected {EXPECTED_DTYPE}.",
        )
        self._require(
            matrix.flags.c_contiguous,
            "Embedding matrix must be C-contiguous.",
        )
        self._require(
            bool(np.isfinite(matrix).all()),
            "Embedding matrix contains NaN or infinite values.",
        )
        norms = np.linalg.norm(matrix, axis=1)
        self._require(
            bool(
                np.allclose(
                    norms,
                    NORMALIZATION_TARGET,
                    atol=NORMALIZATION_TOLERANCE,
                )
            ),
            "One or more matrix vectors are not normalized.",
        )
        LOGGER.info("Matrix shape : %s", matrix.shape)
        LOGGER.info("Matrix dtype : %s", matrix.dtype)

    def _stage_9_verify_faiss_vector_count(self) -> None:
        """Verify FAISS ntotal equals the number of embeddings."""
        self._print_stage(9, "VERIFY FAISS VECTOR COUNT")
        index = self._get_index()
        self._require(
            int(index.ntotal) == len(self.embedding_records),
            "FAISS vector count does not match embedding count: "
            f"ntotal={int(index.ntotal)}, "
            f"embeddings={len(self.embedding_records)}.",
        )
        LOGGER.info("FAISS vector count : %d", int(index.ntotal))

    def _stage_10_verify_index_dimension(self) -> None:
        """Verify FAISS dimension equals the embedding dimension."""
        self._print_stage(10, "VERIFY INDEX DIMENSION")
        index = self._get_index()
        dimension = self._get_embedding_model().dimension
        self._require(
            int(index.d) == dimension,
            "FAISS dimension does not match embedding dimension: "
            f"index={int(index.d)}, embeddings={dimension}.",
        )
        LOGGER.info("FAISS dimension : %d", int(index.d))

    def _stage_11_verify_index_metadata(self) -> None:
        """Load and verify persisted IndexMetadata."""
        self._print_stage(11, "VERIFY INDEX METADATA")
        path = self.output_directory / INDEX_METADATA_FILE_NAME
        payload = self._read_json_object(path)
        try:
            metadata = IndexMetadata.model_validate(payload)
        except ValidationError as exc:
            raise VerificationError(
                "index_metadata.json does not satisfy IndexMetadata."
            ) from exc

        model = self._get_embedding_model()
        matrix = self._get_matrix()
        self._require(
            metadata.project_name == FAISSBuilder.PROJECT_NAME,
            "Index metadata project_name mismatch.",
        )
        self._require(
            metadata.schema_version == EXPECTED_SCHEMA_VERSION,
            "Index metadata schema_version mismatch.",
        )
        self._require(
            metadata.model_name == model.model_name,
            "Index metadata model_name mismatch.",
        )
        self._require(
            metadata.index_type == EXPECTED_INDEX_TYPE,
            "Index metadata index_type mismatch.",
        )
        self._require(
            metadata.metric == EXPECTED_METRIC,
            "Index metadata metric mismatch.",
        )
        self._require(
            metadata.dimension == model.dimension,
            "Index metadata dimension mismatch.",
        )
        self._require(
            metadata.vector_count == len(self.embedding_records),
            "Index metadata vector_count mismatch.",
        )
        self._require(
            metadata.normalized is True,
            "Index metadata must mark vectors as normalized.",
        )
        self._require_non_blank(
            metadata.faiss_version,
            "Index metadata faiss_version",
        )
        expected_checksum = self._matrix_checksum(matrix)
        self._require(
            metadata.matrix_checksum == expected_checksum,
            "Index metadata matrix_checksum mismatch.",
        )
        self.index_metadata = metadata
        LOGGER.info("Schema version  : %s", metadata.schema_version)
        LOGGER.info("Model name      : %s", metadata.model_name)
        LOGGER.info("Index type      : %s", metadata.index_type)
        LOGGER.info("Metric          : %s", metadata.metric)
        LOGGER.info("Matrix checksum : %s", metadata.matrix_checksum)

    def _stage_12_verify_embedding_metadata(self) -> None:
        """Load and verify ordered embedding metadata records."""
        self._print_stage(12, "VERIFY EMBEDDING METADATA")
        path = self.output_directory / EMBEDDING_METADATA_FILE_NAME
        payload = self._read_json_array(path)
        self._require(
            len(payload) == len(self.embedding_records),
            "Embedding metadata count does not match embedding count.",
        )

        metadata_records: list[EmbeddingMetadataRecord] = []
        embedding_ids: set[str] = set()
        chunk_ids: set[str] = set()

        for row, item in enumerate(payload):
            try:
                metadata_record = EmbeddingMetadataRecord.model_validate(
                    item
                )
            except ValidationError as exc:
                raise VerificationError(
                    f"Invalid embedding metadata at row {row}."
                ) from exc

            source = self.embedding_records[row]
            source_metadata = source.chunk.metadata
            expected_chunk_type = getattr(
                source_metadata.chunk_type,
                "value",
                source_metadata.chunk_type,
            )
            self._require(
                metadata_record.faiss_row == row,
                f"Embedding metadata row {row} is out of order.",
            )
            self._require(
                metadata_record.embedding_id == source.embedding_id,
                f"Embedding ID mismatch at row {row}.",
            )
            self._require(
                metadata_record.chunk_id == source.chunk.chunk_id,
                f"Chunk ID mismatch at row {row}.",
            )
            self._require(
                metadata_record.ticker == source_metadata.ticker,
                f"Ticker mismatch at row {row}.",
            )
            self._require(
                metadata_record.company_name
                == source_metadata.company_name,
                f"Company name mismatch at row {row}.",
            )
            self._require(
                metadata_record.fiscal_year
                == source_metadata.fiscal_year,
                f"Fiscal year mismatch at row {row}.",
            )
            self._require(
                metadata_record.chunk_type == str(expected_chunk_type),
                f"Chunk type mismatch at row {row}.",
            )
            self._require(
                metadata_record.section_key
                == source_metadata.section_key,
                f"Section key mismatch at row {row}.",
            )
            self._require(
                metadata_record.section_name
                == source_metadata.section_name,
                f"Section name mismatch at row {row}.",
            )
            self._require(
                metadata_record.title == source.chunk.title,
                f"Title mismatch at row {row}.",
            )
            self._require(
                metadata_record.content == source.chunk.content,
                f"Content mismatch at row {row}.",
            )
            self._require(
                metadata_record.embedding_id not in embedding_ids,
                f"Duplicate embedding_id at metadata row {row}.",
            )
            self._require(
                metadata_record.chunk_id not in chunk_ids,
                f"Duplicate chunk_id at metadata row {row}.",
            )
            embedding_ids.add(metadata_record.embedding_id)
            chunk_ids.add(metadata_record.chunk_id)
            metadata_records.append(metadata_record)

        self.embedding_metadata = metadata_records
        LOGGER.info(
            "Verified %d ordered embedding metadata records.",
            len(metadata_records),
        )

    def _stage_13_verify_saved_files(self) -> None:
        """Verify output directory and all required artifact files."""
        self._print_stage(13, "VERIFY SAVED FILES")
        self._require(
            self.output_directory.exists(),
            f"Output directory does not exist: '{self.output_directory}'.",
        )
        self._require(
            self.output_directory.is_dir(),
            f"Output path is not a directory: '{self.output_directory}'.",
        )

        for file_name in (
            INDEX_FILE_NAME,
            EMBEDDING_METADATA_FILE_NAME,
            INDEX_METADATA_FILE_NAME,
        ):
            path = self.output_directory / file_name
            self._require(
                path.exists(),
                f"Required FAISS artifact is missing: '{path}'.",
            )
            self._require(
                path.is_file(),
                f"FAISS artifact is not a file: '{path}'.",
            )
            self._require(
                path.stat().st_size > 0,
                f"FAISS artifact is empty: '{path}'.",
            )
            LOGGER.info(
                "Verified file: %s (%d bytes)",
                path,
                path.stat().st_size,
            )

    def _stage_14_reload_saved_index(self) -> None:
        """Reload and verify the persisted FAISS index."""
        self._print_stage(14, "RELOAD SAVED INDEX")
        path = self.output_directory / INDEX_FILE_NAME
        try:
            loaded_index = faiss.read_index(str(path))
        except Exception as exc:
            raise VerificationError(
                f"Unable to reload saved FAISS index '{path}'."
            ) from exc

        source_index = self._get_index()
        self._require(
            isinstance(loaded_index, faiss.IndexFlatIP),
            "Reloaded FAISS index is not IndexFlatIP.",
        )
        self._require(
            int(loaded_index.ntotal) == int(source_index.ntotal),
            "Reloaded index vector count mismatch.",
        )
        self._require(
            int(loaded_index.d) == int(source_index.d),
            "Reloaded index dimension mismatch.",
        )
        self._verify_reloaded_search(loaded_index)
        self.loaded_index = loaded_index
        LOGGER.info(
            "Reloaded index with %d vectors and dimension %d.",
            int(loaded_index.ntotal),
            int(loaded_index.d),
        )

    def _stage_15_print_statistics(self) -> None:
        """Calculate, validate, and print final FAISS statistics."""
        self._print_stage(15, "PRINT STATISTICS")
        matrix = self._get_matrix()
        index = self._get_index()
        model = self._get_embedding_model()
        norms = np.linalg.norm(matrix, axis=1)
        average_norm = fmean(float(value) for value in norms)

        self._require(
            bool(np.isfinite(average_norm)),
            "Average vector norm is not finite.",
        )
        self._require(
            bool(
                np.isclose(
                    average_norm,
                    NORMALIZATION_TARGET,
                    atol=NORMALIZATION_TOLERANCE,
                )
            ),
            "Average vector norm is not normalized.",
        )

        LOGGER.info("Number of chunks     : %d", len(self.chunks))
        LOGGER.info(
            "Number of embeddings : %d",
            len(self.embedding_records),
        )
        LOGGER.info("Matrix shape         : %s", matrix.shape)
        LOGGER.info("Vector count         : %d", int(index.ntotal))
        LOGGER.info("Dimension            : %d", int(index.d))
        LOGGER.info("Model name           : %s", model.model_name)
        LOGGER.info("Index type           : %s", EXPECTED_INDEX_TYPE)
        LOGGER.info("Output directory     : %s", self.output_directory)
        LOGGER.info("Average vector norm  : %.6f", average_norm)

    def _verify_chunk_ids(self) -> None:
        """Verify all generated chunk IDs are unique and ordered."""
        chunk_ids = [chunk.chunk_id for chunk in self.chunks]
        self._require(
            all(
                isinstance(chunk_id, str) and bool(chunk_id.strip())
                for chunk_id in chunk_ids
            ),
            "One or more chunks have a blank chunk_id.",
        )
        self._require(
            len(chunk_ids) == len(set(chunk_ids)),
            "Duplicate chunk_id values detected.",
        )

    def _verify_embedding_records(self) -> None:
        """Verify embedding records before index construction."""
        model = self._get_embedding_model()
        embedding_ids: set[str] = set()
        chunk_ids: set[str] = set()

        for row, record in enumerate(self.embedding_records):
            self._require(
                isinstance(record, EmbeddingRecord),
                f"Record at row {row} is not an EmbeddingRecord.",
            )
            self._require(
                record.chunk is self.chunks[row],
                f"EmbeddingRecord at row {row} does not preserve order.",
            )
            self._require_non_blank(
                record.embedding_id,
                f"EmbeddingRecord {row} embedding_id",
            )
            self._require_non_blank(
                record.chunk.chunk_id,
                f"EmbeddingRecord {row} chunk_id",
            )
            self._require(
                record.embedding_id not in embedding_ids,
                f"Duplicate embedding_id at row {row}.",
            )
            self._require(
                record.chunk.chunk_id not in chunk_ids,
                f"Duplicate chunk_id at row {row}.",
            )
            self._require(
                record.model_name == model.model_name,
                f"Model name mismatch at row {row}.",
            )
            self._require(
                record.dimension == model.dimension,
                f"Embedding dimension mismatch at row {row}.",
            )
            self._verify_embedding_vector(
                record.embedding,
                expected_dimension=model.dimension,
                row=row,
            )
            embedding_ids.add(record.embedding_id)
            chunk_ids.add(record.chunk.chunk_id)

    def _verify_embedding_vector(
        self,
        embedding: NDArray[np.float32],
        *,
        expected_dimension: int,
        row: int,
    ) -> None:
        """Verify one embedding vector."""
        self._require(
            isinstance(embedding, np.ndarray),
            f"Embedding at row {row} is not a NumPy array.",
        )
        self._require(
            embedding.dtype == EXPECTED_DTYPE,
            f"Embedding at row {row} has wrong dtype.",
        )
        self._require(
            embedding.shape == (expected_dimension,),
            f"Embedding at row {row} has wrong shape.",
        )
        self._require(
            bool(np.isfinite(embedding).all()),
            f"Embedding at row {row} contains NaN or Inf.",
        )
        norm = float(np.linalg.norm(embedding))
        self._require(
            bool(
                np.isclose(
                    norm,
                    NORMALIZATION_TARGET,
                    atol=NORMALIZATION_TOLERANCE,
                )
            ),
            f"Embedding at row {row} is not normalized (norm={norm}).",
        )

    def _build_expected_matrix(self) -> NDArray[np.float32]:
        """Build the expected contiguous embedding matrix."""
        try:
            matrix = np.ascontiguousarray(
                np.stack(
                    [
                        record.embedding
                        for record in self.embedding_records
                    ],
                    axis=0,
                ),
                dtype=np.float32,
            )
        except (TypeError, ValueError, MemoryError) as exc:
            raise VerificationError(
                "Unable to construct the expected embedding matrix."
            ) from exc
        return matrix

    def _verify_reloaded_search(self, loaded_index: faiss.Index) -> None:
        """Verify the reloaded index returns its source vector as top match."""
        matrix = self._get_matrix()
        self._require(
            matrix.shape[0] > 0,
            "Cannot verify search behavior without vectors.",
        )
        query = np.ascontiguousarray(matrix[0:1], dtype=np.float32)
        try:
            scores, indices = loaded_index.search(query, 1)
        except Exception as exc:
            raise VerificationError(
                "Reloaded FAISS index failed a verification search."
            ) from exc
        self._require(
            scores.shape == (1, 1),
            "Reloaded index returned an unexpected score shape.",
        )
        self._require(
            indices.shape == (1, 1),
            "Reloaded index returned an unexpected index shape.",
        )
        self._require(
            int(indices[0, 0]) == 0,
            "Reloaded index did not return source row 0 as top result.",
        )
        self._require(
            bool(
                np.isclose(
                    float(scores[0, 0]),
                    1.0,
                    atol=NORMALIZATION_TOLERANCE,
                )
            ),
            "Reloaded index source-vector score is not approximately 1.0.",
        )

    @staticmethod
    def _matrix_checksum(matrix: NDArray[np.float32]) -> str:
        """Return the deterministic SHA-256 checksum of a matrix."""
        contiguous = np.ascontiguousarray(matrix, dtype=np.float32)
        return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()

    @staticmethod
    def _read_json_object(path: Path) -> dict[str, Any]:
        """Read a JSON object from disk."""
        try:
            with path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise VerificationError(
                f"Unable to read valid JSON object from '{path}'."
            ) from exc
        if not isinstance(payload, dict):
            raise VerificationError(
                f"Expected JSON object in '{path}'."
            )
        return payload

    @staticmethod
    def _read_json_array(path: Path) -> list[dict[str, Any]]:
        """Read an array of JSON objects from disk."""
        try:
            with path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise VerificationError(
                f"Unable to read valid JSON array from '{path}'."
            ) from exc
        if not isinstance(payload, list):
            raise VerificationError(
                f"Expected JSON array in '{path}'."
            )
        for row, item in enumerate(payload):
            if not isinstance(item, dict):
                raise VerificationError(
                    f"JSON array item at row {row} is not an object."
                )
        return payload

    def _get_document(self) -> Document:
        """Return the built Document or fail verification."""
        self._require(
            isinstance(self.document, Document),
            "Document has not been built.",
        )
        return self.document

    def _get_embedding_model(self) -> EmbeddingModel:
        """Return the initialized EmbeddingModel or fail verification."""
        self._require(
            isinstance(self.embedding_model, EmbeddingModel),
            "EmbeddingModel has not been initialized.",
        )
        return self.embedding_model

    def _get_builder(self) -> FAISSBuilder:
        """Return the initialized FAISSBuilder or fail verification."""
        self._require(
            isinstance(self.builder, FAISSBuilder),
            "FAISSBuilder has not been initialized.",
        )
        return self.builder

    def _get_index(self) -> faiss.Index:
        """Return the built FAISS index or fail verification."""
        self._require(
            isinstance(self.index, faiss.Index),
            "FAISS index has not been built.",
        )
        return self.index

    def _get_matrix(self) -> NDArray[np.float32]:
        """Return the expected embedding matrix or fail verification."""
        self._require(
            isinstance(self.matrix, np.ndarray),
            "Embedding matrix has not been created.",
        )
        return self.matrix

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
    LOGGER.exception("FAISS builder verification failed: %s", exc)
    FAISSBuilderVerifier._print_heading("VERIFICATION FAILED")
    raise SystemExit(1) from exc


def main() -> int:
    """Run FAISSBuilder verification and return a process exit code."""
    _configure_logging()
    try:
        FAISSBuilderVerifier(
            ticker=TICKER,
            fiscal_year=FISCAL_YEAR,
            output_directory=OUTPUT_DIRECTORY,
        ).run()
    except Exception as exc:
        _fail(exc)

    FAISSBuilderVerifier._print_heading("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
