"""Production-grade verifier for the embedding pipeline.

The verifier loads a parsed SEC filing extraction, builds the canonical
Document, generates every retrieval chunk type, creates EmbeddingRecord
objects, and fails loudly when any embedding invariant is violated.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from statistics import fmean
from typing import Final, NoReturn

import numpy as np

from chunking.chunkers.financial_chunker import FinancialChunker
from chunking.chunkers.narrative_chunker import NarrativeChunker
from chunking.chunkers.table_chunker import TableChunker
from embeddings.embedder import EmbeddingModel
from embeddings.embedding_pipeline import EmbeddingPipeline
from ingestion.loader import FilingLoader
from ingestion.pipeline import FilingPipeline
from schemas.chunk import AnyChunk
from schemas.embedding_record import EmbeddingRecord
from schemas.sec_filing import Document


LOGGER: Final[logging.Logger] = logging.getLogger(__name__)
TICKER: Final[str] = "AAPL"
FISCAL_YEAR: Final[int] = 2021
EXPECTED_MODEL_NAME: Final[str] = "BAAI/bge-base-en-v1.5"
EXPECTED_DTYPE: Final[np.dtype[np.float32]] = np.dtype(np.float32)
NORMALIZATION_TARGET: Final[float] = 1.0
NORMALIZATION_TOLERANCE: Final[float] = 1e-3
SAMPLE_VALUE_COUNT: Final[int] = 10
BANNER: Final[str] = "=" * 73
DIVIDER: Final[str] = "-" * 73


class VerificationError(AssertionError):
    """Raised when an EmbeddingPipeline invariant is violated."""


class EmbeddingPipelineVerifier:
    """Execute all EmbeddingPipeline verification stages."""

    def __init__(self, ticker: str, fiscal_year: int) -> None:
        """Initialize the verifier.

        Args:
            ticker: SEC filing ticker used by the extraction directory.
            fiscal_year: SEC filing year used by the extraction directory.
        """
        self.ticker = ticker
        self.fiscal_year = fiscal_year
        self.raw_filing: object | None = None
        self.document: Document | None = None
        self.narrative_chunks: list[AnyChunk] = []
        self.table_chunks: list[AnyChunk] = []
        self.financial_chunks: list[AnyChunk] = []
        self.chunks: list[AnyChunk] = []
        self.embedding_model: EmbeddingModel | None = None
        self.embedding_pipeline: EmbeddingPipeline | None = None
        self.records: list[EmbeddingRecord] = []
        self.rebuilt_records: list[EmbeddingRecord] = []

    def run(self) -> None:
        """Run the complete embedding verification workflow."""
        self._print_heading("EMBEDDING PIPELINE VERIFICATION")
        self._stage_1_load_filing()
        self._stage_2_build_document()
        self._stage_3_build_all_chunks()
        self._stage_4_build_embeddings()
        self._stage_5_verify_counts()
        self._stage_6_verify_embedding_records()
        self._stage_7_verify_embeddings()
        self._stage_8_verify_ids()
        self._stage_9_verify_model()
        self._stage_10_statistics()
        self._stage_11_print_sample_record()

    def _stage_1_load_filing(self) -> None:
        """Load the filing extraction from its canonical directory."""
        self._print_stage(1, "LOAD FILING")
        filing_directory = (
            Path("sec_data") / self.ticker / str(self.fiscal_year)
        )
        loader = FilingLoader(filing_directory)
        self.raw_filing = loader.load()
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

    def _stage_3_build_all_chunks(self) -> None:
        """Build narrative, table, and financial retrieval chunks."""
        self._print_stage(3, "BUILD ALL CHUNKS")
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
        self._verify_chunk_order()

        LOGGER.info("Narrative count : %d", len(self.narrative_chunks))
        LOGGER.info("Table count     : %d", len(self.table_chunks))
        LOGGER.info("Financial count : %d", len(self.financial_chunks))
        LOGGER.info("Total count     : %d", len(self.chunks))

    def _stage_4_build_embeddings(self) -> None:
        """Build EmbeddingRecord objects through EmbeddingPipeline."""
        self._print_stage(4, "BUILD EMBEDDINGS")
        try:
            self.embedding_model = EmbeddingModel()
            self.embedding_pipeline = EmbeddingPipeline(
                self.embedding_model
            )
            records = self.embedding_pipeline.build(self.chunks)
        except Exception as exc:
            raise VerificationError(
                "Embedding model or pipeline failed while building records."
            ) from exc

        self._require(
            isinstance(records, list),
            "EmbeddingPipeline.build() must return a list.",
        )
        self.records = records
        LOGGER.info(
            "EmbeddingPipeline returned %d records.",
            len(self.records),
        )

    def _stage_5_verify_counts(self) -> None:
        """Verify chunk and embedding record counts are identical."""
        self._print_stage(5, "VERIFY COUNTS")
        self._require(
            len(self.records) == len(self.chunks),
            "Embedding record count does not equal chunk count: "
            f"chunks={len(self.chunks)}, records={len(self.records)}.",
        )
        self._require(
            len(self.records) > 0,
            "No embedding records were produced.",
        )
        LOGGER.info("Number of chunks           : %d", len(self.chunks))
        LOGGER.info("Number of EmbeddingRecords : %d", len(self.records))

    def _stage_6_verify_embedding_records(self) -> None:
        """Verify required fields on every EmbeddingRecord."""
        self._print_stage(6, "VERIFY EMBEDDING RECORDS")
        model = self._get_embedding_model()

        for index, record in enumerate(self.records):
            self._require(
                isinstance(record, EmbeddingRecord),
                f"Record at index {index} is not an EmbeddingRecord.",
            )
            self._require(
                record.chunk is not None,
                f"EmbeddingRecord {index} is missing chunk.",
            )
            self._require(
                record.embedding is not None,
                f"EmbeddingRecord {index} is missing embedding vector.",
            )
            self._require_non_blank(
                record.embedding_id,
                f"EmbeddingRecord {index} embedding_id",
            )
            self._require_non_blank(
                record.model_name,
                f"EmbeddingRecord {index} model_name",
            )
            self._require(
                isinstance(record.dimension, int)
                and not isinstance(record.dimension, bool),
                f"EmbeddingRecord {index} dimension must be an integer.",
            )
            self._require(
                record.dimension > 0,
                f"EmbeddingRecord {index} dimension must be positive.",
            )
            self._require(
                record.chunk is self.chunks[index],
                f"EmbeddingRecord {index} does not preserve chunk order.",
            )
            self._require(
                record.chunk.chunk_id == self.chunks[index].chunk_id,
                f"EmbeddingRecord {index} chunk_id mismatch.",
            )
            self._require(
                record.model_name == model.model_name,
                f"EmbeddingRecord {index} model_name mismatch.",
            )
            self._require(
                record.dimension == model.dimension,
                f"EmbeddingRecord {index} dimension mismatch.",
            )

        LOGGER.info(
            "Required fields verified for %d EmbeddingRecords.",
            len(self.records),
        )

    def _stage_7_verify_embeddings(self) -> None:
        """Verify dtype, shape, dimension, finiteness, and normalization."""
        self._print_stage(7, "VERIFY EMBEDDINGS")
        expected_dimension = self._get_embedding_model().dimension

        for index, record in enumerate(self.records):
            embedding = record.embedding
            self._require(
                isinstance(embedding, np.ndarray),
                f"Embedding {index} is not a NumPy array.",
            )
            self._require(
                embedding.dtype == EXPECTED_DTYPE,
                f"Embedding {index} has dtype {embedding.dtype}; "
                f"expected {EXPECTED_DTYPE}.",
            )
            self._require(
                embedding.ndim == 1,
                f"Embedding {index} must be one-dimensional.",
            )
            self._require(
                embedding.shape == (expected_dimension,),
                f"Embedding {index} shape mismatch: "
                f"received {embedding.shape}, "
                f"expected ({expected_dimension},).",
            )
            self._require(
                record.dimension == embedding.shape[0],
                f"Embedding {index} dimension metadata mismatch.",
            )
            self._require(
                bool(np.isfinite(embedding).all()),
                f"Embedding {index} contains NaN or infinite values.",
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
                f"Embedding {index} is not normalized (norm={norm}).",
            )

        LOGGER.info(
            "Embedding vectors verified for %d records.",
            len(self.records),
        )

    def _stage_8_verify_ids(self) -> None:
        """Verify embedding identifiers are unique and deterministic."""
        self._print_stage(8, "VERIFY IDS")
        embedding_ids = [record.embedding_id for record in self.records]
        self._require(
            len(embedding_ids) == len(set(embedding_ids)),
            "Duplicate embedding_id values detected.",
        )

        pipeline = self._get_embedding_pipeline()
        try:
            rebuilt_records = pipeline.build(self.chunks)
        except Exception as exc:
            raise VerificationError(
                "EmbeddingPipeline failed during deterministic ID rebuild."
            ) from exc

        self._require(
            isinstance(rebuilt_records, list),
            "Second EmbeddingPipeline build did not return a list.",
        )
        self.rebuilt_records = rebuilt_records
        rebuilt_ids = [
            record.embedding_id
            for record in self.rebuilt_records
        ]

        self._require(
            len(self.rebuilt_records) == len(self.records),
            "Second embedding build returned a different record count.",
        )
        self._require(
            embedding_ids == rebuilt_ids,
            "Embedding IDs are not deterministic across pipeline runs.",
        )
        self._require(
            [record.chunk.chunk_id for record in self.records]
            == [record.chunk.chunk_id for record in self.rebuilt_records],
            "Embedding record ordering changed across pipeline runs.",
        )

        LOGGER.info(
            "Unique deterministic embedding IDs verified for %d records.",
            len(embedding_ids),
        )

    def _stage_9_verify_model(self) -> None:
        """Verify embedding model identity and runtime properties."""
        self._print_stage(9, "VERIFY MODEL")
        model = self._get_embedding_model()

        self._require_non_blank(model.model_name, "Embedding model name")
        self._require(
            model.model_name == EXPECTED_MODEL_NAME,
            "Unexpected embedding model: "
            f"received {model.model_name!r}, "
            f"expected {EXPECTED_MODEL_NAME!r}.",
        )
        self._require(
            isinstance(model.dimension, int)
            and not isinstance(model.dimension, bool),
            "Embedding model dimension must be an integer.",
        )
        self._require(
            model.dimension > 0,
            "Embedding model dimension must be positive.",
        )
        self._require(
            isinstance(model.batch_size, int)
            and not isinstance(model.batch_size, bool),
            "Embedding model batch_size must be an integer.",
        )
        self._require(
            model.batch_size > 0,
            "Embedding model batch_size must be positive.",
        )
        self._require(
            model.device in {"cpu", "cuda"},
            f"Embedding model device is invalid: {model.device!r}.",
        )

        for index, record in enumerate(self.records):
            self._require(
                record.model_name == model.model_name,
                f"Record {index} model name differs from EmbeddingModel.",
            )
            self._require(
                record.dimension == model.dimension,
                f"Record {index} dimension differs from EmbeddingModel.",
            )

        LOGGER.info("Model name : %s", model.model_name)
        LOGGER.info("Dimension  : %d", model.dimension)
        LOGGER.info("Batch size : %d", model.batch_size)
        LOGGER.info("Device     : %s", model.device)

    def _stage_10_statistics(self) -> None:
        """Calculate, validate, and report embedding statistics."""
        self._print_stage(10, "STATISTICS")
        self._require(
            bool(self.records),
            "Cannot calculate statistics without embedding records.",
        )

        norms = [
            float(np.linalg.norm(record.embedding))
            for record in self.records
        ]
        dimensions = [record.dimension for record in self.records]
        average_norm = fmean(norms)
        average_dimension = fmean(dimensions)
        model = self._get_embedding_model()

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
        self._require(
            average_dimension == float(model.dimension),
            "Average embedding dimension differs from model dimension.",
        )

        LOGGER.info("Total chunks            : %d", len(self.chunks))
        LOGGER.info("Total embedding records : %d", len(self.records))
        LOGGER.info("Average vector norm      : %.6f", average_norm)
        LOGGER.info("Average dimension        : %.2f", average_dimension)
        LOGGER.info("Embedding model          : %s", model.model_name)
        LOGGER.info("Device                   : %s", model.device)

    def _stage_11_print_sample_record(self) -> None:
        """Log the first embedding record for manual inspection."""
        self._print_stage(11, "PRINT SAMPLE RECORD")
        self._require(
            bool(self.records),
            "No EmbeddingRecord is available to display.",
        )
        record = self.records[0]
        chunk_type = record.chunk.metadata.chunk_type
        chunk_type_value = getattr(chunk_type, "value", chunk_type)
        embedding_preview = np.array2string(
            record.embedding[:SAMPLE_VALUE_COUNT],
            precision=8,
            separator=", ",
            suppress_small=False,
        )

        LOGGER.info("Chunk ID               : %s", record.chunk.chunk_id)
        LOGGER.info("Embedding ID           : %s", record.embedding_id)
        LOGGER.info("Model                  : %s", record.model_name)
        LOGGER.info("Dimension              : %d", record.dimension)
        LOGGER.info("First 10 values        : %s", embedding_preview)
        LOGGER.info("Chunk title            : %s", record.chunk.title)
        LOGGER.info("Chunk type             : %s", chunk_type_value)

    def _verify_chunk_order(self) -> None:
        """Verify deterministic chunk grouping and source order."""
        expected_chunks = (
            self.narrative_chunks
            + self.table_chunks
            + self.financial_chunks
        )
        self._require(
            self.chunks == expected_chunks,
            "Combined chunks do not preserve deterministic group order.",
        )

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

    def _get_embedding_pipeline(self) -> EmbeddingPipeline:
        """Return the initialized EmbeddingPipeline or fail verification."""
        self._require(
            isinstance(self.embedding_pipeline, EmbeddingPipeline),
            "EmbeddingPipeline has not been initialized.",
        )
        return self.embedding_pipeline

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
    LOGGER.exception("Embedding pipeline verification failed: %s", exc)
    EmbeddingPipelineVerifier._print_heading("VERIFICATION FAILED")
    raise SystemExit(1) from exc


def main() -> int:
    """Run embedding pipeline verification and return a process exit code."""
    _configure_logging()
    try:
        EmbeddingPipelineVerifier(
            ticker=TICKER,
            fiscal_year=FISCAL_YEAR,
        ).run()
    except Exception as exc:
        _fail(exc)

    EmbeddingPipelineVerifier._print_heading("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
