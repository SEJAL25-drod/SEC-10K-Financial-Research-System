"""
Production-grade verifier for FinancialChunker.

The verifier loads a parsed SEC filing extraction, builds the canonical
Document, generates financial chunks, and fails loudly when any retrieval
invariant is violated.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from statistics import fmean
from typing import Final, NoReturn

from chunking.chunkers.financial_chunker import FinancialChunker
from ingestion.loader import FilingLoader
from ingestion.pipeline import FilingPipeline
from schemas.chunk import FinancialChunk
from schemas.chunk_metadata import ChunkMetadata
from schemas.common import Position, Provenance
from schemas.enums import ChunkType, StatementType
from schemas.financial import FinancialMetric, FinancialStatement
from schemas.sec_filing import Document


LOGGER: Final[logging.Logger] = logging.getLogger(__name__)
BANNER: Final[str] = "=" * 73


class VerificationError(AssertionError):
    """Raised when a FinancialChunker invariant is violated."""


class FinancialChunkerVerifier:
    """Execute all FinancialChunker verification stages."""

    def __init__(self, ticker: str, fiscal_year: int) -> None:
        """Initialize the verifier.

        Args:
            ticker: SEC filing ticker used by the extraction directory.
            fiscal_year: SEC filing fiscal year used by the extraction directory.
        """
        self.ticker = ticker
        self.fiscal_year = fiscal_year
        self.raw_filing: object | None = None
        self.document: Document | None = None
        self.chunks: list[FinancialChunk] = []
        self.total_statements = 0
        self.total_metrics = 0
        self.valid_metrics = 0
        self.skipped_metrics = 0

    def run(self) -> None:
        """Run the complete verification workflow."""
        self._print_heading("FINANCIAL CHUNKER VERIFICATION")
        self._stage_1_load_filing()
        self._stage_2_build_document()
        self._stage_3_build_financial_chunks()
        self._stage_4_verify_counts()
        self._stage_5_verify_required_chunk_fields()
        self._stage_6_verify_metadata()
        self._stage_7_verify_provenance()
        self._stage_8_verify_position()
        self._stage_9_verify_unique_ids()
        self._stage_10_verify_embedding_ids()
        self._stage_11_verify_statistics()
        self._stage_12_print_first_financial_chunk()

    def _stage_1_load_filing(self) -> None:
        """Load the filing extraction from its canonical directory."""
        self._print_stage(1, "LOAD FILING")
        loader = FilingLoader(
            Path("sec_data") / self.ticker / str(self.fiscal_year)
        )
        self.raw_filing = loader.load()
        self._require(self.raw_filing is not None, "FilingLoader returned None.")
        LOGGER.info("Filing loaded for %s %d.", self.ticker, self.fiscal_year)

    def _stage_2_build_document(self) -> None:
        """Build the canonical Document through FilingPipeline."""
        self._print_stage(2, "BUILD DOCUMENT")
        self._require(self.raw_filing is not None, "Raw filing is unavailable.")
        document = FilingPipeline(self.raw_filing).build()
        self._require(isinstance(document, Document), "Pipeline did not return Document.")
        self.document = document
        LOGGER.info("Document built successfully.")

    def _stage_3_build_financial_chunks(self) -> None:
        """Build financial retrieval chunks."""
        self._print_stage(3, "BUILD FINANCIAL CHUNKS")
        document = self._get_document()
        chunker = FinancialChunker()
        chunks = chunker.build(document)
        self._require(isinstance(chunks, list), "FinancialChunker.build() must return a list.")
        self.chunks = chunks
        LOGGER.info("FinancialChunker returned %d chunks.", len(self.chunks))

    def _stage_4_verify_counts(self) -> None:
        """Verify statement, metric, chunk, and skipped metric counts."""
        self._print_stage(4, "VERIFY COUNTS")
        document = self._get_document()
        self.total_statements = len(document.financial_statements)
        self.total_metrics = sum(
            len(statement.metrics)
            for statement in document.financial_statements
            if isinstance(statement, FinancialStatement)
        )
        self.valid_metrics = sum(
            1
            for statement in document.financial_statements
            if isinstance(statement, FinancialStatement)
            for metric in statement.metrics
            if self._is_chunkable_metric(statement, metric)
        )
        self.skipped_metrics = self.total_metrics - self.valid_metrics

        self._require(self.total_statements > 0, "No financial statements were produced.")
        self._require(self.total_metrics > 0, "No financial metrics were produced.")
        self._require(
            len(self.chunks) == self.valid_metrics,
            "Financial chunk count does not equal the valid metric count: "
            f"chunks={len(self.chunks)}, valid_metrics={self.valid_metrics}.",
        )
        self._require(
            self.skipped_metrics >= 0,
            "Skipped metric count cannot be negative.",
        )
        LOGGER.info("Financial Statements: %d", self.total_statements)
        LOGGER.info("Financial Metrics: %d", self.total_metrics)
        LOGGER.info("Financial Chunks: %d", len(self.chunks))
        LOGGER.info("Skipped Metrics: %d", self.skipped_metrics)

    def _stage_5_verify_required_chunk_fields(self) -> None:
        """Verify required fields on every FinancialChunk."""
        self._print_stage(5, "VERIFY REQUIRED CHUNK FIELDS")
        self._require(self.chunks, "No financial chunks are available for verification.")
        required_fields = (
            "chunk_id",
            "title",
            "content",
            "metadata",
            "provenance",
            "position",
            "metric_name",
        )
        for index, chunk in enumerate(self.chunks):
            self._require(
                isinstance(chunk, FinancialChunk),
                f"Chunk at index {index} is not a FinancialChunk.",
            )
            for field_name in required_fields:
                self._require(
                    hasattr(chunk, field_name),
                    f"Chunk at index {index} is missing field '{field_name}'.",
                )
            self._require_non_blank(chunk.chunk_id, f"Chunk {index} chunk_id")
            self._require_non_blank(chunk.title, f"Chunk {index} title")
            self._require_non_blank(chunk.content, f"Chunk {index} content")
            self._require_non_blank(chunk.metric_name, f"Chunk {index} metric_name")
        LOGGER.info("Required fields verified for %d chunks.", len(self.chunks))

    def _stage_6_verify_metadata(self) -> None:
        """Verify metadata fields and cross-object consistency."""
        self._print_stage(6, "VERIFY METADATA")
        document = self._get_document()
        required_fields = (
            "ticker",
            "company_name",
            "fiscal_year",
            "filing_type",
            "chunk_type",
            "statement_type",
            "metric_name",
            "parent_document",
            "parent_id",
            "source_file",
            "section_key",
            "section_name",
            "word_count",
            "token_count",
        )
        valid_statement_types = {member.value for member in StatementType}

        for index, chunk in enumerate(self.chunks):
            metadata = chunk.metadata
            self._require(
                isinstance(metadata, ChunkMetadata),
                f"Chunk {index} metadata is not ChunkMetadata.",
            )
            for field_name in required_fields:
                self._require(
                    hasattr(metadata, field_name),
                    f"Chunk {index} metadata is missing '{field_name}'.",
                )
            self._require(metadata.ticker == document.metadata.ticker, f"Chunk {index} ticker mismatch.")
            self._require(metadata.company_name == document.metadata.company_name, f"Chunk {index} company_name mismatch.")
            self._require(metadata.fiscal_year == document.metadata.fiscal_year, f"Chunk {index} fiscal_year mismatch.")
            self._require(metadata.filing_type == document.metadata.filing_type, f"Chunk {index} filing_type mismatch.")
            self._require(metadata.chunk_type == ChunkType.FINANCIAL, f"Chunk {index} chunk_type is not FINANCIAL.")
            self._require(metadata.statement_type in valid_statement_types, f"Chunk {index} statement_type is invalid.")
            self._require(metadata.metric_name == chunk.metric_name, f"Chunk {index} metric_name mismatch.")
            self._require_non_blank(metadata.parent_document, f"Chunk {index} parent_document")
            self._require_non_blank(metadata.parent_id, f"Chunk {index} parent_id")
            self._require_non_blank(metadata.source_file, f"Chunk {index} source_file")
            self._require_non_blank(metadata.section_key, f"Chunk {index} section_key")
            self._require_non_blank(metadata.section_name, f"Chunk {index} section_name")
            self._require(metadata.word_count > 0, f"Chunk {index} word_count must be positive.")
            self._require(metadata.token_count > 0, f"Chunk {index} token_count must be positive.")
        LOGGER.info("Metadata verified for %d chunks.", len(self.chunks))

    def _stage_7_verify_provenance(self) -> None:
        """Verify provenance fields on every chunk."""
        self._print_stage(7, "VERIFY PROVENANCE")
        for index, chunk in enumerate(self.chunks):
            provenance = chunk.provenance
            self._require(isinstance(provenance, Provenance), f"Chunk {index} provenance is invalid.")
            self._require_non_blank(provenance.source_file, f"Chunk {index} provenance.source_file")
            self._require(hasattr(provenance, "page_number"), f"Chunk {index} provenance lacks page_number.")
            self._require(hasattr(provenance, "section"), f"Chunk {index} provenance lacks section.")
            self._require(chunk.metadata.source_file == provenance.source_file, f"Chunk {index} provenance source mismatch.")
            self._require(chunk.metadata.page_number == provenance.page_number, f"Chunk {index} provenance page mismatch.")
        LOGGER.info("Provenance verified for %d chunks.", len(self.chunks))

    def _stage_8_verify_position(self) -> None:
        """Verify that every chunk contains a Position object."""
        self._print_stage(8, "VERIFY POSITION")
        for index, chunk in enumerate(self.chunks):
            self._require(isinstance(chunk.position, Position), f"Chunk {index} position is not Position.")
        LOGGER.info("Position verified for %d chunks.", len(self.chunks))

    def _stage_9_verify_unique_ids(self) -> None:
        """Verify uniqueness and deterministic regeneration of chunk IDs."""
        self._print_stage(9, "VERIFY UNIQUE IDS")
        identifiers = [chunk.chunk_id for chunk in self.chunks]
        self._require(len(identifiers) == len(set(identifiers)), "Duplicate chunk_id values detected.")
        rebuilt_chunks = FinancialChunker().build(self._get_document())
        rebuilt_identifiers = [chunk.chunk_id for chunk in rebuilt_chunks]
        self._require(identifiers == rebuilt_identifiers, "Chunk IDs are not deterministic across builds.")
        LOGGER.info("Unique deterministic IDs verified for %d chunks.", len(identifiers))

    def _stage_10_verify_embedding_ids(self) -> None:
        """Verify that every financial chunk exposes embedding_id."""
        self._print_stage(10, "VERIFY EMBEDDING IDS")
        for index, chunk in enumerate(self.chunks):
            self._require(hasattr(chunk, "embedding_id"), f"Chunk {index} lacks embedding_id.")
            self._require(
                chunk.embedding_id is None or isinstance(chunk.embedding_id, str),
                f"Chunk {index} embedding_id must be a string or None.",
            )
        LOGGER.info("Embedding ID fields verified for %d chunks.", len(self.chunks))

    def _stage_11_verify_statistics(self) -> None:
        """Calculate, validate, and report financial chunk statistics."""
        self._print_stage(11, "VERIFY STATISTICS")
        self._require(self.chunks, "Cannot calculate statistics without chunks.")
        average_tokens = fmean(chunk.metadata.token_count for chunk in self.chunks)
        average_words = fmean(chunk.metadata.word_count for chunk in self.chunks)
        self._require(average_tokens > 0, "Average token count must be positive.")
        self._require(average_words > 0, "Average word count must be positive.")
        LOGGER.info("Total Statements: %d", self.total_statements)
        LOGGER.info("Total Metrics: %d", self.total_metrics)
        LOGGER.info("Total Chunks: %d", len(self.chunks))
        LOGGER.info("Average Tokens: %.2f", average_tokens)
        LOGGER.info("Average Words: %.2f", average_words)

    def _stage_12_print_first_financial_chunk(self) -> None:
        """Log the first financial chunk for manual inspection."""
        self._print_stage(12, "PRINT FIRST FINANCIAL CHUNK")
        self._require(self.chunks, "No financial chunk is available to display.")
        chunk = self.chunks[0]
        LOGGER.info("Chunk ID: %s", chunk.chunk_id)
        LOGGER.info("Metric Name: %s", chunk.metric_name)
        LOGGER.info("Statement Type: %s", chunk.metadata.statement_type)
        LOGGER.info("Token Count: %d", chunk.metadata.token_count)
        LOGGER.info("Content:\n%s", chunk.content)

    def _get_document(self) -> Document:
        """Return the built Document or fail verification."""
        self._require(isinstance(self.document, Document), "Document has not been built.")
        return self.document

    @staticmethod
    def _is_chunkable_metric(
        statement: FinancialStatement,
        metric: object,
    ) -> bool:
        """Mirror FinancialChunker metric eligibility rules for count checks."""
        if not isinstance(metric, FinancialMetric):
            return False
        if not isinstance(metric.metric_name, str) or not metric.metric_name.strip():
            return False
        if not isinstance(metric.metric_id, str) or not metric.metric_id.strip():
            return False
        if not isinstance(metric.statement_type, StatementType):
            return False
        if metric.statement_type != statement.statement_type:
            return False
        if not isinstance(metric.values, list) or not metric.values:
            return False
        if metric.provenance is not None and not isinstance(metric.provenance, Provenance):
            return False
        return all(
            value is not None
            and isinstance(getattr(value, "fiscal_year", None), int)
            and not isinstance(getattr(value, "fiscal_year", None), bool)
            for value in metric.values
        )

    @staticmethod
    def _require(condition: bool, message: str) -> None:
        """Raise VerificationError when an invariant is false."""
        if not condition:
            raise VerificationError(message)

    @classmethod
    def _require_non_blank(cls, value: object, field_name: str) -> None:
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
        print(f"STAGE {number}")
        print(title)


def _configure_logging() -> None:
    """Configure verifier logging when the application has no handlers."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def _fail(exc: BaseException) -> NoReturn:
    """Log a failure, print the failure banner, and terminate nonzero."""
    LOGGER.exception("Financial chunker verification failed: %s", exc)
    FinancialChunkerVerifier._print_heading("VERIFICATION FAILED")
    raise SystemExit(1) from exc


def main() -> int:
    """Run financial chunker verification and return a process exit code."""
    _configure_logging()
    try:

        FinancialChunkerVerifier(

            ticker="AAPL",

            fiscal_year=2021,

        ).run()
    except Exception as exc:
        _fail(exc)
    FinancialChunkerVerifier._print_heading("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
