"""
Financial Chunker

Builds retrieval-ready FinancialChunk objects from financial statements
contained in a canonical SEC filing Document.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from config.logger import get_logger
from chunking.chunkers.base_chunker import BaseChunker
from schemas.chunk import FinancialChunk
from schemas.common import Position, Provenance
from schemas.sec_filing import Document
from schemas.enums import ChunkType, StatementType
from schemas.financial import FinancialMetric, FinancialStatement


logger = get_logger(__name__)


class FinancialChunker(BaseChunker):
    """Build retrieval-ready chunks for validated financial metrics."""

    def __init__(self) -> None:
        """Initialize the financial chunker."""
        super().__init__()

    SECTION_KEY = "financial_statements"
    SECTION_NAME = "Financial Statements"
    SOURCE_TYPE = "financial_metric"
    CHUNK_NAME = "financial chunks"
    DEFAULT_SOURCE_FILE = "unknown"

    def build(self, document: Document) -> list[FinancialChunk]:
        """Build one financial chunk for every valid financial metric.

        A malformed statement or metric is logged and skipped without
        terminating processing of the remaining financial data.

        Args:
            document: Canonical SEC filing document.

        Returns:
            Retrieval-ready financial chunks in source traversal order.
        """
        self.log_start(self.CHUNK_NAME)
        chunks: list[FinancialChunk] = []

        validation_error = self._document_validation_error(document)
        if validation_error is not None:
            self.log_skip(validation_error)
            self.log_finish(self.CHUNK_NAME, 0)
            return chunks

        for statement_index, statement in enumerate(
            document.financial_statements
        ):
            statement_error = self._statement_validation_error(statement)
            if statement_error is not None:
                self.log_skip(
                    "Invalid financial statement at index "
                    f"{statement_index}: {statement_error}"
                )
                continue

            for metric_index, metric in enumerate(statement.metrics):
                try:
                    chunk = self._build_metric_chunk(
                        document=document,
                        statement=statement,
                        metric=metric,
                        chunk_index=(
                            statement_index * 100000
                            + metric_index
                        ),
                    )
                except (AttributeError, TypeError, ValueError, ValidationError) as exc:
                    self.log_skip(
                        "Financial metric at statement index "
                        f"{statement_index}, metric index {metric_index} "
                        f"could not be processed: {exc}"
                    )
                    continue
                except Exception:
                    logger.exception(
                        "Unexpected error while processing metric '%s' "
                        "in statement '%s'.",
                        self._safe_metric_name(metric),
                        self._enum_value(statement.statement_type),
                    )
                    self.log_skip(
                        "Financial metric at statement index "
                        f"{statement_index}, metric index {metric_index} "
                        "could not be processed because of an unexpected error."
                    )
                    continue

                if chunk is not None:
                    chunks.append(chunk)

        self.log_finish(self.CHUNK_NAME, len(chunks))
        return chunks

    def _build_metric_chunk(
        self,
        *,
        document: Document,
        statement: FinancialStatement,
        metric: FinancialMetric,
        chunk_index: int,
    ) -> FinancialChunk | None:
        """Build a chunk for one metric when the metric is valid.

        Args:
            document: Parent SEC filing document.
            statement: Parent financial statement.
            metric: Financial metric to serialize.
            chunk_index: Deterministic index among successfully built chunks.

        Returns:
            A financial chunk, or None when validation fails.
        """
        metric_error = self._metric_validation_error(metric, statement)
        if metric_error is not None:
            metric_name = self._safe_metric_name(metric)
            self.log_skip(
                f"Invalid financial metric '{metric_name}': {metric_error}"
            )
            return None

        title = self._build_title(statement, metric)
        content = self.normalize_text(
            self._serialize_metric(statement=statement, metric=metric)
        )

        self.validate_title(title)
        self.validate_content(content)

        provenance = self._resolve_provenance(document, metric)
        position = self._resolve_position(metric)
        word_count = self.word_count(content)
        token_count = self.token_count(content)
        statement_type = self._enum_value(statement.statement_type)

        chunk_id = self.identifier.chunk_id(
            chunk_type=ChunkType.FINANCIAL,
            ticker=document.metadata.ticker,
            fiscal_year=document.metadata.fiscal_year,
            section_key=self.SECTION_KEY,
            title=title,
            content=content,
            index=chunk_index,
        )

        metadata = self.metadata_builder.build(
            document=document.metadata,
            chunk_type=ChunkType.FINANCIAL,
            source_type=self.SOURCE_TYPE,
            source_file=provenance.source_file,
            section_key=self.SECTION_KEY,
            section_name=self.SECTION_NAME,
            subsection=provenance.subsection,
            page_number=provenance.page_number,
            parent_document=self._parent_document(document),
            parent_id=metric.metric_id,
            statement_type=statement_type,
            metric_name=metric.metric_name.strip(),
            word_count=word_count,
            token_count=token_count,
        )

        chunk = FinancialChunk(
            chunk_id=chunk_id,
            title=title,
            content=content,
            metadata=metadata,
            provenance=provenance,
            position=position,
            metric_name=metric.metric_name.strip(),
            embedding_id=getattr(metric, "embedding_id", None),
        )
        self.log_chunk_creation(chunk.chunk_id)
        return chunk

    @classmethod
    def _document_validation_error(
        cls,
        document: Document,
    ) -> str | None:
        """Return a document validation error or None when valid."""
        if document is None:
            return "Document cannot be None."
        if not isinstance(document, Document):
            return "Document must be an instance of Document."
        if document.metadata is None:
            return "Document metadata cannot be None."

        required_metadata = (
            "ticker",
            "fiscal_year",
            "filing_type",
        )
        for field_name in required_metadata:
            value = getattr(document.metadata, field_name, None)
            if value is None:
                return f"Document metadata field '{field_name}' is required."
            if isinstance(value, str) and not value.strip():
                return (
                    f"Document metadata field '{field_name}' cannot be blank."
                )

        fiscal_year = document.metadata.fiscal_year
        if isinstance(fiscal_year, bool) or not isinstance(fiscal_year, int):
            return "Document metadata fiscal_year must be an integer."
        if document.financial_statements is None:
            return "Document financial_statements cannot be None."
        if not isinstance(document.financial_statements, list):
            return "Document financial_statements must be a list."
        return None

    @staticmethod
    def _statement_validation_error(
        statement: FinancialStatement,
    ) -> str | None:
        """Return a statement validation error or None when valid."""
        if statement is None:
            return "Financial statement cannot be None."
        if not isinstance(statement, FinancialStatement):
            return "Object must be an instance of FinancialStatement."
        if not isinstance(statement.statement_type, StatementType):
            return "Financial statement has an invalid statement type."
        if statement.metrics is None:
            return "Financial statement metrics cannot be None."
        if not isinstance(statement.metrics, list):
            return "Financial statement metrics must be a list."
        return None

    @staticmethod
    def _metric_validation_error(
        metric: FinancialMetric,
        statement: FinancialStatement,
    ) -> str | None:
        """Return a metric validation error or None when valid."""
        if metric is None:
            return "Financial metric cannot be None."
        if not isinstance(metric, FinancialMetric):
            return "Object must be an instance of FinancialMetric."
        if not isinstance(metric.metric_name, str):
            return "Metric name must be a string."
        if not metric.metric_name.strip():
            return "Metric name cannot be empty."
        if not isinstance(metric.metric_id, str) or not metric.metric_id.strip():
            return "Metric ID cannot be empty."
        if not isinstance(metric.statement_type, StatementType):
            return "Metric has an invalid statement type."
        if metric.statement_type != statement.statement_type:
            return "Metric statement type does not match its parent statement."
        if metric.values is None or not isinstance(metric.values, list):
            return "Metric values must be a list."
        if not metric.values:
            return "Metric must contain at least one value."
        if metric.provenance is not None and not isinstance(
            metric.provenance,
            Provenance,
        ):
            return "Metric provenance is invalid."

        for value_index, financial_value in enumerate(metric.values):
            if financial_value is None:
                return f"Financial value at index {value_index} is invalid."
            fiscal_year = getattr(financial_value, "fiscal_year", None)
            if isinstance(fiscal_year, bool) or not isinstance(fiscal_year, int):
                return (
                    f"Financial value at index {value_index} has an invalid "
                    "fiscal year."
                )

            value = getattr(
                financial_value,
                "value",
                None,
            )

            if value is None:
                return (
                    f"Financial value at index {value_index} "
                    "contains no value."
                )
        return None

    def _serialize_metric(
        self,
        *,
        statement: FinancialStatement,
        metric: FinancialMetric,
    ) -> str:
        """Serialize a financial metric into deterministic retrieval text."""
        statement_type = self._enum_value(statement.statement_type)
        metric_name = metric.metric_name.strip()
        lines = [
            f"Statement: {statement_type}",
            f"Section: {self.SECTION_NAME}",
            f"Metric: {metric_name}",
        ]
        unit = getattr(metric, "unit", None)
        if unit is not None:
            unit_value = self._enum_value(unit).strip()
            if unit_value:
                lines.append(f"Unit: {unit_value}")

        sorted_values = sorted(
            enumerate(metric.values),
            key=lambda item: (-item[1].fiscal_year, item[0]),
        )
        for _, financial_value in sorted_values:
            lines.append(
                f"{financial_value.fiscal_year}: "
                f"{self._format_value(financial_value.value)}"
            )

        notes = getattr(metric, "notes", None)
        if isinstance(notes, str) and notes.strip():
            lines.append(f"Notes: {self.normalize_text(notes)}")

        return "\n\n".join(lines)

    @staticmethod
    def _format_value(value: Any) -> str:
        """Format a financial value without non-deterministic decoration."""
        if value is None:
            return "N/A"
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, float):
            if value == 0:
                return "0"
            if value.is_integer():
                return str(int(value))
            return format(value, ".15g")
        return str(value)

    @classmethod
    def _resolve_provenance(
        cls,
        document: Document,
        metric: FinancialMetric,
    ) -> Provenance:
        """Reuse metric provenance or construct a document-level fallback."""
        provenance = getattr(metric, "provenance", None)
        if isinstance(provenance, Provenance):
            return provenance

        source_file = getattr(document.metadata, "source_file", None)
        if not isinstance(source_file, str) or not source_file.strip():
            source_file = cls.DEFAULT_SOURCE_FILE

        return Provenance(
            source_file=source_file,
            page_number=getattr(metric, "page_number", None),
            section=cls.SECTION_NAME,
            subsection=None,
        )

    @staticmethod
    def _resolve_position(metric: FinancialMetric) -> Position:
        """Reuse an existing metric position or return an empty position."""
        position = getattr(metric, "position", None)
        if isinstance(position, Position):
            return position
        return Position()

    @staticmethod
    def _build_title(
        statement: FinancialStatement,
        metric: FinancialMetric,
    ) -> str:
        """Build a deterministic title for a financial metric chunk."""
        statement_type = FinancialChunker._enum_value(
            statement.statement_type
        )
        return f"{statement_type}: {metric.metric_name.strip()}"

    @staticmethod
    def _safe_metric_name(metric: object) -> str:
        """Return a log-safe metric name for malformed input."""
        metric_name = getattr(metric, "metric_name", None)
        if isinstance(metric_name, str) and metric_name.strip():
            return metric_name.strip()
        return "<unknown>"

    @staticmethod
    def _enum_value(value: object) -> str:
        """Return an enum value as text without changing its semantics."""
        enum_value = getattr(value, "value", value)
        return str(enum_value)

    @staticmethod
    def _parent_document(
        document: Document,
    ) -> str:
        """
        Build deterministic parent document identifier.
        """

        return (
            f"{document.metadata.ticker}_"
            f"{document.metadata.fiscal_year}"
        )
