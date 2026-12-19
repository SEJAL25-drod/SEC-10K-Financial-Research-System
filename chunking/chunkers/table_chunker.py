"""
Table Chunker

Builds retrieval chunks from canonical SEC filing tables.

Each valid table produces:

* TableOverviewChunk
* TableFullChunk
* TableRowChunk for every valid row
"""

from __future__ import annotations

from typing import Final

from chunking.chunkers.base_chunker import BaseChunker
from config.logger import get_logger
from schemas.chunk import (
    AnyChunk,
    TableFullChunk,
    TableOverviewChunk,
    TableRowChunk,
)
from schemas.common import Position, Provenance
from schemas.sec_filing import Document
from schemas.enums import ChunkType
from schemas.table import Table, TableCell, TableRow


logger = get_logger(__name__)


_SOURCE_TYPE: Final[str] = "table"
_UNTITLED_TABLE: Final[str] = "Untitled Table"
_EMPTY_CELL_VALUE: Final[str] = ""
_COLUMN_SEPARATOR: Final[str] = " | "


class TableChunker(BaseChunker):
    """Build retrieval chunks from structured SEC filing tables."""

    def __init__(self) -> None:
        """Initialize the table chunker and shared chunking services."""
        super().__init__()

    def build(self, document: Document) -> list[AnyChunk]:
        """Build retrieval chunks for every table in a document."""
        self._validate_document(document)
        self.log_start("table chunks")
        chunks: list[AnyChunk] = []

        for table_index, table in enumerate(document.tables):
            try:
                self._validate_table(table)
            except (TypeError, ValueError) as exc:
                self.log_skip(
                    self._format_skip_reason(
                        entity="table", index=table_index, error=exc
                    )
                )
                continue

            try:
                chunk = self._build_overview_chunk(
                    document, table, table_index
                )
                chunks.append(chunk)
                self.log_chunk_creation(chunk.chunk_id)
            except (TypeError, ValueError) as exc:
                self.log_skip(
                    self._format_skip_reason(
                        entity="table overview chunk",
                        index=table_index,
                        table_id=table.table_id,
                        error=exc,
                    )
                )

            try:
                chunk = self._build_full_table_chunk(
                    document, table, table_index
                )
                chunks.append(chunk)
                self.log_chunk_creation(chunk.chunk_id)
            except (TypeError, ValueError) as exc:
                self.log_skip(
                    self._format_skip_reason(
                        entity="full table chunk",
                        index=table_index,
                        table_id=table.table_id,
                        error=exc,
                    )
                )

            chunks.extend(
                self._build_row_chunks(document, table, table_index)
            )

        self.log_finish("table chunks", len(chunks))
        return chunks

    def _build_overview_chunk(
        self,
        document: Document,
        table: Table,
        table_index: int,
    ) -> TableOverviewChunk:
        """Build a high-level overview chunk for a table."""
        title = self._safe_title(table)
        content = self._serialize_overview(table)
        self.validate_title(title)
        self.validate_content(content)

        chunk_id = self.identifier.chunk_id(
            chunk_type=ChunkType.TABLE_OVERVIEW,
            ticker=document.metadata.ticker,
            fiscal_year=document.metadata.fiscal_year,
            section_key=table.section_key,
            title=title,
            content=content,
            index=table_index,
        )
        metadata = self.metadata_builder.build(
            document=document.metadata,
            chunk_type=ChunkType.TABLE_OVERVIEW,
            source_type=_SOURCE_TYPE,
            source_file=table.provenance.source_file,
            section_key=table.section_key,
            section_name=table.section_name,
            subsection=table.subsection,
            page_number=self._resolve_page_number(table),
            parent_document=self._parent_document(document),
            parent_id=table.table_id,
            table_type=table.table_type.value,
            table_subtype=table.table_subtype,
            semantic_label=table.semantic_label,
            word_count=self.word_count(content),
            token_count=self.token_count(content),
        )
        return TableOverviewChunk(
            chunk_id=chunk_id,
            title=title,
            content=content,
            metadata=metadata,
            provenance=self._build_provenance(table),
            position=self._build_position(),
            embedding_id=table.embedding_id,
        )

    def _build_full_table_chunk(
        self,
        document: Document,
        table: Table,
        table_index: int,
    ) -> TableFullChunk:
        """Build a chunk containing the complete serialized table."""
        title = self._safe_title(table)
        content = self._serialize_full_table(table)
        self.validate_title(title)
        self.validate_content(content)

        chunk_id = self.identifier.chunk_id(
            chunk_type=ChunkType.TABLE_FULL,
            ticker=document.metadata.ticker,
            fiscal_year=document.metadata.fiscal_year,
            section_key=table.section_key,
            title=title,
            content=content,
            index=table_index,
        )
        metadata = self.metadata_builder.build(
            document=document.metadata,
            chunk_type=ChunkType.TABLE_FULL,
            source_type=_SOURCE_TYPE,
            source_file=table.provenance.source_file,
            section_key=table.section_key,
            section_name=table.section_name,
            subsection=table.subsection,
            page_number=self._resolve_page_number(table),
            parent_document=self._parent_document(document),
            parent_id=table.table_id,
            table_type=table.table_type.value,
            table_subtype=table.table_subtype,
            semantic_label=table.semantic_label,
            word_count=self.word_count(content),
            token_count=self.token_count(content),
        )
        return TableFullChunk(
            chunk_id=chunk_id,
            title=title,
            content=content,
            metadata=metadata,
            provenance=self._build_provenance(table),
            position=self._build_position(),
            embedding_id=table.embedding_id,
        )

    def _build_row_chunks(
        self,
        document: Document,
        table: Table,
        table_index: int,
    ) -> list[TableRowChunk]:
        """Build one retrieval chunk for every valid table row."""
        chunks: list[TableRowChunk] = []
        title = self._safe_title(table)
        for fallback_row_index, row in enumerate(table.rows):
            try:
                self._validate_row(row)
                row_index = self._resolve_row_index(
                    row=row, fallback_index=fallback_row_index
                )
                title = self._safe_title(table)
                content = self._serialize_row(table, row, row_index)
                self.validate_title(title)
                self.validate_content(content)

                chunk_id = self.identifier.chunk_id(
                    chunk_type=ChunkType.TABLE_ROW,
                    ticker=document.metadata.ticker,
                    fiscal_year=document.metadata.fiscal_year,
                    section_key=table.section_key,
                    title=title,
                    content=content,
                    index=self._row_identifier_index(
                        table_index=table_index, row_index=row_index
                    ),
                )
                metadata = self.metadata_builder.build(
                    document=document.metadata,
                    chunk_type=ChunkType.TABLE_ROW,
                    source_type=_SOURCE_TYPE,
                    source_file=table.provenance.source_file,
                    section_key=table.section_key,
                    section_name=table.section_name,
                    subsection=table.subsection,
                    page_number=self._resolve_page_number(table),
                    parent_document=self._parent_document(document),
                    parent_id=table.table_id,
                    table_type=table.table_type.value,
                    table_subtype=table.table_subtype,
                    semantic_label=table.semantic_label,
                    row_index=row_index,
                    word_count=self.word_count(content),
                    token_count=self.token_count(content),
                )
                chunk = TableRowChunk(
                    chunk_id=chunk_id,
                    title=title,
                    content=content,
                    metadata=metadata,
                    provenance=self._build_provenance(table),
                    position=self._build_position(),
                    row_index=row_index,
                    embedding_id=table.embedding_id,
                )
                chunks.append(chunk)
                self.log_chunk_creation(chunk.chunk_id)
            except (TypeError, ValueError) as exc:
                self.log_skip(
                    self._format_skip_reason(
                        entity="table row",
                        index=fallback_row_index,
                        table_index=table_index,
                        table_id=table.table_id,
                        error=exc,
                    )
                )
        return chunks

    def _serialize_overview(self, table: Table) -> str:
        """Serialize concise table-level retrieval context."""
        parts = [
            f"Table: {self._safe_title(table)}",
            f"Section: {self.normalize_text(table.section_name)}",
        ]
        if table.subsection:
            subsection = self.normalize_text(table.subsection)
            if subsection:
                parts.append(f"Subsection: {subsection}")
        if table.semantic_label:
            label = self.normalize_text(table.semantic_label)
            if label:
                parts.append(f"Semantic label: {label}")
        parts.extend(
            [
                f"Table type: {table.table_type.value}",
                f"Rows: {len(table.rows)}",
                f"Columns: {self._column_count(table)}",
            ]
        )
        headers = self._headers_to_text(table.headers)
        if headers:
            parts.append(f"Headers: {headers}")
        context = self._safe_surrounding_text(table)
        if context:
            parts.append(f"Context: {context}")
        return "\n".join(parts)

    def _serialize_full_table(self, table: Table) -> str:
        """Serialize an entire table while preserving row boundaries."""
        parts = [f"Table: {self._safe_title(table)}"]
        context = self._safe_surrounding_text(table)
        if context:
            parts.append(f"Context: {context}")
        headers = self._normalized_headers(table)
        if headers:
            parts.append(_COLUMN_SEPARATOR.join(headers))

        for fallback_index, row in enumerate(table.rows):
            try:
                self._validate_row(row)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "%s",
                    self._format_skip_reason(
                        entity="full-table serialization row",
                        index=fallback_index,
                        table_id=table.table_id,
                        error=exc,
                    ),
                )
                continue
            row_index = self._resolve_row_index(
                row=row, fallback_index=fallback_index
            )
            parts.append(
                f"Row {row_index + 1}: {self._row_to_text(table, row)}"
            )
        return "\n".join(parts)

    def _serialize_row(
        self, table: Table, row: TableRow, row_index: int
    ) -> str:
        """Serialize one table row with sufficient retrieval context."""
        parts = [
            f"Table: {self._safe_title(table)}",
            f"Section: {self.normalize_text(table.section_name)}",
        ]
        if table.subsection:
            subsection = self.normalize_text(table.subsection)
            if subsection:
                parts.append(f"Subsection: {subsection}")
        if table.semantic_label:
            label = self.normalize_text(table.semantic_label)
            if label:
                parts.append(f"Semantic label: {label}")
        parts.append(f"Row {row_index + 1}: {self._row_to_text(table, row)}")
        return "\n".join(parts)

    def _row_to_text(self, table: Table, row: TableRow) -> str:
        """Convert a table row into deterministic header-value pairs."""
        ordered_cells = sorted(
            row.cells, key=lambda cell: (cell.column_index, cell.row_index)
        )
        headers = self._normalized_headers(table)
        values = []
        for cell in ordered_cells:
            header = self._header_for_column(
                headers=headers, column_index=cell.column_index
            )
            value = self.normalize_text(cell.value or _EMPTY_CELL_VALUE)
            values.append(f"{header}: {value}")
        return _COLUMN_SEPARATOR.join(values)

    def _headers_to_text(self, headers: list[str]) -> str:
        """Serialize table headers."""
        normalized_headers = []
        for header in headers:
            normalized = self.normalize_text(header or "")
            if normalized:
                normalized_headers.append(normalized)
        return _COLUMN_SEPARATOR.join(normalized_headers)

    @staticmethod
    def _build_position() -> Position:
        """Build an unset canonical character position."""
        return Position()

    @staticmethod
    def _build_provenance(table: Table) -> Provenance:
        """Build chunk provenance from canonical table provenance."""
        return Provenance(
            source_file=table.provenance.source_file,
            page_number=(
                table.page_number
                if table.page_number is not None
                else table.provenance.page_number
            ),
            section=table.provenance.section or table.section_name,
            subsection=(
                table.provenance.subsection
                if table.provenance.subsection is not None
                else table.subsection
            ),
        )

    def _safe_title(self, table: Table) -> str:
        """Return a valid normalized title for a table."""
        if table.title:
            title = self.normalize_text(table.title)
            if title:
                return title
        if table.semantic_label:
            label = self.normalize_text(table.semantic_label)
            if label:
                return label
        section_name = self.normalize_text(table.section_name)
        if section_name:
            return f"{section_name} - {_UNTITLED_TABLE}"
        return _UNTITLED_TABLE

    def _safe_surrounding_text(self, table: Table) -> str:
        """Return normalized table surrounding text."""
        return self.normalize_text(table.surrounding_text or "")

    @staticmethod
    def _validate_document(document: Document) -> None:
        """Validate document input and required metadata."""
        if not isinstance(document, Document):
            raise TypeError(
                "TableChunker requires a schemas.document.Document instance."
            )
        if document.metadata is None:
            raise ValueError("Document metadata is required.")
        if not document.metadata.ticker.strip():
            raise ValueError("Document metadata ticker cannot be blank.")
        if document.metadata.fiscal_year <= 0:
            raise ValueError("Document metadata fiscal_year must be positive.")
        if (
            document.metadata.source_file is not None
            and not document.metadata.source_file.strip()
        ):
            raise ValueError("Document metadata source_file cannot be blank.")
        if document.tables is None:
            raise ValueError("Document tables cannot be None.")

    def _validate_table(self, table: Table) -> None:
        """Validate a canonical table before chunk construction."""
        if not isinstance(table, Table):
            raise TypeError(
                "Document tables must contain schemas.table.Table instances."
            )
        if not table.table_id.strip():
            raise ValueError("Table table_id cannot be blank.")
        if not table.section_key.strip():
            raise ValueError("Table section_key cannot be blank.")
        if not table.section_name.strip():
            raise ValueError("Table section_name cannot be blank.")
        if table.title is not None:
            self.validate_title(table.title)
        if table.provenance is None:
            raise ValueError("Table provenance is required.")
        if not table.provenance.source_file.strip():
            raise ValueError("Table provenance source_file cannot be blank.")
        if table.page_number is not None and table.page_number < 0:
            raise ValueError("Table page_number cannot be negative.")
        if (
            table.provenance.page_number is not None
            and table.provenance.page_number < 0
        ):
            raise ValueError("Table provenance page_number cannot be negative.")
        if table.rows is None:
            raise ValueError("Table rows cannot be None.")
        if table.headers is None:
            raise ValueError("Table headers cannot be None.")

    @staticmethod
    def _validate_row(row: TableRow) -> None:
        """Validate a canonical table row."""
        if not isinstance(row, TableRow):
            raise TypeError("Table rows must be TableRow instances.")
        if not row.cells:
            raise ValueError("Table row contains no cells.")

        row_indexes: set[int] = set()
        column_indexes: set[int] = set()
        for cell in row.cells:
            if not isinstance(cell, TableCell):
                raise TypeError("Table row cells must be TableCell instances.")
            if cell.row_index < 0:
                raise ValueError("TableCell row_index cannot be negative.")
            if cell.column_index < 0:
                raise ValueError("TableCell column_index cannot be negative.")
            if cell.column_index in column_indexes:
                raise ValueError(
                    "Table row contains duplicate column indexes."
                )
            row_indexes.add(cell.row_index)
            column_indexes.add(cell.column_index)

        if len(row_indexes) != 1:
            raise ValueError(
                "All cells in a table row must share the same row_index."
            )
        if not any(
            cell.value is not None and cell.value.strip()
            for cell in row.cells
        ):
            raise ValueError("Table row contains no non-empty cell values.")

    @staticmethod
    def _format_skip_reason(
        *,
        entity: str,
        index: int,
        error: BaseException,
        table_index: int | None = None,
        table_id: str | None = None,
    ) -> str:
        """Format a consistent reason for skipping invalid input."""
        parts = [f"{entity} index={index}"]
        if table_index is not None:
            parts.append(f"table_index={table_index}")
        if table_id:
            parts.append(f"table_id={table_id}")
        message = str(error).strip() or error.__class__.__name__
        return f"{', '.join(parts)}; reason={message}"

    def _normalized_headers(self, table: Table) -> list[str]:
        """Build normalized headers covering every table column."""
        highest_column_index = -1
        for row in table.rows:
            for cell in row.cells:
                highest_column_index = max(
                    highest_column_index, cell.column_index
                )
        column_count = max(len(table.headers), highest_column_index + 1)
        headers = []
        for column_index in range(column_count):
            header = ""
            if column_index < len(table.headers):
                header = self.normalize_text(
                    table.headers[column_index] or ""
                )
            headers.append(header or f"Column {column_index + 1}")
        return headers

    @staticmethod
    def _header_for_column(
        *, headers: list[str], column_index: int
    ) -> str:
        """Resolve the header for a canonical column index."""
        if column_index < len(headers):
            return headers[column_index]
        return f"Column {column_index + 1}"

    def _column_count(self, table: Table) -> int:
        """Determine the table's effective column count."""
        return len(self._normalized_headers(table))

    @staticmethod
    def _resolve_row_index(
        *, row: TableRow, fallback_index: int
    ) -> int:
        """Resolve a row's canonical index."""
        if not row.cells:
            return fallback_index
        return row.cells[0].row_index

    @staticmethod
    def _resolve_page_number(table: Table) -> int | None:
        """Resolve the most specific page number for a table."""
        if table.page_number is not None:
            return table.page_number
        return table.provenance.page_number

    @staticmethod
    def _parent_document(
        document: Document,
    ) -> str:
        """
        Build parent document identifier.
        """

        return (
            f"{document.metadata.ticker}_"
            f"{document.metadata.fiscal_year}"
        )

    @staticmethod
    def _row_identifier_index(
        *, table_index: int, row_index: int
    ) -> int:
        """Build a deterministic collision-free table-row integer index."""
        if table_index < 0:
            raise ValueError("table_index cannot be negative.")
        if row_index < 0:
            raise ValueError("row_index cannot be negative.")
        index_sum = table_index + row_index
        return ((index_sum * (index_sum + 1)) // 2) + row_index
