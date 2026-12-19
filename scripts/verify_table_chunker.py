"""Standalone verification script for the production TableChunker."""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Sequence
from typing import Final

from chunking.chunkers.table_chunker import TableChunker
from config.logger import get_logger
from ingestion.loader import FilingLoader
from ingestion.pipeline import FilingPipeline
from schemas.chunk import (
    AnyChunk,
    TableFullChunk,
    TableOverviewChunk,
    TableRowChunk,
)
from schemas.sec_filing import Document
from schemas.enums import ChunkType, FilingType
from schemas.table import Table, TableRow
from pathlib import Path


logger = get_logger(__name__)

TICKER: Final[str] = "AAPL"
FISCAL_YEAR: Final[int] = 2021
FILING_TYPE: Final[FilingType] = FilingType.TEN_K
PREVIEW_LENGTH: Final[int] = 500
BANNER: Final[str] = "=" * 73
DIVIDER: Final[str] = "-" * 73


def main() -> int:
    """Run all TableChunker verification stages.

    Returns:
        Zero when all checks pass, otherwise one.
    """
    try:
        _banner("TABLE CHUNKER VERIFICATION")

        _stage(1, "LOAD FILING")
        filing = _load_filing()
        _log_filing(filing)

        _stage(2, "BUILD DOCUMENT")
        document = _build_document(filing)

        _stage(3, "BUILD TABLE CHUNKS")
        chunks = TableChunker().build(document)

        overview_chunks = [
            chunk for chunk in chunks
            if isinstance(chunk, TableOverviewChunk)
        ]
        full_chunks = [
            chunk for chunk in chunks
            if isinstance(chunk, TableFullChunk)
        ]
        row_chunks = [
            chunk for chunk in chunks
            if isinstance(chunk, TableRowChunk)
        ]
        valid_rows, skipped_rows = _count_valid_rows(document.tables)

        _stage(4, "COUNT VERIFICATION")
        logger.info("Tables Loaded        : %d", len(document.tables))
        logger.info("Overview Chunks      : %d", len(overview_chunks))
        logger.info("Full Table Chunks    : %d", len(full_chunks))
        logger.info("Row Chunks           : %d", len(row_chunks))
        logger.info("Skipped Invalid Rows : %d", skipped_rows)
        logger.info("Total Chunks         : %d", len(chunks))

        _stage(5, "VERIFY OVERVIEW CHUNK COUNT")
        assert len(overview_chunks) == len(document.tables), (
            "Overview chunk count does not equal table count."
        )

        _stage(6, "VERIFY FULL TABLE CHUNK COUNT")
        assert len(full_chunks) == len(document.tables), (
            "Full-table chunk count does not equal table count."
        )

        _stage(7, "VERIFY ROW CHUNK COUNT")
        assert len(row_chunks) == valid_rows, (
            f"Expected {valid_rows} row chunks, got {len(row_chunks)}."
        )

        _stage(8, "VERIFY REQUIRED CHUNK FIELDS")
        _verify_required_fields(chunks)

        _stage(9, "VERIFY METADATA")
        _verify_metadata(document, chunks)

        _stage(10, "VERIFY PROVENANCE")
        _verify_provenance(document, chunks)

        _stage(11, "VERIFY POSITION")
        assert all(chunk.position is not None for chunk in chunks), (
            "One or more chunks do not contain a Position object."
        )

        _stage(12, "VERIFY UNIQUE CHUNK IDS")
        identifiers = [chunk.chunk_id for chunk in chunks]
        duplicates = [
            identifier
            for identifier, count in Counter(identifiers).items()
            if count > 1
        ]
        assert not duplicates, f"Duplicate chunk IDs found: {duplicates}"

        _stage(13, "VERIFY EMBEDDING IDS")
        _verify_embedding_ids(document, chunks)

        _stage(14, "CHUNK STATISTICS")
        total_words = sum(chunk.metadata.word_count for chunk in chunks)
        total_tokens = sum(chunk.metadata.token_count for chunk in chunks)
        logger.info("Total Words  : %d", total_words)
        logger.info("Total Tokens : %d", total_tokens)

        _stage(15, "FIRST OVERVIEW CHUNK")
        _show_first(overview_chunks)
        _stage(16, "FIRST FULL TABLE CHUNK")
        _show_first(full_chunks)
        _stage(17, "FIRST ROW CHUNK")
        _show_first(row_chunks)

        _banner("VERIFICATION PASSED")
        logger.info("TableChunker verification completed successfully.")
        return 0
    except AssertionError as exc:
        logger.exception("Verification assertion failed: %s", exc)
        _banner("VERIFICATION FAILED")
        return 1
    except Exception as exc:
        logger.exception("Verification failed: %s", exc)
        _banner("VERIFICATION FAILED")
        return 1


def _load_filing():
    """
    Load the configured SEC filing.
    """

    filing_directory = Path("sec_data") / TICKER / str(FISCAL_YEAR)

    logger.info(
        "Loading filing from %s",
        filing_directory,
    )

    loader = FilingLoader(filing_directory)

    raw_filing = loader.load()

    assert raw_filing is not None

    return raw_filing


def _log_filing(filing: object) -> None:
    """Log filing identity from the loaded object."""
    metadata = getattr(filing, "metadata", None)
    logger.info("Ticker      : %s", getattr(metadata, "ticker", TICKER))
    logger.info(
        "Company     : %s",
        getattr(metadata, "company_name", None) or "Unknown",
    )
    logger.info(
        "Fiscal Year : %s",
        getattr(metadata, "fiscal_year", FISCAL_YEAR),
    )


def _build_document(raw_filing) -> Document:
    """
    Build the canonical Document.
    """

    pipeline = FilingPipeline(raw_filing)

    document = pipeline.build()

    assert isinstance(document, Document)

    assert document.metadata.ticker == TICKER

    assert document.metadata.fiscal_year == FISCAL_YEAR

    logger.info(
        "Document contains %d tables.",
        len(document.tables),
    )

    return document


def _count_valid_rows(tables: Sequence[Table]) -> tuple[int, int]:
    """Count rows accepted and skipped by TableChunker validation."""
    valid = 0
    skipped = 0
    for table_index, table in enumerate(tables):
        for row_index, row in enumerate(table.rows):
            reason = _invalid_row_reason(row)
            if reason is None:
                valid += 1
            else:
                skipped += 1
                logger.warning(
                    "Invalid row skipped: table_index=%d, table_id=%s, "
                    "row_index=%d, reason=%s",
                    table_index,
                    table.table_id,
                    row_index,
                    reason,
                )
    return valid, skipped


def _invalid_row_reason(row: TableRow) -> str | None:
    """Return a TableChunker-compatible row validation failure reason."""
    if not isinstance(row, TableRow):
        return f"unexpected type {type(row).__name__}"
    if not row.cells:
        return "row contains no cells"
    row_indexes = {cell.row_index for cell in row.cells}
    column_indexes = [cell.column_index for cell in row.cells]
    if any(index < 0 for index in row_indexes):
        return "negative row index"
    if any(index < 0 for index in column_indexes):
        return "negative column index"
    if len(column_indexes) != len(set(column_indexes)):
        return "duplicate column indexes"
    if len(row_indexes) != 1:
        return "inconsistent row indexes"
    if not any(cell.value and cell.value.strip() for cell in row.cells):
        return "no non-empty values"
    return None


def _verify_required_fields(chunks: Sequence[AnyChunk]) -> None:
    """Verify universal required chunk fields."""
    for chunk in chunks:
        assert chunk.chunk_id and chunk.chunk_id.strip(), "Blank chunk_id."
        assert chunk.metadata is not None, f"{chunk.chunk_id}: no metadata."
        assert chunk.provenance is not None, (
            f"{chunk.chunk_id}: no provenance."
        )
        assert chunk.position is not None, f"{chunk.chunk_id}: no position."
        assert chunk.content and chunk.content.strip(), (
            f"{chunk.chunk_id}: blank content."
        )


def _verify_metadata(
    document: Document,
    chunks: Sequence[AnyChunk],
) -> None:
    """Verify chunk metadata against document and parent tables."""
    tables = {table.table_id: table for table in document.tables}
    parent_document = _parent_document(document)
    expected_types = {
        TableOverviewChunk: ChunkType.TABLE_OVERVIEW,
        TableFullChunk: ChunkType.TABLE_FULL,
        TableRowChunk: ChunkType.TABLE_ROW,
    }
    for chunk in chunks:
        metadata = chunk.metadata
        assert metadata.parent_id in tables, (
            f"{chunk.chunk_id}: unknown parent_id {metadata.parent_id!r}."
        )
        table = tables[metadata.parent_id]
        assert metadata.ticker == document.metadata.ticker
        assert metadata.company_name == document.metadata.company_name
        assert metadata.fiscal_year == document.metadata.fiscal_year
        assert metadata.filing_type == document.metadata.filing_type
        assert metadata.section_name == table.section_name
        assert metadata.section_key == table.section_key
        assert metadata.parent_document == parent_document
        assert metadata.parent_id == table.table_id
        assert metadata.chunk_type == expected_types[type(chunk)]
        if isinstance(chunk, TableRowChunk):
            assert metadata.row_index == chunk.row_index


def _verify_provenance(
    document: Document,
    chunks: Sequence[AnyChunk],
) -> None:
    """Verify chunk provenance against parent tables."""
    tables = {table.table_id: table for table in document.tables}
    for chunk in chunks:
        table = tables[chunk.metadata.parent_id]
        expected_page = (
            table.page_number
            if table.page_number is not None
            else table.provenance.page_number
        )
        expected_section = table.provenance.section or table.section_name
        assert chunk.provenance.source_file == table.provenance.source_file
        assert chunk.provenance.page_number == expected_page
        assert chunk.provenance.section == expected_section


def _verify_embedding_ids(
    document: Document,
    chunks: Sequence[AnyChunk],
) -> None:
    """Verify all existing table and chunk embedding IDs remain valid."""
    table_ids = {
        table.table_id: table.embedding_id for table in document.tables
    }
    for table_id, embedding_id in table_ids.items():
        if embedding_id is not None:
            assert embedding_id.strip(), (
                f"Table {table_id} has a blank embedding_id."
            )
    for chunk in chunks:
        if chunk.embedding_id is not None:
            assert chunk.embedding_id.strip(), (
                f"Chunk {chunk.chunk_id} has a blank embedding_id."
            )
    for table in document.tables:
        assert table.embedding_id == table_ids[table.table_id], (
            f"Table {table.table_id} embedding_id was modified."
        )


def _show_first(chunks: Sequence[AnyChunk]) -> None:
    """Log the first chunk in a category with a content preview."""
    if not chunks:
        logger.warning("No chunk is available for this diagnostic section.")
        return
    chunk = chunks[0]
    preview = chunk.content[:PREVIEW_LENGTH]
    if len(chunk.content) > PREVIEW_LENGTH:
        preview += "..."
    logger.info("Chunk ID : %s", chunk.chunk_id)
    logger.info("Title    : %s", chunk.title or "None")
    logger.info("Metadata :\n%s", chunk.metadata.model_dump_json(indent=2))
    logger.info("Content  :\n%s", preview)


def _parent_document(document: Document) -> str:
    """
    Return the expected deterministic parent document identifier.
    """

    return (
        f"{document.metadata.ticker}_"
        f"{document.metadata.fiscal_year}"
    )


def _banner(title: str) -> None:
    """Print a human-readable verification banner."""
    print(f"\n{BANNER}\n{title}\n{BANNER}")


def _stage(number: int, title: str) -> None:
    """Print a human-readable stage heading."""
    print(f"\n{DIVIDER}\nSTAGE {number}: {title}\n{DIVIDER}")


if __name__ == "__main__":
    sys.exit(main())
