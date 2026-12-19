"""
Verification Script

Verifies the NarrativeChunker implementation.

Checks
------
1. Chunk count
2. Unique IDs
3. Metadata integrity
4. Provenance integrity
5. Position integrity
6. Content integrity
7. Token statistics
8. Word statistics
"""

from __future__ import annotations

from pathlib import Path

from config.logger import get_logger

from ingestion.loader import FilingLoader
from ingestion.pipeline import FilingPipeline

from chunking.chunkers.narrative_chunker import NarrativeChunker

logger = get_logger(__name__)


def main() -> None:

    print("=" * 80)
    print("VERIFYING NARRATIVE CHUNKER")
    print("=" * 80)

    # ---------------------------------------------------------
    # Load Filing
    # ---------------------------------------------------------

    filing_path = Path("sec_data/AAPL/2021")

    loader = FilingLoader(filing_path)

    raw_document = loader.load()

    document = FilingPipeline(raw_document).build()

    print(f"Ticker        : {document.metadata.ticker}")
    print(f"Company       : {document.metadata.company_name}")
    print(f"Fiscal Year   : {document.metadata.fiscal_year}")
    print()

    # ---------------------------------------------------------
    # Build Chunks
    # ---------------------------------------------------------

    chunker = NarrativeChunker()

    chunks = chunker.build(document)

    print(f"Narrative Blocks : {len(document.narrative_blocks)}")
    print(f"Narrative Chunks : {len(chunks)}")
    print()

    # ---------------------------------------------------------
    # Verify Count
    # ---------------------------------------------------------

    # ---------------------------------------------------------
    # Verify Count
    # ---------------------------------------------------------

    expected_blocks = len(document.narrative_blocks)

    created_chunks = len(chunks)

    skipped_chunks = expected_blocks - created_chunks

    assert created_chunks <= expected_blocks, (
        "Chunker created more chunks than narrative blocks."
    )

    print("✓ Chunk count verification passed")

    print(f"Expected Blocks : {expected_blocks}")

    print(f"Created Chunks : {created_chunks}")

    print(f"Skipped Blocks : {skipped_chunks}")

    # ---------------------------------------------------------
    # Unique IDs
    # ---------------------------------------------------------

    ids = [chunk.chunk_id for chunk in chunks]

    assert len(ids) == len(set(ids)), (
        "Duplicate chunk IDs detected."
    )

    print("✓ Unique ID verification passed")

    # ---------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------

    for chunk in chunks:

        assert chunk.metadata is not None

        assert chunk.metadata.ticker == document.metadata.ticker

        assert (
            chunk.metadata.fiscal_year
            == document.metadata.fiscal_year
        )

        assert chunk.metadata.section_key

        assert chunk.metadata.section_name

    print("✓ Metadata verification passed")

    # ---------------------------------------------------------
    # Provenance
    # ---------------------------------------------------------

    for chunk in chunks:

        assert chunk.provenance is not None

        assert chunk.provenance.source_file

    print("✓ Provenance verification passed")

    # ---------------------------------------------------------
    # Position
    # ---------------------------------------------------------

    for chunk in chunks:

        assert chunk.position is not None

    print("✓ Position verification passed")

    # ---------------------------------------------------------
    # Content
    # ---------------------------------------------------------

    for chunk in chunks:

        assert chunk.content

        assert len(chunk.content) > 20

    print("✓ Content verification passed")

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    total_words = sum(

        chunk.metadata.word_count

        for chunk in chunks

    )

    total_tokens = sum(

        chunk.metadata.token_count

        for chunk in chunks

    )

    print()

    print(f"Total Words  : {total_words:,}")

    print(f"Total Tokens : {total_tokens:,}")

    # ---------------------------------------------------------
    # Sample Output
    # ---------------------------------------------------------

    print()

    print("=" * 80)

    print("FIRST CHUNK")

    print("=" * 80)

    first = chunks[0]

    print(f"Chunk ID     : {first.chunk_id}")

    print(f"Title        : {first.title}")

    print(f"Section      : {first.metadata.section_name}")

    print(f"Tokens       : {first.metadata.token_count}")

    print()

    print(first.content[:500])

    print()

    print("=" * 80)

    print("VERIFICATION PASSED")

    print("=" * 80)


if __name__ == "__main__":

    main()