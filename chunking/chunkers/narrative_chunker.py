"""
Narrative chunker.

Converts narrative blocks from an SEC filing document into
retrieval-ready narrative chunks.
"""

from __future__ import annotations

from pydantic import ValidationError

from config.logger import get_logger
from chunking.chunkers.base_chunker import BaseChunker
from schemas.chunk import NarrativeChunk
from schemas.enums import ChunkType
from schemas.narrative import NarrativeBlock
from schemas.sec_filing import Document
from schemas.common import Position, Provenance

logger = get_logger(__name__)


class NarrativeChunker(BaseChunker):
    """Builds retrieval-ready chunks from narrative blocks."""

    def __init__(self) -> None:
        """Initialize the narrative chunker and shared services."""
        super().__init__()

    def build(
        self,
        document: Document,
    ) -> list[NarrativeChunk]:
        """
        Build narrative chunks for a document.

        Args:
            document:
                Canonical SEC filing document containing
                narrative blocks.

        Returns:
            Retrieval-ready narrative chunks.

        Raises:
            TypeError:
                If document is not a Document instance.

            RuntimeError:
                If an unexpected error prevents chunk construction.
        """
        self._validate_document(document)
        self.log_start("narrative chunks")

        chunks: list[NarrativeChunk] = []

        for index, block in enumerate(document.narrative_blocks):
            try:
                chunk = self._build_chunk(
                    document=document,
                    block=block,
                    index=index,
                )
            except (TypeError, ValueError, ValidationError) as exc:
                self.log_skip(
                    self._format_skip_reason(
                        block=block,
                        index=index,
                        error=exc,
                    )
                )
                continue
            except Exception as exc:
                logger.exception(
                    "Unexpected error while building narrative chunk "
                    "for block_id=%s at index=%d.",
                    block.block_id,
                    index,
                )
                raise RuntimeError(
                    "Failed to build narrative chunk "
                    f"for block_id={block.block_id!r} "
                    f"at index={index}."
                ) from exc

            chunks.append(chunk)
            self.log_chunk_creation(chunk.chunk_id)

        self.log_finish(
            chunk_name="narrative chunks",
            total_chunks=len(chunks),
        )

        return chunks

    def _build_chunk(
        self,
        *,
        document: Document,
        block: NarrativeBlock,
        index: int,
    ) -> NarrativeChunk:
        """Build one narrative chunk.

        Args:
            document: Parent SEC filing document.
            block: Narrative block to convert.
            index: Zero-based position of the block in the document.

        Returns:
            A validated retrieval-ready narrative chunk.

        Raises:
            TypeError: If the block or index has an invalid type.
            ValueError: If required block data is missing or invalid.
            ValidationError: If the resulting chunk fails schema validation.
        """
        self._validate_block(block)
        self._validate_index(index)

        content = self.normalize_text(block.content or "")
        self.validate_content(content)
        if len(content) < 20:

            print()

            print("=" * 80)

            print("SMALL NARRATIVE BLOCK FOUND")

            print("=" * 80)

            print(f"Block ID : {block.block_id}")

            print(f"Section  : {block.section_name}")

            print(f"Content  : {repr(content)}")

            print("=" * 80)

            raise ValueError(
                "Narrative block too small."
            )

        title = self._build_title(block)
        self.validate_title(title)

        word_count = (
            block.word_count
            if block.word_count is not None
            else self.word_count(content)
        )

        token_count = (
            block.token_count
            if block.token_count is not None
            else self.token_count(content)
        )

        chunk_id = self.identifier.chunk_id(
            chunk_type=ChunkType.NARRATIVE,
            ticker=document.metadata.ticker,
            fiscal_year=document.metadata.fiscal_year,
            section_key=block.section_key,
            title=title,
            content=content,
            index=index,
        )


        provenance = block.provenance

        if provenance is None:

            provenance = Provenance(

                source_file=document.metadata.source_file or "",

                page_number=block.page_number,

                section=block.section_name,

                subsection=block.subsection,

            )

        metadata = self.metadata_builder.build(
            document=document.metadata,
            chunk_type=ChunkType.NARRATIVE,
            source_type=type(block).__name__,
            source_file=provenance.source_file,
            section_key=block.section_key,
            section_name=block.section_name,
            subsection=block.subsection,
            page_number=self._resolve_page_number(block),
            parent_id=block.block_id,
            word_count=word_count,
            token_count=token_count,
        )

        return NarrativeChunk(
            chunk_id=chunk_id,
            title=title,
            content=content,
            metadata=metadata,
            provenance=provenance,
            position=block.position or Position(),
            embedding_id=block.embedding_id,
        )

    @staticmethod
    def _validate_document(document: Document) -> None:
        """Validate the document supplied to the chunker.

        Args:
            document: Document to validate.

        Raises:
            TypeError: If the value is not a Document instance.
        """
        if not isinstance(document, Document):
            raise TypeError(
                "NarrativeChunker.build() requires a Document instance."
            )

    @staticmethod
    def _validate_block(block: NarrativeBlock) -> None:
        """Validate structural requirements for a narrative block.

        Args:
            block: Narrative block to validate.

        Raises:
            TypeError: If the value is not a NarrativeBlock instance.
            ValueError: If the block lacks data required by NarrativeChunk.
        """
        if not isinstance(block, NarrativeBlock):
            raise TypeError(
                "Narrative chunk construction requires a "
                "NarrativeBlock instance."
            )

        if not block.block_id.strip():
            raise ValueError("Narrative block_id cannot be blank.")

        if not block.section_key.strip():
            raise ValueError("Narrative section_key cannot be blank.")

        if not block.section_name.strip():
            raise ValueError("Narrative section_name cannot be blank.")


    @staticmethod
    def _validate_index(index: int) -> None:
        """Validate a narrative block index.

        Args:
            index: Zero-based block index.

        Raises:
            TypeError: If index is not an integer.
            ValueError: If index is negative.
        """
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Narrative block index must be an integer.")

        if index < 0:
            raise ValueError(
                "Narrative block index cannot be negative."
            )

    @staticmethod
    def _build_title(block: NarrativeBlock) -> str:
        """Build the retrieval title for a narrative block.

        Args:
            block: Source narrative block.

        Returns:
            Normalized subsection when available, otherwise the normalized
            section name.
        """
        raw_title = block.subsection or block.section_name
        return " ".join(raw_title.split())

    @staticmethod
    def _resolve_page_number(
        block: NarrativeBlock,
    ) -> int | None:
        """Resolve the page number for metadata.

        Args:
            block: Source narrative block.

        Returns:
            The block page number when present, otherwise its provenance
            page number.
        """
        if block.page_number is not None:
            return block.page_number

        if block.provenance is not None:
            return block.provenance.page_number

        return None

    @staticmethod
    def _format_skip_reason(
        *,
        block: NarrativeBlock,
        index: int,
        error: Exception,
    ) -> str:
        """Format a structured reason for skipping an invalid block.

        Args:
            block: Narrative block that could not be converted.
            index: Zero-based position of the block.
            error: Validation or construction error.

        Returns:
            Log-safe skip description.
        """
        return (
            f"narrative block_id={block.block_id!r}, "
            f"index={index}: {error}"
        )