"""
Metadata Builder

Builds ChunkMetadata objects for every retrieval chunk.

Responsibilities
----------------
• Build consistent metadata
• Preserve provenance
• Eliminate duplicated metadata code
• Provide one source of truth

Every chunker MUST use this class.
"""

from __future__ import annotations

from schemas.chunk_metadata import ChunkMetadata
from schemas.enums import ChunkType
from schemas.metadata import DocumentMetadata


class MetadataBuilder:
    """
    Factory for creating ChunkMetadata objects.
    """

    @classmethod
    def build(
        cls,
        *,
        document: DocumentMetadata,
        chunk_type: ChunkType,
        source_type: str,
        source_file: str,
        section_key: str,
        section_name: str,
        subsection: str | None = None,
        page_number: int | None = None,
        parent_document: str | None = None,
        parent_id: str | None = None,
        table_type: str | None = None,
        table_subtype: str | None = None,
        semantic_label: str | None = None,
        row_index: int | None = None,
        statement_type: str | None = None,
        metric_name: str | None = None,
        word_count: int = 0,
        token_count: int = 0,
    ) -> ChunkMetadata:
        """
        Build a complete ChunkMetadata object.
        """

        return ChunkMetadata(

            # -----------------------------------------
            # Document Identity
            # -----------------------------------------

            ticker=document.ticker,

            company_name=document.company_name,

            fiscal_year=document.fiscal_year,

            filing_type=document.filing_type,

            # -----------------------------------------
            # Chunk Identity
            # -----------------------------------------

            chunk_type=chunk_type,

            parent_document=(
                parent_document
                or f"{document.ticker}_{document.fiscal_year}"
            ),

            parent_id=parent_id,

            # -----------------------------------------
            # Filing Location
            # -----------------------------------------

            section_key=section_key,

            section_name=section_name,

            subsection=subsection,

            page_number=page_number,

            # -----------------------------------------
            # Source Information
            # -----------------------------------------

            source_type=source_type,

            source_file=source_file,

            # -----------------------------------------
            # Table Metadata
            # -----------------------------------------

            table_type=table_type,

            table_subtype=table_subtype,

            semantic_label=semantic_label,

            row_index=row_index,

            # -----------------------------------------
            # Financial Metadata
            # -----------------------------------------

            statement_type=statement_type,

            metric_name=metric_name,

            # -----------------------------------------
            # Statistics
            # -----------------------------------------

            word_count=word_count,

            token_count=token_count,
        )