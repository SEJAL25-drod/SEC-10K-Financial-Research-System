"""
Identifier Service

Generates deterministic IDs for every retrieval chunk.

Design Goals
------------
• Stable IDs across runs
• Human-readable prefixes
• No random UUIDs
• Easy debugging
• Future-proof for new chunk types
"""

from __future__ import annotations

import hashlib

from schemas.enums import ChunkType


class IdentifierService:
    """
    Centralized ID generation service.
    """

    PREFIX = {

        ChunkType.NARRATIVE: "NAR",

        ChunkType.TABLE_OVERVIEW: "TABOV",

        ChunkType.TABLE_FULL: "TABFULL",

        ChunkType.TABLE_ROW: "TABROW",

        ChunkType.FINANCIAL: "FIN",

        ChunkType.SUMMARY: "SUM",

        ChunkType.CROSS_REFERENCE: "XREF",

    }

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    @classmethod
    def chunk_id(

        cls,

        chunk_type: ChunkType,

        ticker: str,

        fiscal_year: int,

        section_key: str,

        title: str | None,

        content: str,

        index: int,

    ) -> str:
        """
        Generate deterministic chunk ID.
        """

        prefix = cls.PREFIX[chunk_type]

        digest = cls._digest(

            ticker,

            fiscal_year,

            section_key,

            title,

            content,

        )

        return (

            f"{prefix}_"

            f"{ticker}_"

            f"{fiscal_year}_"

            f"{index:05d}_"

            f"{digest}"
        )

    # ---------------------------------------------------------
    # Internal
    # ---------------------------------------------------------

    @staticmethod
    def _digest(
        ticker: str,
        fiscal_year: int,
        section_key: str,
        title: str | None,
        content: str,
    ) -> str:
        """
        Stable SHA1 digest.
        """

        base = (

            f"{ticker}|"

            f"{fiscal_year}|"

            f"{section_key}|"

            f"{title}|"

            f"{content}"

        )

        return hashlib.sha1(

            base.encode("utf-8")

        ).hexdigest()[:12]