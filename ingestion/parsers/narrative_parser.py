"""
Narrative Parser

Converts separated_text.json into NarrativeBlock objects.
"""

from __future__ import annotations

import hashlib
from typing import Any

import tiktoken

from config.logger import get_logger
from exceptions.base import ParsingError
from schemas.common import Position, Provenance
from schemas.narrative import NarrativeBlock

logger = get_logger(__name__)


class NarrativeParser:
    """
    Parses separated_text.json into NarrativeBlock objects.
    """

    def __init__(self, raw_narratives: list[dict[str, Any]]):

        self.raw = raw_narratives
        self.encoding = tiktoken.get_encoding("cl100k_base")

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def parse(self) -> list[NarrativeBlock]:
        """
        Parse all narrative blocks from every filing.
        """

        logger.info("Parsing narrative blocks.")

        if not isinstance(self.raw, list):
            raise ParsingError(
                "Narrative input must be a list."
            )

        narratives: list[NarrativeBlock] = []

        block_index = 0

        for filing in self.raw:

            sections = filing.get("sections", {})

            if not isinstance(sections, dict):
                continue

            for _, section in sections.items():

                text_blocks = section.get("text_blocks", [])

                if not isinstance(text_blocks, list):
                    continue

                for block in text_blocks:

                    try:

                        narratives.append(
                            self._create_block(
                                item=block,
                                index=block_index,
                            )
                        )

                        block_index += 1

                    except Exception as exc:

                        logger.exception(
                            "Narrative block %d failed.",
                            block_index,
                        )

                        raise ParsingError(
                            f"Failed parsing narrative block {block_index}"
                        ) from exc

        logger.info(
            "Parsed %d narrative blocks.",
            len(narratives),
        )

        return narratives

    # ---------------------------------------------------------
    # Block Creation
    # ---------------------------------------------------------

    def _create_block(
        self,
        item: dict[str, Any],
        index: int,
    ) -> NarrativeBlock:

        section_key = item.get("section_key", "Unknown")

        section_name = item.get("section_name", "Unknown")

        subsection = item.get("subsection")

        content = (
            item.get("content")
            or item.get("text")
            or ""
        ).strip()

        if not content:

            raise ParsingError(
                f"Narrative block {index} has empty content."
            )

        block_id = self._generate_block_id(
            section_key,
            subsection,
            content,
        )

        return NarrativeBlock(

            block_id=block_id,

            section_key=section_key,

            section_name=section_name,

            subsection=subsection,

            content=content,

            word_count=self._word_count(content),

            token_count=self._token_count(content),

            page_number=item.get("page"),

            provenance=Provenance(

                source_file="separated_text.json",

                section=section_key,

                subsection=subsection,

            ),

            position=Position(
                order=index
            ),

            embedding_id=None,
        )

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------

    @staticmethod
    def _word_count(text: str) -> int:

        return len(text.split())

    def _token_count(self, text: str) -> int:

        return len(
            self.encoding.encode(text)
        )

    @staticmethod
    def _generate_block_id(
        section_key: str,
        subsection: str | None,
        content: str,
    ) -> str:

        base = (
            f"{section_key}|"
            f"{subsection}|"
            f"{content[:200]}"
        )

        digest = hashlib.sha1(
            base.encode("utf-8")
        ).hexdigest()

        return f"NAR_{digest[:16]}"