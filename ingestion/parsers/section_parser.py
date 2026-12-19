"""
Section Parser

Converts extracted SEC filing sections into validated
Section schema objects.
"""

from __future__ import annotations

import re
from typing import Any

import tiktoken

from config.logger import get_logger
from exceptions.base import ParsingError
from schemas.section import Section

logger = get_logger(__name__)


class SectionParser:
    """
    Parses text_sections.json into Section objects.
    """

    def __init__(self, raw_sections: dict[str, Any]):

        self.raw = raw_sections

        self.encoding = tiktoken.get_encoding(
            "cl100k_base"
        )

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def parse(self) -> list[Section]:
        """
        Parse every section from the filing.

        Returns
        -------
        list[Section]
        """

        logger.info("Parsing filing sections.")

        sections_data = self.raw.get("sections")

        if sections_data is None:

            raise ParsingError(
                "No 'sections' key found in text_sections.json"
            )

        sections: list[Section] = []

        ticker = self.raw.get("ticker", "UNKNOWN")

        filing_date = self.raw.get("date", "")

        filing_year = filing_date[:4] if filing_date else "UNKNOWN"

        for section_key, section_data in sections_data.items():

            try:

                section = self._create_section(

                    ticker=ticker,

                    filing_year=filing_year,

                    section_key=section_key,

                    data=section_data,
                )

                sections.append(section)

            except Exception as exc:

                logger.exception(
                    "Failed parsing section %s",
                    section_key,
                )

                raise ParsingError(
                    f"Failed parsing section {section_key}"
                ) from exc

        logger.info(
            "Parsed %d filing sections.",
            len(sections),
        )

        return sections

    # ---------------------------------------------------------
    # Section Creation
    # ---------------------------------------------------------

    def _create_section(
        self,
        ticker: str,
        filing_year: str,
        section_key: str,
        data: dict[str, Any],
    ) -> Section:

        section_name = (
            data.get("name", "")
            .strip()
        )

        text = (
            data.get("text")
            or data.get("raw_text")
            or ""
        ).strip()

        if not section_name:

            raise ParsingError(
                f"{section_key} has no section name."
            )

        if not text:

            raise ParsingError(
                f"{section_key} has empty text."
            )

        subsection_titles = self._extract_subsections(
            text
        )

        return Section(

            section_id=self._generate_section_id(
                ticker,
                filing_year,
                section_key,
            ),

            section_key=section_key,

            section_name=section_name,

            text=text,

            subsection_titles=subsection_titles,

            page_start=None,

            page_end=None,

            word_count=self._word_count(text),

            token_count=self._token_count(text),
        )

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------

    @staticmethod
    def _generate_section_id(
        ticker: str,
        filing_year: str,
        section_key: str,
    ) -> str:
        """
        Example

        AAPL_2021_ITEM_1
        """

        normalized = (
            section_key.upper()
            .replace(".", "")
            .replace(" ", "_")
        )

        return (
            f"{ticker.upper()}_"
            f"{filing_year}_"
            f"{normalized}"
        )

    @staticmethod
    def _word_count(text: str) -> int:

        return len(text.split())

    def _token_count(self, text: str) -> int:

        return len(
            self.encoding.encode(text)
        )

    @staticmethod
    def _extract_subsections(
        text: str,
    ) -> list[str]:
        """
        Extract probable subsection headings.

        This is intentionally conservative.

        Later versions can replace this with an
        ML/LLM-based heading detector.
        """

        titles = []

        lines = text.splitlines()

        for line in lines:

            line = line.strip()

            if not line:
                continue

            if len(line) > 80:
                continue

            if line.endswith("."):
                continue

            if line.startswith("Item"):
                continue

            if re.search(r"[a-z].*[A-Z]", line):
                continue

            words = line.split()

            if len(words) > 8:
                continue

            titles.append(line)

        # remove duplicates while preserving order

        seen = set()

        result = []

        for title in titles:

            if title not in seen:

                seen.add(title)

                result.append(title)

        return result