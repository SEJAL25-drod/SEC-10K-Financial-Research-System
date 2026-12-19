"""
Metadata Parser

Converts RawFiling metadata into a validated
DocumentMetadata object.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from config.logger import get_logger
from exceptions.base import ParsingError
from schemas.enums import FilingType
from schemas.metadata import DocumentMetadata
from schemas.raw_filing import RawFiling

logger = get_logger(__name__)


class MetadataParser:
    """
    Parses filing-level metadata from RawFiling.
    """

    def __init__(self, raw_filing: RawFiling):

        self.raw = raw_filing

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def parse(self) -> DocumentMetadata:
        """
        Parse metadata from the filing.

        Returns
        -------
        DocumentMetadata
        """

        logger.info("Parsing filing metadata.")

        source = self._select_source()

        print("\n" + "=" * 60)
        print("METADATA DEBUG")
        print("=" * 60)

        print("Available Keys:")
        print(list(source.keys()))

        print()

        for key in [
            "company_name",
            "company",
            "entity_name",
            "issuer",
            "name",
            "ticker",
            "cik",
            "filing_type",
            "form_type",
        ]:
            print(f"{key:20}: {source.get(key)}")

        metadata = DocumentMetadata(

            ticker=self._ticker(source),

            company_name=source.get("company_name"),

            cik=source.get("cik"),

            accession_number=source.get("accession_no")
            or source.get("accession_number"),

            filing_type=self._filing_type(source),

            filing_date=self._filing_date(source),

            fiscal_year=self._fiscal_year(source),

            source_file=source.get("source_url"),

            sector=source.get("sector"),

            industry=source.get("industry"),

            extraction_timestamp=source.get(
                "extraction_timestamp"
            ),
        )

        logger.info(
            "Metadata parsed successfully for %s %s.",
            metadata.ticker,
            metadata.fiscal_year,
        )

        return metadata

    # ---------------------------------------------------------
    # Private Helpers
    # ---------------------------------------------------------

    def _select_source(self) -> dict:
        """
        Select a metadata source.

        Financial statements contain the cleanest metadata,
        therefore we prefer them.
        """

        for candidate in (

            self.raw.income_statement,

            self.raw.balance_sheet,

            self.raw.cash_flow,

            self.raw.text_sections,

        ):

            if isinstance(candidate, dict):

                return candidate

        raise ParsingError(
            "Unable to locate metadata source."
        )

    @staticmethod
    def _ticker(data: dict) -> str:

        ticker = data.get("ticker")

        if not ticker:

            raise ParsingError(
                "Ticker missing."
            )

        return ticker.strip().upper()

    @staticmethod
    def _filing_type(data: dict) -> FilingType:

        filing = (
            data.get("filing_type")
            or data.get("form_type")
        )

        if filing is None:

            raise ParsingError(
                "Filing type missing."
            )

        filing = filing.upper().strip()

        try:

            return FilingType(filing)

        except ValueError as exc:

            raise ParsingError(
                f"Unsupported filing type: {filing}"
            ) from exc

    @staticmethod
    def _filing_date(data: dict):

        value = (
            data.get("filing_date")
            or data.get("date")
        )

        if not value:

            return None

        try:

            return datetime.strptime(
                value,
                "%Y-%m-%d"
            ).date()

        except ValueError as exc:

            raise ParsingError(
                f"Invalid filing date: {value}"
            ) from exc

    @staticmethod
    def _fiscal_year(data: dict) -> int:

        year = data.get("fiscal_year")

        if year is None:

            raise ParsingError(
                "Fiscal year missing."
            )

        try:

            return int(year)

        except Exception as exc:

            raise ParsingError(
                f"Invalid fiscal year: {year}"
            ) from exc