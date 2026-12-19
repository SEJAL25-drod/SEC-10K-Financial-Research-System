"""
SEC Filing Ingestion Pipeline

Orchestrates the complete ingestion pipeline.

Responsibilities
----------------
1. Parse metadata
2. Parse sections
3. Parse narrative blocks
4. Parse tables
5. Parse financial statements
6. Generate statistics
7. Build Document

This class contains NO parsing logic.
"""

from __future__ import annotations

from config.logger import get_logger

from schemas.sec_filing import Document
from schemas.raw_filing import RawFiling

from ingestion.parsers.metadata_parser import MetadataParser
from ingestion.parsers.section_parser import SectionParser
from ingestion.parsers.narrative_parser import NarrativeParser
from ingestion.parsers.table_parser import TableParser
from ingestion.parsers.financial_parser import FinancialParser

from ingestion.statistics_generator import StatisticsGenerator

logger = get_logger(__name__)


class FilingPipeline:
    """
    Main orchestration class for converting a RawFiling
    into a fully parsed Document.
    """

    def __init__(self, raw_filing: RawFiling):

        self.raw = raw_filing

    # -----------------------------------------------------
    # Public API
    # -----------------------------------------------------

    def build(self) -> Document:
        """
        Execute the complete ingestion pipeline.
        """

        logger.info(
            "Starting filing ingestion pipeline."
        )

        metadata = self._metadata()

        sections = self._sections()

        narratives = self._narratives()

        tables = self._tables()

        financials = self._financials()

        statistics = self._statistics(

            sections,

            narratives,

            tables,

            financials,

        )

        logger.info(
            "Pipeline completed successfully."
        )

        return Document(

            metadata=metadata,

            sections=sections,

            narrative_blocks=narratives,

            tables=tables,

            financial_statements=financials,

            statistics=statistics,

        )

    # -----------------------------------------------------
    # Individual Pipeline Stages
    # -----------------------------------------------------

    def _metadata(self):

        logger.info("Stage 1 : Metadata")

        return MetadataParser(

            self.raw

        ).parse()

    def _sections(self):

        logger.info("Stage 2 : Sections")

        return SectionParser(

            self.raw.text_sections

        ).parse()

    def _narratives(self):

        logger.info("Stage 3 : Narratives")

        return NarrativeParser(

            self.raw.narrative

        ).parse()

    def _tables(self):

        logger.info("Stage 4 : Tables")

        return TableParser(

            self.raw.tables

        ).parse()

    def _financials(self):

        logger.info(
            "Stage 5 : Financial Statements"
        )

        return [

            FinancialParser(

                self.raw.income_statement

            ).parse(),

            FinancialParser(

                self.raw.balance_sheet

            ).parse(),

            FinancialParser(

                self.raw.cash_flow

            ).parse(),

        ]

    def _statistics(

        self,

        sections,

        narratives,

        tables,

        financials,

    ):

        logger.info(
            "Stage 6 : Statistics"
        )

        return StatisticsGenerator(

            sections,

            narratives,

            tables,

            financials,

        ).generate()