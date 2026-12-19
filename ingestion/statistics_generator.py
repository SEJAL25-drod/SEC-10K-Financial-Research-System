"""
Statistics Generator

Computes filing statistics after parsing.
"""

from __future__ import annotations

from schemas.financial import FinancialStatement
from schemas.narrative import NarrativeBlock
from schemas.section import Section
from schemas.statistics import FilingStatistics
from schemas.table import Table


class StatisticsGenerator:
    """
    Generates aggregate statistics for a filing.
    """

    def __init__(
        self,
        sections: list[Section],
        narratives: list[NarrativeBlock],
        tables: list[Table],
        financials: list[FinancialStatement],
    ):

        self.sections = sections
        self.narratives = narratives
        self.tables = tables
        self.financials = financials

    def generate(self) -> FilingStatistics:

        total_metrics = sum(
            len(statement.metrics)
            for statement in self.financials
        )

        total_words = (
            sum(s.word_count for s in self.sections)
            + sum(n.word_count for n in self.narratives)
        )

        total_tokens = (
            sum(s.token_count for s in self.sections)
            + sum(n.token_count for n in self.narratives)
        )

        total_subsections = sum(
            len(section.subsection_titles)
            for section in self.sections
        )

        return FilingStatistics(

            total_sections=len(self.sections),

            total_subsections=total_subsections,

            total_narrative_blocks=len(self.narratives),

            total_tables=len(self.tables),

            total_financial_statements=len(
                self.financials
            ),

            total_financial_metrics=total_metrics,

            total_words=total_words,

            total_tokens=total_tokens,
        )