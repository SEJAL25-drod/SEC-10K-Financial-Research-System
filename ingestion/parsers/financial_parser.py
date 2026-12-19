"""
Financial Statement Parser

Converts extracted financial statements into
FinancialStatement schema objects.
"""

from __future__ import annotations

import hashlib
from typing import Any

from config.logger import get_logger
from exceptions.base import ParsingError
from schemas.common import Provenance
from schemas.enums import FinancialUnit, StatementType
from schemas.financial import (
    FinancialMetric,
    FinancialStatement,
    FinancialValue,
)

logger = get_logger(__name__)


class FinancialParser:
    """
    Parses financial statement JSON into
    FinancialStatement objects.
    """

    def __init__(
        self,
        raw_statement: dict[str, Any],
    ):

        self.raw = raw_statement

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def parse(self) -> FinancialStatement:

        logger.info(
            "Parsing financial statement."
        )

        statement_type = self._statement_type()

        metrics = []

        for row in self.raw.get("rows", []):

            metrics.append(
                self._create_metric(
                    row,
                    statement_type,
                )
            )

        logger.info(
            "Parsed %d financial metrics.",
            len(metrics),
        )

        return FinancialStatement(

            statement_type=statement_type,

            metrics=metrics,
        )

    # ---------------------------------------------------------
    # Metric
    # ---------------------------------------------------------

    def _create_metric(
        self,
        row: dict[str, Any],
        statement_type: StatementType,
    ) -> FinancialMetric:

        label = row.get("label", "").strip()

        if not label:

            raise ParsingError(
                "Financial metric has empty label."
            )

        metric_id = self._metric_id(
            statement_type,
            label,
        )

        values = []

        for period, value in row.get(
            "values",
            {},
        ).items():

            values.append(

                FinancialValue(

                    period=period,

                    fiscal_year=int(
                        period[:4]
                    ),

                    value=value,
                )

            )

        return FinancialMetric(

            metric_id=metric_id,

            metric_name=label,

            statement_type=statement_type,

            values=values,

            hierarchy_level=self._indentation_level(
                row["label"]
            ),

            parent_metric=None,

            unit=self._unit(),

            provenance=Provenance(

                source_file=self.raw.get(
                    "statement_type",
                    "",
                ),

                section="Financial Statements",

                subsection=statement_type.value,
            ),

            embedding_id=None,
        )

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------

    def _statement_type(self) -> StatementType:
        """
        Convert extraction statement type into the canonical enum.
        """

        value = (
            self.raw.get("statement_type", "")
            .strip()
            .lower()
        )

        mapping = {
            "income_statement": StatementType.INCOME_STATEMENT,
            "balance_sheet": StatementType.BALANCE_SHEET,
            "cash_flow": StatementType.CASH_FLOW,

            # Optional: support human-readable values too
            "income statement": StatementType.INCOME_STATEMENT,
            "balance sheet": StatementType.BALANCE_SHEET,
            "cash flow statement": StatementType.CASH_FLOW,
        }

        try:
            return mapping[value]
        except KeyError:
            raise ParsingError(
                f"Unknown statement type: {value!r}"
            )

    def _unit(self) -> FinancialUnit:

        units = (

            self.raw.get("units")

            or self.raw.get("unit")

            or ""

        ).lower()

        if "billion" in units:

            return FinancialUnit.BILLIONS

        if "million" in units:

            return FinancialUnit.MILLIONS

        if "thousand" in units:

            return FinancialUnit.THOUSANDS

        if "share" in units:

            return FinancialUnit.SHARES

        if "percent" in units:

            return FinancialUnit.PERCENT

        if "usd" in units:

            return FinancialUnit.USD

        return FinancialUnit.OTHER

    @staticmethod
    def _metric_id(
        statement: StatementType,
        label: str,
    ) -> str:

        digest = hashlib.sha1(
            (
                statement.value
                + label
            ).encode()
        ).hexdigest()

        return f"FIN_{digest[:16]}"

    @staticmethod
    def _indentation_level(
        label: str,
    ) -> int:

        spaces = len(label) - len(
            label.lstrip()
        )

        return spaces // 4