"""
Financial Statement Models
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from schemas.common import Provenance
from schemas.enums import FinancialUnit
from schemas.enums import StatementType


class FinancialValue(BaseModel):

    model_config = ConfigDict(extra="ignore")

    fiscal_year: int

    value: float | None = None


class FinancialMetric(BaseModel):
    """
    One financial metric.

    Example

    Revenue

        2024 -> 391035

        2023 -> 383285

        2022 -> 365817
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="ignore"
    )

    metric_id: str

    metric_name: str

    statement_type: StatementType

    values: list[FinancialValue] = Field(
        default_factory=list
    )

    hierarchy_level: int = 0

    parent_metric: str | None = None

    unit: FinancialUnit = FinancialUnit.USD

    provenance: Provenance

    embedding_id: str | None = None


class FinancialStatement(BaseModel):
    """
    One financial statement.
    """

    model_config = ConfigDict(extra="ignore")

    statement_type: StatementType

    metrics: list[FinancialMetric] = Field(
        default_factory=list
    )