"""What a question needs in order to be answered.

Describes information needs only. Support/coverage status belongs to the
later evidence evaluators. Company and fiscal-year scope remains in QueryMetadata.
"""
from __future__ import annotations

from enum import Enum
from itertools import product
from typing import Any

from pydantic import BaseModel, ConfigDict


class RequirementType(str, Enum):
    NUMERICAL = "numerical"
    EXPLANATORY = "explanatory"
    COMPARATIVE = "comparative"
    CALCULATION = "calculation"
    CATEGORY_MAPPING = "category_mapping"
    STRATEGY = "strategy"
    # Explicit corpus-wide request; the actual ticker universe comes from
    # CompanyRegistry, not from this requirement object.
    ENTITY_DISCOVERY = "entity_discovery"


class Requirement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requirement_type: RequirementType
    metric_families: tuple[str, ...] = ()
    operations: tuple[str, ...] = ()
    requirement_id: str | None = None
    description: str = ""
    categories: tuple[str, ...] = ()


class EvidenceRequirements(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requirements: tuple[Requirement, ...] = ()
    topics: tuple[str, ...] = ()
    unsupported_forms: tuple[str, ...] = ()

    @property
    def types(self) -> frozenset[RequirementType]:
        return frozenset(r.requirement_type for r in self.requirements)

    @property
    def metric_families(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(
            f for r in self.requirements for f in r.metric_families
        ))

    def targets(self, metadata: Any) -> tuple[tuple[str | None, int | None, str], ...]:
        """Return ticker/year/metric cells needing a figure."""
        families = tuple(dict.fromkeys(
            f
            for r in self.requirements
            if r.requirement_type in (RequirementType.NUMERICAL, RequirementType.CALCULATION)
            for f in r.metric_families
        ))
        return tuple(product(
            metadata.tickers or (None,), metadata.fiscal_years or (None,), families
        ))

    def missing_constraints(self, metadata: Any) -> tuple[str, ...]:
        missing = []
        if not metadata.tickers:
            missing.append("company")
        if (not metadata.fiscal_years
                and metadata.temporal_scope.scope_type.value == "unspecified"):
            missing.append("fiscal_year")
        return tuple(missing)
