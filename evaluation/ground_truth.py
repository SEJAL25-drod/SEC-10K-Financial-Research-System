"""Validated ground-truth records for SEC 10-K agent evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.enums import FilingType
from schemas.query_intent import QueryIntent
from schemas.temporal_scope import TemporalScopeType


class ExpectedFact(BaseModel):
    """One fact copied from actual indexed SEC 10-K evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    supporting_chunk_ids: tuple[str, ...] = Field(min_length=1)
    ticker: str | None = None
    fiscal_year: int | None = Field(default=None, ge=1900)
    numeric_value: float | None = None
    unit: str | None = None
    tolerance: float = Field(default=0.0, ge=0.0)

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().upper()
        if not normalized.isalpha() or not 1 <= len(normalized) <= 5:
            raise ValueError("Expected-fact ticker must contain 1-5 letters.")
        return normalized


class EvaluationCase(BaseModel):
    """One real-data or explicitly synthetic evaluation case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    dataset_kind: Literal["real_sec_10k", "synthetic_fixture"]
    question: str = Field(min_length=1)
    expected_intent: QueryIntent | None = None
    expected_tickers: tuple[str, ...] = Field(default_factory=tuple)
    expected_fiscal_years: tuple[int, ...] = Field(default_factory=tuple)
    expected_comparison: bool | None = None
    expected_temporal_scope: TemporalScopeType | None = None
    expected_evidence_ids: tuple[str, ...] = Field(default_factory=tuple)
    expected_facts: tuple[ExpectedFact, ...] = Field(default_factory=tuple)
    requires_citations: bool = True
    expected_insufficient_evidence: bool = False
    filing_type: FilingType = FilingType.TEN_K
    notes: str | None = None

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Question cannot be empty.")
        return normalized

    @field_validator("expected_tickers", mode="before")
    @classmethod
    def normalize_tickers(cls, value: object) -> tuple[str, ...]:
        output: list[str] = []
        for item in tuple(value or ()):  # type: ignore[arg-type]
            if not isinstance(item, str):
                raise ValueError("Expected tickers must be strings.")
            ticker = item.strip().upper()
            if not ticker.isalpha() or not 1 <= len(ticker) <= 5:
                raise ValueError("Expected ticker must contain 1-5 letters.")
            if ticker not in output:
                output.append(ticker)
        return tuple(output)

    @field_validator("expected_fiscal_years", mode="before")
    @classmethod
    def normalize_years(cls, value: object) -> tuple[int, ...]:
        output: list[int] = []
        for item in tuple(value or ()):  # type: ignore[arg-type]
            if isinstance(item, bool) or not isinstance(item, int) or item < 1900:
                raise ValueError("Expected fiscal years must be integers >= 1900.")
            if item not in output:
                output.append(item)
        return tuple(output)

    @model_validator(mode="after")
    def validate_case(self) -> "EvaluationCase":
        if self.filing_type != FilingType.TEN_K:
            raise ValueError("Evaluation supports SEC 10-K only.")
        if self.expected_insufficient_evidence and self.expected_facts:
            raise ValueError(
                "Insufficient-evidence cases cannot contain expected facts."
            )
        fact_chunks = {
            chunk_id
            for fact in self.expected_facts
            for chunk_id in fact.supporting_chunk_ids
        }
        if self.expected_evidence_ids and not fact_chunks.issubset(
            set(self.expected_evidence_ids)
        ):
            raise ValueError(
                "Expected fact references must be included in expected_evidence_ids."
            )
        return self


def load_evaluation_cases(path: Path) -> tuple[EvaluationCase, ...]:
    """Load and validate JSONL records while preserving source order."""
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path.")
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset does not exist: {path}")
    records: list[EvaluationCase] = []
    identifiers: set[str] = set()
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            payload = json.loads(line)
            case = EvaluationCase.model_validate(payload)
        except Exception as exc:
            raise ValueError(
                f"Invalid evaluation record at line {line_number}."
            ) from exc
        if case.id in identifiers:
            raise ValueError(f"Duplicate evaluation ID '{case.id}'.")
        identifiers.add(case.id)
        records.append(case)
    return tuple(records)
