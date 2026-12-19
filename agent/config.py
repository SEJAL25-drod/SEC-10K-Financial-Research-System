"""Validated configuration for SEC research graph orchestration."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AgentGraphConfig(BaseModel):
    """Bounded retry configuration for citation-validation failures."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    max_answer_retries: int = Field(
        default=1,
        ge=0,
        le=10,
    )