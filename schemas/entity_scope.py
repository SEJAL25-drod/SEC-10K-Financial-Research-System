"""Entity scope models for SEC 10-K research queries."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EntityScopeType(str, Enum):
    """Supported entity scopes for financial research questions."""

    UNSPECIFIED = "unspecified"
    COMPANY = "company"
    MULTI_COMPANY = "multi_company"
    INDUSTRY = "industry"
    GROUP = "group"


class EntityScope(BaseModel):
    """Validated company, industry, or group scope extracted from a query."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scope_type: EntityScopeType = EntityScopeType.UNSPECIFIED
    entities: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("entities", mode="before")
    @classmethod
    def normalize_entities(cls, value: object) -> tuple[str, ...]:
        """Normalize unique non-blank entity labels while preserving order."""
        if value is None:
            return ()
        if isinstance(value, str):
            values = (value,)
        else:
            try:
                values = tuple(value)  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValueError("entities must be a string or iterable of strings.") from exc
        normalized: list[str] = []
        for entity in values:
            if not isinstance(entity, str):
                raise ValueError("Every entity must be a string.")
            entity = entity.strip()
            if not entity:
                raise ValueError("Entity values cannot be empty.")
            if entity not in normalized:
                normalized.append(entity)
        return tuple(normalized)
