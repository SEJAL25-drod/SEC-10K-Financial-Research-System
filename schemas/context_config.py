"""Configuration for deterministic evidence-context construction."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContextConfig(BaseModel):
    """Validated limits used by the ContextBuilder.

    Attributes:
        max_evidence_items:
            Maximum number of evidence items in one package.

        max_context_tokens:
            Approximate maximum number of tokens allowed for evidence
            content sent to the LLM.

        max_context_characters:
            Hard character-level safety limit for the complete evidence
            context.

        max_item_characters:
            Maximum content characters retained per evidence item.

        truncation_marker:
            Marker appended when evidence content is truncated.

        preserve_coverage:
            Preserve available company/year coverage before filling
            remaining capacity by relevance.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    # ------------------------------------------------------------------
    # Evidence count
    # ------------------------------------------------------------------

    max_evidence_items: int = Field(
        default=10,
        ge=1,
        le=200,
    )

    # ------------------------------------------------------------------
    # Token budget
    # ------------------------------------------------------------------

    # This is an approximate evidence-token budget.
    #
    # We intentionally keep this below the model's total TPM/request
    # limit because the final LLM request also contains:
    #   - system instructions
    #   - user query
    #   - output instructions/schema
    #   - generated answer
    #
    # 5500 gives reasonable headroom for an 8000-token model limit.
    max_context_tokens: int = Field(
        default=5000,
        ge=1000,
        le=7000,
    )
    # ------------------------------------------------------------------
    # Character-level safety limits
    # ------------------------------------------------------------------

    # Roughly 4 characters/token is a conservative approximation for
    # ordinary English SEC filing text.
    #
    # 5500 tokens ~= 22000 characters.
    #
    # This remains a secondary safety limit. The token-aware selector
    # below is the primary control.
    max_context_characters: int = Field(
        default=20_000,
        ge=1,
        le=2_000_000,
    )

    max_item_characters: int = Field(
        default=5_000,
        ge=1,
        le=200_000,
    )

    truncation_marker: str = Field(
        default="\n[TRUNCATED]",
        min_length=1,
    )

    preserve_coverage: bool = True

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def validate_limits(self) -> "ContextConfig":
        """Validate relationships between context limits."""

        if self.max_item_characters > self.max_context_characters:
            raise ValueError(
                "max_item_characters cannot exceed "
                "max_context_characters."
            )

        if len(self.truncation_marker) > self.max_item_characters:
            raise ValueError(
                "truncation_marker cannot exceed max_item_characters."
            )

        return self