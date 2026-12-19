"""Validated configuration for semantic retrieval, routing, and reranking."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class RetrievalConfig(BaseModel):
    """
    Configuration shared by Retriever, RetrievalRouter,
    and HybridReranker.

    Candidate flow:
        Retriever keeps up to candidate_k candidates.
        RetrievalRouter keeps up to top_k candidates.
        HybridReranker keeps up to max_results candidates.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    # ------------------------------------------------------------
    # Retrieval and routing limits
    # ------------------------------------------------------------

    candidate_k: int = Field(
        default=100,
        ge=1,
        le=500,
    )

    top_k: int = Field(
        default=30,
        ge=1,
        le=100,
    )

    max_results: int = Field(
        default=12,
        ge=1,
        le=100,
    )

    max_branches: int = Field(
        default=50,
        ge=1,
        le=500,
    )

    score_threshold: float = Field(
        default=0.30,
        ge=-1.0,
        le=1.0,
    )

    # ------------------------------------------------------------
    # Retrieval behavior
    # ------------------------------------------------------------

    normalize_query: bool = True
    remove_duplicates: bool = True
    validate_dimensions: bool = True
    validate_scores: bool = True

    # ------------------------------------------------------------
    # Hybrid reranker weights
    # ------------------------------------------------------------

    semantic_weight: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
    )

    metadata_weight: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
    )

    intent_weight: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
    )

    financial_weight: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
    )

    lexical_weight: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
    )

    # ------------------------------------------------------------
    # Evidence-aware router allocation weights
    # ------------------------------------------------------------

    relevance_weight: float = Field(
        default=0.30,
        ge=0.0,
    )

    query_alignment_weight: float = Field(
        default=0.20,
        ge=0.0,
    )

    entity_coverage_weight: float = Field(
        default=0.12,
        ge=0.0,
    )

    temporal_coverage_weight: float = Field(
        default=0.14,
        ge=0.0,
    )

    evidence_quality_weight: float = Field(
        default=0.08,
        ge=0.0,
    )

    diversity_weight: float = Field(
        default=0.10,
        ge=0.0,
    )

    redundancy_penalty_weight: float = Field(
        default=0.16,
        ge=0.0,
    )

    # ------------------------------------------------------------
    # Cross-field validation
    # ------------------------------------------------------------

    @model_validator(mode="after")
    def validate_configuration(
        self,
    ) -> "RetrievalConfig":
        """Validate retrieval limits and weight groups."""

        if self.max_results > self.top_k:
            raise ValueError(
                "max_results cannot exceed top_k."
            )

        if self.top_k > self.candidate_k:
            raise ValueError(
                "top_k cannot exceed candidate_k."
            )

        if self.rerank_weight_total <= 0.0:
            raise ValueError(
                "At least one reranking weight "
                "must be positive."
            )

        if self.allocation_weight_total <= 0.0:
            raise ValueError(
                "At least one allocation weight "
                "must be positive."
            )

        return self

    # ------------------------------------------------------------
    # Computed totals
    # ------------------------------------------------------------

    @property
    def rerank_weight_total(
        self,
    ) -> float:
        """Return the total configured reranking weight."""
        return (
            self.semantic_weight
            + self.metadata_weight
            + self.intent_weight
            + self.financial_weight
            + self.lexical_weight
        )

    @property
    def allocation_weight_total(
        self,
    ) -> float:
        """Return the total configured allocation weight."""
        return (
            self.relevance_weight
            + self.query_alignment_weight
            + self.entity_coverage_weight
            + self.temporal_coverage_weight
            + self.evidence_quality_weight
            + self.diversity_weight
            + self.redundancy_penalty_weight
        )