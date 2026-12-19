"""Thin node wrappers around verified SEC 10-K pipeline components."""

from __future__ import annotations

from typing import Any

from config.logger import get_logger
from context.context_builder import ContextBuilder
from generation.answer_generator import (
    AnswerGenerator,
    AnswerOutputValidationError,
)
from query.processor import QueryProcessor
from reranking.reranker import HybridReranker
from retrieval.retrieval_router import RetrievalRouter
from validation.citation_validator import CitationValidator
from validation.evidence_validator import EvidenceValidator
from validation.requirement_completeness_validator import RequirementCompletenessValidator
from schemas.retrieval_partition_status import RetrievalPartitionStatus
from agent.state import ResearchAgentState


logger = get_logger(__name__)


class ResearchAgentNodes:
    """Expose one graph node per verified pipeline component."""

    def __init__(
        self,
        *,
        query_processor: QueryProcessor,
        retrieval_router: RetrievalRouter,
        reranker: HybridReranker,
        context_builder: ContextBuilder,
        evidence_validator: EvidenceValidator,
        answer_generator: AnswerGenerator,
        citation_validator: CitationValidator,
        completeness_validator: RequirementCompletenessValidator | None = None,
    ) -> None:
        self._query_processor = query_processor
        self._retrieval_router = retrieval_router
        self._reranker = reranker
        self._context_builder = context_builder
        self._evidence_validator = evidence_validator
        self._answer_generator = answer_generator
        self._citation_validator = citation_validator
        self._completeness_validator = (
            completeness_validator or RequirementCompletenessValidator()
        )

    def process_query(self, state: ResearchAgentState) -> ResearchAgentState:
        """Process the original query."""
        original_query = self._require(state, "original_query", str)
        return {"processed_query": self._query_processor.process(original_query)}

    def retrieve(
        self,
        state: ResearchAgentState,
    ) -> ResearchAgentState:
        """Route retrieval and preserve branch availability."""
        processed_query = self._require(
            state,
            "processed_query",
        )

        routed = (
            self._retrieval_router
            .route_with_status(
                processed_query
            )
        )

        return {
            "retrieval_results": list(
                routed.results
            ),
            "retrieval_partition_statuses": (
                routed.partition_statuses
            ),
        }

    def rerank(self, state: ResearchAgentState) -> ResearchAgentState:
        """Rerank retrieved candidates using the verified reranker."""
        processed_query = self._require(state, "processed_query")
        results = self._require(state, "retrieval_results", list)
        return {
            "reranked_results": self._reranker.rerank(processed_query, results)
        }

    def build_context(self, state: ResearchAgentState) -> ResearchAgentState:
        """Build the verified structured context package."""
        processed_query = self._require(state, "processed_query")
        results = self._require(state, "reranked_results", list)
        return {"context": self._context_builder.build(processed_query, results)}

    def validate_evidence(self, state: ResearchAgentState) -> ResearchAgentState:
        """Validate the context package without altering evidence."""
        context = self._require(state, "context")
        return {"validated_evidence": self._evidence_validator.validate(context)}

    def generate_answer(self, state: ResearchAgentState) -> ResearchAgentState:
        """Generate an answer from valid evidence only."""
        processed_query = self._require(state, "processed_query")
        evidence = self._require(state, "validated_evidence")
        return {
            "generated_answer": self._answer_generator.generate(
                processed_query,
                evidence,
            )
        }

    def repair_answer_citations(
        self,
        state: ResearchAgentState,
    ) -> ResearchAgentState:
        """
        Regenerate once using citation-validation feedback when the
        required company or year exists in validated evidence.
        """
        processed_query = self._require(
            state,
            "processed_query",
        )

        evidence = self._require(
            state,
            "validated_evidence",
        )

        previous_answer = self._require(
            state,
            "generated_answer",
        )

        citation_validation = self._require(
            state,
            "citation_validation",
        )

        return {
            "generated_answer": (
                self._answer_generator
                .repair_citation_coverage(
                    processed_query=processed_query,
                    validated_evidence=evidence,
                    previous_answer=previous_answer,
                    citation_validation=citation_validation,
                )
            )
        }

    def validate_numeric_grounding(
        self,
        state: ResearchAgentState,
    ) -> ResearchAgentState:
        """Run the mandatory financial-number check before citation validation."""
        answer = self._require(state, "generated_answer")
        evidence = self._require(state, "validated_evidence")
        try:
            self._answer_generator.validate_financial_grounding(
                generated_answer=answer,
                validated_evidence=evidence,
            )
        except AnswerOutputValidationError as exc:
            logger.error("Final financial grounding validation failed: %s", exc)
            return {"numeric_validation_error": str(exc)}

        return {"numeric_validation_error": None}

    def finalize_numeric_failure(
        self,
        state: ResearchAgentState,
    ) -> ResearchAgentState:
        """Fail closed when a final answer contains unsupported financial amounts."""
        message = str(
            state.get("numeric_validation_error")
            or "Final financial grounding validation failed."
        )
        return {
            "final_answer": None,
            "errors": tuple(state.get("errors", ())) + (message,),
            "status": "numeric_grounding_failed",
        }

    def validate_citations(
        self,
        state: ResearchAgentState,
    ) -> ResearchAgentState:
        """Apply partition-aware deterministic citation validation."""
        processed_query = self._require(
            state,
            "processed_query",
        )

        evidence = self._require(
            state,
            "validated_evidence",
        )

        answer = self._require(
            state,
            "generated_answer",
        )

        partition_statuses = tuple(
            state.get(
                "retrieval_partition_statuses",
                (),
            )
        )

        validation = (
            self._citation_validator.validate(
                processed_query=processed_query,
                validated_evidence=evidence,
                generated_answer=answer,
                partition_statuses=partition_statuses,
            )
        )

        return {
            "citation_validation": validation
        }

    def validate_completeness(
        self,
        state: ResearchAgentState,
    ) -> ResearchAgentState:
        """Validate answer completeness separately from citation integrity."""
        result = self._completeness_validator.validate(
            processed_query=self._require(state, "processed_query"),
            validated_evidence=self._require(state, "validated_evidence"),
            generated_answer=self._require(state, "generated_answer"),
            citation_validation=self._require(state, "citation_validation"),
            partition_statuses=tuple(
                state.get("retrieval_partition_statuses", ())
            ),
        )
        return {"requirement_completeness": result}

    def increment_retry(self, state: ResearchAgentState) -> ResearchAgentState:
        """Increment the bounded answer retry counter and record the failed attempt."""
        validation = self._require(state, "citation_validation")
        messages = tuple(
            f"{issue.code.value}: {issue.message}"
            for issue in validation.errors
        )
        return {
            "retry_count": int(state.get("retry_count", 0)) + 1,
            "errors": tuple(state.get("errors", ())) + messages,
            "status": "retrying_answer",
        }

    def finalize_success(self, state: ResearchAgentState) -> ResearchAgentState:
        """
        Publish a citation-valid, financially grounded answer.

        A transparently partial answer may be published, but the strict
        is_complete flag remains False. Errors from earlier attempts are
        cleared only after the current validation gates pass.
        """
        validation = self._require(state, "citation_validation")
        if not validation.is_valid:
            raise RuntimeError("Cannot finalize an invalid citation result.")

        if state.get("numeric_validation_error"):
            raise RuntimeError("Cannot finalize an answer that failed financial grounding.")

        completeness = self._require(state, "requirement_completeness")
        if not completeness.is_publishable:
            raise RuntimeError("Cannot publish an answer that failed completeness/grounding policy.")

        return {
            "final_answer": validation.validated_answer,
            "errors": (),
            "status": "completed",
        }

    def finalize_failure(self, state: ResearchAgentState) -> ResearchAgentState:
        """Terminate after bounded retries without publishing an invalid answer."""
        validation = self._require(state, "citation_validation")
        messages = tuple(
            f"{issue.code.value}: {issue.message}"
            for issue in validation.errors
        )
        completeness = state.get("requirement_completeness")
        completeness_messages = tuple(
            f"{issue.code.value}: {issue.message}"
            for issue in getattr(completeness, "errors", ())
        )
        status = (
            "requirement_completeness_failed"
            if completeness_messages and validation.is_valid
            else "citation_validation_failed"
        )
        return {
            "final_answer": None,
            "errors": tuple(state.get("errors", ())) + messages + completeness_messages,
            "status": status,
        }

    @staticmethod
    def _require(
        state: ResearchAgentState,
        key: str,
        expected_type: type[Any] | None = None,
    ) -> Any:
        """Return one required state value with a clear orchestration error."""
        if key not in state or state[key] is None:  # type: ignore[literal-required]
            raise KeyError(f"Graph state is missing required field '{key}'.")
        value = state[key]  # type: ignore[literal-required]
        if expected_type is not None and not isinstance(value, expected_type):
            raise TypeError(
                f"Graph state field '{key}' must be {expected_type.__name__}."
            )
        return value
