"""LangGraph orchestration for the verified SEC 10-K research pipeline."""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from agent.config import AgentGraphConfig
from agent.nodes import ResearchAgentNodes
from agent.state import ResearchAgentState
from schemas.citation_validation import (
    CitationIssueCode,
)
from config.logger import get_logger
from query.scope_gate import evaluate_query_scope
from utils.evidence_coverage import evidence_coverage_years

logger = get_logger(__name__)

class ResearchAgentGraph:
    """Build and run the end-to-end SEC 10-K workflow graph."""

    STRUCTURAL_COVERAGE_CODES = frozenset(
        {
            CitationIssueCode
            .MISSING_COMPANY_COVERAGE,
            CitationIssueCode
            .MISSING_FISCAL_YEAR_COVERAGE,
        }
    )

    def __init__(
        self,
        *,
        nodes: ResearchAgentNodes,
        config: AgentGraphConfig | None = None,
    ) -> None:
        if not isinstance(nodes, ResearchAgentNodes):
            raise TypeError("nodes must be a ResearchAgentNodes instance.")
        resolved_config = config or AgentGraphConfig()
        if not isinstance(resolved_config, AgentGraphConfig):
            raise TypeError("config must be an AgentGraphConfig instance or None.")
        self._nodes = nodes
        self._config = resolved_config
        logger.info(
            "Agent graph max_answer_retries=%d.",
            self._config.max_answer_retries,
        )
        self._compiled = self._build().compile()

    @property
    def compiled(self):
        """Return the compiled LangGraph runnable."""
        return self._compiled


    def invoke(
        self,
        original_query: str,
    ) -> ResearchAgentState:
        """Run one query through scope enforcement and the workflow."""
        if (
            not isinstance(original_query, str)
            or not original_query.strip()
        ):
            raise ValueError(
                "original_query must be a non-empty string."
            )

        normalized_query = original_query.strip()

        scope_decision = evaluate_query_scope(
            normalized_query
        )

        if not scope_decision.supported:
            return {
                "original_query": normalized_query,
                "retry_count": 0,
                "errors": (),
                "status": "unsupported_scope",
                "scope_supported": False,
                "required_source": (
                    scope_decision.required_source
                ),
                "final_answer": (
                    scope_decision.response or
                    "The request is outside the supported "
                    "Form 10-K corpus."
                ),
            }

        return self._compiled.invoke(
            {
                "original_query": normalized_query,
                "retry_count": 0,
                "errors": (),
                "status": "started",
                "scope_supported": True,
            }
        )


    def _build(self) -> StateGraph:
        """Define fixed and conditional graph transitions."""
        graph = StateGraph(ResearchAgentState)
        graph.add_node("process_query", self._nodes.process_query)
        graph.add_node("retrieve", self._nodes.retrieve)
        graph.add_node("rerank", self._nodes.rerank)
        graph.add_node("build_context", self._nodes.build_context)
        graph.add_node("repair_answer_citations", self._nodes.repair_answer_citations)
        graph.add_node("validate_evidence", self._nodes.validate_evidence)
        graph.add_node("generate_answer", self._nodes.generate_answer)
        graph.add_node("validate_numeric_grounding", self._nodes.validate_numeric_grounding)
        graph.add_node("finalize_numeric_failure", self._nodes.finalize_numeric_failure)
        graph.add_node("validate_citations", self._nodes.validate_citations)
        graph.add_node("validate_completeness", self._nodes.validate_completeness)
        graph.add_node("increment_retry", self._nodes.increment_retry)
        graph.add_node("finalize_success", self._nodes.finalize_success)
        graph.add_node("finalize_failure", self._nodes.finalize_failure)

        graph.add_edge(START, "process_query")
        graph.add_edge("process_query", "retrieve")
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "build_context")
        graph.add_edge("build_context", "validate_evidence")
        graph.add_conditional_edges(
            "validate_evidence",
            self._route_after_evidence,
            {
                "answer": "generate_answer",
                "insufficient": "generate_answer",
            },
        )
        graph.add_edge("generate_answer", "validate_numeric_grounding")
        graph.add_conditional_edges(
            "validate_numeric_grounding",
            self._route_after_numeric_validation,
            {
                "valid": "validate_citations",
                "invalid": "finalize_numeric_failure",
            },
        )
        graph.add_conditional_edges(
            "validate_citations",
            self._route_after_citation,
            {
                "success": "validate_completeness",
                "retry": "increment_retry",
                "failure": "finalize_failure",
            },
        )
        graph.add_conditional_edges(
            "validate_completeness",
            self._route_after_completeness,
            {
                "success": "finalize_success",
                "failure": "finalize_failure",
            },
        )
        graph.add_edge(
            "increment_retry",
            "repair_answer_citations",
        )

        graph.add_edge(
            "repair_answer_citations",
            "validate_numeric_grounding",
        )
        graph.add_edge("finalize_numeric_failure", END)
        graph.add_edge("finalize_success", END)
        graph.add_edge("finalize_failure", END)
        return graph

    @staticmethod
    def _route_after_evidence(
        state: ResearchAgentState,
    ) -> Literal["answer", "insufficient"]:
        """Route empty evidence through AnswerGenerator's deterministic path."""
        evidence = state["validated_evidence"]
        return "answer" if evidence.valid_evidence_items else "insufficient"

    @staticmethod
    def _route_after_numeric_validation(
        state: ResearchAgentState,
    ) -> Literal["valid", "invalid"]:
        """Never send numerically unsupported answers to citation or completeness checks."""
        return (
            "invalid"
            if state.get("numeric_validation_error")
            else "valid"
        )

    @staticmethod
    def _route_after_completeness(
        state: ResearchAgentState,
    ) -> Literal["success", "failure"]:
        """Publish grounded answers, including transparently partial answers."""
        result = state["requirement_completeness"]
        return "success" if result.is_publishable else "failure"

    def _route_after_citation(
        self,
        state: ResearchAgentState,
    ) -> Literal[
        "success",
        "retry",
        "failure",
    ]:
        """
        Retry citation omissions only when the missing coverage is
        represented in topic-qualified validated evidence.

        Missing coverage absent from validated evidence is structural.
        Missing coverage present in validated evidence is a generation
        omission and may be repaired once.
        """
        validation = state[
            "citation_validation"
        ]

        if validation.is_valid:
            return "success"

        retry_count = int(
            state.get(
                "retry_count",
                0,
            )
        )

        if (
            retry_count
            >= self._config.max_answer_retries
        ):
            return "failure"

        evidence = state[
            "validated_evidence"
        ]

        available_tickers = frozenset(
            item.chunk.metadata.ticker
            for item in evidence.valid_evidence_items
        )

        available_years = frozenset(
            year
            for item in evidence.valid_evidence_items
            for year in evidence_coverage_years(
                item
            )
        )

        repairable = True

        for issue in validation.errors:
            code = issue.code

            if (
                code
                == CitationIssueCode
                .MISSING_COMPANY_COVERAGE
            ):
                if not any(
                    ticker in issue.message
                    for ticker in available_tickers
                ):
                    repairable = False
                    break

            elif (
                code
                == CitationIssueCode
                .MISSING_FISCAL_YEAR_COVERAGE
            ):
                if not any(
                    str(year) in issue.message
                    for year in available_years
                ):
                    repairable = False
                    break

            else:
                # Unknown or malformed citations can normally be
                # repaired by regeneration from the same evidence.
                continue

        if repairable:
            logger.warning(
                "Citation validation failed with repairable "
                "generation omission(s) %s; performing one "
                "citation-focused answer repair.",
                sorted(
                    issue.code.value
                    for issue in validation.errors
                ),
            )

            return "retry"

        structural_codes = sorted(
            {
                issue.code.value
                for issue in validation.errors
                if issue.code
                in self.STRUCTURAL_COVERAGE_CODES
            }
        )

        logger.warning(
            "Citation validation has structural coverage "
            "error(s) %s; answer regeneration will not be "
            "retried.",
            structural_codes,
        )

        return "failure"
