"""Hybrid query processor for the SEC 10-K financial research pipeline."""

from __future__ import annotations

from config.logger import get_logger
from exceptions.base import RetrievalError
from query.company_registry import CompanyRegistry
from query.deterministic_interpreter import DeterministicQueryInterpreter
from query.llm_interpreter import (
    LLMQueryInterpreter,
    LLMQueryInterpreterError,
)
from query.reconciler import QueryReconciler
from schemas.processed_query import ProcessedQuery


logger = get_logger(__name__)


class QueryProcessingError(RetrievalError):
    """Raised when a natural-language query cannot be processed."""


class QueryProcessingValidationError(QueryProcessingError):
    """Raised when query processor input validation fails."""


class QueryProcessor:
    """
    Orchestrate deterministic extraction, LLM semantics,
    and reconciliation.

    The same CompanyRegistry is shared by the deterministic
    interpreter and reconciler so that company/ticker resolution
    remains corpus-scoped throughout the query-processing pipeline.
    """

    def __init__(
        self,
        company_registry: CompanyRegistry,
        deterministic_interpreter: DeterministicQueryInterpreter | None = None,
        llm_interpreter: LLMQueryInterpreter | None = None,
        reconciler: QueryReconciler | None = None,
    ) -> None:
        """Initialize the hybrid query processor."""

        # ---------------------------------------------------------
        # 1. Validate CompanyRegistry
        # ---------------------------------------------------------

        if not isinstance(
            company_registry,
            CompanyRegistry,
        ):
            raise QueryProcessingValidationError(
                "company_registry must be a CompanyRegistry."
            )

        # ---------------------------------------------------------
        # 2. Create deterministic interpreter if not supplied.
        #
        # It receives the SAME registry used by the processor.
        # ---------------------------------------------------------

        deterministic = (
            deterministic_interpreter
            or DeterministicQueryInterpreter(
                company_registry=company_registry,
            )
        )

        # ---------------------------------------------------------
        # 3. Create reconciler if not supplied.
        #
        # It also receives the SAME registry.
        # ---------------------------------------------------------

        reconciliation = (
            reconciler
            or QueryReconciler(
                company_registry=company_registry,
            )
        )

        # ---------------------------------------------------------
        # 4. Validate dependencies
        # ---------------------------------------------------------

        if not isinstance(
            deterministic,
            DeterministicQueryInterpreter,
        ):
            raise QueryProcessingValidationError(
                "deterministic_interpreter must be "
                "a DeterministicQueryInterpreter."
            )

        if (
            llm_interpreter is not None
            and not isinstance(
                llm_interpreter,
                LLMQueryInterpreter,
            )
        ):
            raise QueryProcessingValidationError(
                "llm_interpreter must be an "
                "LLMQueryInterpreter or None."
            )

        if not isinstance(
            reconciliation,
            QueryReconciler,
        ):
            raise QueryProcessingValidationError(
                "reconciler must be a QueryReconciler."
            )

        # ---------------------------------------------------------
        # 5. Store dependencies
        # ---------------------------------------------------------

        self._company_registry = company_registry
        self._deterministic_interpreter = deterministic
        self._llm_interpreter = llm_interpreter
        self._reconciler = reconciliation

    def process(
        self,
        query: str,
    ) -> ProcessedQuery:
        """Process one natural-language SEC 10-K research query."""

        normalized_query = self._validate_query(
            query
        )

        logger.info(
            "Hybrid query processing started."
        )

        # ---------------------------------------------------------
        # 1. Deterministic interpretation
        # ---------------------------------------------------------

        try:
            deterministic = (
                self._deterministic_interpreter.interpret(
                    normalized_query
                )
            )

        except Exception as exc:
            logger.exception(
                "Deterministic query extraction failed."
            )

            raise QueryProcessingError(
                "Failed to extract explicit query constraints."
            ) from exc

        # ---------------------------------------------------------
        # 2. LLM interpretation
        # ---------------------------------------------------------

        llm_interpretation = None

        if self._llm_interpreter is not None:

            try:
                llm_interpretation = (
                    self._llm_interpreter.interpret(
                        normalized_query
                    )
                )

            except LLMQueryInterpreterError:
                logger.warning(
                    "LLM query interpretation failed; "
                    "using deterministic fallback.",
                    exc_info=True,
                )

            except Exception:
                logger.warning(
                    "Unexpected LLM provider failure; "
                    "using deterministic fallback.",
                    exc_info=True,
                )

        # ---------------------------------------------------------
        # 3. Reconcile interpretations
        # ---------------------------------------------------------

        try:
            processed = (
                self._reconciler.reconcile(
                    original_query=normalized_query,
                    deterministic=deterministic,
                    llm=llm_interpretation,
                )
            )

        except Exception as exc:
            logger.exception(
                "Query reconciliation failed."
            )

            raise QueryProcessingError(
                "Failed to create the processed research query."
            ) from exc

        # ---------------------------------------------------------
        # 4. Log final processed query
        # ---------------------------------------------------------

        logger.info(
            "Hybrid query processing completed with intent '%s', "
            "%d ticker(s), %d fiscal year(s), "
            "temporal_scope='%s', comparison=%s, "
            "and cross_entity_synthesis=%s.",
            processed.intent.value,
            len(processed.metadata.tickers),
            len(processed.metadata.fiscal_years),
            processed.metadata.temporal_scope.scope_type.value,
            processed.metadata.is_comparison,
            processed.metadata.is_cross_entity_synthesis,
        )

        return processed

    @staticmethod
    def _validate_query(
        query: str,
    ) -> str:
        """Validate and safely normalize query input."""

        if query is None:
            raise QueryProcessingValidationError(
                "Query cannot be None."
            )

        if not isinstance(
            query,
            str,
        ):
            raise QueryProcessingValidationError(
                "Query must be a string."
            )

        normalized = query.strip()

        if not normalized:
            raise QueryProcessingValidationError(
                "Query cannot be empty or whitespace-only."
            )

        return normalized