"""Deterministic reconciliation of hybrid query-understanding outputs."""

from __future__ import annotations
import re
from config.logger import get_logger
from exceptions.base import RetrievalError
from query.company_registry import CompanyRegistry
from query.deterministic_interpreter import DeterministicInterpretation
from query.llm_interpreter import LLMInterpretation
from query.requirements_extractor import extract_requirements
from schemas.entity_scope import EntityScope, EntityScopeType
from schemas.enums import FilingType
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata
from schemas.temporal_scope import TemporalScope, TemporalScopeType


logger = get_logger(__name__)


class QueryReconciliationError(RetrievalError):
    """Raised when query interpretations cannot be reconciled."""


class QueryReconciler:
    """Combine authoritative deterministic facts with LLM semantics."""
    
    OPERATING_CASH_FLOW_PATTERN = re.compile(
        r"\b(?:"
        r"operating cash flow|"
        r"cash flow from operations|"
        r"cash from operations|"
        r"net cash from operations|"
        r"net cash provided by operating activities"
        r")\b",
        re.IGNORECASE,
    )

    CONTRIBUTING_FACTOR_PATTERN = re.compile(
        r"\b(?:"
        r"factor|factors|"
        r"driver|drivers|"
        r"contribute|contributed|contributing|contribution|"
        r"cause|caused|causes|"
        r"reason|reasons|"
        r"working capital|"
        r"current assets|current liabilities|"
        r"receivable|receivables|"
        r"inventory|inventories|"
        r"payable|payables"
        r")\b",
        re.IGNORECASE,
    )

    WORKING_CAPITAL_PATTERN = re.compile(
        r"\bworking[\s-]+capital\b",
        re.IGNORECASE,
    )

    M_AND_A_PATTERN = re.compile(
        r"\b(?:mergers?\s+and\s+acquisitions?|m\s*&\s*a|"
        r"business\s+combinations?|acquisition\s+(?:rationale|rationales|strategy|strategies|impact|impacts|effects?)|"
        r"goodwill\s+and\s+intangible\s+assets?)\b",
        re.IGNORECASE,
    )

    ARTIFICIAL_INTELLIGENCE_PATTERN = re.compile(
        r"\b(?:"
        r"artificial[\s-]+intelligence|"
        r"generative[\s-]+ai|"
        r"machine[\s-]+learning|"
        r"ai[\s-]+strateg(?:y|ies)|"
        r"ai[\s-]+investment(?:s)?|"
        r"automation"
        r")\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        company_registry: CompanyRegistry,
    ) -> None:
        """
        Initialize the query reconciler.

        The CompanyRegistry is the authoritative source for determining
        whether a ticker belongs to the indexed corpus.
        """

        if not isinstance(
            company_registry,
            CompanyRegistry,
        ):
            raise TypeError(
                "company_registry must be a CompanyRegistry."
            )

        self._company_registry = company_registry

    def reconcile(
        self,
        *,
        original_query: str,
        deterministic: DeterministicInterpretation,
        llm: LLMInterpretation | None,
    ) -> ProcessedQuery:
        """
        Reconcile deterministic and LLM query interpretations.

        Ticker resolution follows this priority:

        1. Deterministic tickers that exist in the CompanyRegistry.
        2. If no valid deterministic tickers exist, LLM tickers that
           exist in the CompanyRegistry.
        3. If neither source contains valid tickers, no explicit
           ticker constraint is applied.
        """

        # ---------------------------------------------------------
        # 1. Validate deterministic tickers against the corpus.
        # ---------------------------------------------------------

        deterministic_tickers = tuple(
            ticker
            for ticker in deterministic.tickers
            if self._company_registry.is_valid_ticker(
                ticker
            )
        )

        # ---------------------------------------------------------
        # 2. Validate LLM tickers against the corpus.
        # ---------------------------------------------------------

        llm_tickers = (
            ()
            if llm is None
            else tuple(
                ticker
                for ticker in llm.tickers
                if self._company_registry.is_valid_ticker(
                    ticker
                )
            )
        )

        # ---------------------------------------------------------
        # 3. Deterministic ticker information is authoritative.
        #
        # If deterministic extraction found valid tickers,
        # use those.
        #
        # Otherwise, fall back to valid LLM tickers.
        # ---------------------------------------------------------

        tickers = (
            deterministic_tickers
            or llm_tickers
        )

        # ---------------------------------------------------------
        # 4. Fiscal years.
        #
        # Deterministic extraction remains authoritative when
        # explicit years are present.
        # ---------------------------------------------------------

        years = (
            deterministic.fiscal_years
            or (
                ()
                if llm is None
                else llm.fiscal_years
            )
        )

        # ---------------------------------------------------------
        # 5. Temporal scope.
        # ---------------------------------------------------------

        temporal_scope = (
            deterministic.temporal_scope
        )

        if (
            temporal_scope.scope_type
            == TemporalScopeType.UNSPECIFIED
            and llm is not None
        ):
            temporal_scope = llm.temporal_scope

        # ---------------------------------------------------------
        # 6. Comparison.
        # ---------------------------------------------------------

        comparison = (
            deterministic.is_comparison
            if deterministic.has_explicit_comparison
            else (
                deterministic.is_comparison
                if llm is None
                or llm.is_comparison is None
                else llm.is_comparison
            )
        )

        # ---------------------------------------------------------
        # 7. Cross-entity synthesis.
        # ---------------------------------------------------------

        cross_entity = (
            deterministic.is_cross_entity_synthesis
            if deterministic.has_explicit_cross_entity_synthesis
            else (
                deterministic.is_cross_entity_synthesis
                if llm is None
                or llm.is_cross_entity_synthesis is None
                else llm.is_cross_entity_synthesis
            )
        )

        # ---------------------------------------------------------
        # 8. Entity scope.
        #
        # Explicit validated tickers remain authoritative.
        # ---------------------------------------------------------

        entity_scope = self._resolve_entity_scope(
            tickers,
            deterministic.entity_scope,
            None if llm is None else llm.entity_scope,
        )

        # ---------------------------------------------------------
        # 9. Intent.
        # ---------------------------------------------------------

        intent = self._resolve_intent(
            original_query=original_query,
            deterministic=deterministic,
            llm=llm,
        )

        # ---------------------------------------------------------
        # 10. Search query.
        # ---------------------------------------------------------

        search_query = (
            original_query
            if (
                llm is None
                or not llm.search_query
            )
            else llm.search_query.strip()
        )

        # Additive: a failure here must not break query processing.
        try:
            requirements = extract_requirements(
                original_query,
                is_comparison=bool(comparison),
            )
        except Exception:
            logger.warning(
                "Evidence requirement extraction failed.",
                exc_info=True,
            )
            requirements = None

        # ---------------------------------------------------------
        # 11. Construct ProcessedQuery.
        # ---------------------------------------------------------

        try:
            return ProcessedQuery(
                original_query=original_query,
                search_query=search_query,
                intent=intent,
                requirements=requirements,
                metadata=QueryMetadata(
                    tickers=tickers,
                    fiscal_years=years,
                    temporal_scope=temporal_scope,
                    filing_type=FilingType.TEN_K,
                    is_comparison=comparison,
                    is_cross_entity_synthesis=cross_entity,
                    entity_scope=entity_scope,
                ),
            )

        except Exception as exc:
            raise QueryReconciliationError(
                "Failed to construct the reconciled "
                "ProcessedQuery."
            ) from exc

    @classmethod
    def _resolve_intent(
        cls,
        *,
        original_query: str,
        deterministic: DeterministicInterpretation,
        llm: LLMInterpretation | None,
    ) -> QueryIntent:
        """
        Resolve query intent using explicit topic evidence.

        Clear financial and AI topic expressions take precedence
        over ambiguous LLM classifications.

        Preserve the existing operating-cash-flow distinction.
        """

        has_operating_cash_flow = (
            cls.OPERATING_CASH_FLOW_PATTERN.search(
                original_query
            )
            is not None
        )

        asks_for_contributing_factors = (
            cls.CONTRIBUTING_FACTOR_PATTERN.search(
                original_query
            )
            is not None
        )

        # Operating cash flow with explanatory factors
        # belongs to working-capital analysis.
        if (
            has_operating_cash_flow
            and asks_for_contributing_factors
        ):
            logger.info(
                "Resolved intent to working_capital "
                "because operating cash flow and "
                "contributing factors were requested."
            )

            return QueryIntent.WORKING_CAPITAL

        # Explicit working-capital terminology.
        if cls.WORKING_CAPITAL_PATTERN.search(
            original_query
        ):
            logger.info(
                "Resolved intent to working_capital "
                "from explicit query terminology."
            )

            return QueryIntent.WORKING_CAPITAL

        # Explicit artificial-intelligence terminology.
        if cls.ARTIFICIAL_INTELLIGENCE_PATTERN.search(
            original_query
        ):
            logger.info(
                "Resolved intent to ai_and_technology "
                "from explicit query terminology."
            )

            return QueryIntent.AI_AND_TECHNOLOGY

        # Explicit M&A rationale/accounting questions should not be
        # mislabeled as generic business strategy by the LLM classifier.
        if cls.M_AND_A_PATTERN.search(original_query):
            logger.info("Resolved intent to m_and_a from explicit acquisition terminology.")
            return QueryIntent.M_AND_A

        # Preserve the LLM interpretation when no
        # explicit deterministic override applies.
        if (
            llm is not None
            and llm.intent != QueryIntent.UNKNOWN
        ):
            return llm.intent

        # Final deterministic fallback.
        return deterministic.intent

    @staticmethod
    def _resolve_entity_scope(
        tickers: tuple[str, ...],
        deterministic: EntityScope,
        llm: EntityScope | None,
    ) -> EntityScope:
        """
        Resolve the final entity scope.

        Explicit ticker information is authoritative and therefore takes
        precedence over semantic entity interpretation.

        When no explicit tickers are present, an LLM-provided semantic
        entity scope may be more specific than the deterministic
        cross-entity GROUP fallback.

        Examples
        --------
        AAPL
            -> COMPANY("AAPL")

        AAPL + MSFT
            -> MULTI_COMPANY("AAPL", "MSFT")

        "technology companies"
            deterministic -> GROUP
            LLM -> INDUSTRY("technology")
            final -> INDUSTRY("technology")

        "peer group"
            deterministic -> GROUP
            LLM -> GROUP("peer group")
            final -> GROUP("peer group")
        """

        # ---------------------------------------------------------
        # 1. Explicit tickers are authoritative.
        # ---------------------------------------------------------

        if len(tickers) > 1:
            return EntityScope(
                scope_type=EntityScopeType.MULTI_COMPANY,
                entities=tickers,
            )

        if len(tickers) == 1:
            return EntityScope(
                scope_type=EntityScopeType.COMPANY,
                entities=tickers,
            )

        # ---------------------------------------------------------
        # 2. No explicit tickers.
        #
        # Prefer a meaningful LLM semantic scope when available.
        # This allows:
        #
        # "technology companies"
        #     -> INDUSTRY("technology")
        #
        # rather than the deterministic generic GROUP fallback.
        # ---------------------------------------------------------

        if (
            llm is not None
            and llm.scope_type
            != EntityScopeType.UNSPECIFIED
        ):
            return llm

        # ---------------------------------------------------------
        # 3. Fall back to deterministic entity scope.
        # ---------------------------------------------------------

        if (
            deterministic.scope_type
            != EntityScopeType.UNSPECIFIED
        ):
            return deterministic

        # ---------------------------------------------------------
        # 4. No entity scope identified.
        # ---------------------------------------------------------

        return EntityScope()