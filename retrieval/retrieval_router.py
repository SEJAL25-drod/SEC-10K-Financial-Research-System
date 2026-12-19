"""Route processed SEC 10-K queries through recall-aware retrieval branches."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import ValidationError

from config.logger import get_logger
from exceptions.base import RetrievalError
from schemas.enums import ChunkType, FilingType
from schemas.metadata_filter import MetadataFilter
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.retrieval_config import RetrievalConfig
from schemas.retrieval_result import RetrievalResult
from query.temporal_utils import (
    TemporalResolutionError,
    resolve_requested_years,
)
from schemas.retrieval_partition_status import (
    RetrievalPartitionStatus,
)
from schemas.routed_retrieval import (
    RoutedRetrieval,
)

from utils.financial_metrics import (
    match_financial_metric,
    MetricMatchStatus,
    metric_family_match,
    metric_family_query_terms,
    requested_metric_families,
    working_capital_query_terms,
)
from utils.requirement_coverage import requests_latest_filing

logger = get_logger(__name__)

def _is_entity_discovery_query(processed_query) -> bool:
    requirements = getattr(processed_query, "requirements", None)
    for requirement in getattr(requirements, "requirements", ()) or ():
        kind = getattr(getattr(requirement, "requirement_type", None), "value",
                       getattr(requirement, "requirement_type", None))
        if str(kind).lower() == "entity_discovery":
            return True
    return False


_TOKEN_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._&-]*"
)

_YEAR_RE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}(?!\d)"
)

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "who",
        "with",
    }
)


_COMPANY_ALIASES_BY_TICKER: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple", "Apple Inc", "Apple Inc.", "AAPL", "$AAPL"),
    "AMZN": ("Amazon", "Amazon.com", "Amazon.com Inc", "Amazon.com Inc.", "AMZN", "$AMZN"),
    "BAC": ("Bank of America", "Bank of America Corporation", "BAC", "$BAC"),
    "GOOGL": ("Alphabet", "Alphabet Inc", "Alphabet Inc.", "Google", "GOOGL", "$GOOGL"),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "JNJ", "$JNJ"),
    "JPM": ("JPMorgan", "JPMorgan Chase", "JPMorgan Chase & Co.", "JP Morgan", "JPM", "$JPM"),
    "KO": ("Coca-Cola", "Coca Cola", "The Coca-Cola Company", "KO", "$KO"),
    "META": ("Meta", "Meta Platforms", "Meta Platforms Inc", "Meta Platforms Inc.", "Facebook", "META", "$META"),
    "MSFT": ("Microsoft", "Microsoft Corporation", "MSFT", "$MSFT"),
    "NVDA": ("NVIDIA", "Nvidia", "NVIDIA Corporation", "NVDA", "$NVDA"),
    "PEP": ("PepsiCo", "Pepsi", "PepsiCo Inc", "PepsiCo Inc.", "PEP", "$PEP"),
    "PFE": ("Pfizer", "Pfizer Inc", "Pfizer Inc.", "PFE", "$PFE"),
    "TSLA": ("Tesla", "Tesla Inc", "Tesla Inc.", "TSLA", "$TSLA"),
    "WMT": ("Walmart", "Walmart Inc", "Walmart Inc.", "WMT", "$WMT"),
    "XOM": ("Exxon", "ExxonMobil", "Exxon Mobil", "Exxon Mobil Corporation", "XOM", "$XOM"),
}

_COMPANY_NAME_BY_TICKER: dict[str, str] = {
    "AAPL": "Apple",
    "AMZN": "Amazon",
    "BAC": "Bank of America",
    "GOOGL": "Alphabet",
    "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase",
    "KO": "Coca-Cola",
    "META": "Meta",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "PEP": "PepsiCo",
    "PFE": "Pfizer",
    "TSLA": "Tesla",
    "WMT": "Walmart",
    "XOM": "ExxonMobil",
}

_STRUCTURED_METRIC_RE = re.compile(
    r"\bmetric\s*:\s*"
    r"(.+?)"
    r"(?=\s+unit\s*:|\s+(?:19|20)\d{2}\s*:|$)",
    flags=re.IGNORECASE,
)


_EXACT_METRIC_LABELS: dict[
    str,
    frozenset[str],
] = {
    "revenue": frozenset(
        {
            "revenue",
            "total revenue",
            "net revenue",
            "net revenues",
            "net sales",
            "total net sales",
            "net operating revenue",
            "net operating revenues",
            "operating revenue",
            "operating revenues",
        }
    ),
    "net_income": frozenset(
        {
            "net income",
            "net earnings",
        }
    ),
    "operating_income": frozenset(
        {
            "operating income",
            "income from operations",
            "operating profit",
        }
    ),
    "gross_margin": frozenset(
        {
            "gross margin",
            "gross profit margin",
        }
    ),
    "research_and_development": frozenset(
        {
            "research and development",
            "research & development",
            "r&d",
        }
    ),
    "operating_cash_flow": frozenset(
        {
            "operating cash flow",
            "cash from operations",
            "net cash from operations",
            "net cash provided by operations",
            "net cash provided by operating activities",
        }
    ),
    "free_cash_flow": frozenset(
        {
            "free cash flow",
        }
    ),
    "total_assets": frozenset(
        {
            "total assets",
        }
    ),
    "total_liabilities": frozenset(
        {
            "total liabilities",
        }
    ),
    "earnings_per_share": frozenset(
        {
            "earnings per share",
            "basic earnings per share",
            "diluted earnings per share",
            "basic eps",
            "diluted eps",
            "eps",
            "basic (in usd per share)",
            "diluted (in usd per share)",
        }
    ),
}

_CONFLICTING_METRIC_LABELS: dict[
    str,
    frozenset[str],
] = {
    "earnings_per_share": frozenset(
        {
            "basic (in shares)",
            "diluted (in shares)",
            "weighted-average shares",
            "weighted average shares",
            "weighted-average shares outstanding",
            "weighted average shares outstanding",
        }
    ),
    "operating_cash_flow": frozenset(
        {
            "free cash flow",
            "net cash used in investing",
            "net cash used in investing activities",
            "net cash used in financing",
            "net cash used in financing activities",
            "net change in cash and cash equivalents",
        }
    ),
}

_QUERY_METRIC_ALIASES: dict[
    str,
    frozenset[str],
] = {
    "revenue": frozenset(
        {
            "total revenue",
            "net revenue",
            "net revenues",
            "net sales",
            "total net sales",
            "net operating revenue",
            "net operating revenues",
            "operating revenue",
            "operating revenues",
            "revenue",
            "sales",
        }
    ),
    "net_income": frozenset(
        {
            "net income",
            "net earnings",
        }
    ),
    "operating_income": frozenset(
        {
            "operating income",
            "income from operations",
            "operating profit",
        }
    ),
    "gross_margin": frozenset(
        {
            "gross margin",
            "gross profit margin",
        }
    ),
    "research_and_development": frozenset(
        {
            "research and development",
            "research & development",
            "research development",
            "r&d",
            "r & d",
            "r&d spending",
            "r&d expense",
        }
    ),
    "operating_cash_flow": frozenset(
        {
            "operating cash flow",
            "cash from operations",
            "net cash from operations",
            "net cash provided by operations",
            "net cash provided by operating activities",
        }
    ),
    "free_cash_flow": frozenset(
        {
            "free cash flow",
        }
    ),
    "total_assets": frozenset(
        {
            "total assets",
        }
    ),
    "total_liabilities": frozenset(
        {
            "total liabilities",
        }
    ),
    "earnings_per_share": frozenset(
        {
            "earnings per share",
            "basic earnings per share",
            "diluted earnings per share",
            "basic eps",
            "diluted eps",
            "eps",
        }
    ),
}


class RetrievalRouterError(RetrievalError):
    """Raised when routed retrieval fails."""


class RetrievalRouterValidationError(RetrievalRouterError):
    """Raised when retrieval-router input validation fails."""


@runtime_checkable
class SemanticRetriever(Protocol):
    """Public retrieval contract required by RetrievalRouter."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_results: int | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve candidates for one focused branch."""


@runtime_checkable
class StructuredMetadataFilter(Protocol):
    """Metadata-filter contract required by RetrievalRouter."""

    def filter(
        self,
        results: list[RetrievalResult],
        metadata_filter: MetadataFilter | None,
    ) -> list[RetrievalResult]:
        """Apply structured metadata constraints."""


@dataclass(frozen=True, slots=True)
class RetrievalBranch:
    """One focused ticker/year retrieval branch."""

    search_query: str
    metadata_filter: MetadataFilter | None
    ticker: str | None
    fiscal_year: int | None


@dataclass(frozen=True, slots=True)
class EvidenceProfile:
    """
    Query-dependent candidate signals used for allocation.

    These values influence router allocation only. They do not replace
    semantic, lexical, fusion, or final reranking scores.
    """

    result: RetrievalResult
    relevance: float
    query_alignment: float
    metric_match: float
    entities: frozenset[str]
    years: frozenset[int]
    evidence_type: str
    evidence_quality: float
    intent_preference: float
    section_preference: float
    tokens: frozenset[str]


class RetrievalRouter:
    """
    Coordinate recall-aware retrieval for a processed SEC 10-K query.

    Retrieval flow:

        ProcessedQuery
            -> ticker/year branches
            -> topic-preserving branch queries
            -> deep hybrid retrieval
            -> structured metadata filtering
            -> global deduplication
            -> coverage-aware allocation
            -> consecutive router ranks

    The router keeps up to config.top_k candidates. HybridReranker is
    responsible for reducing those candidates to config.max_results.
    """

    @classmethod
    def _remove_company_aliases(
        cls,
        query: str,
        tickers: tuple[str, ...],
    ) -> str:
        """Remove all requested company aliases from shared topic text."""
        cleaned = query
        aliases: list[str] = []

        for ticker in tickers:
            normalized_ticker = ticker.strip().upper()
            aliases.extend(
                _COMPANY_ALIASES_BY_TICKER.get(
                    normalized_ticker,
                    (normalized_ticker, f"${normalized_ticker}"),
                )
            )

        for alias in sorted(set(aliases), key=len, reverse=True):
            cleaned = re.sub(
                rf"(?<![A-Za-z0-9])"
                rf"\$?{re.escape(alias.lstrip('$'))}"
                rf"(?![A-Za-z0-9])",
                " ",
                cleaned,
                flags=re.IGNORECASE,
            )

        return cls._normalize_query_text(cleaned)

    @classmethod
    def _remove_query_years(cls, query: str) -> str:
        """Remove all fiscal-year expressions from shared topic text."""
        cleaned = re.sub(
            r"(?<![A-Za-z0-9])(?:FY\s*)?(?:19|20)\d{2}(?![A-Za-z0-9])",
            " ",
            query,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\b(?:fiscal\s+years?|fiscal\s+year|FY)\b",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cls._normalize_query_text(cleaned)

    @classmethod
    def _deduplicate_query_tokens(cls, query: str) -> str:
        """Remove repeated tokens while preserving their first occurrence."""
        tokens = _TOKEN_RE.findall(query)
        deduplicated: list[str] = []
        seen: set[str] = set()

        for token in tokens:
            key = token.casefold()
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(token)

        return cls._normalize_query_text(" ".join(deduplicated))

    def _branch_topic_phrases(
        self,
        processed_query: ProcessedQuery,
    ) -> tuple[str, ...]:
        """
        Return focused topic phrases for one retrieval branch.

        Explicit financial metrics take priority. Broad working-capital
        questions use the centralized working-capital taxonomy.
        """
        query = (
            processed_query
            .search_query
            .casefold()
        )

        intent = processed_query.intent

        explicit_families = (
            requested_metric_families(
                processed_query.search_query
            )
        )

        if explicit_families:
            phrases = list(metric_family_query_terms(
                explicit_families,
                aliases_per_family=2,
            ))
            # Do not let an explicit metric suppress other requested evidence
            # dimensions such as business segments and revenue drivers.
            if re.search(
                r"\b(?:business\s+segments?|reportable\s+segments?|operating\s+segments?|segment\s+revenue|revenue\s+by\s+segment|segment\s+mix)\b",
                query,
                re.IGNORECASE,
            ):
                phrases.extend((
                    "business segments",
                    "reportable segments",
                    "segment revenue",
                    "Family of Apps",
                    "Reality Labs",
                    "geographic segments",
                ))
            if re.search(
                r"\b(?:drivers?|factors?|reasons?|why|influenc\w+|attribut\w+)\b",
                query,
                re.IGNORECASE,
            ):
                phrases.extend((
                    "revenue drivers",
                    "factors affecting revenue",
                    "advertising revenue",
                    "product mix",
                    "demand and pricing",
                    "foreign exchange impact",
                ))
            return tuple(dict.fromkeys(phrases))

        if intent == QueryIntent.REVENUE_AND_GROWTH:
            return (
                "total revenue",
                "total net sales",
            )

        if (
            intent == QueryIntent.COST_AND_INVESTMENT
            and any(
                phrase in query
                for phrase in (
                    "research and development",
                    "r&d",
                    "r & d",
                    "research development",
                )
            )
        ):
            return (
                "research and development expense",
                "R&D spending",
            )

        if intent == QueryIntent.WORKING_CAPITAL:
            return working_capital_query_terms()

        if intent == QueryIntent.RISK:
            return (
                "risk factors",
                "Item 1A",
                "cybersecurity",
                "competition",
                "regulation",
                "privacy",
                "supply chain",
                "legal proceedings",
            )

        if intent == QueryIntent.COMPETITIVE_POSITION:
            return (
                "competition",
                "competitive position",
            )

        if intent == QueryIntent.AI_AND_TECHNOLOGY:
            return (
                "artificial intelligence investment",
                "generative AI",
                "machine learning",
            )

        return self._metric_query_aliases(
            processed_query.search_query
        )

    def __init__(
        self,
        retriever: SemanticRetriever,
        metadata_filter_engine: StructuredMetadataFilter,
        config: RetrievalConfig,
        company_registry: Any | None = None,
    ) -> None:
        if not isinstance(retriever, SemanticRetriever):
            raise RetrievalRouterValidationError(
                "retriever must implement the SemanticRetriever protocol."
            )

        if not isinstance(
            metadata_filter_engine,
            StructuredMetadataFilter,
        ):
            raise RetrievalRouterValidationError(
                "metadata_filter_engine must implement "
                "StructuredMetadataFilter."
            )

        if not isinstance(config, RetrievalConfig):
            raise RetrievalRouterValidationError(
                "config must be a RetrievalConfig instance."
            )

        self._retriever = retriever
        self._metadata_filter_engine = metadata_filter_engine
        self._config = config
        self._company_registry = company_registry

        logger.info(
            "RetrievalRouter initialized: candidate_k=%d, "
            "top_k=%d, max_results=%d, max_branches=%d.",
            self._config.candidate_k,
            self._config.top_k,
            self._config.max_results,
            self._config.max_branches,
        )

    def route(
        self,
        processed_query: ProcessedQuery,
    ) -> list[RetrievalResult]:
        """
        Route one processed query through focused retrieval branches.

        The returned collection may contain up to config.top_k results.
        Final max_results trimming belongs to HybridReranker.
        """
        self._validate_processed_query(processed_query)

        branches = self._create_branches(processed_query)
        self._validate_branches(branches)

        logger.info(
            "Routing retrieval through %d branch(es): "
            "candidate_k=%d, router_top_k=%d.",
            len(branches),
            self._config.candidate_k,
            self._config.top_k,
        )

        branch_results = [
            self._execute_branch(
                branch=branch,
                position=position,
            )
            for position, branch in enumerate(
                branches,
                start=1,
            )
        ]

        selected = self._allocate_results(
            branch_results=branch_results,
            processed_query=processed_query,
        )

        ranked = self._rebuild_ranks(selected)
        self._validate_final_results(ranked)

        logger.info(
            "Retrieval routing completed with %d result(s).",
            len(ranked),
        )

        return ranked

    
    def route_with_status(
        self,
        processed_query: ProcessedQuery,
    ) -> RoutedRetrieval:
        """Route retrieval and preserve branch availability information."""
        self._validate_processed_query(
            processed_query
        )

        branches = self._create_branches(
            processed_query
        )

        self._validate_branches(
            branches
        )

        logger.info(
            "Routing retrieval through %d branch(es): "
            "candidate_k=%d, router_top_k=%d.",
            len(branches),
            self._config.candidate_k,
            self._config.top_k,
        )

        branch_results: list[
            list[RetrievalResult]
        ] = []

        partition_statuses: list[
            RetrievalPartitionStatus
        ] = []

        for position, branch in enumerate(
            branches,
            start=1,
        ):
            results = self._execute_branch(
                branch=branch,
                position=position,
            )

            branch_results.append(
                results
            )

            partition_statuses.append(
                RetrievalPartitionStatus(
                    ticker=branch.ticker,
                    fiscal_year=branch.fiscal_year,
                    candidate_count=len(results),
                )
            )

        selected = self._allocate_results(
            branch_results=branch_results,
            processed_query=processed_query,
        )

        ranked = self._rebuild_ranks(
            selected
        )

        self._validate_final_results(
            ranked
        )

        logger.info(
            "Retrieval routing completed with %d result(s).",
            len(ranked),
        )

        return RoutedRetrieval(
            results=tuple(ranked),
            partition_statuses=tuple(
                partition_statuses
            ),
        )


    def _create_branches(
        self,
        processed_query: ProcessedQuery,
    ) -> tuple[RetrievalBranch, ...]:
        """Create the ticker/year Cartesian-product retrieval branches."""
        tickers = processed_query.metadata.tickers
        years = self._resolve_years(processed_query)

        if (not tickers and _is_entity_discovery_query(processed_query)
                and self._company_registry is not None):
            tickers = tuple(sorted(self._company_registry.tickers))
            logger.info(
                "Corpus-wide entity discovery enabled for %d indexed companies.",
                len(tickers),
            )

        if not tickers and not years:
            return (
                RetrievalBranch(
                    search_query=processed_query.search_query,
                    metadata_filter=None,
                    ticker=None,
                    fiscal_year=None,
                ),
            )

        ticker_values: tuple[str | None, ...] = (
            tickers or (None,)
        )

        # For corpus-wide "latest filing" discovery, each company has its
        # own latest indexed year. A shared year or an unfiltered branch can
        # silently mix filing vintages, so construct one ticker/year pair
        # from the registry for each company.
        if (
            not processed_query.metadata.tickers
            and _is_entity_discovery_query(processed_query)
            and self._company_registry is not None
            and requests_latest_filing(processed_query)
        ):
            latest_years = self._company_registry.latest_fiscal_years
            branch_pairs = [
                (ticker, latest_years.get(ticker))
                for ticker in ticker_values
            ]
            missing_years = [
                ticker for ticker, fiscal_year in branch_pairs
                if fiscal_year is None
            ]
            if missing_years:
                logger.warning(
                    "Latest-filing discovery has no indexed fiscal year for: %s.",
                    sorted(missing_years),
                )
            branch_pairs = [
                (ticker, fiscal_year)
                for ticker, fiscal_year in branch_pairs
                if fiscal_year is not None
            ]
        else:
            year_values: tuple[int | None, ...] = (
                years or (None,)
            )
            branch_pairs = [
                (ticker, fiscal_year)
                for ticker in ticker_values
                for fiscal_year in year_values
            ]

        if len(branch_pairs) > self._config.max_branches:
            raise RetrievalRouterValidationError(
                "Requested retrieval scope requires "
                f"{len(branch_pairs)} branches, exceeding "
                f"max_branches={self._config.max_branches}."
            )

        branches: list[RetrievalBranch] = []

        for ticker, fiscal_year in branch_pairs:
            branch_query = self._build_branch_query(
                processed_query=processed_query,
                ticker=ticker,
                fiscal_year=fiscal_year,
            )

            metadata_filter = MetadataFilter(
                ticker=ticker,
                fiscal_year=fiscal_year,
            )

            branches.append(
                RetrievalBranch(
                    search_query=branch_query,
                    metadata_filter=metadata_filter,
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                )
            )

        return tuple(branches)

    @staticmethod
    def _resolve_years(
        processed_query: ProcessedQuery,
    ) -> tuple[int, ...]:
        """Return the effective requested fiscal years."""
        try:
            return resolve_requested_years(
                processed_query
            )
        except (
            TypeError,
            TemporalResolutionError,
        ) as exc:
            raise RetrievalRouterValidationError(
                "Failed to resolve requested fiscal years."
            ) from exc


    def _metric_query_aliases(
        self,
        query: str,
    ) -> tuple[str, ...]:
        """
        Return useful topic aliases without replacing the original query.

        Aliases improve semantic and lexical recall while preserving all
        meaningful words from ProcessedQuery.search_query.
        """
        normalized = (
            " "
            + self._normalize_query_text(query).casefold()
            + " "
        )

        aliases: list[str] = []

        if any(
            phrase in normalized
            for phrase in (
                " revenue ",
                " net sales ",
                " sales growth ",
                " revenue growth ",
            )
        ):
            aliases.extend(
                (
                    "revenue",
                    "net sales",
                )
            )

        if any(
            phrase in normalized
            for phrase in (
                " research and development ",
                " r&d ",
                " r & d ",
                " research development ",
            )
        ):
            aliases.extend(
                (
                    "research and development",
                    "R&D expense",
                    "research and development expense",
                )
            )

        if " working capital " in normalized:
            aliases.extend(
                working_capital_query_terms()
            )

        if any(
            phrase in normalized
            for phrase in (
                " risk ",
                " risks ",
                " risk factor ",
                " risk factors ",
            )
        ):
            aliases.extend(
                (
                    "risk factors",
                    "Item 1A",
                )
            )

        if any(
            phrase in normalized
            for phrase in (
                " artificial intelligence ",
                " ai ",
                " ai investment ",
                " ai investments ",
                " generative ai ",
            )
        ):
            aliases.extend(
                (
                    "artificial intelligence",
                    "AI",
                    "machine learning",
                )
            )

        if any(
            phrase in normalized
            for phrase in (
                " business strategy ",
                " strategic priority ",
                " strategic priorities ",
                " growth strategy ",
            )
        ):
            aliases.extend(
                (
                    "business strategy",
                    "strategic priorities",
                    "Item 1 Business",
                    "Item 7 management discussion",
                )
            )

        if any(
            phrase in normalized
            for phrase in (
                " compliance ",
                " regulatory ",
                " regulation ",
                " legal risk ",
                " legal risks ",
            )
        ):
            aliases.extend(
                (
                    "regulatory compliance",
                    "legal and regulatory risks",
                )
            )

        if any(
            phrase in normalized
            for phrase in (
                " cybersecurity ",
                " cyber security ",
                " cyber risk ",
                " cyber risks ",
            )
        ):
            aliases.extend(
                (
                    "cybersecurity",
                    "information security",
                    "cybersecurity risks",
                )
            )

        if any(
            phrase in normalized
            for phrase in (
                " supply chain ",
                " supplier risk ",
                " supplier risks ",
            )
        ):
            aliases.extend(
                (
                    "supply chain",
                    "suppliers",
                    "manufacturing risks",
                )
            )

        if any(
            phrase in normalized
            for phrase in (
                " competitive advantage ",
                " competitive advantages ",
                " competitive position ",
                " competition ",
            )
        ):
            aliases.extend(
                (
                    "competition",
                    "competitive position",
                    "competitive advantages",
                )
            )

        if any(
            phrase in normalized
            for phrase in (
                " acquisition ",
                " acquisitions ",
                " merger ",
                " mergers ",
                " m&a ",
            )
        ):
            aliases.extend(
                (
                    "acquisitions",
                    "business combinations",
                    "strategic rationale",
                )
            )

        return tuple(
            dict.fromkeys(aliases)
        )

    def _build_branch_query(
        self,
        processed_query: ProcessedQuery,
        ticker: str | None,
        fiscal_year: int | None,
    ) -> str:
        """Build a focused query for one ticker/year retrieval branch."""
        base_query = self._normalize_query_text(processed_query.search_query)
        if not base_query:
            raise RetrievalRouterValidationError(
                "Cannot build a branch from a blank search query."
            )

        topic_query = self._remove_company_aliases(
            base_query,
            processed_query.metadata.tickers,
        )
        topic_query = self._remove_query_years(topic_query)
        topic_query = re.sub(
            r"\b(?:compare|comparison|versus|vs\.?|between)\b",
            " ",
            topic_query,
            flags=re.IGNORECASE,
        )

        topic_query = re.sub(
            r"\b(?:reported|report|reported by)\b",
            " ",
            topic_query,
            flags=re.IGNORECASE,
        )

        topic_query = re.sub(
            r"\b(?:for|and|from|to)\b",
            
            " ",
            topic_query,
            flags=re.IGNORECASE,
        )
        topic_query = self._deduplicate_query_tokens(
            self._normalize_query_text(topic_query)
        )

        parts: list[str] = []
        if ticker:
            normalized_ticker = ticker.strip().upper()
            company_name = _COMPANY_NAME_BY_TICKER.get(normalized_ticker)
            if company_name:
                parts.append(company_name)
            parts.append(normalized_ticker)

        parts.extend(self._branch_topic_phrases(processed_query))
        if topic_query:
            parts.append(topic_query)
        if fiscal_year is not None:
            parts.append(f"fiscal year {fiscal_year}")

        normalized_parts: list[str] = []
        seen: set[str] = set()
        for part in parts:
            normalized_part = self._normalize_query_text(part)
            if not normalized_part:
                continue
            key = normalized_part.casefold()
            if key in seen:
                continue
            seen.add(key)
            normalized_parts.append(normalized_part)

        branch_query = " ".join(normalized_parts)
        if not branch_query:
            raise RetrievalRouterValidationError(
                "Constructed branch query cannot be blank."
            )

        logger.info("Built retrieval branch query: %s", branch_query)
        return branch_query

    def _execute_branch(
        self,
        *,
        branch: RetrievalBranch,
        position: int,
    ) -> list[RetrievalResult]:
        """Execute and filter one focused retrieval branch."""
        logger.info(
            "Executing branch %d: ticker=%s, "
            "fiscal_year=%s, query=%r.",
            position,
            branch.ticker,
            branch.fiscal_year,
            branch.search_query,
        )

        try:
            candidates = self._retriever.retrieve(
                branch.search_query,
                top_k=self._config.candidate_k,
                max_results=self._config.candidate_k,
                metadata_filter=branch.metadata_filter,
            )
        except Exception as exc:
            logger.exception(
                "Retrieval failed for branch %d.",
                position,
            )
            raise RetrievalRouterError(
                "Retrieval failed for branch "
                f"{position}."
            ) from exc

        self._validate_result_list(
            candidates,
            context=(
                "retriever output for branch "
                f"{position}"
            ),
        )

        try:
            filtered = (
                self._metadata_filter_engine.filter(
                    candidates,
                    branch.metadata_filter,
                )
            )
        except Exception as exc:
            logger.exception(
                "Metadata filtering failed for "
                "branch %d.",
                position,
            )
            raise RetrievalRouterError(
                "Metadata filtering failed for branch "
                f"{position}."
            ) from exc

        self._validate_result_list(
            filtered,
            context=(
                "metadata-filter output for branch "
                f"{position}"
            ),
        )

        logger.info(
            "Branch %d retained %d/%d candidate(s) "
            "after metadata filtering.",
            position,
            len(filtered),
            len(candidates),
        )

        rrf_scores = getattr(
            self._retriever,
            "_last_rrf_scores",
            {},
        )

        if not isinstance(rrf_scores, dict):
            rrf_scores = {}

        for rank, result in enumerate(
            filtered[:20],
            start=1,
        ):
            logger.debug(
                "Branch %d candidate %02d: "
                "chunk=%s, type=%s, score=%.6f, "
                "fusion=%.6f, content=%r.",
                position,
                rank,
                result.chunk.chunk_id,
                self._enum_value(
                    result.chunk.metadata.chunk_type
                ),
                result.score,
                float(
                    rrf_scores.get(
                        result.chunk.chunk_id,
                        0.0,
                    )
                ),
                result.chunk.content[:180],
            )

        return self._sort_results(filtered)

    
    @classmethod
    def _structured_metric_label(cls, result: RetrievalResult) -> str | None:
        from utils.financial_metrics import structured_metric_label
        return structured_metric_label(result.chunk.content or "")



    @classmethod
    def _requested_metric_family(cls, processed_query: ProcessedQuery) -> str | None:
        """Compatibility interface backed by the authoritative query ontology."""
        families = requested_metric_families(processed_query.original_query)
        return families[0] if families else None



    @classmethod
    def _is_exact_structured_metric(cls, *, processed_query: ProcessedQuery, result: RetrievalResult) -> bool:
        families = requested_metric_families(processed_query.original_query)
        label = cls._structured_metric_label(result)
        return bool(label and any(match_financial_metric(f, result.chunk.content, structured_label=label).satisfies_numerical_requirement for f in families))


    
    @classmethod
    def _is_conflicting_structured_metric(cls, *, processed_query: ProcessedQuery, result: RetrievalResult) -> bool:
        families = requested_metric_families(processed_query.original_query)
        label = cls._structured_metric_label(result)
        return bool(label and families and all(match_financial_metric(f, result.chunk.content, structured_label=label).status == MetricMatchStatus.CONFLICTING for f in families))



    @staticmethod
    def _direct_financial_priority(
        result: RetrievalResult,
    ) -> int:
        """Return deterministic evidence-type priority for metric reservation."""
        priorities = {
            ChunkType.FINANCIAL: 5,
            ChunkType.TABLE_ROW: 4,
            ChunkType.TABLE_FULL: 3,
            ChunkType.TABLE_OVERVIEW: 2,
            ChunkType.NARRATIVE: 1,
            ChunkType.SUMMARY: 1,
        }

        return priorities.get(
            result.chunk.metadata.chunk_type,
            0,
        )


    def _reservation_sort_key(
        self,
        *,
        profile: EvidenceProfile,
        processed_query: ProcessedQuery,
    ) -> tuple[
        float,
        float,
        int,
        float,
        float,
        float,
        str,
        str,
    ]:
        """Return deterministic priority for branch-level evidence reservation."""
        exact_structured_metric = (
            self._is_exact_structured_metric(
                processed_query=processed_query,
                result=profile.result,
            )
        )

        return (
            1.0 if exact_structured_metric else 0.0,
            profile.metric_match,
            self._direct_financial_priority(
                profile.result
            ),
            profile.evidence_quality,
            profile.section_preference,
            profile.relevance,
            profile.result.chunk.chunk_id,
            profile.result.embedding_id,
        )

    @staticmethod
    def _reserve_additional_metric_evidence(
        *,
        processed_query: ProcessedQuery,
        profiles: list[EvidenceProfile],
        already_reserved: list[EvidenceProfile],
        requested_years: tuple[int, ...],
        limit: int,
    ) -> list[EvidenceProfile]:
        """
        Append exact evidence for additional explicitly requested metrics.

        Existing ticker-year reservation remains authoritative. This method
        activates only when the query explicitly requests multiple controlled
        financial metrics.
        """
        if len(already_reserved) >= limit:
            return already_reserved

        metric_families = requested_metric_families(
            processed_query.search_query
        )

        if len(metric_families) <= 1:
            return already_reserved

        requested_tickers = {
            ticker.strip().upper()
            for ticker in processed_query.metadata.tickers
            if ticker
        }

        requested_year_set = {
            int(year)
            for year in requested_years
        }

        if not requested_tickers or not requested_year_set:
            return already_reserved

        selected = list(already_reserved)

        selected_chunks = {
            profile.result.chunk.chunk_id
            for profile in selected
        }

        selected_embeddings = {
            profile.result.embedding_id
            for profile in selected
        }

        for ticker in sorted(requested_tickers):
            for fiscal_year in sorted(
                requested_year_set
            ):
                for metric_family in metric_families:
                    # The normal ticker-year reservation may already
                    # satisfy this metric target. Do not add a duplicate.
                    target_already_covered = any(
                        (
                            str(
                                profile
                                .result
                                .chunk
                                .metadata
                                .ticker
                            ).strip().upper()
                            == ticker
                            and (
                                profile
                                .result
                                .chunk
                                .metadata
                                .fiscal_year
                                == fiscal_year
                            )
                            and metric_family_match(
                                metric_family,
                                " ".join(
                                    part
                                    for part in (
                                        profile
                                        .result
                                        .chunk
                                        .title,
                                        profile
                                        .result
                                        .chunk
                                        .content,
                                    )
                                    if part
                                ),
                            )
                            >= 0.90
                        )
                        for profile in selected
                    )

                    if target_already_covered:
                        continue

                    candidates = [
                        profile
                        for profile in profiles
                        if (
                            str(
                                profile
                                .result
                                .chunk
                                .metadata
                                .ticker
                            ).strip().upper()
                            == ticker
                            and (
                                profile
                                .result
                                .chunk
                                .metadata
                                .fiscal_year
                                == fiscal_year
                            )
                            and (
                                profile
                                .result
                                .chunk
                                .chunk_id
                                not in selected_chunks
                            )
                            and (
                                profile
                                .result
                                .embedding_id
                                not in selected_embeddings
                            )
                            and metric_family_match(
                                metric_family,
                                " ".join(
                                    part
                                    for part in (
                                        profile
                                        .result
                                        .chunk
                                        .title,
                                        profile
                                        .result
                                        .chunk
                                        .content,
                                    )
                                    if part
                                ),
                            )
                            >= 0.90
                        )
                    ]

                    if not candidates:
                        logger.info(
                            "No exact additional metric evidence: "
                            "ticker=%s, fiscal_year=%s, metric=%s.",
                            ticker,
                            fiscal_year,
                            metric_family,
                        )
                        continue

                    winner = max(
                        candidates,
                        key=lambda profile: (
                            metric_family_match(
                                metric_family,
                                " ".join(
                                    part
                                    for part in (
                                        profile
                                        .result
                                        .chunk
                                        .title,
                                        profile
                                        .result
                                        .chunk
                                        .content,
                                    )
                                    if part
                                ),
                            ),
                            profile.evidence_quality,
                            profile.section_preference,
                            profile.relevance,
                            profile.result.chunk.chunk_id,
                            profile.result.embedding_id,
                        ),
                    )

                    selected.append(winner)

                    selected_chunks.add(
                        winner.result.chunk.chunk_id
                    )

                    selected_embeddings.add(
                        winner.result.embedding_id
                    )

                    logger.info(
                        "Reserved additional metric evidence: "
                        "ticker=%s, fiscal_year=%s, metric=%s, "
                        "chunk=%s.",
                        ticker,
                        fiscal_year,
                        metric_family,
                        winner.result.chunk.chunk_id,
                    )

                    if len(selected) >= limit:
                        return selected

        return selected

    def _reserve_discovery_company_evidence(
        self,
        *,
        profiles: list[EvidenceProfile],
        processed_query: ProcessedQuery,
        router_limit: int,
    ) -> list[EvidenceProfile]:
        """Reserve the strongest available evidence once for each indexed company."""
        if not profiles or router_limit <= 0:
            return []

        if self._company_registry is not None:
            tickers = sorted(
                self._normalize_token(value).upper()
                for value in self._company_registry.tickers
            )
        else:
            tickers = sorted({
                str(profile.result.chunk.metadata.ticker or "").strip().upper()
                for profile in profiles
                if profile.result.chunk.metadata.ticker
            })

        reserved: list[EvidenceProfile] = []
        for ticker in tickers:
            candidates = [
                profile for profile in profiles
                if str(profile.result.chunk.metadata.ticker or "").strip().upper() == ticker
            ]
            if not candidates:
                logger.warning(
                    "Entity-discovery router has no retrieved candidate for ticker=%s.",
                    ticker,
                )
                continue

            winner = max(
                candidates,
                key=lambda profile: self._reservation_sort_key(
                    profile=profile,
                    processed_query=processed_query,
                ),
            )
            reserved.append(winner)
            logger.info(
                "Reserved entity-discovery company evidence: ticker=%s, chunk=%s, score=%.4f.",
                ticker, winner.result.chunk.chunk_id, winner.result.score,
            )
            if len(reserved) >= router_limit:
                break

        represented = {
            str(item.result.chunk.metadata.ticker or "").strip().upper()
            for item in reserved
        }
        missing = set(tickers) - represented
        if missing:
            logger.warning(
                "Entity-discovery router company coverage incomplete: "
                "represented=%d/%d, missing=%s.",
                len(represented), len(tickers), sorted(missing),
            )
        else:
            logger.info(
                "Entity-discovery router reserved company coverage for all %d indexed companies.",
                len(tickers),
            )
        return reserved

    def _reserve_branch_metric_evidence(
        self,
        *,
        profiles: list[EvidenceProfile],
        processed_query: ProcessedQuery,
        router_limit: int,
    ) -> list[EvidenceProfile]:
        """
        Reserve the strongest metric-aligned result per available ticker/year.

        Exact structured financial metrics receive first priority. When an
        exact structured record is unavailable, strong unstructured metric
        evidence is preferred before related or generic branch evidence.
        """
        if not profiles or router_limit <= 0:
            return []

        requested_tickers = tuple(
            processed_query.metadata.tickers
        )

        requested_years = self._resolve_years(
            processed_query
        )

        if not requested_tickers:
            requested_tickers = tuple(
                dict.fromkeys(
                    str(
                        profile.result.chunk.metadata.ticker
                    )
                    for profile in profiles
                    if profile.result.chunk.metadata.ticker
                )
            )

        if not requested_years:
            requested_years = tuple(
                dict.fromkeys(
                    int(
                        profile.result.chunk.metadata.fiscal_year
                    )
                    for profile in profiles
                    if (
                        profile.result.chunk.metadata.fiscal_year
                        is not None
                    )
                )
            )

        reserved: list[EvidenceProfile] = []
        reserved_chunk_ids: set[str] = set()
        reserved_embedding_ids: set[str] = set()

        for ticker in requested_tickers:
            normalized_ticker = (
                ticker.strip().upper()
            )

            for fiscal_year in requested_years:
                matching = [
                    profile
                    for profile in profiles
                    if (
                        str(
                            profile.result.chunk.metadata.ticker
                        ).strip().upper()
                        == normalized_ticker
                        and
                        profile.result.chunk.metadata.fiscal_year
                        == fiscal_year
                    )
                ]

                if not matching:
                    logger.debug(
                        "No router reservation candidate for "
                        "ticker=%s, fiscal_year=%s.",
                        normalized_ticker,
                        fiscal_year,
                    )
                    continue

                exact_matching = [
                    profile
                    for profile in matching
                    if self._is_exact_structured_metric(
                        processed_query=processed_query,
                        result=profile.result,
                    )
                ]

                non_conflicting_matching = [
                    profile
                    for profile in matching
                    if not self._is_conflicting_structured_metric(
                        processed_query=processed_query,
                        result=profile.result,
                    )
                ]

                strong_metric_matching = [
                    profile
                    for profile in non_conflicting_matching
                    if profile.metric_match >= 0.74
                ]

                related_metric_matching = [
                    profile
                    for profile in non_conflicting_matching
                    if profile.metric_match >= 0.50
                ]

                if exact_matching:
                    candidate_pool = exact_matching
                    reservation_level = "exact_structured"
                elif strong_metric_matching:
                    candidate_pool = strong_metric_matching
                    reservation_level = "strong_unstructured"
                elif related_metric_matching:
                    candidate_pool = related_metric_matching
                    reservation_level = "related"
                elif non_conflicting_matching:
                    qualified_fallbacks = [
                        profile
                        for profile in non_conflicting_matching
                        if self._is_intent_qualified_fallback(
                            processed_query=processed_query,
                            profile=profile,
                        )
                    ]

                    if not qualified_fallbacks:
                        logger.warning(
                            "No topic-qualified router fallback evidence "
                            "for ticker=%s, fiscal_year=%s, intent=%s.",
                            normalized_ticker,
                            fiscal_year,
                            processed_query.intent.value,
                        )
                        continue

                    candidate_pool = qualified_fallbacks
                    reservation_level = (
                        "topic_qualified_fallback"
                    )
                else:
                    logger.warning(
                        "All router reservation candidates conflict "
                        "with the requested metric for ticker=%s, "
                        "fiscal_year=%s.",
                        normalized_ticker,
                        fiscal_year,
                    )
                    continue

                winner = max(
                    candidate_pool,
                    key=lambda profile: self._reservation_sort_key(
                        profile=profile,
                        processed_query=processed_query,
                    ),
                )

                chunk_id = (
                    winner.result.chunk.chunk_id
                )

                embedding_id = (
                    winner.result.embedding_id
                )

                if (
                    chunk_id in reserved_chunk_ids
                    or embedding_id in reserved_embedding_ids
                ):
                    continue

                reserved.append(
                    winner
                )

                reserved_chunk_ids.add(
                    chunk_id
                )

                reserved_embedding_ids.add(
                    embedding_id
                )

                logger.info(
                    "Reserved branch evidence: "
                    "ticker=%s, fiscal_year=%s, "
                    "chunk=%s, structured_metric=%r, "
                    "exact_metric=%s, metric_match=%.3f, "
                    "reservation_level=%s, type=%s.",
                    normalized_ticker,
                    fiscal_year,
                    chunk_id,
                    self._structured_metric_label(
                        winner.result
                    ),
                    self._is_exact_structured_metric(
                        processed_query=processed_query,
                        result=winner.result,
                    ),
                    winner.metric_match,
                    reservation_level,
                    winner.evidence_type,
                )

                if len(reserved) >= router_limit:
                    logger.warning(
                        "Router reservation count reached "
                        "router limit=%d.",
                        router_limit,
                    )
                    return reserved

        return reserved

    @staticmethod
    def _candidate_text(
        result: RetrievalResult,
    ) -> str:
        """Return candidate title and content for topic qualification."""
        return " ".join(
            part
            for part in (
                result.chunk.title,
                result.chunk.content,
            )
            if part
        )

    def _is_intent_qualified_fallback(
        self,
        *,
        processed_query: ProcessedQuery,
        profile: EvidenceProfile,
    ) -> bool:
        """
        Return whether a generic fallback is relevant to the query intent.

        This prevents an unrelated financial record from being reserved
        merely because its ticker and fiscal year match the branch.
        """
        if (
            processed_query.intent
            != QueryIntent.WORKING_CAPITAL
        ):
            return True

        structured_label = (
            self._structured_metric_label(
                profile.result
            )
        )

        if structured_label in {
            "other current and non-current assets",
            "other current and noncurrent assets",
        }:
            return False

        candidate_text = self._candidate_text(
            profile.result
        )

        return any(
            self._contains_phrase(
                candidate_text,
                term,
            )
            for term in working_capital_query_terms()
        )

    def _allocate_results(
        self,
        branch_results: list[list[RetrievalResult]],
        processed_query: ProcessedQuery,
    ) -> list[RetrievalResult]:
        """
        Globally deduplicate and greedily maximize evidence utility.

        The router retains up to config.top_k candidates. The reranker
        later trims that pool to config.max_results.
        """
        flattened = [
            result
            for branch in branch_results
            for result in branch
        ]

        logger.debug(
            "Evidence allocation received %d candidates "
            "from %d branches.",
            len(flattened),
            len(branch_results),
        )

        if not flattened:
            return []

        unique: list[RetrievalResult] = []
        seen_chunks: set[str] = set()
        seen_embeddings: set[str] = set()

        for result in self._sort_results(flattened):
            chunk_id = result.chunk.chunk_id
            embedding_id = result.embedding_id

            if (
                chunk_id in seen_chunks
                or embedding_id in seen_embeddings
            ):
                logger.debug(
                    "Deduplicated chunk=%s, embedding=%s.",
                    chunk_id,
                    embedding_id,
                )
                continue

            unique.append(result)
            seen_chunks.add(chunk_id)
            seen_embeddings.add(embedding_id)

        profiles = [
            self._build_evidence_profile(
                result=result,
                processed_query=processed_query,
                population=unique,
            )
            for result in unique
        ]

        is_discovery = _is_entity_discovery_query(processed_query)
        if is_discovery and self._company_registry is not None:
            requested_entities = frozenset(
                self._normalize_token(value)
                for value in self._company_registry.tickers
                if value
            )
        else:
            requested_entities = frozenset(
                self._normalize_token(value)
                for value in processed_query.metadata.tickers
                if value
            )

        requested_years = frozenset(
            self._resolve_years(processed_query)
        )

        logger.debug(
            "Allocation has %d unique candidate(s), "
            "requested_entities=%s, requested_years=%s.",
            len(profiles),
            sorted(requested_entities),
            sorted(requested_years),
        )

        for profile in profiles:
            logger.debug(
                "Candidate profile: chunk=%s, "
                "relevance=%.3f, query=%.3f, "
                "metric=%.3f, intent=%.3f, "
                "section=%.3f, entities=%s, "
                "years=%s, type=%s, quality=%.3f.",
                profile.result.chunk.chunk_id,
                profile.relevance,
                profile.query_alignment,
                profile.metric_match,
                profile.intent_preference,
                profile.section_preference,
                sorted(profile.entities),
                sorted(profile.years),
                profile.evidence_type,
                profile.evidence_quality,
            )

        router_limit = min(
            self._config.top_k,
            len(profiles),
        )

        # Corpus-wide discovery has a different first priority from ordinary
        # ticker/year questions: reserve one strong candidate per indexed
        # company before spending slots on additional years or metrics.
        if is_discovery:
            selected = self._reserve_discovery_company_evidence(
                profiles=profiles,
                processed_query=processed_query,
                router_limit=router_limit,
            )
            discovery_reserved = {
                (item.result.chunk.chunk_id, item.result.embedding_id)
                for item in selected
            }
            metric_reserved = self._reserve_branch_metric_evidence(
                profiles=profiles,
                processed_query=processed_query,
                router_limit=router_limit,
            )
            for item in metric_reserved:
                identity = (item.result.chunk.chunk_id, item.result.embedding_id)
                if identity not in discovery_reserved and len(selected) < router_limit:
                    selected.append(item)
                    discovery_reserved.add(identity)
        else:
            selected = self._reserve_branch_metric_evidence(
                profiles=profiles,
                processed_query=processed_query,
                router_limit=router_limit,
            )

        selected = self._reserve_additional_metric_evidence(
            processed_query=processed_query,
            profiles=profiles,
            already_reserved=selected,
            requested_years=tuple(
                sorted(requested_years)
            ),
            limit=router_limit,
        )

        selected_chunk_ids = {
            profile.result.chunk.chunk_id
            for profile in selected
        }

        selected_embedding_ids = {
            profile.result.embedding_id
            for profile in selected
        }

        remaining = [
            profile
            for profile in profiles
            if (
                profile.result.chunk.chunk_id
                not in selected_chunk_ids
                and profile.result.embedding_id
                not in selected_embedding_ids
            )
        ]

        covered_entities: set[str] = set()
        covered_years: set[int] = set()
        type_counts: Counter[str] = Counter()

        for reserved_profile in selected:
            covered_entities.update(
                reserved_profile.entities
                & requested_entities
            )

            covered_years.update(
                reserved_profile.years
                & requested_years
            )

            type_counts[
                reserved_profile.evidence_type
            ] += 1

        logger.info(
            "Router pre-allocation reserved %d "
            "branch evidence item(s); "
            "entity coverage=%s; "
            "temporal coverage=%s.",
            len(selected),
            sorted(covered_entities),
            sorted(covered_years),
        )

        while (
            remaining
            and len(selected) < router_limit
        ):
            scored: list[
                tuple[
                    float,
                    EvidenceProfile,
                    dict[str, float],
                ]
            ] = []

            for profile in remaining:
                utility, signals = self._marginal_utility(
                    profile=profile,
                    selected=selected,
                    requested_entities=requested_entities,
                    requested_years=requested_years,
                    covered_entities=covered_entities,
                    covered_years=covered_years,
                    type_counts=type_counts,
                )

                scored.append(
                    (
                        utility,
                        profile,
                        signals,
                    )
                )

            utility, winner, signals = max(
                scored,
                key=lambda item: (
                    item[0],
                    item[1].metric_match,
                    item[1].section_preference,
                    item[1].intent_preference,
                    item[1].relevance,
                    item[1].query_alignment,
                    item[1].result.chunk.chunk_id,
                    item[1].result.embedding_id,
                ),
            )

            selected.append(winner)
            remaining.remove(winner)

            covered_entities.update(
                winner.entities
                & requested_entities
            )

            covered_years.update(
                winner.years
                & requested_years
            )

            type_counts[winner.evidence_type] += 1

            logger.debug(
                "Selected chunk=%s, utility=%.4f, "
                "signals=%s, entity_coverage=%s, "
                "year_coverage=%s.",
                winner.result.chunk.chunk_id,
                utility,
                signals,
                sorted(covered_entities),
                sorted(covered_years),
            )

        results = [
            profile.result
            for profile in selected
        ]

        logger.info(
            "Evidence allocation selected %d/%d unique "
            "candidate(s); entity coverage=%s; "
            "temporal coverage=%s; evidence types=%s.",
            len(results),
            len(unique),
            sorted(covered_entities),
            sorted(covered_years),
            dict(type_counts),
        )

        for rank, result in enumerate(
            results,
            start=1,
        ):
            logger.debug(
                "Allocated %02d: chunk=%s, year=%s, "
                "type=%s, score=%.6f.",
                rank,
                result.chunk.chunk_id,
                result.chunk.metadata.fiscal_year,
                self._enum_value(
                    result.chunk.metadata.chunk_type
                ),
                result.score,
            )

        return results

    def _build_evidence_profile(
        self,
        result: RetrievalResult,
        processed_query: ProcessedQuery,
        population: list[RetrievalResult],
    ) -> EvidenceProfile:
        """Build query-specific evidence allocation signals."""
        content = result.chunk.content or ""
        title = result.chunk.title or ""
        metadata = result.chunk.metadata
        metadata_text = self._safe_model_text(
            metadata
        )

        candidate_text = " ".join(
            part
            for part in (
                title,
                content,
                metadata_text,
            )
            if part
        )

        candidate_tokens = self._meaningful_tokens(
            candidate_text
        )

        query_tokens = self._meaningful_tokens(
            processed_query.search_query
        )

        query_alignment = self._overlap(
            query_tokens,
            candidate_tokens,
        )

        metric_match = self._metric_match(
            processed_query=processed_query,
            candidate_text=candidate_text,
        )

        if _is_entity_discovery_query(processed_query) and self._company_registry is not None:
            requested_entities = {
                self._normalize_token(value)
                for value in self._company_registry.tickers
                if value
            }
        else:
            requested_entities = {
                self._normalize_token(value)
                for value in processed_query.metadata.tickers
                if value
            }

        metadata_ticker = self._normalize_token(
            getattr(metadata, "ticker", "")
        )

        entities: set[str] = set()

        if metadata_ticker in requested_entities:
            entities.add(metadata_ticker)

        searchable = (
            " "
            + candidate_text.casefold()
            + " "
        )

        for entity in requested_entities:
            if entity in entities:
                continue

            if re.search(
                rf"(?<![a-z0-9])"
                rf"\$?{re.escape(entity)}"
                rf"(?![a-z0-9])",
                searchable,
            ):
                entities.add(entity)

        years = {
            int(value)
            for value in _YEAR_RE.findall(
                candidate_text
            )
        }

        fiscal_year = getattr(
            metadata,
            "fiscal_year",
            None,
        )

        if (
            isinstance(fiscal_year, int)
            and not isinstance(
                fiscal_year,
                bool,
            )
        ):
            years.add(fiscal_year)

        evidence_type = self._enum_value(
            metadata.chunk_type
        )

        relevance = self._normalized_relevance(
            result,
            population,
        )

        evidence_quality = self._evidence_quality(
            content=content,
            metadata_text=metadata_text,
            query_tokens=query_tokens,
            candidate_tokens=candidate_tokens,
            evidence_type=evidence_type,
        )

        intent_preference = (
            self._intent_evidence_preference(
                processed_query=processed_query,
                result=result,
            )
        )

        section_preference = self._section_preference(
            processed_query=processed_query,
            result=result,
        )

        return EvidenceProfile(
            result=result,
            relevance=relevance,
            query_alignment=query_alignment,
            metric_match=metric_match,
            entities=frozenset(entities),
            years=frozenset(years),
            evidence_type=evidence_type,
            evidence_quality=evidence_quality,
            intent_preference=intent_preference,
            section_preference=section_preference,
            tokens=candidate_tokens,
        )

    @classmethod
    def _metric_match(cls, *, processed_query: ProcessedQuery, candidate_text: str) -> float:
        """Aggregate metric alignment without allowing related evidence to satisfy exact coverage."""
        families = requested_metric_families(processed_query.original_query)
        if not families:
            return 0.0
        return sum(match_financial_metric(f, candidate_text).score for f in families) / len(families)



    def _intent_evidence_preference(
        self,
        *,
        processed_query: ProcessedQuery,
        result: RetrievalResult,
    ) -> float:
        """Prefer evidence types suitable for the query intent."""
        intent = processed_query.intent
        chunk_type = result.chunk.metadata.chunk_type

        narrative_intents = {
            QueryIntent.RISK,
            QueryIntent.BUSINESS_STRATEGY,
            QueryIntent.AI_AND_TECHNOLOGY,
            QueryIntent.COMPETITIVE_POSITION,
            QueryIntent.GOVERNANCE_AND_COMPENSATION,
            QueryIntent.M_AND_A,
            QueryIntent.INSIDER_TRADING,
        }

        financial_intents = {
            QueryIntent.FINANCIAL_PERFORMANCE,
            QueryIntent.REVENUE_AND_GROWTH,
            QueryIntent.COST_AND_INVESTMENT,
            QueryIntent.WORKING_CAPITAL,
        }

        if intent in narrative_intents:
            preferences = {
                ChunkType.NARRATIVE: 1.00,
                ChunkType.SUMMARY: 0.95,
                ChunkType.CROSS_REFERENCE: 0.70,
                ChunkType.TABLE_OVERVIEW: 0.45,
                ChunkType.TABLE_FULL: 0.40,
                ChunkType.TABLE_ROW: 0.25,
                ChunkType.FINANCIAL: 0.20,
            }

            return preferences.get(
                chunk_type,
                0.30,
            )

        if intent in financial_intents:
            preferences = {
                ChunkType.FINANCIAL: 1.00,
                ChunkType.TABLE_ROW: 0.90,
                ChunkType.TABLE_FULL: 0.80,
                ChunkType.TABLE_OVERVIEW: 0.75,
                ChunkType.NARRATIVE: 0.70,
                ChunkType.SUMMARY: 0.65,
                ChunkType.CROSS_REFERENCE: 0.45,
            }

            return preferences.get(
                chunk_type,
                0.50,
            )

        return 0.50

    def _section_preference(
        self,
        *,
        processed_query: ProcessedQuery,
        result: RetrievalResult,
    ) -> float:
        """Score likely filing sections for the interpreted query intent."""
        intent = processed_query.intent
        metadata = result.chunk.metadata

        section_text = " ".join(
            part
            for part in (
                getattr(
                    metadata,
                    "section_key",
                    None,
                ),
                getattr(
                    metadata,
                    "section_name",
                    None,
                ),
                getattr(
                    metadata,
                    "subsection",
                    None,
                ),
            )
            if isinstance(part, str)
            and part.strip()
        ).casefold()

        if intent == QueryIntent.RISK:
            if any(
                phrase in section_text
                for phrase in (
                    "item 1a",
                    "risk factor",
                )
            ):
                return 1.0

            return 0.20

        if intent in {
            QueryIntent.BUSINESS_STRATEGY,
            QueryIntent.COMPETITIVE_POSITION,
            QueryIntent.AI_AND_TECHNOLOGY,
        }:
            if any(
                phrase in section_text
                for phrase in (
                    "item 1",
                    "business",
                    "item 7",
                    "management discussion",
                )
            ):
                return 1.0

            return 0.35

        if intent in {
            QueryIntent.FINANCIAL_PERFORMANCE,
            QueryIntent.REVENUE_AND_GROWTH,
            QueryIntent.COST_AND_INVESTMENT,
            QueryIntent.WORKING_CAPITAL,
        }:
            if any(
                phrase in section_text
                for phrase in (
                    "item 7",
                    "item 8",
                    "management discussion",
                    "financial statement",
                    "notes",
                )
            ):
                return 1.0

            return 0.40

        if intent in {
            QueryIntent.GOVERNANCE_AND_COMPENSATION,
            QueryIntent.INSIDER_TRADING,
        }:
            if any(
                phrase in section_text
                for phrase in (
                    "item 10",
                    "item 11",
                    "item 12",
                    "directors",
                    "executive officers",
                    "compensation",
                    "security ownership",
                )
            ):
                return 1.0

            return 0.30

        if intent == QueryIntent.M_AND_A:
            if any(
                phrase in section_text
                for phrase in (
                    "business combinations",
                    "acquisition",
                    "acquisitions",
                    "item 1",
                    "item 7",
                    "notes",
                )
            ):
                return 1.0

            return 0.35

        return 0.50

    def _marginal_utility(
        self,
        *,
        profile: EvidenceProfile,
        selected: list[EvidenceProfile],
        requested_entities: frozenset[str],
        requested_years: frozenset[int],
        covered_entities: set[str],
        covered_years: set[int],
        type_counts: Counter[str],
    ) -> tuple[float, dict[str, float]]:
        """Calculate marginal set-level allocation utility."""
        entity_gain = self._coverage_gain(
            profile.entities,
            requested_entities,
            covered_entities,
        )

        temporal_gain = self._coverage_gain(
            profile.years,
            requested_years,
            covered_years,
        )

        max_similarity = max(
            (
                self._jaccard(
                    profile.tokens,
                    item.tokens,
                )
                for item in selected
            ),
            default=0.0,
        )

        information_gain = 1.0 - max_similarity

        type_novelty = 1.0 / (
            1.0
            + type_counts[profile.evidence_type]
        )

        diversity_gain = (
            information_gain
            + type_novelty
        ) / 2.0

        redundancy = max_similarity
        config = self._config

        base_utility = (
            config.relevance_weight
            * profile.relevance
            + config.query_alignment_weight
            * profile.query_alignment
            + config.entity_coverage_weight
            * entity_gain
            + config.temporal_coverage_weight
            * temporal_gain
            + config.evidence_quality_weight
            * profile.evidence_quality
            + config.diversity_weight
            * diversity_gain
            - config.redundancy_penalty_weight
            * redundancy
        )

        metric_boost = 0.0

        if profile.metric_match >= 0.99:
            metric_boost = 0.60
        elif profile.metric_match >= 0.74:
            metric_boost = 0.30
        elif profile.metric_match >= 0.24:
            metric_boost = 0.05

        intent_boost = (
            0.12
            * profile.intent_preference
        )

        section_boost = (
            0.10
            * profile.section_preference
        )

        utility = (
            base_utility
            + metric_boost
            + intent_boost
            + section_boost
        )

        signals = {
            "relevance": profile.relevance,
            "query_alignment": (
                profile.query_alignment
            ),
            "metric_match": profile.metric_match,
            "metric_boost": metric_boost,
            "intent_preference": (
                profile.intent_preference
            ),
            "intent_boost": intent_boost,
            "section_preference": (
                profile.section_preference
            ),
            "section_boost": section_boost,
            "entity_gain": entity_gain,
            "temporal_gain": temporal_gain,
            "evidence_quality": (
                profile.evidence_quality
            ),
            "diversity_gain": diversity_gain,
            "redundancy": redundancy,
        }

        return utility, {
            key: round(value, 4)
            for key, value in signals.items()
        }

    @staticmethod
    def _coverage_gain(
        candidate_values: frozenset[Any],
        requested_values: frozenset[Any],
        covered_values: set[Any],
    ) -> float:
        if not requested_values:
            return 0.0

        newly_covered = (
            candidate_values
            & requested_values
        ) - covered_values

        return (
            len(newly_covered)
            / len(requested_values)
        )

    @staticmethod
    def _evidence_quality(
        *,
        content: str,
        metadata_text: str,
        query_tokens: frozenset[str],
        candidate_tokens: frozenset[str],
        evidence_type: str,
    ) -> float:
        """Estimate evidence usefulness without making it a hard filter."""
        normalized_content = (
            " ".join(content.split()).strip()
        )

        if not normalized_content:
            return 0.0

        length_signal = min(
            1.0,
            len(candidate_tokens)
            / max(
                1,
                len(query_tokens) * 8,
            ),
        )

        metadata_signal = (
            1.0
            if metadata_text.strip()
            else 0.0
        )

        numeric_signal = min(
            1.0,
            len(
                re.findall(
                    r"(?<!\w)[-+]?\$?\d",
                    normalized_content,
                )
            )
            / 8.0,
        )

        information_signal = 1.0

        words = re.findall(
            r"[A-Za-z0-9]+",
            normalized_content,
        )

        if len(words) < 8:
            information_signal = 0.20
        elif (
            normalized_content.endswith(":")
            and len(words) < 15
        ):
            information_signal = 0.30
        elif len(words) < 20:
            information_signal = 0.65

        is_financial_type = evidence_type in {
            ChunkType.FINANCIAL.value,
            ChunkType.TABLE_ROW.value,
            ChunkType.TABLE_FULL.value,
            ChunkType.TABLE_OVERVIEW.value,
        }

        if is_financial_type:
            return (
                0.30 * length_signal
                + 0.20 * metadata_signal
                + 0.25 * numeric_signal
                + 0.25 * information_signal
            )

        return (
            0.45 * length_signal
            + 0.25 * metadata_signal
            + 0.05 * numeric_signal
            + 0.25 * information_signal
        )

    @staticmethod
    def _normalized_relevance(
        result: RetrievalResult,
        population: list[RetrievalResult],
    ) -> float:
        scores = [
            item.score
            for item in population
        ]

        low = min(scores)
        high = max(scores)

        if math.isclose(
            low,
            high,
        ):
            return 1.0

        return (
            result.score - low
        ) / (
            high - low
        )

    @staticmethod
    def _safe_model_text(
        value: Any,
    ) -> str:
        if hasattr(value, "model_dump"):
            try:
                value = value.model_dump(
                    mode="json"
                )
            except (
                TypeError,
                ValueError,
            ):
                value = value.model_dump()

        return str(value)

    @staticmethod
    def _normalize_query_text(
        value: str,
    ) -> str:
        return " ".join(value.split()).strip()

    @staticmethod
    def _normalize_token(
        value: Any,
    ) -> str:
        return str(value).casefold().strip()

    @staticmethod
    def _enum_value(
        value: Any,
    ) -> str:
        raw = getattr(
            value,
            "value",
            value,
        )

        return (
            ""
            if raw is None
            else str(raw)
        )

    @staticmethod
    def _tokens(
        text: str,
    ) -> frozenset[str]:
        return frozenset(
            token.casefold()
            for token in _TOKEN_RE.findall(text)
        )

    @classmethod
    def _meaningful_tokens(
        cls,
        text: str,
    ) -> frozenset[str]:
        return frozenset(
            token
            for token in cls._tokens(text)
            if (
                token not in _STOP_WORDS
                and len(token) > 1
            )
        )

    @staticmethod
    def _overlap(
        query: frozenset[str],
        candidate: frozenset[str],
    ) -> float:
        if not query:
            return 0.0

        return len(
            query & candidate
        ) / len(query)

    @staticmethod
    def _jaccard(
        left: frozenset[str],
        right: frozenset[str],
    ) -> float:
        union = left | right

        if not union:
            return 0.0

        return len(
            left & right
        ) / len(union)

    @staticmethod
    def _contains_standalone_term(
        text: str,
        term: str,
    ) -> bool:
        if not term:
            return False

        return (
            re.search(
                rf"(?<![A-Za-z0-9])"
                rf"{re.escape(term)}"
                rf"(?![A-Za-z0-9])",
                text,
                flags=re.IGNORECASE,
            )
            is not None
        )

    @staticmethod
    def _contains_phrase(
        text: str,
        phrase: str,
    ) -> bool:
        normalized_text = (
            " ".join(text.casefold().split())
        )

        normalized_phrase = (
            " ".join(phrase.casefold().split())
        )

        if not normalized_phrase:
            return False

        return (
            re.search(
                rf"(?<![a-z0-9])"
                rf"{re.escape(normalized_phrase)}"
                rf"(?![a-z0-9])",
                normalized_text,
            )
            is not None
        )

    @staticmethod
    def _sort_results(
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        return sorted(
            results,
            key=lambda result: (
                -result.score,
                -result.distance,
                result.chunk.chunk_id,
                result.embedding_id,
            ),
        )

    @staticmethod
    def _rebuild_ranks(
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        ranked: list[RetrievalResult] = []

        for rank, result in enumerate(
            results,
            start=1,
        ):
            try:
                updated = result.model_copy(
                    update={
                        "rank": rank,
                    }
                )

                ranked.append(
                    RetrievalResult.model_validate(
                        updated
                    )
                )
            except ValidationError as exc:
                raise RetrievalRouterError(
                    "Failed to assign final retrieval "
                    f"rank {rank}."
                ) from exc

        return ranked

    def _validate_branches(
        self,
        branches: tuple[RetrievalBranch, ...],
    ) -> None:
        if not branches:
            raise RetrievalRouterValidationError(
                "Retrieval routing requires at "
                "least one branch."
            )

        if (
            len(branches)
            > self._config.max_branches
        ):
            raise RetrievalRouterValidationError(
                "Retrieval branch count exceeds "
                "max_branches."
            )

        for position, branch in enumerate(
            branches,
            start=1,
        ):
            if not isinstance(
                branch,
                RetrievalBranch,
            ):
                raise RetrievalRouterValidationError(
                    f"Branch {position} is not a "
                    "RetrievalBranch."
                )

            if not branch.search_query.strip():
                raise RetrievalRouterValidationError(
                    f"Branch {position} search query "
                    "is blank."
                )

    @staticmethod
    def _validate_processed_query(
        processed_query: ProcessedQuery,
    ) -> None:
        if not isinstance(
            processed_query,
            ProcessedQuery,
        ):
            raise RetrievalRouterValidationError(
                "processed_query must be a "
                "ProcessedQuery instance."
            )

        if processed_query.metadata is None:
            raise RetrievalRouterValidationError(
                "ProcessedQuery metadata cannot "
                "be None."
            )

        if (
            processed_query.metadata.filing_type
            != FilingType.TEN_K
        ):
            raise RetrievalRouterValidationError(
                "RetrievalRouter supports SEC "
                "10-K queries only."
            )

        if not processed_query.search_query.strip():
            raise RetrievalRouterValidationError(
                "ProcessedQuery search_query "
                "cannot be blank."
            )

    @staticmethod
    def _validate_result_list(
        results: object,
        *,
        context: str,
    ) -> None:
        if not isinstance(results, list):
            raise RetrievalRouterError(
                f"{context} must be a list."
            )

        for index, result in enumerate(results):
            if not isinstance(
                result,
                RetrievalResult,
            ):
                raise RetrievalRouterError(
                    f"{context} item {index} must "
                    "be a RetrievalResult."
                )

            if result.chunk is None:
                raise RetrievalRouterError(
                    f"{context} item {index} has "
                    "no chunk."
                )

            if not result.chunk.chunk_id.strip():
                raise RetrievalRouterError(
                    f"{context} item {index} has "
                    "a blank chunk ID."
                )

            if not result.embedding_id.strip():
                raise RetrievalRouterError(
                    f"{context} item {index} has "
                    "a blank embedding ID."
                )

            if not math.isfinite(result.score):
                raise RetrievalRouterError(
                    f"{context} item {index} has "
                    "a non-finite score."
                )

            if not math.isfinite(result.distance):
                raise RetrievalRouterError(
                    f"{context} item {index} has "
                    "a non-finite distance."
                )

    def _validate_final_results(
        self,
        results: list[RetrievalResult],
    ) -> None:
        """
        Validate router output.

        The router may return up to top_k results. HybridReranker later
        reduces the collection to max_results.
        """
        if len(results) > self._config.top_k:
            raise RetrievalRouterError(
                "Final routed results exceed top_k."
            )

        chunk_ids = [
            result.chunk.chunk_id
            for result in results
        ]

        embedding_ids = [
            result.embedding_id
            for result in results
        ]

        ranks = [
            result.rank
            for result in results
        ]

        if len(chunk_ids) != len(
            set(chunk_ids)
        ):
            raise RetrievalRouterError(
                "Final chunk IDs are not unique."
            )

        if len(embedding_ids) != len(
            set(embedding_ids)
        ):
            raise RetrievalRouterError(
                "Final embedding IDs are not unique."
            )

        if ranks != list(
            range(
                1,
                len(results) + 1,
            )
        ):
            raise RetrievalRouterError(
                "Final ranks are not consecutive."
            )

        for result in results:
            if not math.isfinite(result.score):
                raise RetrievalRouterError(
                    "Final result score is not finite."
                )

            if not math.isfinite(result.distance):
                raise RetrievalRouterError(
                    "Final result distance is not finite."
                )