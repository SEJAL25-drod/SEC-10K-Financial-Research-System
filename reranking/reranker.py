"""Deterministic hybrid reranking for SEC 10-K retrieval candidates."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from pydantic import ValidationError

from config.logger import get_logger
from exceptions.base import RetrievalError
from schemas.enums import ChunkType, FilingType
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.retrieval_config import RetrievalConfig
from schemas.retrieval_result import RetrievalResult
from query.temporal_utils import resolve_requested_years
from utils.requirement_coverage import is_revenue_driver_query, revenue_driver_score, requests_latest_filing
from utils.financial_metrics import (
    match_financial_metric,
    MetricMatchStatus,
    metric_family_match,
    requested_metric_families,
)

logger = get_logger(__name__)

def _is_entity_discovery_query(processed_query) -> bool:
    requirements = getattr(processed_query, "requirements", None)
    for requirement in getattr(requirements, "requirements", ()) or ():
        kind = getattr(getattr(requirement, "requirement_type", None), "value",
                       getattr(requirement, "requirement_type", None))
        if str(kind).lower() == "entity_discovery":
            return True
    return False


@dataclass(frozen=True, slots=True)
class FinancialMetricRule:
    """Controlled evidence rules for one financial metric family."""

    exact_aliases: frozenset[str]
    related_aliases: frozenset[str]
    conflicting_aliases: frozenset[str]


class HybridRerankerError(RetrievalError):
    """Raised when hybrid reranking fails."""


class HybridRerankerValidationError(HybridRerankerError):
    """Raised when hybrid reranker input validation fails."""


class HybridReranker:
    """Rank retrieved chunks using normalized semantic and evidence signals."""
    MIN_COVERAGE_RELEVANCE: Final[float] = 0.20
    TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9]+")
    STRUCTURED_METRIC_PATTERN: Final[
        re.Pattern[str]
    ] = re.compile(
        r"\bmetric\s*:\s*"
        r"(.+?)"
        r"(?=\s+unit\s*:|\s+(?:19|20)\d{2}\s*:|$)",
        flags=re.IGNORECASE,
    )
    STOP_WORDS: Final[frozenset[str]] = frozenset(
        {
            "a", "an", "and", "are", "as", "at", "be", "by", "for",
            "from", "has", "have", "how", "in", "is", "it", "of", "on",
            "or", "that", "the", "their", "to", "was", "were", "what",
            "which", "with",
        }
    )

    INTENT_SECTION_TERMS: Final[dict[QueryIntent, frozenset[str]]] = {
        QueryIntent.FINANCIAL_PERFORMANCE: frozenset(
            {"financial statements", "management discussion", "mda", "notes"}
        ),
        QueryIntent.REVENUE_AND_GROWTH: frozenset(
            {"financial statements", "management discussion", "mda", "business", "notes"}
        ),
        QueryIntent.COST_AND_INVESTMENT: frozenset(
            {"management discussion", "mda", "financial statements", "notes", "business"}
        ),
        QueryIntent.WORKING_CAPITAL: frozenset(
            {"financial statements", "management discussion", "mda", "notes"}
        ),
        QueryIntent.RISK: frozenset({"risk factors", "risk"}),
        QueryIntent.BUSINESS_STRATEGY: frozenset(
            {"business", "management discussion", "mda"}
        ),
        QueryIntent.AI_AND_TECHNOLOGY: frozenset(
            {"business", "management discussion", "mda", "risk factors"}
        ),
        QueryIntent.M_AND_A: frozenset(
            {"business", "management discussion", "mda", "notes", "financial statements"}
        ),
        QueryIntent.COMPETITIVE_POSITION: frozenset(
            {"business", "competition", "risk factors"}
        ),
        QueryIntent.GOVERNANCE_AND_COMPENSATION: frozenset(
            {"governance", "compensation", "executive compensation"}
        ),
        QueryIntent.INSIDER_TRADING: frozenset(
            {"insider trading", "security ownership", "governance"}
        ),
    }

    INTENT_CONTENT_TERMS: Final[dict[QueryIntent, frozenset[str]]] = {
        QueryIntent.FINANCIAL_PERFORMANCE: frozenset(
            {"revenue", "income", "earnings", "profit", "margin", "cash flow"}
        ),
        QueryIntent.REVENUE_AND_GROWTH: frozenset(
            {"revenue", "sales", "growth", "segment", "customer", "demand"}
        ),
        QueryIntent.COST_AND_INVESTMENT: frozenset(
            {"cost", "expense", "research", "development", "investment", "capital expenditure", "r&d"}
        ),
        QueryIntent.WORKING_CAPITAL: frozenset(
            {"working capital", "receivable", "inventory", "payable", "current assets", "current liabilities"}
        ),
        QueryIntent.RISK: frozenset(
            {"risk", "uncertainty", "exposure", "adverse", "threat"}
        ),
        QueryIntent.BUSINESS_STRATEGY: frozenset(
            {"strategy", "initiative", "business model", "market", "position"}
        ),
        QueryIntent.AI_AND_TECHNOLOGY: frozenset(
            {"artificial intelligence", "ai", "automation", "technology", "machine learning"}
        ),
        QueryIntent.M_AND_A: frozenset(
            {"acquisition", "merger", "divestiture", "business combination"}
        ),
        QueryIntent.COMPETITIVE_POSITION: frozenset(
            {"competition", "competitive", "advantage", "differentiate", "market position"}
        ),
    }

    FINANCIAL_INTENTS: Final[frozenset[QueryIntent]] = frozenset(
        {
            QueryIntent.FINANCIAL_PERFORMANCE,
            QueryIntent.REVENUE_AND_GROWTH,
            QueryIntent.COST_AND_INVESTMENT,
            QueryIntent.WORKING_CAPITAL,
        }
    )
    DIRECT_FINANCIAL_TYPES: Final[frozenset[ChunkType]] = frozenset(
        {
            ChunkType.FINANCIAL,
            ChunkType.TABLE_ROW,
            ChunkType.TABLE_FULL,
            ChunkType.TABLE_OVERVIEW,
        }
    )

    FINANCIAL_METRICS: Final[
        dict[str, FinancialMetricRule]
    ] = {
        "revenue": FinancialMetricRule(
            exact_aliases=frozenset(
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
            related_aliases=frozenset(
                {
                    "segment revenue",
                    "product revenue",
                    "products revenue",
                    "service revenue",
                    "services revenue",
                    "cloud revenue",
                    "revenue growth",
                    "sales growth",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "deferred revenue",
                    "unearned revenue",
                    "short-term unearned revenue",
                    "long-term unearned revenue",
                    "cost of revenue",
                    "contract liabilities",
                    "revenue recognized from deferred revenue",
                }
            ),
        ),
        "gross_margin": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "gross margin",
                    "gross profit margin",
                }
            ),
            related_aliases=frozenset(
                {
                    "gross profit",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "operating margin",
                    "net margin",
                }
            ),
        ),
        "net_income": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "net income",
                    "net earnings",
                }
            ),
            related_aliases=frozenset(
                {
                    "earnings",
                    "profit",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "operating income",
                    "gross profit",
                    "comprehensive income",
                }
            ),
        ),
        "operating_income": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "operating income",
                    "income from operations",
                    "operating profit",
                }
            ),
            related_aliases=frozenset(
                {
                    "operating margin",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "net income",
                    "gross profit",
                }
            ),
        ),
        "operating_margin": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "operating margin",
                }
            ),
            related_aliases=frozenset(
                {
                    "operating income",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "gross margin",
                    "net margin",
                }
            ),
        ),
        "r_and_d": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "research and development",
                    "research & development",
                    "r&d",
                }
            ),
            related_aliases=frozenset(
                {
                    "research and development expense",
                    "research and development expenses",
                    "research and development spending",
                    "r&d expense",
                    "r&d expenses",
                    "r&d spending",
                    "product development",
                }
            ),
            conflicting_aliases=frozenset(),
        ),
        "eps": FinancialMetricRule(
            exact_aliases=frozenset(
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
            related_aliases=frozenset(),
            conflicting_aliases=frozenset(
                {
                    "basic (in shares)",
                    "diluted (in shares)",
                    "weighted-average shares",
                    "weighted average shares",
                    "weighted-average shares outstanding",
                    "weighted average shares outstanding",
                }
            ),
        ),

        "operating_cash_flow": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "operating cash flow",
                    "cash from operations",
                    "net cash from operations",
                    "net cash provided by operations",
                    "net cash provided by operating activities",
                }
            ),
            related_aliases=frozenset(
                {
                    "cash flow",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "free cash flow",
                    "investing cash flow",
                    "financing cash flow",
                    "net cash used in investing",
                    "net cash used in investing activities",
                    "net cash used in financing",
                    "net cash used in financing activities",
                    "net change in cash and cash equivalents",
                }
            ),
        ),
        "free_cash_flow": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "free cash flow",
                }
            ),
            related_aliases=frozenset(
                {
                    "operating cash flow",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "investing cash flow",
                    "financing cash flow",
                }
            ),
        ),
        "total_assets": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "total assets",
                }
            ),
            related_aliases=frozenset(
                {
                    "assets",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "current assets",
                    "total liabilities",
                }
            ),
        ),
        "total_liabilities": FinancialMetricRule(
            exact_aliases=frozenset(
                {
                    "total liabilities",
                }
            ),
            related_aliases=frozenset(
                {
                    "liabilities",
                }
            ),
            conflicting_aliases=frozenset(
                {
                    "current liabilities",
                    "total assets",
                }
            ),
        ),
    }

    NARRATIVE_TYPES: Final[frozenset[ChunkType]] = frozenset(
        {ChunkType.NARRATIVE, ChunkType.SUMMARY}
    )

    def __init__(self, config: RetrievalConfig, company_registry=None) -> None:
        """Initialize the reranker with validated shared configuration."""
        if not isinstance(config, RetrievalConfig):
            raise HybridRerankerValidationError(
                "config must be a RetrievalConfig instance."
            )
        if config.rerank_weight_total <= 0.0:
            raise HybridRerankerValidationError(
                "At least one reranking weight must be positive."
            )
        self._config = config
        self._company_registry = company_registry

    def rerank(
        self,
        processed_query: ProcessedQuery,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Rerank retrieval candidates and populate chunk rerank scores."""
        self._validate_inputs(processed_query, results)
        if not results:
            logger.info("Hybrid reranking received no candidates.")
            return []

        logger.info(
            "Hybrid reranking started for %d candidate(s), intent='%s'.",
            len(results),
            processed_query.intent.value,
        )
        try:
            unique_results = self._deduplicate(results)
            scored = [
                (result, self._hybrid_score(processed_query, result))
                for result in unique_results
            ]
            scored.sort(
                    key=self._scored_sort_key
                )

            effective_limit = self._effective_result_limit(
                processed_query=processed_query,
                scored=scored,
            )

            limited = self._select_with_coverage(
                processed_query=processed_query,
                scored=scored,
            )

            reranked = [
                self._build_result(result, rerank_score, rank)
                for rank, (result, rerank_score) in enumerate(limited, start=1)
            ]
            self._validate_output(
                reranked,
                max_results=effective_limit,
            )
        except HybridRerankerError:
            raise
        except Exception as exc:
            logger.exception("Unexpected hybrid reranking failure.")
            raise HybridRerankerError("Hybrid reranking failed.") from exc

        logger.info(
            "Hybrid reranking completed with %d result(s); top_score=%s.",
            len(reranked),
            None if not reranked else reranked[0].chunk.rerank_score,
        )
        return reranked


    @staticmethod
    def _scored_sort_key(
        item: tuple[
            RetrievalResult,
            float,
        ],
    ) -> tuple[
        float,
        float,
        float,
        str,
        str,
    ]:
        """Return deterministic descending reranker ordering."""
        result, rerank_score = item

        return (
            -rerank_score,
            -result.score,
            -result.distance,
            result.chunk.chunk_id,
            result.embedding_id,
        )

    @staticmethod
    def _reserve_additional_metric_evidence(
        *,
        processed_query: ProcessedQuery,
        scored: list[
            tuple[
                RetrievalResult,
                float,
            ]
        ],
        already_reserved: list[
            tuple[
                RetrievalResult,
                float,
            ]
        ],
        reserved_chunk_ids: set[str],
        reserved_embedding_ids: set[str],
        requested_tickers: tuple[str, ...],
        requested_years: tuple[int, ...],
        limit: int,
    ) -> list[
        tuple[
            RetrievalResult,
            float,
        ]
    ]:
        """
        Append exact evidence for additional requested financial metrics.

        Existing ticker-year coverage reservation remains authoritative.
        This helper activates only for queries containing multiple
        controlled financial metric families.
        """
        if len(already_reserved) >= limit:
            return already_reserved

        metric_families = requested_metric_families(
            processed_query.search_query
        )

        if len(metric_families) <= 1:
            return already_reserved

        if not requested_tickers:
            return already_reserved

        selected = list(already_reserved)

        year_targets: tuple[int | None, ...] = (
            requested_years
            if requested_years
            else (None,)
        )

        for ticker in requested_tickers:
            normalized_ticker = (
                ticker.strip().upper()
            )

            for fiscal_year in year_targets:
                for metric_family in metric_families:
                    target_already_covered = any(
                        (
                            str(
                                item[0]
                                .chunk
                                .metadata
                                .ticker
                            ).strip().upper()
                            == normalized_ticker
                            and (
                                fiscal_year is None
                                or (
                                    item[0]
                                    .chunk
                                    .metadata
                                    .fiscal_year
                                    == fiscal_year
                                )
                            )
                            and metric_family_match(
                                metric_family,
                                HybridReranker
                                ._candidate_text(
                                    item[0]
                                ),
                            )
                            >= 0.90
                        )
                        for item in selected
                    )

                    if target_already_covered:
                        continue

                    candidates = [
                        item
                        for item in scored
                        if (
                            str(
                                item[0]
                                .chunk
                                .metadata
                                .ticker
                            ).strip().upper()
                            == normalized_ticker
                            and (
                                fiscal_year is None
                                or (
                                    item[0]
                                    .chunk
                                    .metadata
                                    .fiscal_year
                                    == fiscal_year
                                )
                            )
                            and (
                                item[0].chunk.chunk_id
                                not in reserved_chunk_ids
                            )
                            and (
                                item[0].embedding_id
                                not in reserved_embedding_ids
                            )
                            and metric_family_match(
                                metric_family,
                                HybridReranker
                                ._candidate_text(
                                    item[0]
                                ),
                            )
                            >= 0.90
                        )
                    ]

                    if not candidates:
                        logger.info(
                            "No exact additional reranker metric "
                            "evidence: ticker=%s, fiscal_year=%s, "
                            "metric=%s.",
                            normalized_ticker,
                            fiscal_year,
                            metric_family,
                        )
                        continue

                    winner = max(
                        candidates,
                        key=lambda item: (
                            metric_family_match(
                                metric_family,
                                HybridReranker
                                ._candidate_text(
                                    item[0]
                                ),
                            ),
                            item[1],
                            item[0].score,
                            -item[0].distance,
                            item[0].chunk.chunk_id,
                            item[0].embedding_id,
                        ),
                    )

                    result, rerank_score = winner

                    selected.append(winner)

                    reserved_chunk_ids.add(
                        result.chunk.chunk_id
                    )

                    reserved_embedding_ids.add(
                        result.embedding_id
                    )

                    logger.info(
                        "Reserved additional reranker metric "
                        "evidence: ticker=%s, fiscal_year=%s, "
                        "metric=%s, chunk=%s, "
                        "metric_match=%.2f, "
                        "rerank_score=%.6f.",
                        normalized_ticker,
                        fiscal_year,
                        metric_family,
                        result.chunk.chunk_id,
                        metric_family_match(
                            metric_family,
                            HybridReranker
                            ._candidate_text(result),
                        ),
                        rerank_score,
                    )

                    if len(selected) >= limit:
                        return selected

        return selected


    def _effective_result_limit(
        self,
        *,
        processed_query: ProcessedQuery,
        scored: list[tuple[RetrievalResult, float]],
    ) -> int:
        """Return the output cap, expanding it only for entity discovery."""
        if _is_entity_discovery_query(processed_query):
            represented = {
                str(item[0].chunk.metadata.ticker).strip().upper()
                for item in scored
                if item[0].chunk.metadata.ticker
            }
            return min(
                max(self._config.max_results, len(represented)),
                self._config.top_k,
                len(scored),
            )

        return min(self._config.max_results, len(scored))

    def _select_with_coverage(
        self,
        *,
        processed_query: ProcessedQuery,
        scored: list[
            tuple[
                RetrievalResult,
                float,
            ]
        ],
    ) -> list[
        tuple[
            RetrievalResult,
            float,
        ]
    ]:
        """
        Preserve topic-relevant evidence for requested coverage.

        For year-specific questions, reserve one relevant item for every
        available requested ticker-year pair.

        For year-unspecified multi-company questions, reserve one relevant
        item for every requested ticker.

        Remaining positions are filled using normal global reranking.
        """
        # Use the same effective cap as final output validation.
        limit = self._effective_result_limit(
            processed_query=processed_query,
            scored=scored,
        )

        if limit <= 0:
            return []

        requested_tickers = tuple(
            str(ticker).strip().upper()
            for ticker in (
                processed_query
                .metadata
                .tickers
            )
            if ticker
        )

        requested_years = tuple(
            sorted(
                {
                    int(year)
                    for year in resolve_requested_years(
                        processed_query
                    )
                }
            )
        )

        if not requested_tickers:
            if _is_entity_discovery_query(processed_query):
                by_ticker: dict[str, list[tuple[RetrievalResult, float]]] = {}
                for item in scored:
                    ticker = str(item[0].chunk.metadata.ticker or "").strip().upper()
                    if ticker:
                        by_ticker.setdefault(ticker, []).append(item)

                # Tests and legacy construction paths may create the reranker
                # without running __init__. Treat a missing registry exactly
                # like an explicitly absent registry.
                company_registry = getattr(self, "_company_registry", None)
                expected_tickers = (
                    set(company_registry.tickers)
                    if company_registry is not None
                    else set(by_ticker)
                )
                latest_years = (
                    company_registry.latest_fiscal_years
                    if company_registry is not None and requests_latest_filing(processed_query)
                    else {}
                )
                reserved: list[tuple[RetrievalResult, float]] = []
                missing_tickers: list[str] = []
                for ticker in sorted(expected_tickers):
                    candidates = by_ticker.get(ticker, [])
                    if not candidates:
                        missing_tickers.append(ticker)
                        continue
                    latest_year = latest_years.get(ticker)
                    if requests_latest_filing(processed_query):
                        if latest_year is None:
                            missing_tickers.append(ticker)
                            logger.warning(
                                "Latest filing requested but registry has no indexed fiscal year for ticker=%s; "
                                "excluding it rather than substituting an older filing.",
                                ticker,
                            )
                            continue
                        latest_candidates = [
                            item for item in candidates
                            if int(item[0].chunk.metadata.fiscal_year or -1) == int(latest_year)
                        ]
                        if not latest_candidates:
                            missing_tickers.append(ticker)
                            logger.warning(
                                "Latest-filing evidence unavailable after retrieval for ticker=%s latest_year=%s; "
                                "excluding older-year evidence from latest-filing results.",
                                ticker, latest_year,
                            )
                            continue
                        pool = latest_candidates
                    else:
                        pool = candidates

                    winner = max(
                        pool,
                        key=lambda item: (
                            revenue_driver_score(processed_query, item[0]),
                            self._coverage_relevance(processed_query, item[0]),
                            item[1],
                            float(getattr(item[0], "score", 0.0) or 0.0),
                            -float(getattr(item[0], "distance", 0.0) or 0.0),
                            item[0].chunk.chunk_id,
                        ),
                    )
                    reserved.append(winner)

                selected_ids = {
                    (item[0].chunk.chunk_id, item[0].embedding_id)
                    for item in reserved
                }
                reserved.extend(
                    item for item in scored
                    if (item[0].chunk.chunk_id, item[0].embedding_id) not in selected_ids
                    and len(reserved) < limit
                    and not (
                        requests_latest_filing(processed_query)
                        and (
                            latest_years.get(
                                str(item[0].chunk.metadata.ticker or "").strip().upper()
                            ) is None
                            or int(item[0].chunk.metadata.fiscal_year or -1)
                            != int(latest_years.get(
                                str(item[0].chunk.metadata.ticker or "").strip().upper()
                            ))
                        )
                    )
                )
                # Coverage reservation is performed in ticker order. Restore
                # the public reranker contract before ranks are assigned.
                reserved.sort(key=self._scored_sort_key)
                logger.info(
                    "Entity-discovery reranking retained %d/%d companies: %s; missing=%s",
                    len({item[0].chunk.metadata.ticker for item in reserved}),
                    len(expected_tickers), sorted({item[0].chunk.metadata.ticker for item in reserved}),
                    sorted(missing_tickers),
                )
                return reserved[:limit]
            return scored[:limit]

        reserved: list[
            tuple[
                RetrievalResult,
                float,
            ]
        ] = []

        reserved_chunk_ids: set[str] = set()
        reserved_embedding_ids: set[str] = set()

        if requested_years:
            required_targets: list[
                tuple[str, int | None]
            ] = [
                (
                    ticker,
                    fiscal_year,
                )
                for ticker in requested_tickers
                for fiscal_year in requested_years
            ]
        else:
            required_targets = [
                (
                    ticker,
                    None,
                )
                for ticker in requested_tickers
            ]

        # --------------------------------------------------------------
        # First pass: preserve ordinary ticker-year coverage.
        # --------------------------------------------------------------
        for ticker, fiscal_year in required_targets:
            matching: list[
                tuple[
                    RetrievalResult,
                    float,
                ]
            ] = []

            for item in scored:
                result = item[0]
                metadata = result.chunk.metadata

                result_ticker = str(
                    metadata.ticker
                ).strip().upper()

                if result_ticker != ticker:
                    continue

                if (
                    fiscal_year is not None
                    and metadata.fiscal_year
                    != fiscal_year
                ):
                    continue

                matching.append(
                    item
                )

            if not matching:
                logger.debug(
                    "No reranker coverage candidate for "
                    "ticker=%s, fiscal_year=%s.",
                    ticker,
                    fiscal_year,
                )
                continue

            relevant = [
                item
                for item in matching
                if self._coverage_relevance(
                    processed_query,
                    item[0],
                )
                >= self.MIN_COVERAGE_RELEVANCE
            ]

            if not relevant:
                best_relevance = max(
                    (
                        self._coverage_relevance(
                            processed_query,
                            item[0],
                        )
                        for item in matching
                    ),
                    default=0.0,
                )

                logger.warning(
                    "Reranker found candidates but no coverage "
                    "evidence met the relevance threshold: "
                    "ticker=%s, fiscal_year=%s, intent=%s, "
                    "best_relevance=%.2f, threshold=%.2f.",
                    ticker,
                    fiscal_year,
                    processed_query.intent.value,
                    best_relevance,
                    self.MIN_COVERAGE_RELEVANCE,
                )
                continue

            # Highest coverage relevance, rerank score and retrieval
            # score win. Smaller IDs resolve a complete tie.
            winner = min(
                relevant,
                key=lambda item: (
                    -self._coverage_relevance(
                        processed_query,
                        item[0],
                    ),
                    -item[1],
                    -item[0].score,
                    item[0].distance,
                    item[0].chunk.chunk_id,
                    item[0].embedding_id,
                ),
            )

            result, rerank_score = winner

            if (
                result.chunk.chunk_id
                in reserved_chunk_ids
                or result.embedding_id
                in reserved_embedding_ids
            ):
                continue

            reserved.append(
                winner
            )

            reserved_chunk_ids.add(
                result.chunk.chunk_id
            )

            reserved_embedding_ids.add(
                result.embedding_id
            )

            logger.info(
                "Reserved reranker coverage evidence: "
                "ticker=%s, fiscal_year=%s, chunk=%s, "
                "structured_metric=%r, "
                "coverage_relevance=%.2f, "
                "rerank_score=%.6f.",
                ticker,
                fiscal_year,
                result.chunk.chunk_id,
                self._structured_metric_label(
                    result
                ),
                self._coverage_relevance(
                    processed_query,
                    result,
                ),
                rerank_score,
            )

            if len(reserved) >= limit:
                break

        # --------------------------------------------------------------
        # Second pass: preserve exact evidence for additional metrics.
        #
        # This block must be outside the required_targets loop.
        # --------------------------------------------------------------
        reserved = self._reserve_additional_metric_evidence(
            processed_query=processed_query,
            scored=scored,
            already_reserved=reserved,
            reserved_chunk_ids=reserved_chunk_ids,
            reserved_embedding_ids=reserved_embedding_ids,
            requested_tickers=requested_tickers,
            requested_years=requested_years,
            limit=limit,
        )

        # This assignment must always execute, even when no ordinary
        # coverage candidate met the relevance threshold.
        selected: list[
            tuple[
                RetrievalResult,
                float,
            ]
        ] = list(
            reserved
        )

        # --------------------------------------------------------------
        # Third pass: fill remaining positions by global rerank order.
        # --------------------------------------------------------------
        for item in scored:
            if len(selected) >= limit:
                break

            result = item[0]

            if (
                result.chunk.chunk_id
                in reserved_chunk_ids
                or result.embedding_id
                in reserved_embedding_ids
            ):
                continue

            selected.append(
                item
            )

            reserved_chunk_ids.add(
                result.chunk.chunk_id
            )

            reserved_embedding_ids.add(
                result.embedding_id
            )

        selected.sort(
            key=self._scored_sort_key
        )

        logger.info(
            "Coverage-preserving reranker selection "
            "retained %d reserved item(s) and "
            "%d total item(s).",
            len(reserved),
            len(selected),
        )

        return selected


    def _hybrid_score(
        self,
        query: ProcessedQuery,
        result: RetrievalResult,
    ) -> float:
        """Return a normalized weighted score in the inclusive range [0, 1]."""
        financial_signal = self._financial_signal(query, result)
        metric_signal = self._metric_signal(query, result)

        # For financial questions, combine evidence-type relevance
        # with explicit financial-metric matching.
        if query.intent in self.FINANCIAL_INTENTS:
            financial_signal = (
                0.55 * financial_signal
                + 0.45 * metric_signal
            )

        components = (
            (self._config.semantic_weight, self._semantic_signal(result)),
            (self._config.metadata_weight, self._metadata_signal(query, result)),
            (self._config.intent_weight, self._intent_signal(query, result)),
            (self._config.financial_weight, financial_signal),
            (self._config.lexical_weight, self._lexical_signal(query, result)),
        )
        weighted = sum(weight * signal for weight, signal in components)

        logger.debug(
            "Reranker metric signal: chunk=%s, "
            "structured_metric=%r, metric_signal=%.2f.",
            result.chunk.chunk_id,
            self._structured_metric_label(result),
            metric_signal,
        )

        return round(weighted / self._config.rerank_weight_total, 12)

    @staticmethod
    def _semantic_signal(result: RetrievalResult) -> float:
        """Map the Retriever's bounded [-1, 1] score linearly to [0, 1]."""
        return (result.score + 1.0) / 2.0

    @staticmethod
    def _metadata_signal(
        query: ProcessedQuery,
        result: RetrievalResult,
    ) -> float:
        """Measure alignment with effective query metadata constraints."""
        metadata = query.metadata
        chunk_metadata = result.chunk.metadata

        checks: list[bool] = [
            chunk_metadata.filing_type
            == FilingType.TEN_K
        ]

        if metadata.tickers:
            checks.append(
                chunk_metadata.ticker
                in metadata.tickers
            )

        requested_years = resolve_requested_years(
            query
        )

        if requested_years:
            checks.append(
                chunk_metadata.fiscal_year
                in requested_years
            )

        return sum(checks) / len(checks)

    def _intent_signal(
        self,
        query: ProcessedQuery,
        result: RetrievalResult,
    ) -> float:
        """Measure section and content alignment with the controlled intent."""
        if query.intent in {QueryIntent.UNKNOWN, QueryIntent.GENERAL}:
            return 0.5
        metadata = result.chunk.metadata
        section_text = " ".join(
            value
            for value in (
                metadata.section_key,
                metadata.section_name,
                metadata.subsection,
            )
            if value
        ).lower()
        content_text = self._candidate_text(result).lower()
        section_terms = self.INTENT_SECTION_TERMS.get(query.intent, frozenset())
        content_terms = self.INTENT_CONTENT_TERMS.get(query.intent, frozenset())
        section_match = self._term_coverage(section_text, section_terms)
        content_match = self._term_coverage(content_text, content_terms)
        if not section_terms and not content_terms:
            return 0.5
        return (section_match + content_match) / 2.0

    def _financial_signal(
        self,
        query: ProcessedQuery,
        result: RetrievalResult,
    ) -> float:
        """Prefer evidence forms appropriate to the query intent."""
        chunk_type = result.chunk.metadata.chunk_type
        if query.intent in self.FINANCIAL_INTENTS:
            if chunk_type in self.DIRECT_FINANCIAL_TYPES:
                return 1.0
            if chunk_type in self.NARRATIVE_TYPES:
                return 0.55
            return 0.35
        if query.intent in {
            QueryIntent.RISK,
            QueryIntent.BUSINESS_STRATEGY,
            QueryIntent.AI_AND_TECHNOLOGY,
            QueryIntent.COMPETITIVE_POSITION,
            QueryIntent.GOVERNANCE_AND_COMPENSATION,
            QueryIntent.INSIDER_TRADING,
        }:
            if chunk_type in self.NARRATIVE_TYPES:
                return 1.0
            if chunk_type in self.DIRECT_FINANCIAL_TYPES:
                return 0.25
            return 0.5
        return 0.5

    def _lexical_signal(
        self,
        query: ProcessedQuery,
        result: RetrievalResult,
    ) -> float:
        """Calculate query-token coverage in candidate title and content."""
        query_tokens = self._tokens(query.search_query)
        if not query_tokens:
            return 0.0
        candidate_tokens = self._tokens(self._candidate_text(result))
        overlap = query_tokens.intersection(candidate_tokens)
        return len(overlap) / len(query_tokens)
    
    
    @staticmethod
    def _contains_phrase(
        text: str,
        phrase: str,
    ) -> bool:
        """Return True when a normalized phrase occurs as a standalone sequence."""
        normalized_text = " ".join(
            text.casefold().split()
        )

        normalized_phrase = " ".join(
            phrase.casefold().split()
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

    
    def _requested_metric(self, query: ProcessedQuery) -> str | None:
        # Lightweight discovery fixtures and a few legacy callers may not
        # carry the full ProcessedQuery text fields. In that case there is no
        # metric to resolve; do not fail company-coverage selection.
        query_text = (
            getattr(query, "original_query", None)
            or getattr(query, "search_query", None)
            or ""
        )
        if not query_text:
            return None
        families = requested_metric_families(query_text)
        return families[0] if families else None



    def _coverage_relevance(
        self,
        query: ProcessedQuery,
        result: RetrievalResult,
    ) -> float:
        """
        Return topic relevance used for ticker-year reservation.

        Exact financial metric matching is preferred when the query
        requests a recognized metric. Broad intent relevance is used for
        narrative and broad financial questions such as working capital,
        risk, AI, competition, and M&A.

        A minimal entity-discovery query may intentionally omit the original
        query text and intent. Return neutral relevance in that case; the
        caller still reserves one candidate per company and uses retrieval
        scores as tie-breakers.
        """
        if not (
            getattr(query, "original_query", None)
            or getattr(query, "search_query", None)
        ):
            return 0.0

        requested_metric = self._requested_metric(
            query
        )

        if is_revenue_driver_query(query):
            driver_signal = revenue_driver_score(query, result)
            if driver_signal <= 0.0:
                return 0.0
            metric_signal = self._metric_signal(query, result)
            lexical_signal = self._lexical_signal(query, result)
            intent_signal = self._intent_signal(query, result)
            return (
                0.45 * driver_signal
                + 0.20 * metric_signal
                + 0.20 * intent_signal
                + 0.15 * lexical_signal
            )

        if requested_metric is not None:
            requirements = getattr(query, "requirements", None)
            has_explanatory_need = bool(
                requirements
                and any(
                    getattr(getattr(item, "requirement_type", None), "value", "")
                    == "explanatory"
                    for item in requirements.requirements
                )
            )
            if not has_explanatory_need:
                return self._metric_signal(query, result)

            # Explanatory financial questions need relevant MD&A narrative as
            # well as metric identity; a metric-only score suppresses drivers.
            metric_signal = self._metric_signal(query, result)
            lexical_signal = self._lexical_signal(query, result)
            intent_signal = self._intent_signal(query, result)
            chunk_type = result.chunk.metadata.chunk_type
            narrative_signal = (
                1.0 if chunk_type in self.NARRATIVE_TYPES
                else 0.45 if chunk_type in self.DIRECT_FINANCIAL_TYPES
                else 0.25
            )
            if metric_signal <= 0.0 and lexical_signal <= 0.0:
                return 0.0
            return (
                0.30 * metric_signal
                + 0.30 * lexical_signal
                + 0.20 * intent_signal
                + 0.20 * narrative_signal
            )

        candidate_text = (
            self._candidate_text(result)
            .casefold()
        )

        intent_terms = self.INTENT_CONTENT_TERMS.get(
            query.intent,
            frozenset(),
        )

        content_signal = self._term_coverage(
            candidate_text,
            intent_terms,
        )

        intent_signal = self._intent_signal(
            query,
            result,
        )

        lexical_signal = self._lexical_signal(
            query,
            result,
        )

        chunk_type = result.chunk.metadata.chunk_type

        type_signal = self._financial_signal(
            query,
            result,
        )

        if query.intent == QueryIntent.WORKING_CAPITAL:
            working_capital_terms = (
                "working capital",
                "current assets",
                "current liabilities",
                "accounts receivable",
                "receivables",
                "inventory",
                "inventories",
                "accounts payable",
                "payables",
                "operating cash flow",
                "cash from operations",
            )

            working_capital_matches = sum(
                1
                for term in working_capital_terms
                if self._contains_phrase(
                    candidate_text,
                    term,
                )
            )

            if working_capital_matches == 0:
                return 0.0

            term_signal = min(
                1.0,
                working_capital_matches / 2.0,
            )

            return (
                0.50 * term_signal
                + 0.20 * intent_signal
                + 0.15 * lexical_signal
                + 0.15 * type_signal
            )

        if (
            content_signal <= 0.0
            and lexical_signal <= 0.0
        ):
            return 0.0

        return (
            0.45 * content_signal
            + 0.25 * intent_signal
            + 0.20 * lexical_signal
            + 0.10 * type_signal
        )


    def _metric_signal(self, query: ProcessedQuery, result: RetrievalResult) -> float:
        """Authoritative identity signal for all requested metric families."""
        if query.intent not in self.FINANCIAL_INTENTS:
            return 0.0
        families = requested_metric_families(query.original_query)
        if not families:
            return 0.0
        candidate = self._candidate_text(result)
        return sum(match_financial_metric(f, candidate).score for f in families) / len(families)


    @classmethod
    def _structured_metric_label(cls, result: RetrievalResult) -> str | None:
        from utils.financial_metrics import structured_metric_label
        return structured_metric_label(result.chunk.content or "")


    @classmethod
    def _candidate_text(cls, result: RetrievalResult) -> str:
        """Return safely combined candidate title and content text."""
        return " ".join(
            value for value in (result.chunk.title, result.chunk.content) if value
        )

    @classmethod
    def _tokens(cls, value: str) -> set[str]:
        """Tokenize lowercase alphanumeric terms and remove stop words."""
        return {
            token
            for token in cls.TOKEN_PATTERN.findall(value.lower())
            if token not in cls.STOP_WORDS
        }

    @staticmethod
    def _term_coverage(text: str, terms: Iterable[str]) -> float:
        """Return bounded coverage of a small maintained term collection."""
        values = tuple(terms)
        if not values:
            return 0.0
        matches = sum(1 for term in values if term in text)
        return min(1.0, matches / min(2, len(values)))

    def _deduplicate(
        self,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Retain the strongest unique chunk and embedding deterministically."""
        ordered = sorted(
            results,
            key=lambda result: (
                -result.score,
                -result.distance,
                result.chunk.chunk_id,
                result.embedding_id,
            ),
        )
        selected: list[RetrievalResult] = []
        chunk_ids: set[str] = set()
        embedding_ids: set[str] = set()
        for result in ordered:
            if result.chunk.chunk_id in chunk_ids:
                continue
            if result.embedding_id in embedding_ids:
                continue
            selected.append(result)
            chunk_ids.add(result.chunk.chunk_id)
            embedding_ids.add(result.embedding_id)
        return selected

    @staticmethod
    def _build_result(
        result: RetrievalResult,
        rerank_score: float,
        rank: int,
    ) -> RetrievalResult:
        """Copy a result, preserving semantic fields and setting chunk score."""
        try:
            chunk = result.chunk.model_copy(
                deep=True,
                update={"rerank_score": rerank_score},
            )
            return RetrievalResult.model_validate(
                result.model_copy(
                    update={
                        "chunk": chunk,
                        "rank": rank,
                    }
                )
            )
        except ValidationError as exc:
            raise HybridRerankerError(
                f"Failed to build reranked result at rank {rank}."
            ) from exc

    @staticmethod
    def _validate_inputs(
        processed_query: ProcessedQuery,
        results: list[RetrievalResult],
    ) -> None:
        """Validate query, corpus constraint, and candidate collection."""
        if not isinstance(processed_query, ProcessedQuery):
            raise HybridRerankerValidationError(
                "processed_query must be a ProcessedQuery instance."
            )
        if processed_query.metadata.filing_type != FilingType.TEN_K:
            raise HybridRerankerValidationError(
                "HybridReranker supports SEC 10-K queries only."
            )
        if results is None:
            raise HybridRerankerValidationError("results cannot be None.")
        if not isinstance(results, list):
            raise HybridRerankerValidationError("results must be a list.")
        for index, result in enumerate(results):
            if not isinstance(result, RetrievalResult):
                raise HybridRerankerValidationError(
                    f"results item {index} must be a RetrievalResult."
                )
            if not math.isfinite(result.score):
                raise HybridRerankerValidationError(
                    f"results item {index} has a non-finite score."
                )

    def _validate_output(
        self,
        results: list[RetrievalResult],
        *,
        max_results: int | None = None,
    ) -> None:
        """Validate final reranking invariants against the effective query cap.

        The default preserves the original strict configured cap for callers
        that validate results independently of a query.
        """
        allowed_results = (
            self._config.max_results
            if max_results is None
            else max_results
        )
        if len(results) > allowed_results:
            raise HybridRerankerError(
                "Reranked results exceed the effective max_results limit "
                f"({allowed_results})."
            )
        if [result.rank for result in results] != list(
            range(1, len(results) + 1)
        ):
            raise HybridRerankerError("Reranked result ranks are invalid.")
        scores = [result.chunk.rerank_score for result in results]
        if any(score is None or not math.isfinite(score) for score in scores):
            raise HybridRerankerError("A rerank score is missing or non-finite.")
        if scores != sorted(scores, reverse=True):
            raise HybridRerankerError("Rerank scores are not descending.")
        if len({result.chunk.chunk_id for result in results}) != len(results):
            raise HybridRerankerError("Reranked chunk IDs are not unique.")
        if len({result.embedding_id for result in results}) != len(results):
            raise HybridRerankerError("Reranked embedding IDs are not unique.")
