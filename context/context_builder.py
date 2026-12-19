"""Build deterministic, provenance-preserving SEC 10-K evidence packages."""

from __future__ import annotations

import math

from pydantic import ValidationError

from config.logger import get_logger
from exceptions.base import RetrievalError
from utils.evidence_coverage import evidence_coverage_years
from utils.requirement_coverage import (
    evaluate_requirement_coverage, required_coverage_keys, evaluate_dual_coverage,
)
from utils.requirement_coverage import is_revenue_driver_query, revenue_driver_score, is_revenue_driver_evidence, requests_latest_filing
from utils.financial_metrics import match_financial_metric
from utils.financial_metrics import (
    metric_family_match,
    requested_metric_families,
)
from schemas.context_config import ContextConfig
from schemas.context_package import (
    ContextPackage,
    ContextStatistics,
    EvidenceItem,
)
from schemas.enums import ChunkType, FilingType
from schemas.processed_query import ProcessedQuery
from schemas.retrieval_result import RetrievalResult

from query.temporal_utils import (
    TemporalResolutionError,
    resolve_requested_years,
)
from schemas.query_intent import QueryIntent


logger = get_logger(__name__)

def _is_entity_discovery_query(processed_query) -> bool:
    requirements = getattr(processed_query, "requirements", None)
    for requirement in getattr(requirements, "requirements", ()) or ():
        kind = getattr(getattr(requirement, "requirement_type", None), "value",
                       getattr(requirement, "requirement_type", None))
        if str(kind).lower() == "entity_discovery":
            return True
    return False



class ContextBuildError(RetrievalError):
    """Raised when an evidence context cannot be built."""


class ContextBuildValidationError(ContextBuildError):
    """Raised when context-builder input or configuration is invalid."""


class ContextBuilder:
    """Convert ranked retrieval results into a structured evidence package.

    The builder performs three levels of context control:

    1. Deduplication
    2. Coverage-aware + token-budget-aware evidence selection
    3. Character-level truncation as a final safety mechanism

    The builder never modifies the original RetrievalResult objects.
    """

    # Approximate characters per token used for deterministic local
    # estimation without requiring a tokenizer dependency.
    #
    # This is intentionally conservative for ordinary SEC filing text.
    _CHARS_PER_TOKEN = 4.0

    def __init__(
        self,
        config: ContextConfig | None = None,
        company_registry=None,
    ) -> None:
        """Initialize the context builder.

        Args:
            config:
                Optional validated context-size configuration.

        Raises:
            ContextBuildValidationError:
                If config is invalid.
        """
        resolved = config or ContextConfig()

        if not isinstance(resolved, ContextConfig):
            raise ContextBuildValidationError(
                "config must be a ContextConfig instance or None."
            )

        self._config = resolved
        self._company_registry = company_registry

    # ==================================================================
    # PUBLIC BUILD
    # ==================================================================

    def build(
        self,
        processed_query: ProcessedQuery,
        results: list[RetrievalResult],
    ) -> ContextPackage:
        """Build a serializable, coverage-aware evidence package.

        Args:
            processed_query:
                Validated query that produced the evidence.

            results:
                Already-ranked retrieval results from the reranker.

        Returns:
            Immutable validated ContextPackage.

        Raises:
            ContextBuildValidationError:
                If input is invalid.

            ContextBuildError:
                If package construction unexpectedly fails.
        """
        self._validate_inputs(processed_query, results)

        logger.info(
            "Building context from %d result(s) for intent '%s'.",
            len(results),
            processed_query.intent.value,
        )

        try:
            # ----------------------------------------------------------
            # 1. Remove duplicate chunks/embeddings.
            # ----------------------------------------------------------
            unique_results = self._deduplicate(results)

            # ----------------------------------------------------------
            # 2. Select evidence while preserving:
            #    - company coverage
            #    - year coverage
            #    - relevance
            #    - token budget
            # ----------------------------------------------------------
            selected = self._select_results(
                processed_query,
                unique_results,
            )

            # ----------------------------------------------------------
            # 3. Build immutable evidence items.
            #
            #    Character truncation remains a final safety layer.
            # ----------------------------------------------------------
            evidence_items = self._build_evidence_items(
                selected, processed_query=processed_query
            )

            requested_tickers = self._requested_tickers(processed_query)
            if (_is_entity_discovery_query(processed_query)
                    and self._company_registry is not None):
                requested_tickers = {
                    str(ticker).strip().upper()
                    for ticker in self._company_registry.tickers
                }
            requested_years = self._requested_years(processed_query)
            expected_company_scope = (
                {str(t).strip().upper() for t in self._company_registry.tickers}
                if _is_entity_discovery_query(processed_query) and self._company_registry is not None
                else set(requested_tickers)
            )
            dual_coverage = evaluate_dual_coverage(
                processed_query, evidence_items,
                expected_tickers=expected_company_scope or None,
                years=requested_years or None,
            )
            logger.info(
                "DUAL_COVERAGE company=%.3f (%d/%d) question=%.3f (%d/%d) joint=%.3f "
                "missing_companies=%s missing_requirements=%s",
                dual_coverage.company_coverage,
                len(dual_coverage.companies_supported & dual_coverage.companies_required),
                len(dual_coverage.companies_required),
                dual_coverage.question_coverage,
                len(dual_coverage.requirements_supported & dual_coverage.requirements_required),
                len(dual_coverage.requirements_required),
                dual_coverage.joint_coverage,
                sorted(dual_coverage.missing_companies),
                sorted(dual_coverage.missing_requirements, key=str),
            )
            final_tickers = {
                str(item.chunk.metadata.ticker).strip().upper()
                for item in evidence_items
            }
            final_pairs = {
                (str(item.chunk.metadata.ticker).strip().upper(), year)
                for item in evidence_items
                for year in evidence_coverage_years(item)
            }
            missing_pairs = {
                (ticker, year)
                for ticker in requested_tickers
                for year in requested_years
            } - final_pairs
            missing_tickers = requested_tickers - final_tickers
            if _is_entity_discovery_query(processed_query):
                logger.info(
                    "ENTITY_DISCOVERY_CONTEXT_COVERAGE requested=%d represented=%d "
                    "missing=%s evidence_items=%d.",
                    len(requested_tickers), len(final_tickers),
                    sorted(missing_tickers), len(evidence_items),
                )
                if is_revenue_driver_query(processed_query):
                    relevant_tickers = {
                        str(item.chunk.metadata.ticker).strip().upper()
                        for item in evidence_items
                        if is_revenue_driver_evidence(processed_query, item)
                    }
                    logger.info(
                        "ENTITY_DISCOVERY_RELEVANT_COVERAGE requested=%d relevant=%d missing=%s",
                        len(requested_tickers), len(relevant_tickers),
                        sorted(requested_tickers - relevant_tickers),
                    )
                if requests_latest_filing(processed_query):
                    latest_years = (
                        self._company_registry.latest_fiscal_years
                        if self._company_registry is not None else {}
                    )
                    latest_covered = {
                        str(item.chunk.metadata.ticker).strip().upper()
                        for item in evidence_items
                        if latest_years.get(str(item.chunk.metadata.ticker).strip().upper())
                        == int(item.chunk.metadata.fiscal_year or -1)
                    }
                    logger.info(
                        "ENTITY_DISCOVERY_LATEST_FILING_COVERAGE requested=%d latest=%d missing=%s",
                        len(requested_tickers), len(latest_covered),
                        sorted(requested_tickers - latest_covered),
                    )
            if missing_pairs or missing_tickers:
                logger.warning(
                    "Final context coverage incomplete: pairs=%s, tickers=%s",
                    sorted(missing_pairs), sorted(missing_tickers),
                )

            required = required_coverage_keys(
                processed_query,
                years=requested_years,
                expected_tickers=expected_company_scope or None,
            )
            supported = set()
            for item in evidence_items:
                supported.update(evaluate_requirement_coverage(
                    processed_query,
                    item,
                    years=requested_years,
                    expected_tickers=expected_company_scope or None,
                ).supported)
            if required - supported:
                logger.warning(
                    "Final retained context missing requirement cells: %s",
                    sorted(required - supported, key=str),
                )

            # ----------------------------------------------------------
            # 4. Build statistics.
            # ----------------------------------------------------------
            statistics = self._build_statistics(
                input_count=len(results),
                unique_count=len(unique_results),
                evidence_items=evidence_items,
            )

            # ----------------------------------------------------------
            # 5. Build final context package.
            # ----------------------------------------------------------
            package = ContextPackage(
                original_query=processed_query.original_query,
                search_query=processed_query.search_query,
                intent=processed_query.intent,
                query_metadata=processed_query.metadata,
                filing_type=processed_query.metadata.filing_type,
                evidence_items=tuple(evidence_items),
                statistics=statistics,
            )

        except ContextBuildError:
            raise

        except (ValidationError, ValueError, TypeError) as exc:
            logger.exception(
                "Context package validation failed."
            )
            raise ContextBuildError(
                "Failed to construct a valid evidence context package."
            ) from exc

        logger.info(
            "Context contains %d evidence item(s), %d compan%s, "
            "%d fiscal year(s), and %d truncated item(s).",
            package.statistics.evidence_count,
            len(package.statistics.companies_represented),
            (
                "y"
                if len(package.statistics.companies_represented) == 1
                else "ies"
            ),
            len(package.statistics.fiscal_years_represented),
            package.statistics.truncated_count,
        )

        return package

    # ==================================================================
    # INPUT VALIDATION
    # ==================================================================

    @staticmethod
    def _validate_inputs(
        processed_query: ProcessedQuery,
        results: list[RetrievalResult],
    ) -> None:
        """Validate query, result collection, evidence, and 10-K scope."""

        if not isinstance(processed_query, ProcessedQuery):
            raise ContextBuildValidationError(
                "processed_query must be a ProcessedQuery instance."
            )

        if processed_query.metadata.filing_type != FilingType.TEN_K:
            raise ContextBuildValidationError(
                "ContextBuilder supports SEC 10-K queries only."
            )

        if results is None:
            raise ContextBuildValidationError(
                "results cannot be None."
            )

        if not isinstance(results, list):
            raise ContextBuildValidationError(
                "results must be a list."
            )

        for index, result in enumerate(results):

            if not isinstance(result, RetrievalResult):
                raise ContextBuildValidationError(
                    f"results[{index}] must be a RetrievalResult."
                )

            if result.rank < 1:
                raise ContextBuildValidationError(
                    f"results[{index}] rank must be positive."
                )

            if result.chunk is None:
                raise ContextBuildValidationError(
                    f"results[{index}] must contain a chunk."
                )

            if not isinstance(result.chunk.content, str):
                raise ContextBuildValidationError(
                    f"results[{index}] chunk content must be a string."
                )

            if result.chunk.metadata.filing_type != FilingType.TEN_K:
                raise ContextBuildValidationError(
                    f"results[{index}] is not SEC 10-K evidence."
                )

    # ==================================================================
    # DEDUPLICATION
    # ==================================================================

    @classmethod
    def _deduplicate(
        cls,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Retain the strongest ranked occurrence for each identity."""

        ordered = sorted(
            enumerate(results),
            key=lambda item: cls._quality_key(
                item[1],
                item[0],
            ),
        )

        accepted: list[tuple[int, RetrievalResult]] = []

        chunk_ids: set[str] = set()
        embedding_ids: set[str] = set()

        for original_index, result in ordered:

            if result.chunk.chunk_id in chunk_ids:
                continue

            if result.embedding_id in embedding_ids:
                continue

            accepted.append(
                (original_index, result)
            )

            chunk_ids.add(result.chunk.chunk_id)
            embedding_ids.add(result.embedding_id)

        # Restore original ranked input order.
        accepted.sort(
            key=lambda item: item[0]
        )

        return [
            result
            for _, result in accepted
        ]

    @staticmethod
    def _quality_key(
        result: RetrievalResult,
        original_index: int,
    ) -> tuple[float, float, float, int, int, str, str]:
        """Return deterministic strongest-occurrence ordering."""

        rerank = result.chunk.rerank_score

        return (
            float(result.rank),
            -(
                float(rerank)
                if rerank is not None
                else float("-inf")
            ),
            -float(result.score),
            original_index,
            len(result.chunk.content),
            result.chunk.chunk_id,
            result.embedding_id,
        )

    # ==================================================================
    # COVERAGE + TOKEN-AWARE SELECTION
    # ==================================================================

    def _reserve_additional_metric_evidence(
        self,
        *,
        processed_query: ProcessedQuery,
        results: list[RetrievalResult],
        requested_tickers: set[str],
        requested_years: set[int],
        selected: list[RetrievalResult],
        selected_ids: set[str],
        selected_embedding_ids: set[str],
        remaining_tokens: int,
        remaining_characters: int,
        max_items: int,
    ) -> tuple[
        list[RetrievalResult],
        set[str],
        set[str],
        int,
        int,
    ]:
        """
        Reserve exact evidence for explicitly requested compound metrics.

        This additive pass activates only when the query requests two or
        more controlled financial metrics. Existing context-selection logic
        remains authoritative for all other questions.
        """
        metric_families = requested_metric_families(
            processed_query.original_query
        )

        if len(metric_families) <= 1:
            return (
                selected,
                selected_ids,
                selected_embedding_ids,
                remaining_tokens,
                remaining_characters,
            )

        if not requested_tickers:
            return (
                selected,
                selected_ids,
                selected_embedding_ids,
                remaining_tokens,
                remaining_characters,
            )

        year_targets: tuple[int | None, ...] = (
            tuple(
                sorted(
                    requested_years
                )
            )
            if requested_years
            else (None,)
        )

        for ticker in sorted(
            requested_tickers
        ):
            for fiscal_year in year_targets:
                for metric_family in metric_families:
                    if len(selected) >= max_items:
                        return (
                            selected,
                            selected_ids,
                            selected_embedding_ids,
                            remaining_tokens,
                            remaining_characters,
                        )

                    target_already_covered = any(
                        (
                            str(
                                result
                                .chunk
                                .metadata
                                .ticker
                            ).strip().upper()
                            == ticker
                            and (
                                fiscal_year is None
                                or (
                                    result
                                    .chunk
                                    .metadata
                                    .fiscal_year
                                    == fiscal_year
                                )
                            )
                            and match_financial_metric(
                                metric_family,
                                " ".join(
                                    value
                                    for value in (
                                        result.chunk.title,
                                        result.chunk.content,
                                    )
                                    if value
                                ),
                            ).satisfies_numerical_requirement
                        )
                        for result in selected
                    )

                    if target_already_covered:
                        continue

                    eligible: list[
                        tuple[
                            RetrievalResult,
                            int,
                            float,
                        ]
                    ] = []

                    for result in results:
                        metadata = (
                            result.chunk.metadata
                        )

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

                        if (
                            result.chunk.chunk_id
                            in selected_ids
                        ):
                            continue

                        if (
                            result.embedding_id
                            in selected_embedding_ids
                        ):
                            continue

                        candidate_text = " ".join(
                            value
                            for value in (
                                result.chunk.title,
                                result.chunk.content,
                            )
                            if value
                        )

                        metric_match = match_financial_metric(
                            metric_family,
                            candidate_text,
                        )

                        metric_score = metric_match.score

                        if metric_score < 0.90:
                            continue

                        token_cost, character_cost = self._candidate_cost(result)
                        if (character_cost <= 0 or token_cost > remaining_tokens
                                or character_cost > remaining_characters):
                            continue

                        eligible.append(
                            (
                                result,
                                token_cost,
                                metric_score,
                            )
                        )

                    if not eligible:
                        logger.info(
                            "No exact context metric evidence: "
                            "ticker=%s, fiscal_year=%s, "
                            "metric=%s.",
                            ticker,
                            fiscal_year,
                            metric_family,
                        )
                        continue

                    (
                        winner,
                        token_cost,
                        metric_score,
                    ) = min(
                        eligible,
                        key=lambda item: (
                            -item[2],
                            -self._relevance_score(
                                item[0]
                            ),
                            -self._evidence_quality_score(
                                item[0]
                            ),
                            item[0].rank,
                            item[0].chunk.chunk_id,
                            item[0].embedding_id,
                        ),
                    )

                    selected.append(
                        winner
                    )

                    selected_ids.add(
                        winner.chunk.chunk_id
                    )

                    selected_embedding_ids.add(
                        winner.embedding_id
                    )

                    remaining_tokens -= token_cost
                    remaining_characters -= self._candidate_cost(winner)[1]

                    logger.info(
                        "Reserved additional context metric "
                        "evidence: ticker=%s, "
                        "fiscal_year=%s, metric=%s, "
                        "chunk=%s, metric_match=%.2f, "
                        "tokens=%d.",
                        ticker,
                        fiscal_year,
                        metric_family,
                        winner.chunk.chunk_id,
                        metric_score,
                        token_cost,
                    )

        return (
            selected,
            selected_ids,
            selected_embedding_ids,
            remaining_tokens,
            remaining_characters,
        )

    @staticmethod
    def _is_compact_numerical_query(
        processed_query: ProcessedQuery,
        requested_tickers: set[str],
        requested_years: set[int],
    ) -> bool:
        """
        Return whether a query needs a compact direct-numerical context.

        Compact mode is limited to one company, at most one fiscal year,
        exactly one controlled financial metric, and no comparison or
        cross-company synthesis.
        """
        metric_families = requested_metric_families(
            processed_query.original_query
        )

        financial_intents = {
            QueryIntent.FINANCIAL_PERFORMANCE,
            QueryIntent.REVENUE_AND_GROWTH,
            QueryIntent.COST_AND_INVESTMENT,
            QueryIntent.WORKING_CAPITAL,
        }

        requirements = processed_query.requirements
        complex_needs = bool(requirements and any(
            r.requirement_type.value in (
                "explanatory", "comparative", "calculation",
                "category_mapping", "strategy",
            ) for r in requirements.requirements
        ))
        return (
            not complex_needs
            and processed_query.intent
            in financial_intents
            and len(requested_tickers) == 1
            and len(requested_years) <= 1
            and len(metric_families) == 1
            and not (
                processed_query
                .metadata
                .is_comparison
            )
            and not (
                processed_query
                .metadata
                .is_cross_entity_synthesis
            )
        )

    def _select_results(
        self,
        processed_query: ProcessedQuery,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """
        Select evidence using pair-aware coverage and token budgeting.

        For year-specific queries, coverage is measured using requested
        ticker-year pairs.

        For year-unspecified queries, coverage is measured using requested
        companies.

        Direct one-company, one-year, one-metric numerical questions use
        a smaller evidence budget to preserve provider-request headroom.
        """
        if not results:
            return []

        requested_tickers = (
            self._requested_tickers(
                processed_query
            )
        )
        entity_discovery = _is_entity_discovery_query(processed_query)
        if entity_discovery:
            if self._company_registry is not None:
                requested_tickers = {
                    str(ticker).strip().upper()
                    for ticker in self._company_registry.tickers
                }
            elif not requested_tickers:
                requested_tickers = {
                    str(result.chunk.metadata.ticker).strip().upper()
                    for result in results if result.chunk.metadata.ticker
                }

        requested_years = (
            self._requested_years(
                processed_query
            )
        )

        compact_numerical = (
            self._is_compact_numerical_query(
                processed_query,
                requested_tickers,
                requested_years,
            )
        )

        effective_max_items = (
            min(self._config.max_evidence_items, 4)
            if compact_numerical
            else self._config.max_evidence_items
        )
        if entity_discovery:
            # Preserve one short evidence item per company when available.
            # The token and character budgets remain hard safety limits.
            effective_max_items = min(
                len(results), max(effective_max_items, len(requested_tickers))
            )

        effective_token_budget = (
            min(
                self._config.max_context_tokens,
                1800,
            )
            if compact_numerical
            else self._config.max_context_tokens
        )

        if compact_numerical:
            logger.info(
                "Using compact numerical context: "
                "max_items=%d, token_budget=%d.",
                effective_max_items,
                effective_token_budget,
            )

        required_pairs: set[
            tuple[str, int]
        ] = {
            (
                ticker,
                fiscal_year,
            )
            for ticker in requested_tickers
            for fiscal_year in requested_years
        }

        company_only_coverage = bool(
            requested_tickers
            and not requested_years
        )

        coverage_required = bool(
            required_pairs
            or company_only_coverage
            or (
                processed_query
                .metadata
                .is_comparison
            )
            or (
                processed_query
                .metadata
                .is_cross_entity_synthesis
            )
        )

        if not self._config.preserve_coverage and not entity_discovery:
            return self._select_by_budget(
                results,
                requested_tickers=(
                    requested_tickers
                ),
                requested_years=(
                    requested_years
                ),
                coverage_required=(
                    coverage_required
                ),
                max_items=effective_max_items,
                token_budget=(
                    effective_token_budget
                ),
            )

        selected: list[
            RetrievalResult
        ] = []

        selected_ids: set[str] = set()
        selected_embedding_ids: set[str] = set()

        covered_pairs: set[
            tuple[str, int]
        ] = set()

        covered_tickers: set[str] = set()

        remaining_tokens = effective_token_budget
        remaining_characters = self._config.max_context_characters

        candidates = list(
            results
        )

        if entity_discovery:
            # For discovery, company representation is the primary objective.
            # Reserve one compact item per company before secondary requirement
            # evidence can consume the limited context budget.
            (
                selected, selected_ids, selected_embedding_ids,
                remaining_tokens, remaining_characters,
            ) = self._reserve_required_coverage(
                results=results,
                requested_tickers=requested_tickers,
                requested_years=requested_years,
                selected=selected,
                selected_ids=selected_ids,
                selected_embedding_ids=selected_embedding_ids,
                remaining_tokens=remaining_tokens,
                remaining_characters=remaining_characters,
                max_items=effective_max_items,
                processed_query=processed_query,
                max_item_characters=self._discovery_item_char_limit(len(requested_tickers)),
            )
            (
                selected, selected_ids, selected_embedding_ids,
                remaining_tokens, remaining_characters,
            ) = self._reserve_requirement_evidence(
                processed_query=processed_query,
                results=results,
                selected=selected,
                selected_ids=selected_ids,
                selected_embedding_ids=selected_embedding_ids,
                remaining_tokens=remaining_tokens,
                remaining_characters=remaining_characters,
                max_items=effective_max_items,
                requested_years=requested_years,
            )
        else:
            (
                selected,
                selected_ids,
                selected_embedding_ids,
                remaining_tokens,
                remaining_characters,
            ) = self._reserve_requirement_evidence(
                processed_query=processed_query,
                results=results,
                selected=selected,
                selected_ids=selected_ids,
                selected_embedding_ids=selected_embedding_ids,
                remaining_tokens=remaining_tokens,
                remaining_characters=remaining_characters,
                max_items=effective_max_items,
                requested_years=requested_years,
            )
            (
                selected, selected_ids, selected_embedding_ids,
                remaining_tokens, remaining_characters,
            ) = self._reserve_required_coverage(
                results=results,
                requested_tickers=requested_tickers,
                requested_years=requested_years,
                selected=selected,
                selected_ids=selected_ids,
                selected_embedding_ids=selected_embedding_ids,
                remaining_tokens=remaining_tokens,
                remaining_characters=remaining_characters,
                max_items=effective_max_items,
                processed_query=processed_query,
            )

        (
            selected,
            selected_ids,
            selected_embedding_ids,
            remaining_tokens,
            remaining_characters,
        ) = self._reserve_additional_metric_evidence(
            processed_query=processed_query,
            results=results,
            requested_tickers=requested_tickers,
            requested_years=requested_years,
            selected=selected,
            selected_ids=selected_ids,
            selected_embedding_ids=(
                selected_embedding_ids
            ),
            remaining_tokens=remaining_tokens,
            remaining_characters=remaining_characters,
            max_items=effective_max_items,
        )

        # Initialize company/year coverage from metric evidence
        # preselected by the additive metric pass and requirement pass.
        for reserved_result in selected:
            metadata = (
                reserved_result
                .chunk
                .metadata
            )

            ticker = str(
                metadata.ticker
            ).strip().upper()

            candidate_years = {
                int(year)
                for year in evidence_coverage_years(
                    reserved_result
                )
            }

            covered_pairs.update(
                {
                    (
                        ticker,
                        fiscal_year,
                    )
                    for fiscal_year
                    in candidate_years
                    if (
                        ticker in requested_tickers
                        and fiscal_year
                        in requested_years
                    )
                }
            )

            if ticker in requested_tickers:
                covered_tickers.add(
                    ticker
                )

        covered_requirements = set()
        for reserved_result in selected:
            covered_requirements.update(evaluate_requirement_coverage(
                processed_query, reserved_result, years=requested_years
            ).supported)
        candidates = [
            candidate
            for candidate in candidates
            if (
                candidate.chunk.chunk_id
                not in selected_ids
                and candidate.embedding_id
                not in selected_embedding_ids
            )
        ]

        while candidates:
            if (
                len(selected)
                >= effective_max_items
            ):
                break

            best_result: (
                RetrievalResult | None
            ) = None

            best_utility = float(
                "-inf"
            )

            best_tokens = 0
            best_characters = 0

            for result in candidates:
                if (
                    result.chunk.chunk_id
                    in selected_ids
                    or result.embedding_id
                    in selected_embedding_ids
                ):
                    continue

                token_cost, character_cost = self._candidate_cost(result)

                if (token_cost > remaining_tokens
                        or character_cost > remaining_characters
                        or character_cost <= 0):
                    continue

                metadata = (
                    result.chunk.metadata
                )

                ticker = str(
                    metadata.ticker
                ).strip().upper()

                candidate_years = {
                    int(year)
                    for year
                    in evidence_coverage_years(
                        result
                    )
                }

                candidate_pairs = {
                    (
                        ticker,
                        fiscal_year,
                    )
                    for fiscal_year
                    in candidate_years
                    if (
                        ticker
                        in requested_tickers
                        and fiscal_year
                        in requested_years
                    )
                }

                pair_gain = len(
                    (
                        candidate_pairs
                        & required_pairs
                    )
                    - covered_pairs
                )

                entity_gain = 0

                if (
                    company_only_coverage
                    and ticker
                    in requested_tickers
                    and ticker
                    not in covered_tickers
                ):
                    entity_gain = 1

                relevance = (
                    self._relevance_score(
                        result
                    )
                )

                evidence_quality = (
                    self._evidence_quality_score(
                        result
                    )
                )

                pair_efficiency = (
                    pair_gain
                    / max(
                        token_cost,
                        1,
                    )
                )

                already_same_entity = (
                    ticker
                    in covered_tickers
                )

                redundant_pairs = len(
                    candidate_pairs
                    & covered_pairs
                )

                redundancy_penalty = (
                    0.10
                    if already_same_entity
                    else 0.0
                )

                redundancy_penalty += (
                    0.05
                    * redundant_pairs
                )

                coverage_bonus = 0.0

                if coverage_required:
                    coverage_bonus += (
                        2.00
                        * pair_gain
                    )

                coverage_bonus += (
                    1.50
                    * entity_gain
                )

                supported_requirements = evaluate_requirement_coverage(
                    processed_query, result, years=requested_years
                ).supported
                requirement_gain = len(supported_requirements - covered_requirements)
                redundancy_penalty += 0.10 * len(supported_requirements & covered_requirements)
                utility = (
                    relevance
                    + 2.0 * requirement_gain
                    + coverage_bonus
                    + 0.50
                    * evidence_quality
                    + 0.25
                    * pair_efficiency
                    - redundancy_penalty
                )

                if (
                    utility > best_utility
                    or (
                        math.isclose(
                            utility,
                            best_utility,
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                        and (
                            self._tie_break_key(
                                result
                            )
                            < self._tie_break_key(
                                best_result
                            )
                        )
                    )
                ):
                    best_result = result
                    best_utility = utility
                    best_tokens = token_cost
                    best_characters = character_cost

            if best_result is None:
                break

            selected.append(
                best_result
            )

            selected_ids.add(
                best_result.chunk.chunk_id
            )

            selected_embedding_ids.add(
                best_result.embedding_id
            )

            remaining_tokens -= best_tokens
            remaining_characters -= best_characters

            metadata = (
                best_result
                .chunk
                .metadata
            )

            ticker = str(
                metadata.ticker
            ).strip().upper()

            candidate_years = {
                int(year)
                for year
                in evidence_coverage_years(
                    best_result
                )
            }

            covered_pairs.update(
                {
                    (
                        ticker,
                        fiscal_year,
                    )
                    for fiscal_year
                    in candidate_years
                    if (
                        ticker
                        in requested_tickers
                        and fiscal_year
                        in requested_years
                    )
                }
            )

            if ticker in requested_tickers:
                covered_tickers.add(
                    ticker
                )

            covered_requirements.update(evaluate_requirement_coverage(
                processed_query, best_result, years=requested_years
            ).supported)
            candidates.remove(
                best_result
            )

        input_order = {
            result.chunk.chunk_id: index
            for index, result
            in enumerate(
                results
            )
        }

        selected.sort(
            key=lambda result: (
                input_order[
                    result.chunk.chunk_id
                ]
            )
        )

        logger.info(
            "Context selection retained %d/%d result(s); "
            "estimated evidence tokens=%d/%d.",
            len(selected),
            len(results),
            sum(self._candidate_cost(result)[0] for result in selected),
            effective_token_budget,
        )

        if coverage_required:
            missing_pairs = (
                required_pairs
                - covered_pairs
            )

            missing_tickers = (
                requested_tickers
                - covered_tickers
            )

            if (
                missing_pairs
                or (
                    company_only_coverage
                    and missing_tickers
                )
            ):
                logger.warning(
                    "Context selection could not fully satisfy "
                    "requested coverage. Missing pairs=%s, "
                    "missing tickers=%s.",
                    sorted(
                        missing_pairs
                    ),
                    sorted(
                        missing_tickers
                    ),
                )

        required = required_coverage_keys(processed_query, years=requested_years)
        if required - covered_requirements:
            logger.warning(
                "Context selection missing requirement cells: %s",
                sorted(required - covered_requirements, key=str),
            )
        return selected

    def _reserve_requirement_evidence(
        self,
        *,
        processed_query: ProcessedQuery,
        results: list[RetrievalResult],
        selected: list[RetrievalResult],
        selected_ids: set[str],
        selected_embedding_ids: set[str],
        remaining_tokens: int,
        remaining_characters: int,
        max_items: int,
        requested_years: set[int],
    ) -> tuple[list[RetrievalResult], set[str], set[str], int, int]:
        """Reserve evidence for uncovered requirement cells before relevance fill.

        This gives explanatory/comparative/strategy requirements an explicit
        reservation pass instead of relying only on a small utility bonus in
        the later greedy selector.
        """
        required = set(required_coverage_keys(
            processed_query,
            years=requested_years,
        ))
        if not required:
            return (
                selected, selected_ids, selected_embedding_ids,
                remaining_tokens, remaining_characters,
            )

        covered = set()
        for item in selected:
            covered.update(evaluate_requirement_coverage(
                processed_query, item, years=requested_years
            ).supported)
        missing = required - covered

        while missing and len(selected) < max_items:
            eligible = []
            for result in results:
                if (result.chunk.chunk_id in selected_ids
                        or result.embedding_id in selected_embedding_ids):
                    continue
                support = set(evaluate_requirement_coverage(
                    processed_query, result, years=requested_years
                ).supported)
                gains = support & missing
                if not gains:
                    continue
                tokens, chars = self._candidate_cost(result)
                if chars <= 0 or tokens > remaining_tokens or chars > remaining_characters:
                    continue
                eligible.append((result, gains, tokens, chars))

            if not eligible:
                break

            winner, gains, tokens, chars = max(
                eligible,
                key=lambda row: (
                    len(row[1]),
                    self._relevance_score(row[0]),
                    self._evidence_quality_score(row[0]),
                    -row[2],
                    -row[0].rank,
                    row[0].chunk.chunk_id,
                ),
            )
            selected.append(winner)
            selected_ids.add(winner.chunk.chunk_id)
            selected_embedding_ids.add(winner.embedding_id)
            remaining_tokens -= tokens
            remaining_characters -= chars
            covered.update(gains)
            missing = required - covered

        if missing:
            logger.warning(
                "Requirement reservation could not satisfy %d cell(s): %s",
                len(missing),
                sorted(missing, key=str),
            )
        else:
            logger.info(
                "Requirement reservation satisfied %d requirement cell(s).",
                len(required),
            )

        return (
            selected, selected_ids, selected_embedding_ids,
            remaining_tokens, remaining_characters,
        )

    def _reserve_required_coverage(
        self, *, results: list[RetrievalResult],
        requested_tickers: set[str], requested_years: set[int],
        selected: list[RetrievalResult], selected_ids: set[str],
        selected_embedding_ids: set[str], remaining_tokens: int,
        remaining_characters: int, max_items: int,
        processed_query: ProcessedQuery | None = None,
        max_item_characters: int | None = None,
    ) -> tuple[list[RetrievalResult], set[str], set[str], int, int]:
        """Reserve feasible company-year evidence with actual requirement support."""
        if not requested_tickers:
            return selected, selected_ids, selected_embedding_ids, remaining_tokens, remaining_characters

        targets = [(ticker, year) for ticker in sorted(requested_tickers)
                   for year in (sorted(requested_years) if requested_years else [None])]
        # Prefer evidence that covers multiple missing targets per slot.
        missing = set(targets)
        while missing and len(selected) < max_items:
            eligible = []
            for result in results:
                if (result.chunk.chunk_id in selected_ids
                        or result.embedding_id in selected_embedding_ids):
                    continue
                ticker = str(result.chunk.metadata.ticker).strip().upper()
                years = evidence_coverage_years(result)
                gains = {(t, y) for t, y in missing
                         if t == ticker and (y is None or y in years)}
                if not gains:
                    continue
                if processed_query is not None and _is_entity_discovery_query(processed_query):
                    latest_years = (
                        self._company_registry.latest_fiscal_years
                        if self._company_registry is not None and requests_latest_filing(processed_query) else {}
                    )
                    expected_latest = latest_years.get(ticker)
                    ticker_candidates = [
                        row for row in results
                        if str(row.chunk.metadata.ticker).strip().upper() == ticker
                    ]
                    has_latest_candidate = any(
                        int(row.chunk.metadata.fiscal_year or -1) == int(expected_latest)
                        for row in ticker_candidates
                    ) if expected_latest is not None else False
                    if has_latest_candidate and int(result.chunk.metadata.fiscal_year or -1) != int(expected_latest):
                        continue
                tokens, chars = self._candidate_cost(result, max_characters=max_item_characters)
                if chars <= 0 or tokens > remaining_tokens or chars > remaining_characters:
                    continue
                eligible.append((result, gains, tokens, chars))
            if not eligible:
                break
            winner, gains, tokens, chars = min(
                eligible,
                key=lambda row: (
                    -revenue_driver_score(processed_query, row[0])
                    if processed_query is not None and _is_entity_discovery_query(processed_query) else 0.0,
                    -len(evaluate_requirement_coverage(
                        processed_query, row[0], years=requested_years
                    ).supported) if processed_query is not None else 0,
                    -len(row[1]),
                    row[3] if max_item_characters is not None else 0,
                    -self._relevance_score(row[0]),
                    -self._evidence_quality_score(row[0]),
                    row[0].rank, row[0].chunk.chunk_id),
            )
            selected.append(winner)
            selected_ids.add(winner.chunk.chunk_id)
            selected_embedding_ids.add(winner.embedding_id)
            remaining_tokens -= tokens
            remaining_characters -= chars
            missing -= gains
        if missing:
            logger.warning("Could not reserve all feasible coverage targets: %s", sorted(missing, key=str))
        return selected, selected_ids, selected_embedding_ids, remaining_tokens, remaining_characters

    # ==================================================================
    # BUDGET-ONLY SELECTION
    # ==================================================================

    def _select_by_budget(
        self,
        results: list[RetrievalResult],
        *,
        requested_tickers: set[str],
        requested_years: set[int],
        coverage_required: bool,
        max_items: int,
        token_budget: int,
    ) -> list[RetrievalResult]:
        """
        Select strongest ranked evidence within the effective budget.

        The requested coverage arguments remain available for consistent
        selection-method signatures and future diagnostics.
        """
        selected: list[
            RetrievalResult
        ] = []

        remaining_tokens = (
            token_budget
        )

        covered_tickers: set[str] = set()
        covered_years: set[int] = set()

        for result in results:
            if len(selected) >= max_items:
                break

            token_cost = (
                self._estimate_tokens(
                    result.chunk.content
                )
            )

            if token_cost > remaining_tokens:
                continue

            selected.append(
                result
            )

            remaining_tokens -= token_cost

            metadata = (
                result.chunk.metadata
            )

            ticker = str(
                metadata.ticker
            ).strip().upper()

            if ticker:
                covered_tickers.add(
                    ticker
                )

            covered_years.update(
                int(year)
                for year
                in evidence_coverage_years(
                    result
                )
            )

        logger.info(
            "Budget-only context selection retained %d/%d "
            "result(s); estimated evidence tokens=%d/%d.",
            len(selected),
            len(results),
            self._estimate_total_tokens(
                selected
            ),
            token_budget,
        )

        if coverage_required:
            missing_tickers = (
                requested_tickers
                - covered_tickers
            )

            missing_years = (
                requested_years
                - covered_years
            )

            if (
                missing_tickers
                or missing_years
            ):
                logger.warning(
                    "Budget-only context selection could not "
                    "fully satisfy requested coverage. "
                    "Missing tickers=%s, missing years=%s.",
                    sorted(
                        missing_tickers
                    ),
                    sorted(
                        missing_years
                    ),
                )

        return selected

    # ==================================================================
    # SCORING HELPERS
    # ==================================================================

    @classmethod
    def _estimate_tokens(
        cls,
        content: str,
    ) -> int:
        """Estimate token count deterministically.

        This deliberately avoids adding a tokenizer dependency to the
        retrieval/context layer.

        The estimate is:

            ceil(characters / 4)

        This is only used for budget selection. The actual model
        tokenizer remains the final authority at generation time.
        """
        if not content:
            return 1

        return max(
            1,
            math.ceil(
                len(content)
                / cls._CHARS_PER_TOKEN
            ),
        )

    @classmethod
    def _estimate_total_tokens(
        cls,
        results: list[RetrievalResult],
    ) -> int:
        """Estimate total evidence tokens."""

        return sum(
            cls._estimate_tokens(
                result.chunk.content
            )
            for result in results
        )

    @staticmethod
    def _requested_tickers(
        processed_query: ProcessedQuery,
    ) -> set[str]:
        """Return normalized requested company tickers."""

        return {
            ticker.upper().strip()
            for ticker in processed_query.metadata.tickers
            if ticker
        }

    @staticmethod
    def _requested_years(
        processed_query: ProcessedQuery,
    ) -> set[int]:
        """Return effective requested years using shared query semantics."""

        try:
            return {
                int(year)
                for year in resolve_requested_years(
                    processed_query
                )
            }

        except (
            TypeError,
            TemporalResolutionError,
        ) as exc:
            raise ContextBuildValidationError(
                "Failed to resolve requested fiscal years."
            ) from exc


    @staticmethod
    def _relevance_score(
        result: RetrievalResult,
    ) -> float:
        """Return the strongest available relevance signal."""

        rerank = result.chunk.rerank_score

        if rerank is not None:
            return float(rerank)

        return float(result.score)

    @staticmethod
    def _evidence_quality_score(
        result: RetrievalResult,
    ) -> float:
        """Return a light evidence-type quality preference.

        This is intentionally weaker than reranker relevance.

        The reranker remains responsible for determining semantic and
        metric relevance.
        """

        chunk_type = result.chunk.metadata.chunk_type

        raw = getattr(
            chunk_type,
            "value",
            chunk_type,
        )

        text = str(raw).upper()

        if "TABLE_ROW" in text:
            return 1.00

        if "FINANCIAL" in text:
            return 0.95

        if "TABLE_FULL" in text:
            return 0.90

        if "TABLE_OVERVIEW" in text:
            return 0.85

        if "SECTION_SUMMARY" in text:
            return 0.75

        if "NARRATIVE" in text:
            return 0.65

        return 0.50

    @staticmethod
    def _tie_break_key(
        result: RetrievalResult | None,
    ) -> tuple[float, float, int, str]:
        """Deterministic tie-breaking key."""

        if result is None:
            return (
                float("inf"),
                float("inf"),
                10**9,
                "",
            )

        rerank = result.chunk.rerank_score

        return (
            -(
                float(rerank)
                if rerank is not None
                else float("-inf")
            ),
            -float(result.score),
            result.rank,
            result.chunk.chunk_id,
        )

    # ==================================================================
    # EVIDENCE ITEM BUILDING
    # ==================================================================

    def _build_evidence_items(
        self,
        selected: list[RetrievalResult],
        processed_query: ProcessedQuery | None = None,
    ) -> list[EvidenceItem]:
        """Copy selected chunks and enforce final text limits.

        Token-aware selection has already happened.

        This character-based limit is retained as a second safety layer
        so that unusually token-dense text cannot create an unexpectedly
        large prompt.
        """

        evidence_items: list[EvidenceItem] = []

        remaining = (
            self._config.max_context_characters
        )
        discovery_limit = None
        if processed_query is not None and _is_entity_discovery_query(processed_query):
            requested = self._requested_tickers(processed_query)
            if self._company_registry is not None:
                requested = {str(t).strip().upper() for t in self._company_registry.tickers}
            discovery_limit = self._discovery_item_char_limit(len(requested))

        for result in selected:

            if remaining <= 0:
                break

            original_content = result.chunk.content

            allowed = min(
                self._config.max_item_characters,
                remaining,
                discovery_limit if discovery_limit is not None else self._config.max_item_characters,
            )

            retained, truncated = self._truncate_content(
                original_content,
                allowed,
            )

            if not retained and original_content:
                break

            chunk_copy = result.chunk.model_copy(
                deep=True,
                update={
                    "content": retained,
                },
            )

            evidence_items.append(
                EvidenceItem(
                    context_position=(
                        len(evidence_items) + 1
                    ),
                    retrieval_rank=result.rank,
                    chunk_id=result.chunk.chunk_id,
                    embedding_id=result.embedding_id,
                    score=result.score,
                    distance=result.distance,
                    rerank_score=result.chunk.rerank_score,
                    chunk=chunk_copy,
                    content_truncated=truncated,
                    original_content_characters=(
                        len(original_content)
                    ),
                    retained_content_characters=(
                        len(retained)
                    ),
                )
            )

            remaining -= len(retained)

        return evidence_items

    # ==================================================================
    # TRUNCATION
    # ==================================================================

    def _truncate_content(
        self,
        content: str,
        allowed: int,
    ) -> tuple[str, bool]:
        """Retain a deterministic prefix and explicit truncation marker."""

        if len(content) <= allowed:
            return content, False

        marker = self._config.truncation_marker

        if allowed < len(marker):
            return "", True

        prefix_length = (
            allowed - len(marker)
        )

        return (
            f"{content[:prefix_length]}{marker}",
            True,
        )

    # ==================================================================
    # STATISTICS
    # ==================================================================

    @staticmethod
    def _build_statistics(
        *,
        input_count: int,
        unique_count: int,
        evidence_items: list[EvidenceItem],
    ) -> ContextStatistics:
        """Build ordered deterministic context statistics."""

        companies: list[str] = []
        fiscal_years: list[int] = []
        chunk_types: list[ChunkType] = []
        sections: list[str] = []

        for item in evidence_items:

            metadata = item.chunk.metadata

            if metadata.ticker not in companies:
                companies.append(
                    metadata.ticker
                )

            coverage_years = (
                evidence_coverage_years(item)
            )

            logger.debug(
                "Context evidence chunk=%s filing_year=%s "
                "coverage_years=%s.",
                item.chunk_id,
                metadata.fiscal_year,
                sorted(coverage_years),
            )

            for coverage_year in sorted(
                coverage_years
            ):
                if coverage_year not in fiscal_years:
                    fiscal_years.append(
                        coverage_year
                    )

            if metadata.chunk_type not in chunk_types:
                chunk_types.append(
                    metadata.chunk_type
                )

            if metadata.section_name not in sections:
                sections.append(
                    metadata.section_name
                )

        return ContextStatistics(
            input_result_count=input_count,
            unique_result_count=unique_count,
            evidence_count=len(evidence_items),
            total_content_characters=sum(
                item.retained_content_characters
                for item in evidence_items
            ),
            truncated_count=sum(
                1
                for item in evidence_items
                if item.content_truncated
            ),
            companies_represented=tuple(
                companies
            ),
            fiscal_years_represented=tuple(
                fiscal_years
            ),
            chunk_types_represented=tuple(
                chunk_types
            ),
            sections_represented=tuple(
                sections
            ),
        )

    def _retained_content(
        self,
        result: RetrievalResult,
        max_characters: int | None = None,
    ) -> str:
        content = result.chunk.content

        allowed = min(
            len(content),
            self._config.max_item_characters,
            max_characters if max_characters is not None else self._config.max_item_characters,
        )

        retained, _ = self._truncate_content(
            content,
            allowed,
        )

        return retained
    def _discovery_item_char_limit(self, company_count: int) -> int:
        """Allocate a compact, approximately equal evidence budget per company."""
        if company_count <= 0:
            return self._config.max_item_characters
        token_char_budget = max(1, (self._config.max_context_tokens * 4 - company_count) // company_count)
        character_budget = max(1, self._config.max_context_characters // company_count)
        return min(self._config.max_item_characters, token_char_budget, character_budget)

    def _candidate_cost(
        self, result: RetrievalResult, max_characters: int | None = None
    ) -> tuple[int, int]:
        """Shared cost of the actual retained evidence content."""
        retained = self._retained_content(result, max_characters=max_characters)
        return self._estimate_tokens(retained), len(retained)
