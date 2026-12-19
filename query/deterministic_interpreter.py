"""Deterministic extraction of explicit SEC 10-K query constraints."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Final

from query.company_registry import CompanyRegistry
from schemas.entity_scope import EntityScope, EntityScopeType
from schemas.query_intent import QueryIntent
from schemas.temporal_scope import TemporalScope, TemporalScopeType


@dataclass(frozen=True, slots=True)
class DeterministicInterpretation:
    """Explicit facts extracted deterministically from a query."""

    search_query: str
    intent: QueryIntent
    tickers: tuple[str, ...]
    fiscal_years: tuple[int, ...]
    temporal_scope: TemporalScope
    is_comparison: bool
    has_explicit_comparison: bool
    is_cross_entity_synthesis: bool
    has_explicit_cross_entity_synthesis: bool
    entity_scope: EntityScope


class DeterministicQueryInterpreter:
    """
    Extract explicit structured facts from a query.

    Company/ticker resolution is corpus-scoped through CompanyRegistry.
    This prevents arbitrary uppercase tokens such as R, D, AI, or SEC
    from being interpreted as tickers.
    """

    MIN_FISCAL_YEAR: Final[int] = 1900
    MAX_FISCAL_YEAR: Final[int] = 2100

    YEAR_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"(?<![\w-])(?:19|20)\d{2}(?![\w-])"
    )

    RANGE_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"\b(?:from|between)?\s*"
        r"((?:19|20)\d{2})"
        r"\s*(?:-|–|—|to|through)\s*"
        r"((?:19|20)\d{2})\b",
        re.IGNORECASE,
    )

    EXPLICIT_TICKER_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"\b(?:ticker|symbol)\s*[:=]?\s*\$?"
        r"([A-Za-z]{1,5})\b",
        re.IGNORECASE,
    )

    COMPARISON_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"\b(?:compare|comparison|compared|versus|vs\.?|"
        r"relative\s+to|differences?\s+between|contrast)\b",
        re.IGNORECASE,
    )

    CROSS_ENTITY_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"\b(?:across|among|industry-wide|sector-wide|"
        r"peer\s+group|group-wide|companies|firms)\b",
        re.IGNORECASE,
    )

    OVER_TIME_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"\b(?:over\s+time|over\s+the\s+years|trend|"
        r"trends|longitudinally)\b",
        re.IGNORECASE,
    )

    RECENT_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"\b(?:recent|recently|latest|current)\b",
        re.IGNORECASE,
    )

    HISTORICAL_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"\b(?:historical|historically|history|long-term)\b",
        re.IGNORECASE,
    )

    # Used only to identify bare uppercase ticker candidates.
    # The CompanyRegistry decides whether a candidate is actually valid.
    BARE_TICKER_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"(?<![A-Za-z0-9])"
        r"\$?"
        r"([A-Z]{1,5})"
        r"(?![A-Za-z0-9])"
    )

    def __init__(
        self,
        company_registry: CompanyRegistry,
    ) -> None:
        """
        Initialize the deterministic interpreter.

        Parameters
        ----------
        company_registry:
            Authoritative registry of companies/tickers present
            in the indexed corpus.
        """

        if not isinstance(
            company_registry,
            CompanyRegistry,
        ):
            raise TypeError(
                "company_registry must be a CompanyRegistry."
            )

        self._company_registry = company_registry

    def interpret(
        self,
        query: str,
    ) -> DeterministicInterpretation:
        """Extract explicit facts from a validated query."""

        normalized_query = self._normalize_query(
            query
        )

        tickers = self._extract_tickers(
            normalized_query
        )

        years = self._extract_fiscal_years(
            normalized_query
        )

        comparison = (
            self.COMPARISON_PATTERN.search(
                normalized_query
            )
            is not None
        )

        cross_entity = (
            self.CROSS_ENTITY_PATTERN.search(
                normalized_query
            )
            is not None
        )

        return DeterministicInterpretation(
            search_query=normalized_query,
            intent=QueryIntent.UNKNOWN,
            tickers=tickers,
            fiscal_years=years,
            temporal_scope=self._extract_temporal_scope(
                normalized_query,
                years,
            ),
            is_comparison=comparison,
            has_explicit_comparison=comparison,
            is_cross_entity_synthesis=cross_entity,
            has_explicit_cross_entity_synthesis=cross_entity,
            entity_scope=self._derive_entity_scope(
                tickers,
                cross_entity,
            ),
        )

    @staticmethod
    def _normalize_query(
        query: str,
    ) -> str:
        """
        Normalize query text before deterministic extraction.

        Handles:
        - HTML entities
        - curly apostrophes
        - possessive company names

        Example:
            Microsoft's R&D
            ->
            Microsoft R&D
        """

        if not isinstance(query, str):
            raise TypeError(
                "query must be a string."
            )

        normalized = html.unescape(
            query
        )

        normalized = normalized.replace(
            "’",
            "'",
        )

        normalized = re.sub(
            r"(?i)([A-Za-z])['’]s\b",
            r"\1",
            normalized,
        )

        return normalized.strip()

    def _extract_tickers(
        self,
        query: str,
    ) -> tuple[str, ...]:
        """
        Extract tickers using the corpus-scoped company registry.

        Valid sources:

        1. Company names
           Microsoft -> MSFT
           Apple -> AAPL

        2. Explicit ticker syntax
           ticker: MSFT
           symbol: AAPL

        3. Dollar ticker syntax
           $MSFT
           $AAPL

        4. Bare ticker symbols
           MSFT
           AAPL

        Bare uppercase tokens are accepted ONLY when the ticker
        exists in CompanyRegistry.
        """

        candidates: list[
            tuple[int, str]
        ] = []

        # --------------------------------------------------
        # 1. Company-name resolution
        #
        # We find the actual position of each company alias
        # in the query so that company ordering is preserved.
        # --------------------------------------------------

        normalized_query = (
            self._company_registry.normalize_text(
                query
            )
        )

        company_matches: list[
            tuple[int, str]
        ] = []

        for alias, ticker in (
            self._company_registry.aliases.items()
        ):

            if not alias:
                continue

            pattern = re.compile(
                rf"(?<![a-z0-9])"
                rf"{re.escape(alias)}"
                rf"(?![a-z0-9])"
            )

            match = pattern.search(
                normalized_query
            )

            if match is not None:
                company_matches.append(
                    (
                        match.start(),
                        ticker,
                    )
                )

        company_matches.sort(
            key=lambda item: item[0]
        )

        for position, ticker in company_matches:
            candidates.append(
                (
                    position,
                    ticker,
                )
            )

        # --------------------------------------------------
        # 2. Explicit ticker syntax
        #
        # ticker: MSFT
        # symbol: AAPL
        # --------------------------------------------------

        explicit_spans: list[
            tuple[int, int]
        ] = []

        for match in (
            self.EXPLICIT_TICKER_PATTERN
            .finditer(query)
        ):

            ticker = (
                match.group(1)
                .strip()
                .upper()
            )

            explicit_spans.append(
                (
                    match.start(),
                    match.end(),
                )
            )

            if self._company_registry.is_valid_ticker(
                ticker
            ):
                candidates.append(
                    (
                        match.start(1),
                        ticker,
                    )
                )

        # --------------------------------------------------
        # 3. Bare ticker candidates
        #
        # Examples:
        #
        # AAPL
        # MSFT
        # GOOGL
        #
        # But:
        #
        # R
        # D
        # AI
        # SEC
        #
        # are rejected unless they exist in the registry.
        # --------------------------------------------------

        for match in self.BARE_TICKER_PATTERN.finditer(
            query
        ):

            # Skip anything already covered by:
            #
            # ticker: MSFT
            # symbol: AAPL
            #
            if any(
                start <= match.start() < end
                for start, end in explicit_spans
            ):
                continue

            ticker = match.group(1)

            if self._company_registry.is_valid_ticker(
                ticker
            ):
                candidates.append(
                    (
                        match.start(1),
                        ticker,
                    )
                )

        # --------------------------------------------------
        # 4. Sort all candidates by their position
        # in the original query.
        # --------------------------------------------------

        candidates.sort(
            key=lambda item: item[0]
        )

        # --------------------------------------------------
        # 5. Remove duplicates while preserving order.
        # --------------------------------------------------

        result: list[str] = []

        for _, ticker in candidates:

            if ticker not in result:
                result.append(
                    ticker
                )

        return tuple(result)

    def _extract_fiscal_years(
        self,
        query: str,
    ) -> tuple[int, ...]:
        """Extract valid fiscal years from the query."""

        result: list[int] = []

        for match in self.YEAR_PATTERN.finditer(
            query
        ):

            year = int(
                match.group(0)
            )

            if (
                self.MIN_FISCAL_YEAR
                <= year
                <= self.MAX_FISCAL_YEAR
                and year not in result
            ):
                result.append(
                    year
                )

        return tuple(result)

    def _extract_temporal_scope(
        self,
        query: str,
        years: tuple[int, ...],
    ) -> TemporalScope:
        """Determine the explicit temporal scope."""

        range_match = (
            self.RANGE_PATTERN.search(
                query
            )
        )

        if range_match is not None:

            start_year = int(
                range_match.group(1)
            )

            end_year = int(
                range_match.group(2)
            )

            return TemporalScope(
                scope_type=TemporalScopeType.RANGE,
                start_year=min(
                    start_year,
                    end_year,
                ),
                end_year=max(
                    start_year,
                    end_year,
                ),
            )

        if len(years) == 1:

            return TemporalScope(
                scope_type=TemporalScopeType.SPECIFIC_YEAR
            )

        if len(years) > 1:

            return TemporalScope(
                scope_type=TemporalScopeType.MULTIPLE_YEARS
            )

        if self.OVER_TIME_PATTERN.search(
            query
        ):

            return TemporalScope(
                scope_type=TemporalScopeType.OVER_TIME
            )

        if self.RECENT_PATTERN.search(
            query
        ):

            return TemporalScope(
                scope_type=TemporalScopeType.RECENT
            )

        if self.HISTORICAL_PATTERN.search(
            query
        ):

            return TemporalScope(
                scope_type=TemporalScopeType.HISTORICAL
            )

        return TemporalScope()

    @staticmethod
    def _derive_entity_scope(
        tickers: tuple[str, ...],
        cross_entity: bool,
    ) -> EntityScope:
        """Derive the entity scope from resolved tickers."""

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

        if cross_entity:

            return EntityScope(
                scope_type=EntityScopeType.GROUP
            )

        return EntityScope()