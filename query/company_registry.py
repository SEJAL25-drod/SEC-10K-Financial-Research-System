"""
Corpus-scoped company registry for SEC 10-K query understanding.

The registry is built from ticker and company_name values stored in
embedding_metadata.json.

It provides:
- authoritative ticker validation
- automatic company aliases
- exceptional aliases for names such as Google -> GOOGL
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Final


class CompanyRegistryError(RuntimeError):
    """Raised when the company registry cannot be built."""


class CompanyRegistry:
    """Authoritative company universe derived from the indexed corpus."""

    LEGAL_SUFFIXES: Final[tuple[str, ...]] = (
        "incorporated",
        "inc",
        "corporation",
        "corp",
        "company",
        "co",
        "limited",
        "ltd",
        "plc",
        "llc",
    )

    # Only aliases that cannot reliably be generated from
    # the legal company name.
    EXCEPTIONAL_ALIASES: Final[dict[str, str]] = {
        # Amazon
        "amazon": "AMZN",
        "amazon.com": "AMZN",

        # Alphabet
        "google": "GOOGL",

        # Meta Platforms
        "meta": "META",
        "facebook": "META",

        # JPMorgan Chase
        "jp morgan": "JPM",
        "jp morgan chase": "JPM",
        "jpmorgan": "JPM",

        # Coca-Cola
        "coca cola": "KO",
        "coca-cola": "KO",
        "coke": "KO",

        # Exxon Mobil
        "exxon": "XOM",
        "exxonmobil": "XOM",

        # Johnson & Johnson
        "johnson and johnson": "JNJ",

        # Bank of America
        "bank of america": "BAC",
        "bank of america corporation": "BAC",
        "bank of america corp": "BAC",
        "bofa": "BAC",

        # PepsiCo
        "pepsi": "PEP",

        # NVIDIA
        "nvidia": "NVDA",
    }

    _WHITESPACE_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"\s+"
    )

    def __init__(
        self,
        *,
        tickers: set[str],
        aliases: dict[str, str],
        latest_fiscal_years: dict[str, int] | None = None,
    ) -> None:

        if not tickers:
            raise CompanyRegistryError(
                "Company registry cannot be empty."
            )

        self._tickers = frozenset(tickers)
        self._aliases = dict(aliases)
        self._latest_fiscal_years = {
            str(ticker).strip().upper(): int(year)
            for ticker, year in (latest_fiscal_years or {}).items()
            if ticker and year is not None
        }

    @classmethod
    def from_embedding_metadata(
        cls,
        metadata_path: str | Path,
    ) -> "CompanyRegistry":
        """
        Build the registry from embedding_metadata.json.
        """

        path = Path(metadata_path)

        if not path.exists():
            raise CompanyRegistryError(
                f"Embedding metadata file not found: {path}"
            )

        try:
            with path.open(
                "r",
                encoding="utf-8",
            ) as file:
                payload = json.load(file)

        except Exception as exc:
            raise CompanyRegistryError(
                f"Failed to load embedding metadata: {path}"
            ) from exc

        if not isinstance(payload, list):
            raise CompanyRegistryError(
                "embedding_metadata.json must contain a list."
            )

        company_pairs: set[tuple[str, str]] = set()
        latest_fiscal_years: dict[str, int] = {}

        for record in payload:

            if not isinstance(record, dict):
                continue

            ticker = record.get("ticker")
            company_name = record.get("company_name")

            if not isinstance(ticker, str):
                continue

            if not isinstance(company_name, str):
                continue

            ticker = ticker.strip().upper()
            company_name = company_name.strip()

            if not ticker or not company_name:
                continue

            company_pairs.add(
                (ticker, company_name)
            )

            raw_year = record.get("fiscal_year")
            try:
                fiscal_year = int(raw_year)
            except (TypeError, ValueError):
                fiscal_year = None
            if fiscal_year is not None:
                latest_fiscal_years[ticker] = max(
                    fiscal_year,
                    latest_fiscal_years.get(ticker, fiscal_year),
                )

        if not company_pairs:
            raise CompanyRegistryError(
                "No valid ticker/company_name pairs found."
            )

        tickers = {
            ticker
            for ticker, _ in company_pairs
        }

        aliases: dict[str, str] = {}

        for ticker, company_name in sorted(
            company_pairs
        ):

            generated_aliases = cls._generate_aliases(
                company_name
            )

            for alias in generated_aliases:

                existing = aliases.get(alias)

                if existing is None:
                    aliases[alias] = ticker

                elif existing != ticker:
                    raise CompanyRegistryError(
                        f"Ambiguous company alias '{alias}': "
                        f"{existing} vs {ticker}"
                    )

        # Add exceptional aliases only when the ticker
        # actually exists in this corpus.
        for alias, ticker in cls.EXCEPTIONAL_ALIASES.items():

            if ticker not in tickers:
                continue

            existing = aliases.get(alias)

            if existing is None:
                aliases[alias] = ticker

            elif existing != ticker:
                raise CompanyRegistryError(
                    f"Alias conflict for '{alias}': "
                    f"{existing} vs {ticker}"
                )

        return cls(
            tickers=tickers,
            aliases=aliases,
            latest_fiscal_years=latest_fiscal_years,
        )

    @classmethod
    def _generate_aliases(
        cls,
        company_name: str,
    ) -> set[str]:
        """
        Generate aliases from a legal company name.

        Example:

            Microsoft Corporation
                -> microsoft corporation
                -> microsoft
        """

        normalized = cls.normalize_text(
            company_name
        )

        if not normalized:
            return set()

        aliases = {normalized}

        words = normalized.split()

        # Remove legal suffixes from the end.
        while words and words[-1] in cls.LEGAL_SUFFIXES:

            words.pop()

            if words:
                aliases.add(
                    " ".join(words)
                )

        return aliases

    @classmethod
    def normalize_text(
        cls,
        value: str,
    ) -> str:
        """
        Normalize text for company matching.

        Handles:
        - HTML entities
        - curly apostrophes
        - possessives
        - punctuation
        - whitespace
        """

        text = html.unescape(value)

        text = text.replace(
            "’",
            "'",
        )

        text = text.replace(
            "‘",
            "'",
        )

        # Microsoft's -> Microsoft
        # Apple's -> Apple
        text = re.sub(
            r"(?i)([A-Za-z])['’]s\b",
            r"\1",
            text,
        )

        text = re.sub(
            r"(?i)([A-Za-z])['’]\b",
            r"\1",
            text,
        )

        text = text.lower()

        # Normalize punctuation to spaces.
        text = re.sub(
            r"[^a-z0-9]+",
            " ",
            text,
        )

        text = cls._WHITESPACE_PATTERN.sub(
            " ",
            text,
        )

        return text.strip()

    @property
    def tickers(self) -> frozenset[str]:
        """Return all tickers in the indexed corpus."""
        return self._tickers

    @property
    def latest_fiscal_years(self) -> dict[str, int]:
        """Return the latest indexed filing year for each ticker."""
        return dict(self._latest_fiscal_years)

    @property
    def aliases(self) -> dict[str, str]:
        """Return a copy of alias mappings."""
        return dict(self._aliases)

    def is_valid_ticker(
        self,
        ticker: str,
    ) -> bool:
        """Return whether a ticker exists in the corpus."""

        if not isinstance(ticker, str):
            return False

        return (
            ticker.strip().upper()
            in self._tickers
        )

    def resolve_alias(
        self,
        alias: str,
    ) -> str | None:
        """Resolve one company alias to a ticker."""

        normalized = self.normalize_text(
            alias
        )

        if not normalized:
            return None

        return self._aliases.get(
            normalized
        )

    def resolve_query_companies(
        self,
        query: str,
    ) -> tuple[str, ...]:
        """
        Resolve company names appearing in a query.

        Longer aliases are checked first.
        """

        normalized_query = self.normalize_text(
            query
        )

        if not normalized_query:
            return ()

        result: list[str] = []

        aliases_by_length = sorted(
            self._aliases.items(),
            key=lambda item: (
                len(item[0]),
                item[0],
            ),
            reverse=True,
        )

        for alias, ticker in aliases_by_length:

            pattern = re.compile(
                rf"(?<![a-z0-9])"
                rf"{re.escape(alias)}"
                rf"(?![a-z0-9])"
            )

            if pattern.search(
                normalized_query
            ):

                if ticker not in result:
                    result.append(ticker)

        return tuple(result)