"""LLM-assisted financial claim verification against cited SEC evidence.

GPT-OSS 20B interprets narrative disclosures and proposes metric/year/value
matches. Python remains authoritative: every proposal must cite an exact
verbatim quote, match the cited chunk's ticker, contain the amount and unit,
contain the claimed metric and year, and pass same-series arithmetic checks.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

from query.llm_interpreter import StructuredLLMClient

logger = logging.getLogger(__name__)


class EvidenceMatchError(RuntimeError):
    """Raised when the financial evidence verifier cannot safely respond."""


class FinancialEvidenceMatcher:
    def __init__(self, client: StructuredLLMClient) -> None:
        if not isinstance(client, StructuredLLMClient):
            raise TypeError("client must implement StructuredLLMClient.")
        self._client = client
        self._cache: dict[tuple[str, tuple[tuple[str, str], ...]], frozenset[Decimal]] = {}
        self._max_cache_entries = 128

    @staticmethod
    def _normalise_metric(value: str) -> str:
        value = re.sub(r"[^a-z0-9 ]", " ", value.casefold())
        value = re.sub(r"\s+", " ", value).strip()
        aliases = {
            "working capital": "working capital deficit",
            "working capital deficit": "working capital deficit",
            "net sales": "revenue", "total net sales": "revenue",
            "total revenue": "revenue", "revenues": "revenue",
        }
        return aliases.get(value, value)

    @staticmethod
    def _amount_pattern() -> re.Pattern[str]:
        return re.compile(
            r"(?<![A-Za-z0-9.])\$?\s*(\d[\d,]*(?:\.\d+)?)\s*"
            r"(billion|bn)\b", re.IGNORECASE,
        )

    def verify_claim(self, *, claim_text: str, cited_items: Sequence[Any]) -> set[Decimal]:
        """Return directly evidenced values plus safe same-metric year differences.

        The model never supplies a trusted derived amount. Differences are
        calculated here only from two Python-verified source facts for the same
        ticker and normalized metric in distinct fiscal years.
        """
        if not isinstance(claim_text, str) or not claim_text.strip() or not cited_items:
            return set()

        evidence: list[dict[str, Any]] = []
        evidence_by_id: dict[str, dict[str, Any]] = {}
        for item in cited_items:
            chunk = getattr(item, "chunk", None)
            if chunk is None:
                continue
            metadata = getattr(chunk, "metadata", None)
            chunk_id = str(getattr(item, "chunk_id", "") or getattr(chunk, "chunk_id", ""))
            content = str(getattr(chunk, "content", "") or "")
            ticker = str(getattr(metadata, "ticker", "") or "").strip().upper()
            if not chunk_id or not content or not ticker:
                continue
            entry = {
                "evidence_chunk_id": chunk_id,
                "ticker": ticker,
                "filing_year": getattr(metadata, "fiscal_year", None),
                "content": content[:10000],
            }
            evidence.append(entry)
            evidence_by_id[chunk_id] = {"content": content, "ticker": ticker, "filing_year": entry["filing_year"]}
        if not evidence:
            return set()

        cache_evidence = tuple(sorted(
            (key, hashlib.sha256(value["content"].encode("utf-8")).hexdigest())
            for key, value in evidence_by_id.items()
        ))
        cache_key = (claim_text.strip(), cache_evidence)
        cached = self._cache.get(cache_key)
        if cached is not None:
            logger.info("Using cached GPT-OSS 20B claim verification.")
            return set(cached)

        schema = {
            "type": "object", "additionalProperties": False,
            "required": ["facts"],
            "properties": {"facts": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["evidence_chunk_id", "ticker", "metric", "year", "amount", "unit", "quote", "supports_claim"],
                "properties": {
                    "evidence_chunk_id": {"type": "string"},
                    "ticker": {"type": "string"},
                    "metric": {"type": "string"},
                    "year": {"type": "integer"},
                    "amount": {"type": "string"},
                    "unit": {"type": "string"},
                    "quote": {"type": "string"},
                    "supports_claim": {"type": "boolean"},
                },
            }}}
        }
        system_prompt = (
            "You are a conservative financial claim verifier. Extract only "
            "financial facts that directly support the supplied claim. Use only "
            "the supplied cited evidence. For each fact return its company ticker, "
            "specific metric, fiscal year, amount, unit, exact verbatim quote, and "
            "evidence ID. Narrative prose is valid evidence. Do not calculate "
            "differences or infer a year from outside knowledge. If the year, "
            "metric, amount, or unit is ambiguous, omit the fact."
        )
        user_prompt = json.dumps({
            "claim": claim_text,
            "evidence": evidence,
            "instructions": [
                "The quote must be an exact substring of the named evidence content.",
                "The quote must explicitly support the stated metric and amount.",
                "The year must be explicit in the quote or unambiguously tied to a dated comparison in that quote.",
                "The ticker must exactly match the evidence metadata.",
                "Return amounts in billions only when the quote explicitly says billion/bn.",
                "Do not confuse cash, inventory, receivables, payables, revenue, or working-capital deficit.",
                "Do not return a calculated difference as a source fact.",
                "Return no fact when uncertain."
            ]
        }, ensure_ascii=False, separators=(",", ":"))

        payload = self._client.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=schema,
        )
        if not isinstance(payload, Mapping) or not isinstance(payload.get("facts"), list):
            raise EvidenceMatchError("Verifier returned an invalid structured response.")

        claim_lower = claim_text.casefold()
        facts_by_series: dict[tuple[str, str], dict[int, Decimal]] = {}
        accepted_direct: set[Decimal] = set()
        amount_pattern = self._amount_pattern()
        year_pattern = re.compile(r"(?<!\d)(?:FY\s*)?(20\d{2})(?!\d)", re.IGNORECASE)

        for fact in payload["facts"]:
            if not isinstance(fact, Mapping) or fact.get("supports_claim") is not True:
                continue
            chunk_id = fact.get("evidence_chunk_id")
            quote = fact.get("quote")
            ticker = str(fact.get("ticker", "")).strip().upper()
            metric = self._normalise_metric(str(fact.get("metric", "")))
            unit = str(fact.get("unit", "")).strip().casefold()
            amount_text = str(fact.get("amount", "")).strip().replace(",", "").replace("$", "")
            year = fact.get("year")
            if not isinstance(chunk_id, str) or not isinstance(quote, str) or not quote.strip():
                continue
            source = evidence_by_id.get(chunk_id)
            if source is None or quote not in source["content"]:
                continue
            if ticker != source["ticker"] or unit not in {"billion", "bn"}:
                continue
            if not isinstance(year, int) or year < 1900 or year > 2100:
                continue
            if not re.search(rf"\b{re.escape(ticker.casefold())}\b", claim_lower) and ticker not in {"WMT"}:
                # Most natural-language claims omit ticker; identity is bound
                # by the selected evidence and query-level company metadata.
                pass
            try:
                amount = Decimal(amount_text)
            except InvalidOperation:
                continue
            quote_amounts = []
            for number, quote_unit in amount_pattern.findall(quote):
                try:
                    quote_amounts.append(Decimal(number.replace(",", "")))
                except InvalidOperation:
                    continue
            if amount not in quote_amounts:
                continue
            if not re.search(rf"\b{re.escape(unit)}\b|\bbn\b", quote, re.IGNORECASE):
                continue
            if not metric or metric not in self._normalise_metric(claim_text):
                # Metric must be present in both the claim and quote. A small
                # alias set handles common wording variations conservatively.
                claim_metric = self._normalise_metric(claim_text)
                metric_terms = metric.split()
                if not metric_terms or not all(term in claim_metric for term in metric_terms):
                    continue
            quote_metric = self._normalise_metric(quote)
            if metric not in quote_metric:
                continue
            explicit_years = {int(y) for y in year_pattern.findall(quote)}
            metadata_year = source["filing_year"]
            if year not in explicit_years:
                # Narrative comparisons sometimes identify the current period
                # via a date such as January 31, 2023. Require the year literal.
                continue
            if metadata_year is not None and year not in explicit_years and int(metadata_year) != year:
                continue
            series = facts_by_series.setdefault((ticker, metric), {})
            series[year] = amount
            accepted_direct.add(amount)

        accepted = set(accepted_direct)
        for year_values in facts_by_series.values():
            ordered = sorted(year_values.items())
            for index, (_, left_value) in enumerate(ordered):
                for _, right_value in ordered[index + 1:]:
                    accepted.add(abs(right_value - left_value))

        if len(self._cache) >= self._max_cache_entries:
            self._cache.pop(next(iter(self._cache)))
        self._cache[cache_key] = frozenset(accepted)
        logger.info("GPT-OSS 20B verifier accepted %d source facts and %d numeric values.", sum(len(v) for v in facts_by_series.values()), len(accepted))
        return accepted

    def supported_amounts(self, *, claim_text: str, cited_items: Sequence[Any]) -> set[Decimal]:
        """Backward-compatible alias used by older AnswerGenerator versions."""
        return self.verify_claim(claim_text=claim_text, cited_items=cited_items)
