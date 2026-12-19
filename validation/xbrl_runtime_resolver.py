"""Read-only runtime resolver for Inline XBRL units in existing SEC filing HTML.

This module does not modify source filings, chunks, metadata, or embeddings.
It only returns a unit scale when the filing contains an unambiguous matching
USD Inline XBRL fact.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import os
from pathlib import Path
import re
from typing import Optional

try:
    from lxml import html as lxml_html
except ImportError:  # Fail closed: callers simply receive no resolved unit.
    lxml_html = None


@dataclass(frozen=True, slots=True)
class XBRLFact:
    concept: str
    raw_value: Decimal
    scale: int
    unit_ref: str
    currency: str
    fiscal_year: int | None
    context_ref: str
    dimensions: tuple[str, ...]


_CONCEPTS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "Revenues",
    ),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "total_assets": ("Assets",),
    "total_liabilities": ("Liabilities",),
    "inventory": ("InventoryNet",),
    "accounts_receivable": ("AccountsReceivableNetCurrent", "AccountsReceivableNet"),
    "accounts_payable": ("AccountsPayableCurrent", "AccountsPayable"),
    "research_and_development": ("ResearchAndDevelopmentExpense",),
}

def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

def _local_name(element) -> str:
    tag = str(getattr(element, "tag", ""))
    return tag.rsplit("}", 1)[-1].split(":")[-1]

def _year_from_context(context, context_ref: str) -> int | None:
    if context is None:
        return None
    ends = context.xpath(".//*[contains(translate(local-name(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'enddate')]/text()")
    if ends:
        match = re.match(r"(\d{4})-", str(ends[0]).strip())
        if match:
            return int(match.group(1))
    # Instant contexts are valid for balance-sheet facts.
    instants = context.xpath(".//*[contains(translate(local-name(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'instant')]/text()")
    if instants:
        match = re.match(r"(\d{4})-", str(instants[0]).strip())
        if match:
            return int(match.group(1))
    return None

def _dimension_members(context) -> tuple[str, ...]:
    if context is None:
        return ()
    members = []
    for node in context.xpath(".//*[contains(translate(local-name(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'explicitmember')]"):
        value = " ".join(node.itertext()).strip()
        if value:
            # Strip the taxonomy prefix but retain the member name.
            members.append(value.split(":")[-1])
    return tuple(members)

def _parse_decimal(text: str, sign: str | None) -> Decimal | None:
    cleaned = re.sub(r"\s+", "", text or "").replace(",", "")
    if not cleaned:
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if sign == "-" and value > 0:
        value = -value
    return value

def _unit_currency(root, unit_ref: str) -> str:
    if not unit_ref:
        return ""
    units = root.xpath(
        "//*[contains(translate(local-name(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), ':unit') and @id=$unit_id]", unit_id=unit_ref
    )
    if not units:
        # Common SEC Inline XBRL unit id for USD.
        return "USD" if unit_ref.casefold() in {"usd", "usdollars"} else ""
    measures = []
    for unit in units:
        measures.extend(unit.xpath(".//*[contains(translate(local-name(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'measure')]/text()"))
    joined = " ".join(str(x) for x in measures).casefold()
    if "usd" in joined or "iso4217:usd" in joined:
        return "USD"
    return ""

def _concept_matches(metric: str, concept: str) -> bool:
    candidates = _CONCEPTS.get(metric, ())
    local_concept = concept.split(":")[-1]
    return any(local_concept.casefold() == candidate.casefold() for candidate in candidates)

def _dimension_matches_quote(dimensions: tuple[str, ...], quote: str) -> bool:
    if not dimensions:
        return True
    q = _norm(quote)
    # A dimensioned fact is accepted only when its member is identifiable in
    # the cited table row. This prevents a segment fact being used as a total.
    for member in dimensions:
        member = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", member)
        member_norm = _norm(member)
        member_norm = re.sub(r"\b(segment|member)\b", " ", member_norm)
        member_norm = re.sub(r"\s+", " ", member_norm).strip()
        # Also support common member names such as AmericasSegmentMember.
        tokens = [t for t in member_norm.split() if t not in {"segment", "member"}]
        meaningful = " ".join(tokens)
        if meaningful and meaningful in q:
            return True
        if tokens and any(len(token) >= 4 and token in q.split() for token in tokens):
            return True
    return False

class XBRLRuntimeResolver:
    """Resolve table-cell units from the existing local filing HTML."""

    def __init__(self, sec_data_dir: str | Path | None = None):
        if sec_data_dir is None:
            env_path = os.getenv("SEC_DATA_DIR")
            if env_path:
                sec_data_dir = Path(env_path)
            else:
                # Expected location when this module lives in <repo>/validation/.
                sec_data_dir = Path(__file__).resolve().parents[1] / "sec_data"
        self.sec_data_dir = Path(sec_data_dir).expanduser().resolve()

    def filing_path(self, ticker: str, fiscal_year: int) -> Path:
        return self.sec_data_dir / ticker.upper() / str(fiscal_year) / "filing_10k.html"

    @lru_cache(maxsize=64)
    def _facts_for_filing(self, ticker: str, fiscal_year: int, mtime_ns: int) -> tuple[XBRLFact, ...]:
        del mtime_ns  # Included in the cache key so a changed file is re-read.
        if lxml_html is None:
            return ()
        path = self.filing_path(ticker, fiscal_year)
        if not path.is_file():
            return ()
        try:
            root = lxml_html.parse(str(path))
        except (OSError, ValueError, Exception):
            return ()

        contexts = {}
        for ctx in root.xpath("//*[contains(translate(local-name(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), ':context') and @id]"):
            contexts[str(ctx.get("id"))] = ctx

        facts: list[XBRLFact] = []
        for node in root.xpath("//*[contains(translate(local-name(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), ':nonfraction')]"):
            concept = str(node.get("name") or "")
            context_ref = str(node.get("contextref") or node.get("contextRef") or "")
            unit_ref = str(node.get("unitref") or node.get("unitRef") or "")
            if not concept or not context_ref or not unit_ref:
                continue
            scale_text = str(node.get("scale") or "0").strip()
            if not re.fullmatch(r"-?\d+", scale_text):
                continue
            value = _parse_decimal("".join(node.itertext()), node.get("sign"))
            if value is None:
                continue
            context = contexts.get(context_ref)
            year = _year_from_context(context, context_ref)
            currency = _unit_currency(root, unit_ref)
            dimensions = _dimension_members(context)
            facts.append(XBRLFact(
                concept=concept,
                raw_value=value,
                scale=int(scale_text),
                unit_ref=unit_ref,
                currency=currency,
                fiscal_year=year,
                context_ref=context_ref,
                dimensions=dimensions,
            ))
        return tuple(facts)

    def resolve_table_value(
        self,
        *,
        ticker: str,
        filing_year: int,
        fact_year: int,
        metric: str,
        raw_value: str,
        quote: str,
    ) -> str | None:
        """Return 'millions'/'billions'/etc only for a unique safe USD match.

        Inline XBRL scale is an exponent applied to the displayed value:
        USD amount = displayed value * 10**scale. The returned unit is the
        equivalent unit for the displayed value, e.g. scale=6 => millions.
        """
        if not ticker or not filing_year or not fact_year or not metric:
            return None
        path = self.filing_path(ticker, filing_year)
        if not path.is_file():
            return None
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            return None
        facts = self._facts_for_filing(ticker.upper(), int(filing_year), mtime_ns)

        try:
            target = Decimal(str(raw_value).replace(",", "").strip())
        except InvalidOperation:
            return None

        matched = [
            fact for fact in facts
            if fact.currency == "USD"
            and fact.raw_value == target
            and fact.fiscal_year == int(fact_year)
            and _concept_matches(metric, fact.concept)
            and _dimension_matches_quote(fact.dimensions, quote)
        ]
        if not matched:
            return None

        scales = {fact.scale for fact in matched}
        # Conflicting Inline XBRL scales are ambiguous: fail closed.
        if len(scales) != 1:
            return None
        scale = next(iter(scales))
        return {
            3: "thousands",
            6: "millions",
            9: "billions",
            12: "trillions",
            0: "units",
        }.get(scale)
