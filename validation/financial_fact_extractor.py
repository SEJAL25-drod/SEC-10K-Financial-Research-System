"""Deterministic extraction and normalization of financial facts from cited SEC evidence.

All monetary amounts are normalized to USD billions using Decimal. Table
units may be resolved at runtime from the existing Inline XBRL filing HTML.
No source data, chunks, metadata, or embeddings are modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Mapping, Sequence
from validation.xbrl_runtime_resolver import XBRLRuntimeResolver

try:
    from .xbrl_runtime_resolver import XBRLRuntimeResolver
except ImportError:  # Supports direct execution/import during local tests.
    from xbrl_runtime_resolver import XBRLRuntimeResolver


@dataclass(frozen=True, slots=True)
class FinancialFact:
    ticker: str
    metric: str
    fiscal_year: int | None
    value_billions: Decimal
    source_value: Decimal
    source_unit: str
    chunk_id: str
    quote: str


_AMOUNT = re.compile(
    r"(?<![A-Za-z0-9.])(?:US\$|USD\s*|\$)?\s*"
    r"(\(?-?\d[\d,]*(?:\.\d+)?\)?)\s*"
    r"(trillion|trillions|tn|billion|billions|bn|million|millions|mn|thousand|thousands|k|m|b|%)(?![A-Za-z])",
    re.I,
)
_YEAR = re.compile(r"(?<!\d)(?:FY\s*)?((?:19|20)\d{2})(?!\d)", re.I)
_CHANGE_WORDS = re.compile(
    r"\b(increase|increases|increased|decrease|decreases|decreased|change|changes|changed|"
    r"difference|differences|grew|growth|decline|declines|declined|rose|fell|drop|drops|dropped)\b",
    re.I,
)

_METRICS: dict[str, tuple[str, ...]] = {
    "revenue": ("total net sales", "net sales", "total revenue", "revenues", "revenue", "sales"),
    "working_capital": ("working capital deficit", "net working capital", "working capital"),
    "inventory": ("inventories", "inventory"),
    "accounts_receivable": ("accounts receivable", "trade receivables", "receivables"),
    "accounts_payable": ("accounts payable", "trade payables", "payables"),
    "cash_and_cash_equivalents": ("cash and cash equivalents", "cash equivalents", "cash and cash"),
    "accrued_liabilities": ("accrued liabilities", "accrued liability"),
    "operating_cash_flow": ("net cash provided by operating activities", "net cash from operations", "cash from operations", "operating cash flow"),
    "operating_income": ("income from operations", "operating income", "operating earnings"),
    "net_income": ("net income", "net earnings", "net profit"),
    "research_and_development": ("research and development", "research & development", "r&d"),
    "total_assets": ("total assets",),
    "total_liabilities": ("total liabilities",),
    "current_assets": ("total current assets", "current assets"),
    "current_liabilities": ("total current liabilities", "current liabilities"),
    "eps": ("diluted earnings per share", "earnings per share", "diluted eps", "basic eps", "eps"),
    "acquisition_cash_flow": (
        "cash used for acquisitions", "cash used in acquisitions", "cash paid for acquisitions",
        "cash outflows for acquisitions", "acquisitions of businesses", "acquisition of businesses",
        "business acquisitions", "acquisition activity", "acquisitions", "business combinations",
        "merger and acquisition activity", "mergers and acquisitions", "acquisition", "business acquisition", "acquire",
    ),
    "purchase_consideration": ("total purchase consideration", "purchase consideration", "cash consideration", "consideration transferred"),
    "goodwill": ("goodwill",),
    "intangible_assets": ("identifiable intangible assets", "intangible assets"),
    "bargain_purchase_gain": ("bargain purchase gain", "gain on bargain purchase"),
}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normal_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.casefold())).strip()


def _alias_pattern(alias: str) -> re.Pattern[str]:
    words = [re.escape(x) for x in _normal_text(alias).split()]
    return re.compile(r"(?<![a-z0-9])" + r"\s+".join(words) + r"(?![a-z0-9])", re.I)


def _metric_mentions(text: str) -> list[tuple[int, int, str]]:
    found: list[tuple[int, int, str]] = []
    for metric, aliases in _METRICS.items():
        for alias in aliases:
            for match in _alias_pattern(alias).finditer(text):
                found.append((match.start(), match.end(), metric))
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    result: list[tuple[int, int, str]] = []
    for candidate in found:
        if any(candidate[0] >= old[0] and candidate[1] <= old[1] for old in result):
            continue
        result.append(candidate)
    return result


def _norm_metric(text: str) -> str | None:
    mentions = _metric_mentions(text)
    if not mentions:
        return None
    return min(mentions, key=lambda x: (x[0], -(x[1] - x[0])))[2]


def _normalize_unit(unit: Any) -> str:
    raw = str(unit or "").casefold().strip()
    raw = re.sub(r"\b(?:usd|us\$|dollars?)\b", " ", raw)
    tokens = set(re.sub(r"[^a-z]+", " ", raw).split())
    if tokens & {"trillion", "trillions", "tn"}:
        return "trillions"
    if tokens & {"billion", "billions", "bn", "b"}:
        return "billions"
    if tokens & {"million", "millions", "mn", "m"}:
        return "millions"
    if tokens & {"thousand", "thousands", "k"}:
        return "thousands"
    raise ValueError(f"Unsupported financial unit: {unit}")


def _to_billions(value: Decimal, unit: str) -> Decimal:
    u = _normalize_unit(unit)
    if u == "trillions":
        return value * Decimal("1000")
    if u == "billions":
        return value
    if u == "millions":
        return value / Decimal("1000")
    if u == "thousands":
        return value / Decimal("1000000")
    raise ValueError(f"Unsupported financial unit: {unit}")


def _metadata_unit(metadata: Any) -> str | None:
    """Read explicit human-readable units; never interpret numeric XBRL scale as a unit."""
    for key in ("unit", "value_unit", "unit_scale", "financial_unit"):
        value = _get(metadata, key, None)
        if value:
            try:
                return _normalize_unit(value)
            except ValueError:
                continue
    return None


def _decimal(raw: str) -> Decimal:
    value = raw.replace(",", "").strip()
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1]
    return Decimal(value)


def _chunk_parts(item: Any) -> tuple[str, str, int | None, str, str, str | None]:
    chunk = _get(item, "chunk", item)
    metadata = _get(chunk, "metadata", {}) or {}
    ticker = str(_get(metadata, "ticker", "") or "").upper().strip()
    content = str(_get(chunk, "content", "") or _get(chunk, "text", "") or "")
    year_raw = _get(metadata, "fiscal_year", None)
    try:
        year = int(year_raw) if year_raw is not None else None
    except (TypeError, ValueError):
        year = None
    chunk_id = str(_get(item, "chunk_id", "") or _get(chunk, "chunk_id", "") or "")
    metric_name = str(_get(metadata, "metric_name", "") or "")
    metadata_unit = _metadata_unit(metadata)
    return ticker, content, year, chunk_id, metric_name, metadata_unit


def _append_fact(
    facts: list[FinancialFact], seen: set[tuple[Any, ...]], *, ticker: str,
    metric: str, year: int | None, raw_value: str, unit: str,
    chunk_id: str, quote: str,
) -> None:
    try:
        source = _decimal(raw_value)
        normalized = _to_billions(source, unit)
    except (InvalidOperation, ValueError):
        return
    fact = FinancialFact(ticker, metric, year, normalized, source, unit, chunk_id, quote.strip())
    key = (ticker, metric, year, normalized, chunk_id)
    if key not in seen:
        facts.append(fact)
        seen.add(key)


def _table_scale(content: str) -> str | None:
    patterns = (
        ("millions", r"\b(?:amounts?\s+)?in\s+millions\b|\$\s*in\s+millions\b|dollars?\s+in\s+millions\b|\(\s*in\s+millions\s*\)"),
        ("billions", r"\b(?:amounts?\s+)?in\s+billions\b|\$\s*in\s+billions\b|dollars?\s+in\s+billions\b|\(\s*in\s+billions\s*\)"),
        ("thousands", r"\b(?:amounts?\s+)?in\s+thousands\b|\$\s*in\s+thousands\b|\(\s*in\s+thousands\s*\)"),
        ("trillions", r"\b(?:amounts?\s+)?in\s+trillions\b|\(\s*in\s+trillions\s*\)"),
    )
    for unit, pattern in patterns:
        if re.search(pattern, content, re.I):
            return unit
    return None


def extract_financial_facts(
    cited_items: Sequence[Any],
    *,
    xbrl_resolver: XBRLRuntimeResolver | None = None,
) -> list[FinancialFact]:
    """Extract facts from cited chunks; use local XBRL only for unscaled table rows."""
    facts: list[FinancialFact] = []
    seen: set[tuple[Any, ...]] = set()
    resolver = xbrl_resolver or XBRLRuntimeResolver()

    for item in cited_items:
        ticker, content, filing_year, chunk_id, metadata_metric, metadata_unit = _chunk_parts(item)
        if not content or not ticker:
            continue
        default_metric = _norm_metric(metadata_metric or content) if (metadata_metric or content) else None

        # 1) Canonical Metric/Unit chunks.
        metric_match = re.search(r"\bMetric\s*:\s*(.*?)\s+Unit\s*:", content, re.I | re.S)
        unit_match = re.search(r"\bUnit\s*:\s*(trillions?|billions?|millions?|thousands?|tn|bn|mn)\b(.*)", content, re.I | re.S)
        if metric_match and unit_match:
            metric = _norm_metric(metric_match.group(1)) or re.sub(r"\W+", "_", metric_match.group(1).strip().lower())
            unit, tail = unit_match.group(1), unit_match.group(2)
            for match in re.finditer(r"(?<!\d)((?:19|20)\d{2})\s*[:=]\s*\$?\s*(\(?-?\d[\d,]*(?:\.\d+)?\)?)", tail):
                _append_fact(facts, seen, ticker=ticker, metric=metric, year=int(match.group(1)),
                             raw_value=match.group(2), unit=unit, chunk_id=chunk_id, quote=match.group(0))

        # 1b) Metric-scoped structured chunks with explicit metadata unit.
        if default_metric and metadata_unit:
            for match in re.finditer(
                r"(?<!\d)((?:19|20)\d{2})\s*[:=]\s*\$?\s*(\(?-?\d[\d,]*(?:\.\d+)?\)?)",
                content,
            ):
                _append_fact(
                    facts, seen, ticker=ticker, metric=default_metric,
                    year=int(match.group(1)), raw_value=match.group(2),
                    unit=metadata_unit, chunk_id=chunk_id, quote=match.group(0),
                )

        # 2) Narrative facts: only amounts with explicit unit suffixes.
        for sentence in re.split(r"(?<=[;])\s+|(?<=[.!?])\s+(?=[A-Z])|\n+", content):
            amounts = list(_AMOUNT.finditer(sentence))
            if not amounts:
                continue
            metric_mentions = _metric_mentions(sentence)
            if not metric_mentions:
                continue
            years = list(_YEAR.finditer(sentence))
            for index, amount in enumerate(amounts):
                if len(amounts) >= 2 and len(years) >= 2 and "respectively" in sentence.casefold() and index < len(years):
                    year = int(years[index].group(1))
                elif years:
                    preceding = [y for y in years if y.end() <= amount.start()]
                    nearest_year = max(preceding, key=lambda y: y.end()) if preceding else min(
                        years, key=lambda y: abs((y.start() + y.end()) / 2 - (amount.start() + amount.end()) / 2)
                    )
                    year = int(nearest_year.group(1))
                else:
                    year = filing_year
                nearest_metric = min(
                    metric_mentions,
                    key=lambda m: min(abs(amount.start() - m[1]), abs(m[0] - amount.end())),
                )
                _append_fact(
                    facts, seen, ticker=ticker, metric=nearest_metric[2], year=year,
                    raw_value=amount.group(1), unit=amount.group(2),
                    chunk_id=chunk_id, quote=sentence,
                )

        # 3) Table rows. Use an explicit table scale first; otherwise resolve
        # each individual cell against the matching Inline XBRL fact.
        explicit_scale = _table_scale(content) or metadata_unit
        lines = content.splitlines()
        header_years: list[int] = []
        for line in lines:
            found_years = [int(y) for y in _YEAR.findall(line)]
            if len(found_years) >= 2:
                header_years = found_years
                break

        if header_years:
            for line in lines:
                mentions = _metric_mentions(line)
                metric = mentions[0][2] if mentions else default_metric
                if not metric:
                    continue
                numbers = re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w.])", line)
                year_tokens = {str(year) for year in header_years}
                numbers = [value for value in numbers if value not in year_tokens]
                if len(numbers) < len(header_years):
                    continue
                row_values = numbers[-len(header_years):]
                for year, raw in zip(header_years, row_values):
                    unit = explicit_scale
                    if unit is None and filing_year is not None:
                        unit = resolver.resolve_table_value(
                            ticker=ticker,
                            filing_year=filing_year,
                            fact_year=year,
                            metric=metric,
                            raw_value=raw,
                            quote=line,
                        )
                    if unit and unit != "units":
                        _append_fact(
                            facts, seen, ticker=ticker, metric=metric, year=year,
                            raw_value=raw, unit=unit, chunk_id=chunk_id, quote=line,
                        )

    return facts


def normalize_claim_amounts(claim_text: str) -> list[Decimal]:
    values: list[Decimal] = []
    for match in _AMOUNT.finditer(claim_text):
        unit = match.group(2)
        if unit == "%":
            continue
        try:
            values.append(_to_billions(_decimal(match.group(1)), unit))
        except (InvalidOperation, ValueError):
            continue
    return values


def supported_claim_amounts(
    claim_text: str,
    cited_items: Sequence[Any],
    *,
    xbrl_resolver: XBRLRuntimeResolver | None = None,
) -> set[Decimal]:
    """Return exact cited facts plus safe same-company/metric/year differences."""
    if not normalize_claim_amounts(claim_text):
        return set()
    facts = extract_financial_facts(cited_items, xbrl_resolver=xbrl_resolver)
    if not facts:
        return set()

    mentioned_metrics = {m[2] for m in _metric_mentions(claim_text)}
    if len(mentioned_metrics) == 1:
        only_metric = next(iter(mentioned_metrics))
        facts = [fact for fact in facts if fact.metric == only_metric]

    allowed = {fact.value_billions for fact in facts}
    if _CHANGE_WORDS.search(claim_text):
        series: dict[tuple[str, str], dict[int, Decimal]] = {}
        for fact in facts:
            if fact.fiscal_year is not None:
                series.setdefault((fact.ticker, fact.metric), {})[fact.fiscal_year] = fact.value_billions
        for year_values in series.values():
            ordered = sorted(year_values.items())
            for i, (_, left) in enumerate(ordered):
                for _, right in ordered[i + 1:]:
                    allowed.add(abs(right - left))
    return allowed
