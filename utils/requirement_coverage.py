"""Shared, conservative evidence-to-requirement coverage for SEC 10-K.

A coverage key represents a requirement actually supported by a chunk, not
merely a company/year present in its provenance. No citation fields are changed.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from schemas.evidence_requirements import RequirementType
from utils.evidence_coverage import evidence_coverage_years
from utils.financial_metrics import match_financial_metric

CoverageKey = tuple[str, str | None, int | None, str | None]


@dataclass(frozen=True, slots=True)
class RequirementCoverage:
    supported: frozenset[CoverageKey]
    applicable: frozenset[CoverageKey]
    related_metrics: frozenset[str] = frozenset()

    @property
    def missing(self) -> frozenset[CoverageKey]:
        return self.applicable - self.supported


@dataclass(frozen=True, slots=True)
class DualCoverage:
    """Independent company and question coverage for one evidence set."""
    companies_supported: frozenset[str]
    companies_required: frozenset[str]
    requirements_supported: frozenset[CoverageKey]
    requirements_required: frozenset[CoverageKey]

    @property
    def missing_companies(self) -> frozenset[str]:
        return self.companies_required - self.companies_supported

    @property
    def missing_requirements(self) -> frozenset[CoverageKey]:
        return self.requirements_required - self.requirements_supported

    @property
    def company_coverage(self) -> float:
        return (len(self.companies_supported & self.companies_required) / len(self.companies_required)) if self.companies_required else 1.0

    @property
    def question_coverage(self) -> float:
        # No denominator means coverage was not evaluated, not that every
        # requirement was satisfied. Returning 0 prevents silent 0/0 passes.
        return (len(self.requirements_supported & self.requirements_required) / len(self.requirements_required)) if self.requirements_required else 0.0

    @property
    def joint_coverage(self) -> float:
        return self.company_coverage * self.question_coverage


def _kind(chunk: Any) -> str:
    value = getattr(chunk.metadata.chunk_type, "value", chunk.metadata.chunk_type)
    return str(value).upper()


def _text(chunk: Any) -> str:
    return " ".join(str(x) for x in (getattr(chunk, "title", ""), chunk.content) if x)



_LATEST_FILING_QUERY_RE = re.compile(r"\b(?:latest|most\s+recent|newest|current)\b", re.IGNORECASE)

_REVENUE_DRIVER_QUERY_RE = re.compile(
    r"\b(?:revenue|sales|net\s+sales)\b.{0,60}\b(?:drivers?|factors?|growth|increase|increased|grew)\b|"
    r"\b(?:drivers?|factors?)\b.{0,60}\b(?:revenue|sales|net\s+sales)\b",
    re.IGNORECASE,
)
_REVENUE_TERM_RE = re.compile(r"\b(?:revenue|revenues|sales|net\s+sales)\b", re.IGNORECASE)
_REVENUE_DRIVER_STRONG_RE = re.compile(
    r"\b(?:due\s+to|driven\s+by|contributed\s+to|resulted\s+from|"
    r"reflecting|attributable\s+to|primarily\s+because|as\s+a\s+result\s+of|"
    r"higher\s+(?:unit\s+)?sales|increased\s+(?:unit\s+)?sales|"
    r"growth\s+was\s+driven|revenue\s+increased|sales\s+increased|"
    r"sales\s+grew|revenue\s+grew|higher\s+volume|higher\s+pricing|"
    r"price\s+increases?|volume\s+increases?|customer\s+demand|"
    r"advertising\s+sales|subscription\s+revenue|cloud\s+revenue|"
    r"product\s+mix|membership\s+income|new\s+products?)\b",
    re.IGNORECASE,
)
_REVENUE_DRIVER_WEAK_RE = re.compile(
    r"\b(?:growth|increased|increase|grew|higher|demand|volume|pricing|"
    r"units|subscriptions?|advertising|cloud|product\s+mix|membership|"
    r"shipments?|customers?|services|segment\s+sales|segment\s+revenue)\b",
    re.IGNORECASE,
)
_REVENUE_BOILERPLATE_RE = re.compile(
    r"\b(?:contingent\s+(?:consideration|payment)|wholesaler\s+concentration|"
    r"interest\s+expense|interest\s+income|risk\s+factors?)\b",
    re.IGNORECASE,
)

def requests_latest_filing(query: Any) -> bool:
    """Whether the user explicitly asks for the latest/current filing."""
    question = " ".join(str(getattr(query, name, "") or "") for name in ("original_query", "search_query"))
    return bool(_LATEST_FILING_QUERY_RE.search(question))

def is_revenue_driver_query(query: Any) -> bool:
    """Whether the question explicitly asks for revenue/sales growth drivers."""
    question = " ".join(str(getattr(query, name, "") or "") for name in ("original_query", "search_query"))
    return bool(_REVENUE_DRIVER_QUERY_RE.search(question))

def revenue_driver_score(query: Any, evidence: Any) -> float:
    """Return a conservative 0..1 relevance score for revenue-driver evidence.

    A revenue mention alone is not a driver. Strong causal language receives the
    highest score; otherwise the passage must contain an explicit growth/driver cue.
    """
    if not is_revenue_driver_query(query):
        return 1.0
    chunk = getattr(evidence, "chunk", evidence)
    text = _text(chunk)
    if not _REVENUE_TERM_RE.search(text):
        return 0.0
    strong = bool(_REVENUE_DRIVER_STRONG_RE.search(text))
    weak = bool(_REVENUE_DRIVER_WEAK_RE.search(text))
    if _REVENUE_BOILERPLATE_RE.search(text) and not strong:
        return 0.0
    if strong:
        return 1.0
    if weak:
        return 0.55
    return 0.0

def is_revenue_driver_evidence(query: Any, evidence: Any) -> bool:
    """True only when a passage has topical and directional driver evidence."""
    return revenue_driver_score(query, evidence) >= 0.50

def required_coverage_keys(
    query: Any, *, years: set[int] | None = None, expected_tickers: set[str] | tuple[str, ...] | None = None
) -> frozenset[CoverageKey]:
    """Build the company × requirement × year coverage matrix.

    ``expected_tickers`` is supplied by CompanyRegistry for corpus-wide
    discovery; otherwise the explicit tickers from query metadata are used.
    The optional argument preserves compatibility with existing callers.
    """
    requirements = getattr(query, "requirements", None)
    if requirements is None:
        return frozenset()
    scoped_tickers = tuple(str(t).upper() for t in (expected_tickers or ()))
    if not scoped_tickers:
        scoped_tickers = tuple(str(t).upper() for t in getattr(query.metadata, "tickers", ()))
    tickers = scoped_tickers or (None,)
    target_years = tuple(sorted(years)) if years else tuple(query.metadata.fiscal_years)
    target_years = target_years or (None,)
    keys: set[CoverageKey] = set()
    for requirement in requirements.requirements:
        kind = requirement.requirement_type.value
        if requirement.requirement_type in (RequirementType.NUMERICAL, RequirementType.CALCULATION):
            for ticker in tickers:
                for year in target_years:
                    for family in requirement.metric_families:
                        keys.add(("metric", ticker, year, family))
        elif requirement.requirement_type == RequirementType.EXPLANATORY:
            # Keep each explanatory dimension separate. A revenue-driver
            # request must not collapse with a business-segment request.
            dimensions: list[str] = []
            dimensions.extend(f"metric:{family}" for family in requirement.metric_families)
            dimensions.extend(str(category) for category in requirement.categories)
            if not dimensions:
                dimensions.append("general")
            for ticker in tickers:
                for year in target_years:
                    for dimension in dimensions:
                        keys.add(("explanatory", ticker, year, dimension))
        elif requirement.requirement_type in (RequirementType.COMPARATIVE,
                                               RequirementType.CATEGORY_MAPPING, RequirementType.STRATEGY):
            for ticker in tickers:
                for year in target_years:
                    keys.add((kind, ticker, year, None))
        elif kind == "entity_discovery":
            for ticker in tickers:
                for year in target_years:
                    keys.add(("entity_discovery", ticker, year, None))
    return frozenset(keys)


def evaluate_requirement_coverage(
    query: Any, evidence: Any, *, years: set[int] | None = None,
    expected_tickers: set[str] | tuple[str, ...] | None = None,
) -> RequirementCoverage:
    """Conservatively identify supported cells; no semantic guess counts as exact.

    Narrative/category/strategy cells are *candidate* coverage only, not proof
    of answer sufficiency. Callers must still apply relevance thresholds.
    """
    chunk = getattr(evidence, "chunk", evidence)
    applicable = required_coverage_keys(query, years=years, expected_tickers=expected_tickers)
    if not applicable:
        return RequirementCoverage(frozenset(), applicable)
    ticker = str(getattr(chunk.metadata, "ticker", "")).strip().upper()
    expected_tickers = {k[1] for k in applicable if k[1] is not None}
    if expected_tickers and ticker not in expected_tickers:
        return RequirementCoverage(frozenset(), applicable)
    represented_years = evidence_coverage_years(chunk)
    text = _text(chunk)
    kind = _kind(chunk)
    supported: set[CoverageKey] = set()
    related: set[str] = set()
    for key in applicable:
        requirement, requested_ticker, year, family = key
        if requested_ticker is not None and requested_ticker != ticker:
            continue
        if year is not None and year not in represented_years:
            continue
        if requirement == "metric" and family:
            match = match_financial_metric(family, text)
            if match.satisfies_numerical_requirement:
                supported.add(key)
            elif match.status.value == "RELATED":
                related.add(family)
        elif requirement == "explanatory":
            dimension = family or "general"
            if dimension.startswith("metric:"):
                narrative = any(tag in kind for tag in ("NARRATIVE", "SUMMARY", "OVERVIEW"))
                metric_family = dimension.split(":", 1)[1]
                # Revenue-driver scoring is deliberately specialized; other
                # explanatory metrics require an explicit metric mention and
                # a narrative evidence type.
                if metric_family in {"revenue", "net_sales"}:
                    qualifies = is_revenue_driver_evidence(query, evidence)
                else:
                    qualifies = bool(match_financial_metric(metric_family, text).satisfies_numerical_requirement)
                if narrative and qualifies:
                    supported.add(key)
            elif dimension == "business_segments":
                segment_evidence = bool(re.search(
                    r"\b(?:segments?|geographic|reportable|operating\s+segments?|"
                    r"segment\s+revenue|segment\s+mix|business\s+units?)\b",
                    text, re.IGNORECASE,
                ))
                if segment_evidence and any(tag in kind for tag in ("NARRATIVE", "SUMMARY", "OVERVIEW", "TABLE")):
                    supported.add(key)
            elif dimension == "general":
                narrative = any(tag in kind for tag in ("NARRATIVE", "SUMMARY", "OVERVIEW"))
                if narrative and (not is_revenue_driver_query(query) or is_revenue_driver_evidence(query, evidence)):
                    supported.add(key)
        elif requirement == "entity_discovery":
            # Per-company representation is a candidate cell. For revenue
            # driver discovery, require driver evidence rather than any mention.
            if is_revenue_driver_query(query):
                if is_revenue_driver_evidence(query, evidence):
                    supported.add(key)
            elif text.strip():
                supported.add(key)
        elif requirement == "category_mapping":
            if any(tag in kind for tag in ("NARRATIVE", "SUMMARY", "OVERVIEW", "TABLE")):
                supported.add(key)
        elif requirement == "strategy":
            if any(tag in kind for tag in ("NARRATIVE", "SUMMARY", "OVERVIEW")):
                supported.add(key)
        elif requirement == "comparative":
            # A comparative answer requires multiple evidence cells. A single
            # chunk only contributes a candidate cell for its own attribution.
            if text.strip():
                supported.add(key)
    return RequirementCoverage(frozenset(supported), applicable, frozenset(related))


def evaluate_dual_coverage(
    query: Any, evidence_items: Any, *, expected_tickers: set[str] | tuple[str, ...] | None = None,
    years: set[int] | None = None,
) -> DualCoverage:
    """Evaluate both coverage dimensions without allowing one to mask the other.

    A company counts only when at least one of its evidence items qualifies for
    the query's principal evidence need. For revenue-driver questions, a mere
    revenue mention is insufficient. Requirement coverage is tracked at the
    company/year/requirement level using ``evaluate_requirement_coverage``.
    """
    required_companies = frozenset(
        str(t).upper() for t in (expected_tickers or getattr(getattr(query, "metadata", None), "tickers", ())) if t
    )
    required = required_coverage_keys(query, years=years, expected_tickers=set(required_companies))
    supported: set[CoverageKey] = set()
    companies: set[str] = set()
    for item in evidence_items or ():
        chunk = getattr(item, "chunk", item)
        ticker = str(getattr(getattr(chunk, "metadata", None), "ticker", "") or "").strip().upper()
        if not ticker or (required_companies and ticker not in required_companies):
            continue
        result = evaluate_requirement_coverage(
            query, item, years=years, expected_tickers=set(required_companies) or None
        )
        supported.update(result.supported)
        if is_revenue_driver_query(query):
            qualifies = is_revenue_driver_evidence(query, item)
        elif required:
            qualifies = bool(result.supported)
        else:
            qualifies = bool(_text(chunk).strip())
        if qualifies:
            companies.add(ticker)
    return DualCoverage(
        companies_supported=frozenset(companies),
        companies_required=required_companies,
        requirements_supported=frozenset(supported),
        requirements_required=required,
    )
