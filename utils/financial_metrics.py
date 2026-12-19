"""Controlled financial metric resolution for SEC 10-K queries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class FinancialMetricRule:
    """Aliases used to recognize and validate one metric family."""

    query_aliases: frozenset[str]
    exact_labels: frozenset[str]
    related_labels: frozenset[str]
    conflicting_labels: frozenset[str]


STRUCTURED_METRIC_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\bmetric\s*:\s*"
    r"(.+?)"
    r"(?=\s+unit\s*:|\s+(?:19|20)\d{2}\s*:|$)",
    flags=re.IGNORECASE,
)


FINANCIAL_METRICS: Final[
    dict[str, FinancialMetricRule]
] = {
    "revenue": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "total revenue",
                "net revenue",
                "net revenues",
                "net sales",
                "total net sales",
                "operating revenue",
                "operating revenues",
                "revenue",
                "sales",
            }
        ),
        exact_labels=frozenset(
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
        related_labels=frozenset(
            {
                "segment revenue",
                "product revenue",
                "products revenue",
                "service revenue",
                "services revenue",
                "cloud revenue",
            }
        ),
        conflicting_labels=frozenset(
            {
                "deferred revenue",
                "unearned revenue",
                "cost of revenue",
                "contract liabilities",
            }
        ),
    ),
    "net_income": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "net income",
                "net earnings",
            }
        ),
        exact_labels=frozenset(
            {
                "net income",
                "net earnings",
            }
        ),
        related_labels=frozenset(
            {
                "earnings",
                "profit",
            }
        ),
        conflicting_labels=frozenset(
            {
                "operating income",
                "gross profit",
                "comprehensive income",
            }
        ),
    ),
    "operating_income": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "operating income",
                "income from operations",
                "operating profit",
            }
        ),
        exact_labels=frozenset(
            {
                "operating income",
                "income from operations",
                "operating profit",
            }
        ),
        related_labels=frozenset(
            {
                "operating margin",
            }
        ),
        conflicting_labels=frozenset(
            {
                "net income",
                "gross profit",
            }
        ),
    ),

    "earnings_per_share": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "earnings per share",
                "basic earnings per share",
                "diluted earnings per share",
                "basic eps",
                "diluted eps",
                "eps",
            }
        ),
        exact_labels=frozenset(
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
        related_labels=frozenset(),
        conflicting_labels=frozenset(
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

    "research_and_development": FinancialMetricRule(
        query_aliases=frozenset(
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
        exact_labels=frozenset(
            {
                "research and development",
                "research & development",
                "r&d",
            }
        ),
        related_labels=frozenset(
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
        conflicting_labels=frozenset(),
    ),
    "operating_cash_flow": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "operating cash flow",
                "cash flow from operations",
                "cash from operations",
                "net cash from operations",
                "net cash provided by operations",
                "net cash provided by operating activities",
            }
        ),
        exact_labels=frozenset(
            {
                "operating cash flow",
                "cash flow from operations",
                "cash from operations",
                "net cash from operations",
                "net cash provided by operations",
                "net cash provided by operating activities",
            }
        ),
        related_labels=frozenset(
            {
                "cash flow",
            }
        ),
        conflicting_labels=frozenset(
            {
                "free cash flow",
                "net cash used in investing",
                "net cash used in financing",
                "net change in cash and cash equivalents",
            }
        ),
    ),
    "total_assets": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "total assets",
            }
        ),
        exact_labels=frozenset(
            {
                "total assets",
            }
        ),
        related_labels=frozenset(
            {
                "assets",
            }
        ),
        conflicting_labels=frozenset(
            {
                "current assets",
                "total liabilities",
            }
        ),
    ),
    "total_liabilities": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "total liabilities",
            }
        ),
        exact_labels=frozenset(
            {
                "total liabilities",
            }
        ),
        related_labels=frozenset(
            {
                "liabilities",
            }
        ),
        conflicting_labels=frozenset(
            {
                "current liabilities",
                "total assets",
            }
        ),
    ),

    "current_liabilities": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "current liabilities",
                "total current liabilities",
            }
        ),
        exact_labels=frozenset(
            {
                "current liabilities",
                "total current liabilities",
            }
        ),
        related_labels=frozenset(
            {
                "accrued liabilities",
                "accrued expenses",
            }
        ),
        conflicting_labels=frozenset(
            {
                "total liabilities",
                "non-current liabilities",
                "current assets",
                "total current assets",
            }
        ),
    ),

    "current_assets": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "current assets",
                "total current assets",
            }
        ),
        exact_labels=frozenset(
            {
                "current assets",
                "total current assets",
            }
        ),
        related_labels=frozenset(
            {
                "cash and cash equivalents",
                "marketable securities",
            }
        ),
        conflicting_labels=frozenset(
            {
                "total assets",
                "non-current assets",
                "noncurrent assets",
                "other current and non-current assets",
                "other current and noncurrent assets",
                "current liabilities",
                "total current liabilities",
            }
        ),
    ),
    "accounts_receivable": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "accounts receivable",
                "receivables",
                "receivable",
            }
        ),
        exact_labels=frozenset(
            {
                "accounts receivable",
                "accounts receivable, net",
                "accounts receivable, net and other",
                "receivables",
                "receivables, net",
            }
        ),
        related_labels=frozenset(
            {
                "customer receivables",
                "vendor receivables",
                "seller receivables",
                "other receivables",
            }
        ),
        conflicting_labels=frozenset(
            {
                "accounts payable",
                "inventories",
            }
        ),
    ),
    "inventories": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "inventories",
                "inventory",
            }
        ),
        exact_labels=frozenset(
            {
                "inventories",
                "inventory",
                "inventories, net",
            }
        ),
        related_labels=frozenset(
            {
                "inventory balances",
                "inventory valuation",
            }
        ),
        conflicting_labels=frozenset(
            {
                "accounts receivable",
                "accounts payable",
            }
        ),
    ),
    "accounts_payable": FinancialMetricRule(
        query_aliases=frozenset(
            {
                "accounts payable",
                "payables",
                "payable",
            }
        ),
        exact_labels=frozenset(
            {
                "accounts payable",
                "accounts payable and accrued expenses",
                "accounts payable and other",
                "accounts payable, accrued expenses and other",
            }
        ),
        related_labels=frozenset(
            {
                "vendor payables",
                "trade payables",
                "supplier payables",
            }
        ),
        conflicting_labels=frozenset(
            {
                "accounts receivable",
                "notes payable",
                "inventories",
            }
        ),
    ),
}

WORKING_CAPITAL_METRIC_FAMILIES: Final[
    tuple[str, ...]
] = (
    "current_assets",
    "current_liabilities",
    "accounts_receivable",
    "inventories",
    "accounts_payable",
    "operating_cash_flow",
)


def normalize_metric_text(value: str) -> str:
    """Normalize metric text for controlled comparisons."""

    return " ".join(
        value.casefold().split()
    ).strip()


def contains_phrase(
    text: str,
    phrase: str,
) -> bool:
    """Return whether a phrase occurs as a standalone sequence."""

    normalized_text = normalize_metric_text(text)
    normalized_phrase = normalize_metric_text(phrase)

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

def metric_family_query_terms(
    metric_families: tuple[str, ...],
    *,
    aliases_per_family: int = 2,
) -> tuple[str, ...]:
    """
    Return deterministic query-expansion terms for metric families.

    The controlled taxonomy remains authoritative. This helper does
    not duplicate financial aliases in retrieval components.
    """
    if aliases_per_family < 1:
        raise ValueError(
            "aliases_per_family must be positive."
        )

    terms: list[str] = []

    for family in metric_families:
        rule = FINANCIAL_METRICS.get(
            family
        )

        if rule is None:
            continue

        aliases = sorted(
            {
                normalize_metric_text(alias)
                for alias in rule.query_aliases
                if normalize_metric_text(alias)
            },
            key=lambda alias: (
                -len(alias.split()),
                -len(alias),
                alias,
            ),
        )

        for alias in aliases[
            :aliases_per_family
        ]:
            if alias not in terms:
                terms.append(
                    alias
                )

    return tuple(
        terms
    )

def working_capital_query_terms() -> tuple[str, ...]:
    """Return controlled terms for broad working-capital retrieval."""
    return (
        "working capital",
        *metric_family_query_terms(
            WORKING_CAPITAL_METRIC_FAMILIES,
            aliases_per_family=2,
        ),
    )

def requested_metric_families(
    query_text: str,
) -> tuple[str, ...]:
    """
    Return every explicitly requested controlled metric family.

    Ordering follows first occurrence in the query, with longer aliases
    preferred when multiple aliases identify the same family.
    """

    normalized_query = normalize_metric_text(
        query_text
    )

    matches: list[
        tuple[
            int,
            int,
            str,
        ]
    ] = []

    for family, rule in FINANCIAL_METRICS.items():
        family_positions: list[
            tuple[int, int]
        ] = []

        for alias in rule.query_aliases:
            normalized_alias = normalize_metric_text(
                alias
            )

            match = re.search(
                rf"(?<![a-z0-9])"
                rf"{re.escape(normalized_alias)}"
                rf"(?![a-z0-9])",
                normalized_query,
            )

            if match is None:
                continue

            family_positions.append(
                (
                    match.start(),
                    -len(normalized_alias),
                )
            )

        if not family_positions:
            continue

        position, negative_length = min(
            family_positions
        )

        matches.append(
            (
                position,
                negative_length,
                family,
            )
        )

    matches.sort()

    return tuple(
        family
        for _, _, family in matches
    )


def structured_metric_label(
    content: str,
) -> str | None:
    """Extract the normalized metric label from structured evidence."""

    match = STRUCTURED_METRIC_PATTERN.search(
        content or ""
    )

    if match is None:
        return None

    value = normalize_metric_text(
        match.group(1)
    )

    return value or None


from enum import Enum


class MetricMatchStatus(str, Enum):
    EXACT = "EXACT"
    EQUIVALENT = "EQUIVALENT"
    RELATED = "RELATED"
    CONFLICTING = "CONFLICTING"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class MetricMatchResult:
    family: str
    status: MetricMatchStatus
    score: float
    matched_label: str | None = None
    source: str = "unknown"
    unit: str | None = None
    scale: str | None = None

    @property
    def satisfies_numerical_requirement(self) -> bool:
        return self.status in (MetricMatchStatus.EXACT, MetricMatchStatus.EQUIVALENT)


# General accounting concepts that must not be confused with the parent metric.
# These are ontology-level modifiers, not issuer- or benchmark-specific exceptions.
_METRIC_QUALIFIERS = (
    "segment", "product", "products", "service", "services", "cloud",
    "deferred", "unearned", "accrued", "share", "cost of", "gross",
    "operating", "net", "current", "noncurrent", "non-current",
    "total", "other", "contract", "basic", "diluted", "adjusted",
)
_DISTINCT_REVENUE = (
    "accrued revenue", "revenue share", "revenue sharing",
    "accrued revenue share", "revenue participation", "segment sales",
    "product sales", "service sales", "gross revenue",
)
_DISTINCT_METRICS = {
    "revenue": _DISTINCT_REVENUE,
    "current_assets": ("working capital",),
    "current_liabilities": ("working capital",),
    "net_income": ("operating cash flow", "cash from operations"),
    "operating_income": ("operating cash flow", "cash from operations"),
    "operating_cash_flow": ("net income", "operating income"),
    "inventories": ("cost of revenue", "cost of sales"),
}
_UNIT_RE = re.compile(r"\bunit\s*:\s*([^|\n]+)", re.I)
_SCALE_RE = re.compile(r"\b(?:scale|in)\s*[: ]\s*(thousands|millions|billions)\b", re.I)


def _labels_for(family: str) -> tuple[set[str], set[str], set[str]]:
    rule = FINANCIAL_METRICS[family]
    exact = {normalize_metric_text(x) for x in rule.exact_labels}
    related = {normalize_metric_text(x) for x in rule.related_labels}
    conflict = {normalize_metric_text(x) for x in rule.conflicting_labels}
    conflict.update(_DISTINCT_METRICS.get(family, ()))
    return exact, related, conflict


def _classify_label(family: str, label: str, *, structured: bool) -> MetricMatchResult:
    exact, related, conflict = _labels_for(family)
    label = normalize_metric_text(label)
    source = "structured" if structured else "text"
    if label in conflict:
        return MetricMatchResult(family, MetricMatchStatus.CONFLICTING, 0.0, label, source)
    if label in exact:
        canonical = normalize_metric_text(family.replace("_", " "))
        status = MetricMatchStatus.EXACT if label == canonical else MetricMatchStatus.EQUIVALENT
        return MetricMatchResult(family, status, 1.0 if structured else 0.90, label, source)
    if label in related:
        return MetricMatchResult(family, MetricMatchStatus.RELATED, 0.60 if structured else 0.55, label, source)
    # A structured label is the identity of the row; never upgrade it
    # from incidental mentions elsewhere in the chunk.
    if structured:
        return MetricMatchResult(family, MetricMatchStatus.UNKNOWN, 0.0, label, source)
    return MetricMatchResult(family, MetricMatchStatus.UNKNOWN, 0.0)


def match_financial_metric(
    metric_family: str,
    candidate_text: str,
    *,
    structured_label: str | None = None,
    unit: str | None = None,
    scale: str | None = None,
) -> MetricMatchResult:
    """Classify identity, not semantic similarity. Never infer ticker or year.

    Explicit structured_label takes priority; otherwise an embedded Metric:
    row label takes priority. Unstructured prose is only positive when an
    unambiguous, controlled metric label can be identified.
    """
    if metric_family not in FINANCIAL_METRICS:
        return MetricMatchResult(metric_family, MetricMatchStatus.UNKNOWN, 0.0)
    text = candidate_text if isinstance(candidate_text, str) else ""
    label = structured_label if structured_label is not None else structured_metric_label(text)
    if label is not None:
        result = _classify_label(metric_family, label, structured=True)
    else:
        normalized = normalize_metric_text(text)
        exact, related, conflict = _labels_for(metric_family)
        # Find longest recognized spans. A broader alias embedded inside a
        # qualified, different measure is not independent exact evidence.
        labels = sorted(exact | related | conflict, key=lambda x: (-len(x), x))
        spans = []
        for candidate in labels:
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(candidate) + r"(?![a-z0-9])", normalized):
                if any(a <= m.start() and m.end() <= b for a, b, _ in spans):
                    continue
                spans.append((m.start(), m.end(), candidate))
        # Remove shorter spans even when discovered before a longer match.
        spans = [row for row in spans if not any(
            other != row and other[0] <= row[0] and row[1] <= other[1]
            for other in spans)]
        statuses = [_classify_label(metric_family, lab, structured=False) for _, _, lab in spans]
        if any(r.status == MetricMatchStatus.CONFLICTING for r in statuses):
            result = MetricMatchResult(metric_family, MetricMatchStatus.CONFLICTING, 0.0, source="text")
        elif any(r.status == MetricMatchStatus.RELATED for r in statuses) and any(r.satisfies_numerical_requirement for r in statuses):
            result = MetricMatchResult(metric_family, MetricMatchStatus.UNKNOWN, 0.0, source="text")
        elif any(r.satisfies_numerical_requirement for r in statuses):
            result = next(r for r in statuses if r.satisfies_numerical_requirement)
        elif any(r.status == MetricMatchStatus.RELATED for r in statuses):
            result = next(r for r in statuses if r.status == MetricMatchStatus.RELATED)
        else:
            result = MetricMatchResult(metric_family, MetricMatchStatus.UNKNOWN, 0.0)
        # Reject qualified variants not explicitly established as equivalent.
        if result.satisfies_numerical_requirement:
            for _, _, lab in spans:
                if lab not in exact:
                    continue
                for m in re.finditer(r"(?<![a-z0-9])" + re.escape(lab) + r"(?![a-z0-9])", normalized):
                    prefix = normalized[max(0, m.start()-35):m.start()].strip().split()
                    suffix = normalized[m.end():m.end()+25].strip().split()
                    preceding = " ".join(prefix[-2:])
                    following = " ".join(suffix[:2])
                    if (preceding in _METRIC_QUALIFIERS or
                        (prefix and prefix[-1] in _METRIC_QUALIFIERS and
                         normalize_metric_text(prefix[-1] + " " + lab) not in exact) or
                        (following.startswith("share") and "share" not in lab)):
                        result = MetricMatchResult(metric_family, MetricMatchStatus.UNKNOWN, 0.0, source="text")
                        break
    found_unit = unit or (m.group(1).strip() if (m := _UNIT_RE.search(text)) else None)
    found_scale = scale or (m.group(1).lower() if (m := _SCALE_RE.search(text)) else None)
    return MetricMatchResult(result.family, result.status, result.score,
                             result.matched_label, result.source, found_unit, found_scale)


def metric_family_match(metric_family: str, candidate_text: str) -> float:
    """Backward-compatible numerical score from authoritative classification."""
    return match_financial_metric(metric_family, candidate_text).score
