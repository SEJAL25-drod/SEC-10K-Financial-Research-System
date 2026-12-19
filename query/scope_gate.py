"""Deterministic filing-scope enforcement for the 10-K agent."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScopeDecision:
    """Outcome of checking a question against the 10-K-only scope."""

    supported: bool
    required_source: str | None
    response: str | None


_SCOPE_RULES: tuple[
    tuple[re.Pattern[str], str, str],
    ...,
] = (
    (
        re.compile(
            r"(?<![A-Za-z0-9])"
            r"(?:form\s*)?10[\s-]*q"
            r"(?![A-Za-z0-9])",
            flags=re.IGNORECASE,
        ),
        "Form 10-Q",
        (
            "This request requires evidence from SEC Form 10-Q. "
            "The current research agent is restricted to Form "
            "10-K filings, so the request is outside the "
            "supported corpus."
        ),
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9])"
            r"(?:form\s*)?8[\s-]*k"
            r"(?![A-Za-z0-9])",
            flags=re.IGNORECASE,
        ),
        "Form 8-K",
        (
            "This request requires evidence from SEC Form 8-K. "
            "The current research agent is restricted to Form "
            "10-K filings, so the request is outside the "
            "supported corpus."
        ),
    ),
    (
        re.compile(
            r"\b(?:def\s*14a|proxy statement|proxy filing|"
            r"summary compensation table|pay versus performance|"
            r"ceo pay ratio|executive compensation changes)\b",
            flags=re.IGNORECASE,
        ),
        "DEF 14A proxy statement",
        (
            "This request requires detailed proxy-statement "
            "disclosures, generally reported in SEC Form "
            "DEF 14A. The current research agent is restricted "
            "to Form 10-K filings."
        ),
    ),
    (
        re.compile(
            r"\b(?:insider trading|insider transaction|"
            r"insider transactions|form\s*3|form\s*4|"
            r"form\s*5|forms\s*3\s*,?\s*4\s*,?\s*"
            r"(?:and|or)?\s*5)\b",
            flags=re.IGNORECASE,
        ),
        "SEC Forms 3, 4, or 5",
        (
            "This request requires insider-transaction "
            "disclosures from SEC Forms 3, 4, or 5. "
            "The current research agent is restricted to "
            "Form 10-K filings."
        ),
    ),
)


def evaluate_query_scope(
    question: str,
) -> ScopeDecision:
    """Check whether a question fits the 10-K-only corpus."""
    normalized = " ".join(
        question.split()
    ).strip()

    for pattern, required_source, response in _SCOPE_RULES:
        if pattern.search(normalized) is not None:
            return ScopeDecision(
                supported=False,
                required_source=required_source,
                response=response,
            )

    return ScopeDecision(
        supported=True,
        required_source=None,
        response=None,
    )