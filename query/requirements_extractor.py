"""Deterministic extraction of EvidenceRequirements from the ORIGINAL question.

The extractor distinguishes requests for values from requests for explanations.
It intentionally does not infer a comparison merely because multiple companies
were detected by an upstream classifier.
"""
from __future__ import annotations

import re
from typing import Pattern

from utils.financial_metrics import (
    FINANCIAL_METRICS,
    contains_phrase,
    normalize_metric_text,
    requested_metric_families,
)
from schemas.evidence_requirements import (
    EvidenceRequirements,
    Requirement,
    RequirementType as T,
)


def _rx(pattern: str) -> Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# Do not classify "risk factors" as an explanatory request by itself.
EXPLANATORY = _rx(
    r"\b(?:why\b|explain\w*|drivers?\b|drove\b|driven\b|"
    r"(?<!risk )factors?\b|reasons?\b|caus(?:e|ed|es|ing)\b|"
    r"attribut\w+|contribut\w+|due\s+to\b)"
)

# Explicit comparative wording only. "Across" and multiple entities alone
# are deliberately excluded because they caused false comparative targets.
COMPARATIVE = _rx(
    r"\b(?:compar\w*|contrast\w*|versus|vs\.?|differ\w*|higher|lower|"
    r"highest|lowest|largest|smallest|most|least|relative\s+to|"
    r"outperform\w*|rank(?:ed|ing)?)\b"
)

STRATEGY = _rx(r"\b(?:strateg\w+|approach(?:es)?|positioning|roadmaps?|priorit\w+)\b")

# Corpus-wide discovery is distinct from an ordinary company-specific M&A question.
# Require explicit discovery language so normal acquisition questions are unchanged.
ENTITY_DISCOVERY = _rx(
    # Normal spaced forms, including a numeric count.
    r"\b(?:(?:identify|list|find|show)\s+(?:the\s+)?"
    r"(?:\d+\s+)?(?:indexed\s+)?"
    r"(?:companies|firms|issuers|registrants)|"
    r"all\s+(?:the\s+)?(?:\d+\s+)?(?:indexed\s+)?"
    r"(?:companies|firms|issuers|registrants)|"
    # Common typo/compact form: "all15 indexed companies".
    r"all\d+\s+(?:indexed\s+)?"
    r"(?:companies|firms|issuers|registrants))\b|"
    r"\b(?:companies|firms|issuers|registrants)\s+(?:that|which)\s+"
    r"(?:disclosed|reported|announced|completed|entered|undertook)\b|"
    r"\b(?:across|among)\s+(?:all\s+)?(?:indexed\s+)?"
    r"(?:companies|firms|issuers)\b|"
    # Question-first form: "Which companies disclosed/reported ...?"
    r"\b(?:which|what)\s+(?:companies|firms|issuers|registrants)\s+"
    r"(?:that\s+)?(?:disclosed|reported|announced|completed|entered|undertook)\b"
)

# Segment requests are a distinct evidence need from generic revenue explanations.
SEGMENT_CUE = _rx(
    r"\b(?:business\s+segments?|reportable\s+segments?|operating\s+segments?|"
    r"segment\s+revenue|revenue\s+by\s+segment|segment\s+mix)\b"
)

# A bare mention of "revenue growth" is not automatically a request for
# numerical values or a percentage calculation. Driver/explanation questions
# can use the same phrase; explicit value/rate/period cues are handled below.
GROWTH_VALUE_CUE = _rx(
    r"\b(?:revenue|net\s+sales|sales)\s+growth\b|"
    r"\bgrowth\s+in\s+(?:revenue|net\s+sales|sales)\b"
)
CATEGORY = _rx(
    r"\b(?:classif\w+|categori[sz](?:e|ed|es|ing)|map(?:ped|ping|s)?|"
    r"risk[\s-]+categor\w+|categor\w+\s+of\s+(?:\w+\s+)?risks?|"
    r"group(?:ed)?\s+(?:\w+\s+){0,4}(?:into|by))\b"
)

# Deliberately narrow: "What factors drove R&D spending?" must not be
# treated as a request for the R&D dollar amount.
VALUE_CUE = _rx(
    r"\b(?:how\s+much|what\s+amount|what\s+total|total\s+amount|"
    r"financial\s+figures?|reported\s+figures?|numerical\s+values?|"
    r"dollar\s+amounts?|quantif\w+|calculate\s+the\s+amount|"
    r"what\s+(?:was|were|is|are)\s+(?:the\s+)?"
    # Permit a company possessive (e.g. Apple's) before the metric.
    r"(?:[A-Za-z][A-Za-z0-9&.,-]*(?:\s+[A-Za-z][A-Za-z0-9&.,-]*){0,3}['’]s\s+)?"
    r"(?:(?:total|reported|net|annual)\s+)?"
    r"(?:revenue|sales|income|profit|expenses?|spending|"
    r"research\s+and\s+development|r\s*&\s*d|cash\s+flow|"
    r"assets?|liabilities|earnings|operating\s+income|net\s+income))\b"
)

WORKING_CAPITAL = _rx(r"\bworking[\s-]+capital\b")
CURRENT_RATIO = _rx(r"\bcurrent\s+ratio\b|\bworking[\s-]+capital\s+ratio\b")

TEMPORAL_COMPARISON = _rx(
    r"\bfrom\s+(?:fiscal\s+)?(?:fy\s*)?(?:19|20)\d{2}\s+"
    r"(?:to|through|until|and)\s+(?:fiscal\s+)?(?:fy\s*)?(?:19|20)\d{2}\b|"
    r"\bbetween\s+(?:fiscal\s+)?(?:fy\s*)?(?:19|20)\d{2}\s+"
    r"and\s+(?:fiscal\s+)?(?:fy\s*)?(?:19|20)\d{2}\b"
)

OPERATIONS = {
    "percentage_change": _rx(
        r"\b(?:percent(?:age)?\s+(?:change|increase|decrease|growth)|"
        r"growth\s+rate|year[\s-]over[\s-]year|yoy)\b"
    ),
    "cagr": _rx(r"\b(?:cagr|compound\s+annual\s+growth\s+rate)\b"),
    "change": _rx(
        r"\b(?:chang(?:e|ed|es)|increas(?:e|ed|es)|decreas(?:e|d|es)|"
        r"grew|grown|grow|growth|declin\w+)\b"
    ),
    "difference": _rx(r"\b(?:difference|how\s+much\s+(?:more|less|higher|lower)|by\s+how\s+much)\b"),
    "ratio": _rx(r"\b(?:ratio|margin|as\s+a\s+(?:percentage|share|proportion)\s+of)\b"),
}
CALCULATE_VERB = _rx(r"\b(?:calculat\w+|comput\w+|derive\w+)\b")
CALCULATION_CUE = _rx(
    r"\b(?:by\s+how\s+much|percentage\s+(?:increase|decrease|change)|"
    r"growth\s+rate|cagr|compound\s+annual\s+growth|"
    r"difference\s+between|calculate|compute|derive|ratio|margin)\b"
)

# "The change in revenue" explicitly asks for a change measure; this differs
# from "How did revenue change?", which can be answered without calculation.
EXPLICIT_CHANGE_IN = _rx(r"\bchange\s+in\b")

TOPICS = {
    "artificial_intelligence": _rx(r"\b(?:ai|artificial[\s-]+intelligence|machine[\s-]+learning)\b"),
    "cloud": _rx(r"\bcloud\b"),
}

UNSUPPORTED_FORMS = {
    "10-Q": _rx(r"\b10[\s-]?q\b|\bquarterly\s+reports?\b"),
    "8-K": _rx(r"\b8[\s-]?k\b"),
    "20-F": _rx(r"\b20[\s-]?f\b"),
    "S-1": _rx(r"\bs[\s-]?1\b"),
    "DEF 14A": _rx(r"\bdef[\s-]?14a\b|\bproxy\s+statements?\b"),
    "Forms 3/4/5": _rx(r"\bforms?\s+[345]\b"),
}


def _metrics(question: str) -> tuple[str, ...]:
    """Find controlled metric families across supported rule-schema versions.

    The current financial-metrics registry uses ``exact_aliases``,
    ``related_aliases`` and ``conflicting_aliases``. Older revisions used
    ``query_aliases`` and ``conflicting_labels``. Read both shapes so this
    extractor does not silently lose every metric when the registry evolves.
    """
    text = normalize_metric_text(question)
    found: list[str] = []

    for family, rule in FINANCIAL_METRICS.items():
        exact_aliases = (
            getattr(rule, "exact_aliases", ())
            or getattr(rule, "query_aliases", ())
        )
        related_aliases = getattr(rule, "related_aliases", ())
        conflicting_aliases = (
            getattr(rule, "conflicting_aliases", ())
            or getattr(rule, "conflicting_labels", ())
        )

        # Exclude look-alike labels such as "deferred revenue" and
        # "cost of revenue" before accepting a broader alias match.
        if any(contains_phrase(text, alias) for alias in conflicting_aliases):
            continue

        aliases = tuple(exact_aliases) + tuple(related_aliases)
        if any(contains_phrase(text, alias) for alias in aliases):
            found.append(family)

    # Retain registry ordering while avoiding duplicates.
    return tuple(dict.fromkeys(found))


def extract_requirements(question: str, *, is_comparison: bool = False) -> EvidenceRequirements:
    """Extract evidence requirements from the original question.

    `is_comparison` is retained for backward compatibility but does not
    independently create a comparative requirement. The question wording is
    authoritative; this avoids false comparisons caused by broad classifiers.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    question = question.strip()

    metrics = _metrics(question)
    operations = [name for name, pattern in OPERATIONS.items() if pattern.search(question)]
    explicit_calc = bool(CALCULATE_VERB.search(question))
    calculation_cue = bool(CALCULATION_CUE.search(question))
    explanatory = bool(EXPLANATORY.search(question))
    explicit_comparison = bool(COMPARATIVE.search(question))
    temporal_comparison = bool(TEMPORAL_COMPARISON.search(question))
    comparative = explicit_comparison or temporal_comparison
    value_requested = bool(VALUE_CUE.search(question))
    # "Report revenue, net income and cash flow" is an explicit request for
    # reported figures even though it does not use the phrase "what was".
    if not value_requested and re.search(r"\breport(?:ed)?\b", question, re.IGNORECASE):
        value_requested = bool(metrics)
    segment_requested = bool(SEGMENT_CUE.search(question))
    # "Revenue growth drivers" is qualitative. Do not manufacture numerical
    # and percentage-change requirements merely because "growth" appears.
    # Explicit requests such as "revenue growth rate", "year-over-year",
    # "percentage change", "how much", or "calculate" remain numerical via
    # VALUE_CUE / OPERATIONS / CALCULATION_CUE below.
    growth_value_requested = bool(GROWTH_VALUE_CUE.search(question)) and not explanatory

    found: list[Requirement] = []
    entity_discovery = bool(ENTITY_DISCOVERY.search(question))
    if entity_discovery:
        found.append(Requirement(
            requirement_type=T.ENTITY_DISCOVERY,
            description="Identify corpus companies with evidence matching the requested condition",
        ))
    operands: tuple[str, ...] = ()
    working_capital_mentioned = bool(WORKING_CAPITAL.search(question) or CURRENT_RATIO.search(question))
    temporal_metric_change = temporal_comparison and "change" in operations

    # Working capital/current ratio requires operands only when a value or
    # derived result is requested, not when the user asks for explanatory factors.
    if working_capital_mentioned and (
        explicit_calc or calculation_cue or value_requested or comparative or temporal_metric_change
    ):
        operands = ("current_assets", "current_liabilities")
        derived_name = "current_ratio" if CURRENT_RATIO.search(question) else "working_capital"
        operations = [derived_name, *[op for op in operations if op != "ratio"]]

    if growth_value_requested and "percentage_change" not in operations:
        operations.append("percentage_change")

    all_metrics = tuple(dict.fromkeys((*metrics, *operands)))

    # A qualitative comparison (e.g. risk factors or strategy) should not
    # automatically become a numerical request. A comparison of a financial
    # metric, however, normally requests the underlying values.
    # A generic revenue-growth-driver question is qualitative. An explicit
    # metric change (e.g. "change in revenue" or "increase in R&D expense")
    # still requests the reported metric, even when it also asks why.
    generic_revenue_growth_explanation = (
        explanatory
        and bool(GROWTH_VALUE_CUE.search(question))
        and not explicit_calc
        and not calculation_cue
        and not value_requested
        and not bool(re.search(r"\b(?:growth\s+rate|year[\s-]over[\s-]year|yoy)\b", question, re.IGNORECASE))
    )
    metric_change_requested = "change" in operations and bool(all_metrics)
    numerical_requested = (
        value_requested
        or (growth_value_requested and bool(all_metrics) and not explanatory)
        or (explicit_comparison and not explanatory and bool(all_metrics))
        or temporal_metric_change
        or (metric_change_requested and not generic_revenue_growth_explanation)
        or (bool(operations) and not explanatory and not working_capital_mentioned)
        or explicit_calc
        or calculation_cue
    )
    if all_metrics and numerical_requested:
        found.append(Requirement(requirement_type=T.NUMERICAL, metric_families=all_metrics))

    # A reported change is not inherently an arithmetic calculation.
    derived_measure = bool(working_capital_mentioned and operands)
    explicit_metric_change = bool(
        re.search(
            r"\bwhat\s+(?:was|is)\s+(?:the\s+)?change\s+in\b",
            question,
            re.IGNORECASE,
        )
        and all_metrics
    )

    computed_operation = (
        calculation_cue
        or temporal_metric_change
        or explicit_metric_change
        or any(
            op in {"percentage_change", "cagr", "ratio", "difference"}
            for op in operations
        )
    )
    if explicit_calc or derived_measure or computed_operation:
        found.append(
            Requirement(
                requirement_type=T.CALCULATION,
                metric_families=all_metrics,
                operations=tuple(operations),
            )
        )

    if explanatory:
        found.append(Requirement(requirement_type=T.EXPLANATORY, metric_families=metrics))
    if segment_requested:
        found.append(
            Requirement(
                requirement_type=T.EXPLANATORY,
                description="major business segments",
                categories=("business_segments",),
            )
        )
    if comparative:
        # In a qualitative driver comparison, compare the explanations, not
        # reported revenue values unless the question explicitly requests them.
        comparative_metrics = () if generic_revenue_growth_explanation else all_metrics
        found.append(Requirement(
            requirement_type=T.COMPARATIVE,
            metric_families=comparative_metrics,
        ))
    if CATEGORY.search(question):
        found.append(Requirement(requirement_type=T.CATEGORY_MAPPING))
    if STRATEGY.search(question):
        found.append(Requirement(requirement_type=T.STRATEGY))

    return EvidenceRequirements(
        requirements=tuple(found),
        topics=tuple(name for name, pattern in TOPICS.items() if pattern.search(question)),
        unsupported_forms=tuple(name for name, pattern in UNSUPPORTED_FORMS.items() if pattern.search(question)),
    )
