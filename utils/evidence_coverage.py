"""Conservative extraction of fiscal years represented by SEC evidence."""
from __future__ import annotations

import re
from typing import Any

_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_TABLE_DELIMITER_RE = re.compile(r"\||\t|\s{2,}|[,;]")
_HEADER_LABEL_RE = re.compile(
    r"^\s*(?:table|columns?|headers?|years?|fiscal\s+years?|year\s+ended)",
    re.IGNORECASE,
)


def evidence_coverage_years(evidence: Any) -> frozenset[int]:
    """Return years genuinely represented by an evidence item's content.

    The filing year is always included as the conservative baseline. Additional
    years are admitted only when the evidence has tabular structure and a
    header-like line explicitly presents two or more comparative year columns.
    Citation/provenance metadata is never modified.
    """
    chunk = getattr(evidence, "chunk", evidence)
    metadata = getattr(chunk, "metadata", None)
    if metadata is None:
        return frozenset()

    filing_year = getattr(metadata, "fiscal_year", None)
    years: set[int] = set()
    if isinstance(filing_year, int):
        years.add(filing_year)

    content = getattr(chunk, "content", "")
    if not isinstance(content, str) or not content.strip():
        return frozenset(years)

    chunk_type = _enum_text(getattr(metadata, "chunk_type", ""))
    table_typed = "TABLE" in chunk_type.upper()

    for line in content.splitlines():
        line_years = {int(match.group(0)) for match in _YEAR_RE.finditer(line)}
        if len(line_years) < 2:
            continue
        structured = bool(_TABLE_DELIMITER_RE.search(line))
        header_labeled = bool(_HEADER_LABEL_RE.search(line))
        if (table_typed and structured) or header_labeled:
            years.update(line_years)

    return frozenset(years)


def _enum_text(value: Any) -> str:
    """Return stable text for an enum-like value without schema assumptions."""
    raw = getattr(value, "value", value)
    return "" if raw is None else str(raw)
