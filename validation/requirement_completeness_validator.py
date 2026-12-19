"""Deterministic completeness validation for SEC Form 10-K answers.

This validator is intentionally distinct from citation identity/provenance
validation. It evaluates whether requirements that are supported by the
selected validated evidence are represented in claims tied to valid evidence.

Important safeguards:
- does not silently fall back to uncited full-answer text when claims exist;
- accepts either `chunk_id` or `evidence_chunk_id` citation schemas;
- recognizes financial metric aliases and structured metric metadata;
- uses represented financial years when supplied by chunk metadata;
- does not require two numbers for qualitative comparisons;
- avoids Cartesian ticker/year expansion when explicit target pairs exist;
- treats metric-based comparative requirements as company/metric coverage cells.

The existing public `validate(...)` interface and result schema are retained.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable

from utils.requirement_coverage import is_revenue_driver_query, is_revenue_driver_evidence, requests_latest_filing
from schemas.requirement_completeness import (
    CompletenessIssueCode,
    CompletenessStatus,
    RequirementCompletenessIssue,
    RequirementCompletenessResult,
)

_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NUMBER_RE = re.compile(r"(?<![A-Za-z])[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9&.-]{2,}")
_DISCLOSURE_RE = re.compile(
    r"\b(?:selected|available|provided|retrieved)\s+evidence\b|"
    r"\bevidence\s+(?:does\s+not|doesn't|did\s+not|lacks?|was\s+not)\b|"
    r"\bnot\s+(?:available|supported)\s+in\s+(?:the\s+)?(?:selected|provided|retrieved)?\s*evidence\b",
    re.IGNORECASE,
)
_EXPLANATION_RE = re.compile(
    r"\b(?:because|due\s+to|driven\s+by|drivers?|resulted\s+from|"
    r"reflects?|primarily|attributable\s+to|explains?|owing\s+to|"
    r"contributed\s+to|stemmed\s+from|was\s+caused\s+by)\b",
    re.IGNORECASE,
)
_SEGMENT_EVIDENCE_RE = re.compile(
    r"\b(?:segments?|family\s+of\s+apps|reality\s+labs|greater\s+china|"
    r"rest\s+of\s+asia\s+pacific|americas|europe|japan)\b",
    re.IGNORECASE,
)

_CALCULATION_RE = re.compile(
    r"(?:[-+*/=]|\b(?:increase|decrease|change|difference|growth|"
    r"margin|rate|ratio|calculated|rose|fell|declined|grew|from|to)\b)",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    "about", "after", "also", "among", "answer", "before", "company",
    "could", "evidence", "explain", "financial", "filing", "from",
    "have", "include", "information", "question", "report", "requested",
    "show", "that", "their", "there", "these", "this", "those", "using",
    "what", "when", "where", "which", "with", "would", "year",
    "compare", "compared", "comparing", "companies", "major",
    "primary", "reported", "reporting", "fiscal", "form", "annual",
})

_COMPANY_ALIASES = {
    "AAPL": ("apple",), "MSFT": ("microsoft",), "GOOGL": ("alphabet", "google"),
    "META": ("meta", "meta platforms"), "AMZN": ("amazon",),
    "NVDA": ("nvidia",), "WMT": ("walmart",), "JPM": ("jpmorgan", "jpmorgan chase"),
    "BAC": ("bank of america",), "KO": ("coca-cola", "coca cola"),
    "PEP": ("pepsico",), "XOM": ("exxonmobil", "exxon mobil"),
    "JNJ": ("johnson & johnson", "johnson and johnson"), "PFE": ("pfizer",),
    "TSLA": ("tesla",),
}

_METRIC_ALIASES = {
    "revenue": ("revenue", "revenues", "net sales", "total net sales", "sales"),
    "research_and_development": (
        "research and development", "research & development", "r&d", "rd expense", "research development",
    ),
    "net_income": ("net income", "net earnings", "net profit"),
    "operating_income": ("operating income", "income from operations", "operating earnings"),
    "operating_cash_flow": (
        "operating cash flow", "cash from operations", "net cash from operations",
        "net cash provided by operating activities",
    ),
    "current_assets": ("current assets", "total current assets"),
    "current_liabilities": ("current liabilities", "total current liabilities"),
    "assets": ("total assets", "assets"),
    "liabilities": ("total liabilities", "liabilities"),
    "eps": ("earnings per share", "diluted eps", "basic eps", "eps"),
}


@dataclass(frozen=True, slots=True)
class _Cell:
    identifier: str
    requirement_type: str
    ticker: str | None
    year: int | None
    metric: str | None
    category: str | None
    operations: tuple[str, ...]
    topic_tokens: frozenset[str]


class RequirementCompletenessValidator:
    """Validate requirements against selected evidence and cited answer claims."""

    def __init__(self, company_registry: Any | None = None) -> None:
        self._company_registry = company_registry

    def validate(
        self,
        *,
        processed_query: Any,
        validated_evidence: Any,
        generated_answer: Any,
        citation_validation: Any,
        partition_statuses: Iterable[Any] = (),
    ) -> RequirementCompletenessResult:
        """Validate requested coverage using only claim-linked valid evidence."""
        requirements = getattr(processed_query, "requirements", None)
        cells = self._build_cells(processed_query, requirements)
        citation_valid = bool(getattr(citation_validation, "is_valid", False))
        items = tuple(getattr(validated_evidence, "valid_evidence_items", ()) or ())
        evidence_by_id = {
            self._item_chunk_id(item): item
            for item in items
            if self._item_chunk_id(item)
        }

        evidence_supported = {
            cell.identifier for cell in cells
            if self._evidence_supports(cell, items, query=processed_query)
        }
        answer_text = self._answer_text(generated_answer)
        claim_evidence = self._cited_claim_evidence(generated_answer, evidence_by_id)
        has_claims = getattr(generated_answer, "claims", None) is not None

        # An empty requirement set is normal for broad narrative questions.
        # It must not be mislabeled as an insufficient-evidence failure.
        unsupported_forms = tuple(
            getattr(requirements, "unsupported_forms", ()) or ()
        )
        if not cells and not unsupported_forms:
            errors = []
            if not citation_valid:
                errors.append(RequirementCompletenessIssue(
                    code=CompletenessIssueCode.CITATION_VALIDATION_FAILED,
                    message="Citation validation failed; the answer cannot be classified as fully grounded.",
                ))
            grounding = self._enum_text(getattr(generated_answer, "grounding_status", "")).lower()
            insufficient = bool(getattr(generated_answer, "insufficient_evidence", False))
            if insufficient or grounding == "insufficient_evidence":
                errors.append(RequirementCompletenessIssue(
                    code=CompletenessIssueCode.INCORRECT_GROUNDING_STATUS,
                    message="The query has no extracted evidence requirements, but the answer is marked insufficient-evidence.",
                ))
            status = (
                CompletenessStatus.FULLY_GROUNDED_COMPLETE
                if citation_valid and not errors
                else CompletenessStatus.INCOMPLETE_AVAILABLE_EVIDENCE
            )
            return RequirementCompletenessResult(
                status=status,
                is_complete=not errors,
                citation_grounded=citation_valid,
                applicable_requirement_ids=(),
                evidence_supported_requirement_ids=(),
                answer_covered_requirement_ids=(),
                unsupported_requirement_ids=(),
                omitted_available_requirement_ids=(),
                errors=tuple(errors),
                warnings=(),
            )

        answer_supported = {
            cell.identifier for cell in cells
            if cell.identifier in evidence_supported
            and self._answer_covers(
                cell, answer_text, claim_evidence, has_claims, query=processed_query
            )
        }
        applicable = {cell.identifier for cell in cells}
        unsupported = applicable - evidence_supported
        omitted = evidence_supported - answer_supported
        errors: list[RequirementCompletenessIssue] = []
        warnings: list[RequirementCompletenessIssue] = []

        if not citation_valid:
            errors.append(RequirementCompletenessIssue(
                code=CompletenessIssueCode.CITATION_VALIDATION_FAILED,
                message="Citation validation failed; the answer cannot be classified as fully grounded.",
            ))

        by_id = {cell.identifier: cell for cell in cells}
        for identifier in sorted(omitted):
            errors.append(self._omission_issue(by_id[identifier]))

        insufficient = bool(getattr(generated_answer, "insufficient_evidence", False))
        grounding = self._enum_text(getattr(generated_answer, "grounding_status", "")).lower()
        disclosure_present = bool(_DISCLOSURE_RE.search(answer_text))
        undisclosed_entity_gaps = [
            by_id[identifier]
            for identifier in sorted(unsupported)
            if by_id[identifier].requirement_type == "entity_discovery_explanatory"
            and not self._limitation_disclosed_for_company(by_id[identifier].ticker, answer_text)
        ]
        for cell in undisclosed_entity_gaps:
            errors.append(RequirementCompletenessIssue(
                code=CompletenessIssueCode.MISSING_EVIDENCE_DISCLOSURE,
                message=(
                    f"The answer does not explicitly account for {cell.ticker}: "
                    "relevant evidence from its latest indexed filing was not supported."
                ),
                requirement_id=cell.identifier,
                requirement_type=cell.requirement_type,
                ticker=cell.ticker,
                fiscal_year=cell.year,
                supported_by_available_evidence=False,
            ))

        # Unsupported requirements are a warning when the answer transparently
        # discloses the limitation; do not turn every retrieval miss into a hard failure.
        if unsupported and not disclosure_present:
            errors.append(RequirementCompletenessIssue(
                code=CompletenessIssueCode.MISSING_EVIDENCE_DISCLOSURE,
                message=(
                    "Some requested requirements were not supportable from the selected evidence; "
                    "the answer must disclose those limitations before publication."
                ),
            ))

        expected_status = self._expected_status(
            citation_valid=citation_valid,
            supported=evidence_supported,
            covered=answer_supported,
            unsupported=unsupported,
        )
        if self._grounding_inconsistent(
            grounding=grounding, insufficient=insufficient, expected=expected_status
        ):
            errors.append(RequirementCompletenessIssue(
                code=CompletenessIssueCode.INCORRECT_GROUNDING_STATUS,
                message=(
                    f"Answer grounding status '{grounding or 'missing'}' is inconsistent with "
                    f"requirement completeness status '{expected_status.value}'."
                ),
            ))

        for identifier in sorted(unsupported):
            cell = by_id[identifier]
            warnings.append(RequirementCompletenessIssue(
                code=CompletenessIssueCode.MISSING_EVIDENCE_DISCLOSURE,
                message=f"Requirement '{identifier}' was not supportable from the selected validated evidence.",
                requirement_id=identifier,
                requirement_type=cell.requirement_type,
                ticker=cell.ticker,
                fiscal_year=cell.year,
                metric_family=cell.metric,
                category=cell.category,
                supported_by_available_evidence=False,
            ))

        status = expected_status
        if omitted or (errors and expected_status == CompletenessStatus.FULLY_GROUNDED_COMPLETE):
            status = CompletenessStatus.INCOMPLETE_AVAILABLE_EVIDENCE

        return RequirementCompletenessResult(
            status=status,
            # The schema defines `is_complete` strictly: only a fully grounded
            # result can be complete. Partial/insufficient results may still be
            # useful, but must never set this flag to True.
            is_complete=(
                status == CompletenessStatus.FULLY_GROUNDED_COMPLETE
                and citation_valid
                and not omitted
                and not undisclosed_entity_gaps
                and not errors
            ),
            citation_grounded=citation_valid,
            applicable_requirement_ids=tuple(sorted(applicable)),
            evidence_supported_requirement_ids=tuple(sorted(evidence_supported)),
            answer_covered_requirement_ids=tuple(sorted(answer_supported)),
            unsupported_requirement_ids=tuple(sorted(unsupported)),
            omitted_available_requirement_ids=tuple(sorted(omitted)),
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    def _build_cells(self, query: Any, requirements: Any) -> tuple[_Cell, ...]:
        """Build requirement cells without blindly crossing every ticker/year.

        Explicit target pairs are preferred. If the query schema only exposes
        separate ticker/year lists, one-dimensional scopes are expanded safely.
        For multi-ticker AND multi-year scopes, numerical, calculation,
        explanatory, strategy, and metric-comparative requirements are expanded
        to the requested ticker-year panel. This prevents year-specific requests
        from being satisfied by evidence from an arbitrary year.
        """
        metadata = getattr(query, "metadata", None)
        raw_requirements = tuple(getattr(requirements, "requirements", ()) or ())
        entity_discovery = any(
            self._enum_text(getattr(item, "requirement_type", "")).lower() == "entity_discovery"
            for item in raw_requirements
        )
        tickers = self._strings_upper(getattr(metadata, "tickers", ()))
        if entity_discovery and self._company_registry is not None:
            tickers = tuple(sorted(self._company_registry.tickers))
        years = self._years(getattr(metadata, "fiscal_years", ()))
        latest_years = (
            self._company_registry.latest_fiscal_years
            if entity_discovery and self._company_registry is not None and requests_latest_filing(query) else {}
        )
        pairs = self._explicit_pairs(query, metadata)

        if pairs:
            scopes: tuple[tuple[str | None, int | None], ...] = pairs
        elif len(tickers) <= 1:
            scopes = tuple((tickers[0] if tickers else None, year) for year in years) or ((tickers[0] if tickers else None, None),)
        else:
            scopes = tuple((ticker, years[0] if len(years) == 1 else None) for ticker in tickers)

        cells: list[_Cell] = []
        seen: set[str] = set()
        for index, requirement in enumerate(raw_requirements, start=1):
            kind = self._enum_text(getattr(requirement, "requirement_type", "unknown")).lower()
            if kind == "entity_discovery":
                # Corpus-wide completeness is evaluated against the indexed
                # CompanyRegistry in ContextBuilder; this validator's ordinary
                # _Cell model is company/year scoped and must not collapse the
                # whole corpus into one synthetic tickerless requirement.
                continue
            requirement_id = self._requirement_id(requirement, index)
            metrics = self._strings(getattr(requirement, "metric_families", ()))
            categories = self._category_values(requirement)
            original_question = (
                getattr(query, "original_query", None)
                or getattr(query, "question", None)
                or ""
            )
            description = self._requirement_text(requirement)
            topics = self._tokens(f"{original_question} {description}")

            # IMPORTANT: comparative requirements can carry metric_families too.
            # Preserve that metric so revenue/net-sales aliases are checked.
            if kind in {"numerical", "calculation", "comparative", "explanatory", "strategy"} and metrics:
                dimensions = tuple((metric, None) for metric in metrics)
            elif categories and kind in {"category_mapping", "explanatory", "strategy"}:
                dimensions = tuple((None, category) for category in categories)
            else:
                dimensions = ((None, None),)

            req_pairs = self._explicit_pairs(requirement, requirement)
            cell_kind = kind
            if req_pairs:
                req_scopes = req_pairs
            elif entity_discovery and kind == "explanatory" and tickers and not years:
                # One requirement cell per indexed company, tied to that company's
                # latest indexed filing partition rather than a wildcard ticker/year.
                req_scopes = tuple((ticker, latest_years.get(ticker)) for ticker in tickers)
                cell_kind = "entity_discovery_explanatory"
            elif kind in {"numerical", "calculation", "explanatory", "strategy"} and tickers and years:
                req_scopes = tuple((ticker, year) for ticker in tickers for year in years)
            elif kind in {"numerical", "calculation", "explanatory", "strategy"} and tickers:
                req_scopes = tuple((ticker, None) for ticker in tickers)
            elif kind == "comparative" and tickers and years and metrics:
                # A multi-year comparison requires each company/year cell;
                # a wildcard year can otherwise hide a missing year.
                req_scopes = tuple((ticker, year) for ticker in tickers for year in years)
            elif kind == "comparative" and tickers:
                req_scopes = tuple((ticker, None) for ticker in tickers)
            else:
                req_scopes = scopes

            operations = self._strings(getattr(requirement, "operations", ()))
            for ticker, year in req_scopes:
                for metric, category in dimensions:
                    suffix = ":".join((ticker or "*", str(year) if year is not None else "*", metric or category or "*"))
                    identifier = f"{requirement_id}:{suffix}"
                    if identifier in seen:
                        continue
                    seen.add(identifier)
                    cells.append(_Cell(
                        identifier=identifier,
                        requirement_type=cell_kind,
                        ticker=ticker,
                        year=year,
                        metric=metric,
                        category=category,
                        operations=operations,
                        topic_tokens=topics,
                    ))
        return tuple(cells)

    @staticmethod
    def _explicit_pairs(*sources: Any) -> tuple[tuple[str | None, int | None], ...]:
        pairs: list[tuple[str | None, int | None]] = []
        names = ("company_year_pairs", "ticker_year_pairs", "target_pairs", "company_period_pairs")
        for source in sources:
            if source is None:
                continue
            for name in names:
                raw = getattr(source, name, None)
                if not raw:
                    continue
                for item in raw:
                    if isinstance(item, dict):
                        ticker = item.get("ticker") or item.get("company")
                        year = item.get("fiscal_year") or item.get("year")
                    else:
                        ticker = getattr(item, "ticker", None)
                        year = getattr(item, "fiscal_year", getattr(item, "year", None))
                    ticker = str(ticker).strip().upper() if ticker else None
                    year = int(year) if isinstance(year, int) and not isinstance(year, bool) else None
                    pairs.append((ticker, year))
        return tuple(dict.fromkeys(pairs))

    def _evidence_supports(
        self, cell: _Cell, items: tuple[Any, ...], *, query: Any | None = None
    ) -> bool:
        for item in items:
            chunk = getattr(item, "chunk", item)
            metadata = getattr(chunk, "metadata", None)
            if metadata is None:
                continue
            ticker = str(getattr(metadata, "ticker", "")).strip().upper()
            if cell.ticker and ticker != cell.ticker:
                continue
            if cell.requirement_type == "entity_discovery_explanatory":
                filing_year = getattr(metadata, "fiscal_year", None)
                if query is not None and requests_latest_filing(query) and cell.year is None:
                    # No authoritative indexed latest-year metadata: do not
                    # mislabel an arbitrary filing as the latest filing.
                    continue
                if cell.year is not None and int(filing_year or -1) != int(cell.year):
                    continue
                if query is not None and is_revenue_driver_query(query):
                    if not is_revenue_driver_evidence(query, chunk):
                        continue
            elif cell.year is not None and cell.year not in self._evidence_years(chunk):
                continue

            text = self._chunk_text(chunk)
            if cell.metric and not self._metric_present(cell.metric, chunk, text):
                continue
            if cell.category:
                category_supported = (
                    self._segment_evidence_present(text)
                    if cell.category == "business_segments"
                    else self._phrase_present(cell.category, text)
                )
                if not category_supported:
                    continue

            if cell.requirement_type in {"explanatory", "entity_discovery_explanatory", "strategy", "comparative", "category_mapping"}:
                # Comparative metric evidence is identified by company metadata
                # and the metric alias/structured metric check above. Requiring
                # broad question-token overlap can reject valid financial rows.
                if cell.requirement_type == "comparative" and cell.metric:
                    pass
                elif cell.requirement_type == "entity_discovery_explanatory":
                    # Revenue-driver relevance was checked against the original query above.
                    pass
                elif cell.topic_tokens and not (cell.topic_tokens & self._tokens(text)):
                    continue

            if cell.requirement_type in {"numerical", "calculation"} and not _NUMBER_RE.search(text):
                continue
            return True
        return False

    def _answer_covers(
        self,
        cell: _Cell,
        answer_text: str,
        claim_evidence: tuple[tuple[str, tuple[Any, ...]], ...],
        has_claims: bool,
        *, query: Any | None = None,
    ) -> bool:
        # If structured claims exist, only those claims and their own citations
        # can establish coverage. Do not borrow unrelated citations from another claim.
        candidates = claim_evidence
        if not has_claims and answer_text:
            # Backward compatibility for legacy answer objects only.
            candidates = ((answer_text, ()),)

        for text, cited_items in candidates:
            if cell.ticker and not self._company_present(cell.ticker, text):
                continue
            if cell.year is not None and cell.requirement_type != "entity_discovery_explanatory" and str(cell.year) not in text:
                continue
            if cell.metric and not self._metric_present(cell.metric, None, text):
                continue
            if cell.category:
                category_covered = (
                    self._segment_evidence_present(text)
                    if cell.category == "business_segments"
                    else self._phrase_present(cell.category, text)
                )
                if not category_covered:
                    continue

            if cell.requirement_type in {"explanatory", "entity_discovery_explanatory", "strategy", "comparative"}:
                # For metric-based comparisons, company + metric + claim-linked
                # evidence is the coverage test. Topic overlap is too brittle:
                # a valid claim may say "net sales" while the question says "revenue".
                if cell.requirement_type == "comparative" and cell.metric:
                    pass
                elif cell.requirement_type == "entity_discovery_explanatory":
                    pass
                elif cell.topic_tokens and not (cell.topic_tokens & self._tokens(text)):
                    continue

            if cell.requirement_type in {"numerical", "calculation"}:
                if not _NUMBER_RE.search(text):
                    continue
                if cell.requirement_type == "calculation":
                    if not _CALCULATION_RE.search(text):
                        continue
                    if cell.operations and not self._operation_present(cell.operations, text):
                        continue

            if cell.requirement_type == "category_mapping":
                if not cell.ticker or not cell.category or not self._association_present(text, cell.ticker, cell.category):
                    continue

            # A claim only counts if at least one of its cited chunks independently
            # supports this cell. This closes the prior "any valid citation" loophole.
            if cited_items and not any(
                self._evidence_supports(cell, (item,), query=query) for item in cited_items
            ):
                continue
            if has_claims and not cited_items:
                continue
            return True
        return False

    @staticmethod
    def _operation_present(operations: tuple[str, ...], text: str) -> bool:
        normalized = text.lower()
        aliases = {
            "percentage_change": ("percent", "%", "percentage", "growth rate"),
            "cagr": ("cagr", "compound annual growth"),
            "difference": ("difference", "more than", "less than", "higher", "lower"),
            "ratio": ("ratio", "margin", "%", "percent"),
            "change": ("change", "increased", "decreased", "grew", "declined", "rose", "fell"),
            "working_capital": ("working capital",),
            "current_ratio": ("current ratio",),
        }
        return any(
            any(alias in normalized for alias in aliases.get(operation, (operation.replace("_", " "),)))
            for operation in operations
        )

    def _cited_claim_evidence(
        self, answer: Any, evidence_by_id: dict[str, Any]
    ) -> tuple[tuple[str, tuple[Any, ...]], ...]:
        claims = tuple(getattr(answer, "claims", ()) or ())
        citations = tuple(getattr(answer, "citations", ()) or ())
        citation_to_chunk: dict[int, str] = {}
        for citation in citations:
            number = getattr(citation, "citation_number", None)
            chunk_id = getattr(citation, "chunk_id", None) or getattr(citation, "evidence_chunk_id", None)
            if isinstance(number, int) and chunk_id:
                citation_to_chunk[number] = str(chunk_id)

        results: list[tuple[str, tuple[Any, ...]]] = []
        for claim in claims:
            text = str(getattr(claim, "text", "") or "").strip()
            if not text:
                continue
            numbers = tuple(getattr(claim, "citation_numbers", ()) or ())
            direct_ids = tuple(getattr(claim, "evidence_chunk_ids", ()) or ())
            chunk_ids = tuple(dict.fromkeys(
                [citation_to_chunk[number] for number in numbers if number in citation_to_chunk]
                + [str(chunk_id) for chunk_id in direct_ids]
            ))
            linked_items = tuple(evidence_by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in evidence_by_id)
            if linked_items:
                results.append((text, linked_items))
        return tuple(results)

    @staticmethod
    def _expected_status(*, citation_valid: bool, supported: set[str], covered: set[str], unsupported: set[str]) -> CompletenessStatus:
        if not supported:
            return CompletenessStatus.INSUFFICIENT_EVIDENCE
        if supported - covered:
            return CompletenessStatus.INCOMPLETE_AVAILABLE_EVIDENCE
        if unsupported:
            return CompletenessStatus.PARTIALLY_GROUNDED
        if citation_valid:
            return CompletenessStatus.FULLY_GROUNDED_COMPLETE
        return CompletenessStatus.INCOMPLETE_AVAILABLE_EVIDENCE

    @staticmethod
    def _grounding_inconsistent(*, grounding: str, insufficient: bool, expected: CompletenessStatus) -> bool:
        if expected == CompletenessStatus.INSUFFICIENT_EVIDENCE:
            return not insufficient or grounding != "insufficient_evidence"
        if insufficient or grounding == "insufficient_evidence":
            return True
        if expected == CompletenessStatus.PARTIALLY_GROUNDED:
            return grounding not in {"partially_grounded", "partial"}
        if expected == CompletenessStatus.FULLY_GROUNDED_COMPLETE:
            # The LLM may conservatively label a fully covered answer as
            # partially_grounded. Do not fail the graph for an under-confident
            # label when citation validation and every available requirement
            # cell independently pass. Over-claiming is still rejected above.
            return grounding not in {"grounded", "fully_grounded", "fully_grounded_complete", "partially_grounded", "partial"}
        return False

    @staticmethod
    def _omission_issue(cell: _Cell) -> RequirementCompletenessIssue:
        code = {
            "numerical": CompletenessIssueCode.MISSING_FINANCIAL_METRIC,
            "calculation": CompletenessIssueCode.MISSING_CALCULATION_COMPONENT,
            "explanatory": CompletenessIssueCode.MISSING_EXPLANATION,
            "entity_discovery_explanatory": CompletenessIssueCode.MISSING_EXPLANATION,
            "category_mapping": CompletenessIssueCode.MISSING_COMPANY_CATEGORY_MAPPING,
        }.get(cell.requirement_type, CompletenessIssueCode.AVAILABLE_EVIDENCE_OMITTED)
        detail = cell.metric or cell.category or cell.requirement_type
        return RequirementCompletenessIssue(
            code=code,
            message=f"Answer omitted supported requirement '{cell.identifier}' ({detail}); relevant evidence was available to generation.",
            requirement_id=cell.identifier,
            requirement_type=cell.requirement_type,
            ticker=cell.ticker,
            fiscal_year=cell.year,
            metric_family=cell.metric,
            category=cell.category,
            supported_by_available_evidence=True,
        )

    @staticmethod
    def _limitation_disclosed_for_company(ticker: str | None, answer_text: str) -> bool:
        if not ticker:
            return False
        aliases = tuple(dict.fromkeys((str(ticker).lower(), *_COMPANY_ALIASES.get(str(ticker).upper(), ()))))
        limitation = re.compile(
            r"(?:no|not|unable|could not|cannot|insufficient|missing|unavailable|" 
            r"not found|not present|does not contain|doesn't contain).{0,100}" 
            r"(?:relevant|latest|filing|evidence|driver|disclosure)|" 
            r"(?:relevant|latest|filing|evidence|driver|disclosure).{0,100}" 
            r"(?:not available|not found|not present|unavailable|insufficient|missing)",
            re.IGNORECASE | re.DOTALL,
        )
        text = answer_text or ""
        for alias in aliases:
            for match in re.finditer(re.escape(alias), text, re.IGNORECASE):
                window = text[max(0, match.start() - 180):match.end() + 260]
                if limitation.search(window):
                    return True
        return False

    @staticmethod
    def _segment_evidence_present(text: str) -> bool:
        """Recognize common SEC segment labels without requiring literal 'business segments'."""
        return bool(_SEGMENT_EVIDENCE_RE.search(text or ""))

    @staticmethod
    def _association_present(text: str, ticker: str, category: str) -> bool:
        normalized = " ".join(text.lower().split())
        ticker_aliases = _COMPANY_ALIASES.get(ticker.upper(), (ticker.lower(),))
        ticker_positions = [normalized.find(alias) for alias in ticker_aliases if normalized.find(alias) >= 0]
        category_pos = normalized.find(category.lower())
        return bool(ticker_positions) and category_pos >= 0 and min(abs(pos - category_pos) for pos in ticker_positions) <= 220

    @staticmethod
    def _answer_text(answer: Any) -> str:
        values = [str(getattr(answer, "answer_text", "") or "")]
        values.extend(str(getattr(claim, "text", "") or "") for claim in tuple(getattr(answer, "claims", ()) or ()))
        return "\n".join(value for value in values if value.strip())

    @staticmethod
    def _chunk_text(chunk: Any) -> str:
        metadata = getattr(chunk, "metadata", None)
        values = [getattr(chunk, "title", ""), getattr(chunk, "content", "")]
        if metadata is not None:
            values.extend((getattr(metadata, "metric_name", ""), getattr(metadata, "semantic_label", "")))
        return " ".join(str(value) for value in values if value)

    @staticmethod
    def _evidence_years(chunk: Any) -> frozenset[int]:
        metadata = getattr(chunk, "metadata", None)
        years: set[int] = set()
        if metadata is not None:
            filing_year = getattr(metadata, "fiscal_year", None)
            if isinstance(filing_year, int) and not isinstance(filing_year, bool):
                years.add(filing_year)
        for source in (metadata, chunk):
            if source is None:
                continue
            for name in (
                "coverage_years", "supported_fiscal_years", "financial_years",
                "fiscal_years", "represented_years", "period_years",
            ):
                raw = getattr(source, name, ()) or ()
                if isinstance(raw, (str, int)):
                    raw = (raw,)
                for value in raw:
                    try:
                        year = int(value)
                    except (TypeError, ValueError):
                        continue
                    if 1900 <= year <= 2100:
                        years.add(year)
        return frozenset(years)

    @staticmethod
    def _requirement_id(requirement: Any, index: int) -> str:
        for name in ("requirement_id", "id", "key"):
            value = getattr(requirement, name, None)
            if value is not None and str(value).strip():
                return str(value).strip()
        return f"requirement_{index}"

    @staticmethod
    def _requirement_text(requirement: Any) -> str:
        values = []
        for name in ("description", "text", "question", "topic", "name", "label"):
            value = getattr(requirement, name, None)
            if isinstance(value, str) and value.strip():
                values.append(value)
        values.extend(RequirementCompletenessValidator._strings(getattr(requirement, "metric_families", ())))
        values.extend(RequirementCompletenessValidator._category_values(requirement))
        return " ".join(values)

    @staticmethod
    def _category_values(requirement: Any) -> tuple[str, ...]:
        values: list[str] = []
        for name in ("categories", "category_names", "labels", "category_values", "target_categories"):
            values.extend(RequirementCompletenessValidator._strings(getattr(requirement, name, ())))
        return tuple(dict.fromkeys(values))

    @staticmethod
    def _strings(values: Any) -> tuple[str, ...]:
        if values is None:
            return ()
        if isinstance(values, str):
            values = (values,)
        try:
            return tuple(str(value).strip().lower() for value in values if str(value).strip())
        except TypeError:
            return ()

    @staticmethod
    def _strings_upper(values: Any) -> tuple[str, ...]:
        if values is None:
            return ()
        if isinstance(values, str):
            values = (values,)
        try:
            return tuple(dict.fromkeys(str(value).strip().upper() for value in values if str(value).strip()))
        except TypeError:
            return ()

    @staticmethod
    def _years(values: Any) -> tuple[int, ...]:
        if values is None:
            return ()
        if isinstance(values, (str, int)):
            values = (values,)
        result = []
        try:
            for value in values:
                if isinstance(value, int) and not isinstance(value, bool) and 1900 <= value <= 2100:
                    result.append(value)
                elif isinstance(value, str) and value.isdigit() and 1900 <= int(value) <= 2100:
                    result.append(int(value))
        except TypeError:
            return ()
        return tuple(dict.fromkeys(result))

    @staticmethod
    def _tokens(text: str) -> frozenset[str]:
        tokens = {
            token.lower()
            for token in _WORD_RE.findall(text or "")
            if token.lower() not in _STOPWORDS
        }
        # Small domain synonym expansion prevents equivalent SEC wording from
        # being rejected while retaining company/year/claim-citation checks.
        if "ai" in tokens or {"artificial", "intelligence"}.issubset(tokens):
            tokens.update({"ai", "artificial", "intelligence"})
        if "cloud" in tokens or "clouds" in tokens:
            tokens.update({"cloud", "computing", "services", "infrastructure"})
        if "cash" in tokens:
            tokens.update({"cash", "equivalents", "balance"})
        if "accrued" in tokens:
            tokens.update({"liabilities", "expenses", "accruals"})
        if "revenue" in tokens or "revenues" in tokens or "sales" in tokens:
            tokens.update({"revenue", "revenues", "sales"})
        return frozenset(tokens)

    @staticmethod
    def _normalize_phrase(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    @classmethod
    def _phrase_present(cls, phrase: str, text: str) -> bool:
        left = cls._normalize_phrase(phrase)
        right = cls._normalize_phrase(text)
        return bool(left) and re.search(rf"(?<![a-z0-9]){re.escape(left)}(?![a-z0-9])", right) is not None

    @classmethod
    def _metric_present(cls, metric: str, chunk: Any, text: str) -> bool:
        metadata = getattr(chunk, "metadata", None) if chunk is not None else None
        structured = []
        for source in (metadata, chunk):
            if source is None:
                continue
            for name in ("metric_name", "metric_family", "financial_metric", "semantic_label"):
                value = getattr(source, name, None)
                if value:
                    structured.append(str(value))
        candidates = _METRIC_ALIASES.get(metric.lower(), (metric.replace("_", " "),))
        if any(cls._phrase_present(candidate, " ".join(structured)) for candidate in candidates):
            return True
        return any(cls._phrase_present(candidate, text) for candidate in candidates)

    @staticmethod
    def _company_present(ticker: str, text: str) -> bool:
        ticker = ticker.upper()
        if re.search(rf"(?<![A-Z0-9]){re.escape(ticker)}(?![A-Z0-9])", text, re.IGNORECASE):
            return True
        return any(RequirementCompletenessValidator._phrase_present(alias, text) for alias in _COMPANY_ALIASES.get(ticker, ()))

    @staticmethod
    def _item_chunk_id(item: Any) -> str:
        direct = getattr(item, "chunk_id", None)
        if direct:
            return str(direct)
        chunk = getattr(item, "chunk", None)
        return str(getattr(chunk, "chunk_id", "") or "")

    @staticmethod
    def _enum_text(value: Any) -> str:
        raw = getattr(value, "value", value)
        return "" if raw is None else str(raw).lower()
