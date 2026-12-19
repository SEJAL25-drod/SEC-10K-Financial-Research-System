"""Deterministic validation of SEC 10-K evidence context packages."""

from __future__ import annotations

import math
import re
from collections import Counter

from config.logger import get_logger
from exceptions.base import RetrievalError
from schemas.context_package import ContextPackage, EvidenceItem
from schemas.enums import FilingType
from schemas.evidence_validation import (
    EvidenceIssueCode,
    EvidenceIssueSeverity,
    EvidenceValidationIssue,
    EvidenceValidationReport,
    ValidatedEvidencePackage,
)
from schemas.temporal_scope import TemporalScopeType


logger = get_logger(__name__)
_YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


class EvidenceValidationError(RetrievalError):
    """Raised when evidence validation cannot be completed."""


class EvidenceValidationInputError(EvidenceValidationError):
    """Raised when the validator receives invalid input."""


class EvidenceValidator:
    """Validate context evidence without retrieval, reranking, or LLM calls."""

    def validate(self, context: ContextPackage) -> ValidatedEvidencePackage:
        """Validate one context package and preserve usable evidence.

        Hard-invalid evidence is reported and excluded from
        ``valid_evidence_items``. The original context remains unchanged and
        fully available for debugging in the returned package.

        Args:
            context: Context package produced by ContextBuilder.

        Returns:
            Validated evidence package with valid evidence and diagnostics.

        Raises:
            EvidenceValidationInputError: If context is not a ContextPackage.
            EvidenceValidationError: If validation cannot be completed.
        """
        if not isinstance(context, ContextPackage):
            raise EvidenceValidationInputError(
                "context must be a ContextPackage instance."
            )

        logger.info(
            "Evidence validation started for %d evidence item(s).",
            len(context.evidence_items),
        )

        try:
            issues: list[EvidenceValidationIssue] = []
            package_hard_failure = self._validate_package_scope(context, issues)
            duplicate_positions = self._validate_duplicates(context, issues)
            valid_items: list[EvidenceItem] = []

            for expected_position, item in enumerate(
                context.evidence_items,
                start=1,
            ):
                hard_invalid = package_hard_failure
                hard_invalid |= expected_position in duplicate_positions
                hard_invalid |= self._validate_item(
                    context=context,
                    item=item,
                    expected_position=expected_position,
                    issues=issues,
                )
                if not hard_invalid:
                    valid_items.append(item)

            companies = self._ordered_unique(
                item.chunk.metadata.ticker for item in valid_items
            )
            years = self._ordered_unique(
                item.chunk.metadata.fiscal_year for item in valid_items
            )
            missing_companies, missing_years = self._add_coverage_diagnostics(
                context=context,
                companies=companies,
                years=years,
                issues=issues,
            )
            hard_count = sum(
                issue.severity == EvidenceIssueSeverity.HARD
                for issue in issues
            )
            warning_count = len(issues) - hard_count
            invalid_count = len(context.evidence_items) - len(valid_items)
            report = EvidenceValidationReport(
                total_evidence_count=len(context.evidence_items),
                valid_evidence_count=len(valid_items),
                invalid_evidence_count=invalid_count,
                hard_failure_count=hard_count,
                warning_count=warning_count,
                companies_represented=companies,
                fiscal_years_represented=years,
                missing_requested_companies=missing_companies,
                missing_requested_years=missing_years,
                issues=tuple(issues),
            )
            validated = ValidatedEvidencePackage(
                context=context,
                valid_evidence_items=tuple(valid_items),
                report=report,
            )
        except EvidenceValidationError:
            raise
        except Exception as exc:
            logger.exception("Evidence validation failed unexpectedly.")
            raise EvidenceValidationError(
                "Failed to validate the evidence package."
            ) from exc

        logger.info(
            "Evidence validation completed with %d valid item(s), %d hard "
            "failure(s), and %d warning(s).",
            report.valid_evidence_count,
            report.hard_failure_count,
            report.warning_count,
        )
        return validated

    @staticmethod
    def _validate_package_scope(
        context: ContextPackage,
        issues: list[EvidenceValidationIssue],
    ) -> bool:
        """Validate package and query-level SEC 10-K scope."""
        if (
            context.filing_type == FilingType.TEN_K
            and context.query_metadata.filing_type == FilingType.TEN_K
        ):
            return False
        issues.append(
            EvidenceValidator._issue(
                EvidenceIssueSeverity.HARD,
                EvidenceIssueCode.PACKAGE_FILING_TYPE_MISMATCH,
                "Context package and query metadata must be SEC 10-K.",
            )
        )
        return True

    @staticmethod
    def _validate_duplicates(
        context: ContextPackage,
        issues: list[EvidenceValidationIssue],
    ) -> set[int]:
        """Report duplicate identities without modifying the context."""
        chunk_counts = Counter(
            item.chunk_id for item in context.evidence_items
        )
        embedding_counts = Counter(
            item.embedding_id for item in context.evidence_items
        )
        duplicate_positions: set[int] = set()
        for item in context.evidence_items:
            if chunk_counts[item.chunk_id] > 1:
                duplicate_positions.add(item.context_position)
                issues.append(
                    EvidenceValidator._item_issue(
                        item,
                        EvidenceIssueSeverity.HARD,
                        EvidenceIssueCode.DUPLICATE_CHUNK_ID,
                        f"Duplicate chunk_id '{item.chunk_id}' is present.",
                    )
                )
            if embedding_counts[item.embedding_id] > 1:
                duplicate_positions.add(item.context_position)
                issues.append(
                    EvidenceValidator._item_issue(
                        item,
                        EvidenceIssueSeverity.HARD,
                        EvidenceIssueCode.DUPLICATE_EMBEDDING_ID,
                        f"Duplicate embedding_id '{item.embedding_id}' is present.",
                    )
                )
        return duplicate_positions

    def _validate_item(
        self,
        *,
        context: ContextPackage,
        item: EvidenceItem,
        expected_position: int,
        issues: list[EvidenceValidationIssue],
    ) -> bool:
        """Run hard and soft checks for one evidence item."""
        hard_invalid = False
        metadata = item.chunk.metadata

        if item.context_position != expected_position:
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.INVALID_CONTEXT_POSITION,
                    "Evidence context positions must be consecutive.",
                )
            )
        if item.retrieval_rank < 1:
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.INVALID_RETRIEVAL_RANK,
                    "Evidence retrieval_rank must be positive.",
                )
            )
        if (
            item.chunk_id != item.chunk.chunk_id
            or item.embedding_id != item.chunk.embedding_id
        ):
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.BROKEN_IDENTITY,
                    "Evidence identity does not match the embedded chunk.",
                )
            )
        if metadata.filing_type != FilingType.TEN_K:
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.EVIDENCE_FILING_TYPE_MISMATCH,
                    "Evidence item is not from an SEC 10-K filing.",
                )
            )

        allowed_tickers = context.query_metadata.tickers
        if allowed_tickers and metadata.ticker not in allowed_tickers:
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.TICKER_MISMATCH,
                    f"Evidence ticker '{metadata.ticker}' is outside explicit query constraints.",
                )
            )

        allowed_years = self._allowed_fiscal_years(context)
        if allowed_years is not None and metadata.fiscal_year not in allowed_years:
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.FISCAL_YEAR_MISMATCH,
                    f"Evidence fiscal year {metadata.fiscal_year} is outside explicit query constraints.",
                )
            )

        if not isinstance(item.chunk.content, str) or not item.chunk.content.strip():
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.EMPTY_CONTENT,
                    "Evidence content is empty or whitespace-only.",
                )
            )
        if not math.isfinite(item.score) or not -1.0 <= item.score <= 1.0:
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.INVALID_SCORE,
                    "Evidence semantic score is invalid.",
                )
            )
        if item.rerank_score is not None and not math.isfinite(item.rerank_score):
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.INVALID_RERANK_SCORE,
                    "Evidence rerank score is not finite.",
                )
            )

        source_file = item.chunk.provenance.source_file
        if not isinstance(source_file, str) or not source_file.strip():
            hard_invalid = True
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.HARD,
                    EvidenceIssueCode.MISSING_REQUIRED_PROVENANCE,
                    "Evidence provenance source_file is missing.",
                )
            )
        if item.chunk.provenance.page_number is None:
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.WARNING,
                    EvidenceIssueCode.MISSING_OPTIONAL_PROVENANCE,
                    "Evidence provenance page_number is unavailable.",
                )
            )

        mentioned_years = self._mentioned_years(item.chunk.content)
        comparative_years = tuple(
            year for year in mentioned_years if year != metadata.fiscal_year
        )
        if comparative_years:
            issues.append(
                self._item_issue(
                    item,
                    EvidenceIssueSeverity.WARNING,
                    EvidenceIssueCode.COMPARATIVE_YEARS_IN_CONTENT,
                    "Evidence content mentions comparative year(s) "
                    f"{comparative_years}; document fiscal year remains "
                    f"{metadata.fiscal_year}.",
                )
            )
        return hard_invalid

    @staticmethod
    def _allowed_fiscal_years(
        context: ContextPackage,
    ) -> frozenset[int] | None:
        """Resolve explicit document-year constraints without inventing dates."""
        metadata = context.query_metadata
        scope = metadata.temporal_scope
        if scope.scope_type == TemporalScopeType.RANGE:
            if scope.start_year is None or scope.end_year is None:
                return frozenset()
            return frozenset(range(scope.start_year, scope.end_year + 1))
        if scope.scope_type in {
            TemporalScopeType.SPECIFIC_YEAR,
            TemporalScopeType.MULTIPLE_YEARS,
        }:
            return frozenset(metadata.fiscal_years)
        if metadata.fiscal_years:
            return frozenset(metadata.fiscal_years)
        return None

    @staticmethod
    def _mentioned_years(content: str) -> tuple[int, ...]:
        """Extract unique plausible years from content in source order."""
        values: list[int] = []
        for match in _YEAR_PATTERN.finditer(content):
            year = int(match.group(0))
            if year not in values:
                values.append(year)
        return tuple(values)

    def _add_coverage_diagnostics(
        self,
        *,
        context: ContextPackage,
        companies: tuple[str, ...],
        years: tuple[int, ...],
        issues: list[EvidenceValidationIssue],
    ) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """Report missing explicit coverage without fabricating evidence."""
        missing_companies = tuple(
            ticker
            for ticker in context.query_metadata.tickers
            if ticker not in companies
        )
        allowed_years = self._allowed_fiscal_years(context)
        requested_year_order = (
            tuple(sorted(allowed_years)) if allowed_years is not None else ()
        )
        missing_years = tuple(year for year in requested_year_order if year not in years)

        for ticker in missing_companies:
            issues.append(
                self._issue(
                    EvidenceIssueSeverity.WARNING,
                    EvidenceIssueCode.MISSING_REQUESTED_COMPANY,
                    f"No valid evidence is available for requested ticker '{ticker}'.",
                )
            )
        for year in missing_years:
            issues.append(
                self._issue(
                    EvidenceIssueSeverity.WARNING,
                    EvidenceIssueCode.MISSING_REQUESTED_YEAR,
                    f"No valid evidence is available for requested fiscal year {year}.",
                )
            )
        if (
            context.query_metadata.is_cross_entity_synthesis
            and not context.query_metadata.tickers
            and len(companies) < 2
        ):
            issues.append(
                self._issue(
                    EvidenceIssueSeverity.WARNING,
                    EvidenceIssueCode.LIMITED_CROSS_ENTITY_COVERAGE,
                    "Cross-entity query contains valid evidence from fewer than two companies.",
                )
            )
        return missing_companies, missing_years

    @staticmethod
    def _ordered_unique(values: object) -> tuple:
        """Return unique values while preserving source order."""
        output: list[object] = []
        for value in values:  # type: ignore[union-attr]
            if value not in output:
                output.append(value)
        return tuple(output)

    @staticmethod
    def _issue(
        severity: EvidenceIssueSeverity,
        code: EvidenceIssueCode,
        message: str,
    ) -> EvidenceValidationIssue:
        """Create one package-level validation issue."""
        return EvidenceValidationIssue(
            severity=severity,
            code=code,
            message=message,
        )

    @staticmethod
    def _item_issue(
        item: EvidenceItem,
        severity: EvidenceIssueSeverity,
        code: EvidenceIssueCode,
        message: str,
    ) -> EvidenceValidationIssue:
        """Create one evidence-item validation issue."""
        return EvidenceValidationIssue(
            severity=severity,
            code=code,
            message=message,
            context_position=max(1, item.context_position),
            chunk_id=item.chunk_id,
            embedding_id=item.embedding_id,
        )
