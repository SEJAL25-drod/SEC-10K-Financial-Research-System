"""Deterministic final-gate validation for generated answer citations."""

from __future__ import annotations

from collections import Counter

from config.logger import get_logger
from exceptions.base import RetrievalError
from query.temporal_utils import resolve_requested_years
from validation.coverage_utils import available_fiscal_years
from schemas.answer import GeneratedAnswer, GroundingStatus
from schemas.citation_validation import (
    CitationIssueCode,
    CitationIssueSeverity,
    CitationValidationIssue,
    CitationValidationResult,
)
from schemas.enums import FilingType
from schemas.evidence_validation import ValidatedEvidencePackage
from schemas.processed_query import ProcessedQuery
from schemas.retrieval_partition_status import (
    RetrievalPartitionStatus,
)
from utils.evidence_coverage import evidence_coverage_years
from utils.financial_metrics import (
    metric_family_match,
    requested_metric_families,
)


logger = get_logger(__name__)


class CitationValidationError(RetrievalError):
    """Raised when citation validation cannot be completed."""


class CitationValidationInputError(CitationValidationError):
    """Raised when citation-validator input is invalid."""


class CitationValidator:
    """Validate answer citation integrity, provenance, scope, and coverage."""

    def validate(
        self,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
        generated_answer: GeneratedAnswer,
        partition_statuses: tuple[
            RetrievalPartitionStatus,
            ...,
        ] = (),
    ) -> CitationValidationResult:
        """Validate a generated answer against exact validated evidence."""
        self._validate_inputs(
            processed_query,
            validated_evidence,
            generated_answer,
            partition_statuses,
        )

        logger.info(
            "Citation validation started for %d claim(s) "
            "and %d citation(s).",
            len(generated_answer.claims),
            len(generated_answer.citations),
        )

        logger.debug(
            "Citation validation partition availability: %s.",
            tuple(
                {
                    "ticker": status.ticker,
                    "fiscal_year": status.fiscal_year,
                    "candidate_count": status.candidate_count,
                    "is_available": status.is_available,
                }
                for status in partition_statuses
            ),
        )

        try:
            issues: list[CitationValidationIssue] = []

            self._validate_answer_identity(
                processed_query,
                generated_answer,
                issues,
            )

            self._validate_numbering(
                generated_answer,
                issues,
            )

            evidence_by_chunk = {
                item.chunk_id: item
                for item in validated_evidence.valid_evidence_items
            }

            all_context_chunks = {
                item.chunk_id
                for item in validated_evidence.context.evidence_items
            }

            citation_by_number = {
                citation.citation_number: citation
                for citation in generated_answer.citations
            }

            valid_citation_numbers: set[int] = set()
            valid_cited_chunk_ids: set[str] = set()

            covered_tickers: list[str] = []
            covered_years: list[int] = []

            self._validate_claim_references(
                generated_answer,
                citation_by_number,
                issues,
            )

            self._validate_duplicate_citations(
                generated_answer,
                issues,
            )

            allowed_years = self._allowed_years(
                processed_query
            )

            for citation in generated_answer.citations:
                evidence = evidence_by_chunk.get(
                    citation.chunk_id
                )

                if evidence is None:
                    code = (
                        CitationIssueCode.REMOVED_EVIDENCE_REFERENCE
                        if citation.chunk_id in all_context_chunks
                        else CitationIssueCode.UNKNOWN_EVIDENCE_CHUNK
                    )

                    issues.append(
                        self._error(
                            code,
                            (
                                "Citation does not reference "
                                "a valid evidence item."
                            ),
                            citation_number=(
                                citation.citation_number
                            ),
                            chunk_id=citation.chunk_id,
                        )
                    )

                    continue

                valid = (
                    self._validate_citation_against_evidence(
                        citation=citation,
                        evidence=evidence,
                        issues=issues,
                    )
                )

                if (
                    processed_query.metadata.tickers
                    and citation.ticker
                    not in processed_query.metadata.tickers
                ):
                    valid = False

                    issues.append(
                        self._error(
                            CitationIssueCode
                            .CITATION_OUTSIDE_QUERY_TICKERS,
                            (
                                "Citation ticker is outside "
                                "explicit query constraints."
                            ),
                            citation_number=(
                                citation.citation_number
                            ),
                            chunk_id=citation.chunk_id,
                        )
                    )

                evidence_years = evidence_coverage_years(
                    evidence
                )

                if (
                    allowed_years is not None
                    and not (
                        evidence_years
                        & allowed_years
                    )
                ):
                    valid = False

                    issues.append(
                        self._error(
                            CitationIssueCode
                            .CITATION_OUTSIDE_QUERY_YEARS,
                            (
                                "Cited evidence does not cover "
                                "an explicitly requested year."
                            ),
                            citation_number=(
                                citation.citation_number
                            ),
                            chunk_id=citation.chunk_id,
                        )
                    )

                if not valid:
                    continue

                valid_citation_numbers.add(
                    citation.citation_number
                )

                valid_cited_chunk_ids.add(
                    citation.chunk_id
                )


                if citation.ticker not in covered_tickers:
                    covered_tickers.append(
                        citation.ticker
                    )

                applicable_years = (
                    evidence_years
                    if allowed_years is None
                    else evidence_years
                    & allowed_years
                )

                logger.debug(
                    "Citation %d chunk=%s filing_year=%s "
                    "evidence_coverage_years=%s "
                    "requested_years=%s "
                    "applicable_coverage_years=%s.",
                    citation.citation_number,
                    citation.chunk_id,
                    citation.fiscal_year,
                    sorted(evidence_years),
                    (
                        None
                        if allowed_years is None
                        else sorted(allowed_years)
                    ),
                    sorted(applicable_years),
                )

                for coverage_year in sorted(
                    applicable_years
                ):
                    if coverage_year not in covered_years:
                        covered_years.append(
                            coverage_year
                        )

            self._validate_claims_use_valid_citations(
                generated_answer,
                valid_citation_numbers,
                issues,
            )

            logger.debug(
                "Citation coverage requested_years=%s "
                "final_covered_years=%s.",
                (
                    None
                    if allowed_years is None
                    else sorted(allowed_years)
                ),
                sorted(covered_years),
            )

            logger.debug(
                "Citation coverage inputs: "
                "covered_tickers=%s, covered_years=%s, "
                "available_tickers=%s, available_years=%s, "
                "unavailable_years=%s.",
                sorted(covered_tickers),
                sorted(covered_years),
                sorted(
                    self._available_tickers(
                        partition_statuses
                    )
                ),
                sorted(
                    self._available_years(
                        partition_statuses
                    )
                ),
                sorted(
                    self._unavailable_years(
                        partition_statuses
                    )
                ),
            )

            self._validate_coverage(
                processed_query=processed_query,
                validated_evidence=validated_evidence,
                generated_answer=generated_answer,
                covered_tickers=tuple(
                    covered_tickers
                ),
                covered_years=tuple(
                    covered_years
                ),
                valid_cited_chunk_ids=frozenset(
                    valid_cited_chunk_ids
                ),
                partition_statuses=partition_statuses,
                issues=issues,
            )

            if (
                not validated_evidence
                .valid_evidence_items
            ):
                issues.append(
                    self._warning(
                        CitationIssueCode
                        .EMPTY_VALIDATED_EVIDENCE,
                        (
                            "No valid evidence was available "
                            "for citation validation."
                        ),
                    )
                )

            errors = tuple(
                issue
                for issue in issues
                if (
                    issue.severity
                    == CitationIssueSeverity.ERROR
                )
            )

            warnings = tuple(
                issue
                for issue in issues
                if (
                    issue.severity
                    == CitationIssueSeverity.WARNING
                )
            )

            result = CitationValidationResult(
                is_valid=not errors,
                validated_answer=generated_answer,
                errors=errors,
                warnings=warnings,
                covered_tickers=tuple(
                    covered_tickers
                ),
                covered_fiscal_years=tuple(
                    covered_years
                ),
                validated_citation_count=len(
                    valid_citation_numbers
                ),
            )

        except CitationValidationError:
            raise

        except Exception as exc:
            logger.exception(
                "Citation validation failed unexpectedly."
            )

            raise CitationValidationError(
                "Failed to validate generated-answer citations."
            ) from exc

        logger.info(
            "Citation validation completed with "
            "is_valid=%s, %d error(s), "
            "%d warning(s), and "
            "%d validated citation(s).",
            result.is_valid,
            len(result.errors),
            len(result.warnings),
            result.validated_citation_count,
        )

        return result

    @staticmethod
    def _validate_inputs(
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
        generated_answer: GeneratedAnswer,
        partition_statuses: tuple[
            RetrievalPartitionStatus,
            ...,
        ],
    ) -> None:
        """Validate input types without mutating source objects."""
        if not isinstance(
            processed_query,
            ProcessedQuery,
        ):
            raise CitationValidationInputError(
                "processed_query must be a "
                "ProcessedQuery instance."
            )

        if not isinstance(
            validated_evidence,
            ValidatedEvidencePackage,
        ):
            raise CitationValidationInputError(
                "validated_evidence must be a "
                "ValidatedEvidencePackage."
            )

        if not isinstance(
            generated_answer,
            GeneratedAnswer,
        ):
            raise CitationValidationInputError(
                "generated_answer must be a "
                "GeneratedAnswer instance."
            )

        if not isinstance(
            partition_statuses,
            tuple,
        ):
            raise CitationValidationInputError(
                "partition_statuses must be a tuple."
            )

        for index, status in enumerate(
            partition_statuses
        ):
            if not isinstance(
                status,
                RetrievalPartitionStatus,
            ):
                raise CitationValidationInputError(
                    "partition_statuses item "
                    f"{index} must be a "
                    "RetrievalPartitionStatus."
                )

    @staticmethod
    def _available_years(
        partition_statuses: tuple[
            RetrievalPartitionStatus,
            ...,
        ],
    ) -> frozenset[int]:
        """Return requested years whose branches had candidates."""
        return frozenset(
            status.fiscal_year
            for status in partition_statuses
            if (
                status.is_available
                and status.fiscal_year is not None
            )
        )

    @staticmethod
    def _available_tickers(
        partition_statuses: tuple[
            RetrievalPartitionStatus,
            ...,
        ],
    ) -> frozenset[str]:
        """Return requested tickers with an available branch."""
        return frozenset(
            status.ticker
            for status in partition_statuses
            if (
                status.is_available
                and status.ticker is not None
            )
        )

    @staticmethod
    def _unavailable_years(
        partition_statuses: tuple[
            RetrievalPartitionStatus,
            ...,
        ],
    ) -> frozenset[int]:
        """Return years whose branches produced zero candidates."""
        return frozenset(
            status.fiscal_year
            for status in partition_statuses
            if (
                not status.is_available
                and status.fiscal_year is not None
            )
        )

    @staticmethod
    def _available_partitions(
        partition_statuses: tuple[
            RetrievalPartitionStatus,
            ...,
        ],
    ) -> frozenset[
        tuple[
            str,
            int,
        ]
    ]:
        """Return available ticker/year retrieval partitions."""
        return frozenset(
            (
                status.ticker,
                status.fiscal_year,
            )
            for status in partition_statuses
            if (
                status.is_available
                and status.ticker is not None
                and status.fiscal_year is not None
            )
        )

    @staticmethod
    def _validate_answer_identity(
        processed_query: ProcessedQuery,
        answer: GeneratedAnswer,
        issues: list[
            CitationValidationIssue
        ],
    ) -> None:
        """Validate answer/query identity and insufficiency consistency."""
        if not answer.answer_text.strip():
            issues.append(
                CitationValidator._error(
                    CitationIssueCode.EMPTY_ANSWER,
                    "Generated answer text is empty.",
                )
            )

        if (
            answer.original_query
            != processed_query.original_query
        ):
            issues.append(
                CitationValidator._error(
                    CitationIssueCode.QUERY_MISMATCH,
                    (
                        "Generated answer does not "
                        "match the processed query."
                    ),
                )
            )

        if (
            answer.intent
            != processed_query.intent
        ):
            issues.append(
                CitationValidator._error(
                    CitationIssueCode.INTENT_MISMATCH,
                    (
                        "Generated answer intent does "
                        "not match the processed query."
                    ),
                )
            )

        expected_insufficient = (
            answer.grounding_status
            == GroundingStatus.INSUFFICIENT_EVIDENCE
        )

        if (
            answer.insufficient_evidence
            != expected_insufficient
        ):
            issues.append(
                CitationValidator._error(
                    CitationIssueCode
                    .INSUFFICIENCY_STATE_MISMATCH,
                    (
                        "Answer insufficiency flag and "
                        "grounding status disagree."
                    ),
                )
            )

    @staticmethod
    def _validate_numbering(
        answer: GeneratedAnswer,
        issues: list[
            CitationValidationIssue
        ],
    ) -> None:
        """Validate deterministic claim and citation numbering."""
        claim_numbers = tuple(
            claim.claim_number
            for claim in answer.claims
        )

        if claim_numbers != tuple(
            range(
                1,
                len(answer.claims) + 1,
            )
        ):
            issues.append(
                CitationValidator._error(
                    CitationIssueCode
                    .NON_CONSECUTIVE_CLAIM_NUMBERS,
                    (
                        "Claim numbers must be "
                        "consecutive and ordered."
                    ),
                )
            )

        citation_numbers = tuple(
            citation.citation_number
            for citation in answer.citations
        )

        if citation_numbers != tuple(
            range(
                1,
                len(answer.citations) + 1,
            )
        ):
            issues.append(
                CitationValidator._error(
                    CitationIssueCode
                    .NON_CONSECUTIVE_CITATION_NUMBERS,
                    (
                        "Citation numbers must be "
                        "consecutive and ordered."
                    ),
                )
            )

    @staticmethod
    def _validate_claim_references(
        answer: GeneratedAnswer,
        citation_by_number: dict[
            int,
            object,
        ],
        issues: list[
            CitationValidationIssue
        ],
    ) -> None:
        """Validate every material claim's citation references."""
        for claim in answer.claims:
            if not claim.citation_numbers:
                issues.append(
                    CitationValidator._error(
                        CitationIssueCode
                        .CLAIM_WITHOUT_CITATION,
                        (
                            "Every material claim must "
                            "cite evidence."
                        ),
                        claim_number=(
                            claim.claim_number
                        ),
                    )
                )

            if (
                len(
                    claim.citation_numbers
                )
                != len(
                    set(
                        claim.citation_numbers
                    )
                )
            ):
                issues.append(
                    CitationValidator._warning(
                        CitationIssueCode
                        .DUPLICATE_CITATION_REFERENCE,
                        (
                            "Claim contains a duplicate "
                            "citation reference."
                        ),
                        claim_number=(
                            claim.claim_number
                        ),
                    )
                )

            for number in claim.citation_numbers:
                if number not in citation_by_number:
                    issues.append(
                        CitationValidator._error(
                            CitationIssueCode
                            .UNKNOWN_CITATION_NUMBER,
                            (
                                "Claim references unknown "
                                f"citation number {number}."
                            ),
                            claim_number=(
                                claim.claim_number
                            ),
                            citation_number=number,
                        )
                    )

    @staticmethod
    def _validate_duplicate_citations(
        answer: GeneratedAnswer,
        issues: list[
            CitationValidationIssue
        ],
    ) -> None:
        """Reject duplicated logical citations."""
        chunk_counts = Counter(
            citation.chunk_id
            for citation in answer.citations
        )

        embedding_counts = Counter(
            citation.embedding_id
            for citation in answer.citations
        )

        for citation in answer.citations:
            if (
                chunk_counts[
                    citation.chunk_id
                ] > 1
                or embedding_counts[
                    citation.embedding_id
                ] > 1
            ):
                issues.append(
                    CitationValidator._error(
                        CitationIssueCode
                        .DUPLICATE_CITATION_IDENTITY,
                        (
                            "Citation list contains "
                            "duplicate evidence identity."
                        ),
                        citation_number=(
                            citation.citation_number
                        ),
                        chunk_id=citation.chunk_id,
                    )
                )

    @staticmethod
    def _validate_citation_against_evidence(
        *,
        citation: object,
        evidence: object,
        issues: list[
            CitationValidationIssue
        ],
    ) -> bool:
        """Validate citation identity, provenance, and filing metadata."""
        valid = True

        metadata = evidence.chunk.metadata
        provenance = evidence.chunk.provenance

        comparisons = (
            (
                citation.embedding_id,
                evidence.embedding_id,
                CitationIssueCode
                .EMBEDDING_ID_MISMATCH,
                (
                    "Citation embedding_id does not "
                    "match validated evidence."
                ),
            ),
            (
                citation.ticker,
                metadata.ticker,
                CitationIssueCode.TICKER_MISMATCH,
                (
                    "Citation ticker does not match "
                    "validated evidence."
                ),
            ),
            (
                citation.fiscal_year,
                metadata.fiscal_year,
                CitationIssueCode
                .FISCAL_YEAR_MISMATCH,
                (
                    "Citation fiscal_year does not "
                    "match validated evidence."
                ),
            ),
            (
                citation.filing_type,
                metadata.filing_type,
                CitationIssueCode
                .FILING_TYPE_MISMATCH,
                (
                    "Citation filing_type does not "
                    "match validated evidence."
                ),
            ),
            (
                citation.source_file,
                provenance.source_file,
                CitationIssueCode
                .SOURCE_FILE_MISMATCH,
                (
                    "Citation source_file does not "
                    "match evidence provenance."
                ),
            ),
            (
                citation.page_number,
                provenance.page_number,
                CitationIssueCode
                .PAGE_NUMBER_MISMATCH,
                (
                    "Citation page_number does not "
                    "match evidence provenance."
                ),
            ),
            (
                citation.section,
                provenance.section,
                CitationIssueCode
                .SECTION_MISMATCH,
                (
                    "Citation section does not "
                    "match evidence provenance."
                ),
            ),
            (
                citation.subsection,
                provenance.subsection,
                CitationIssueCode
                .SUBSECTION_MISMATCH,
                (
                    "Citation subsection does not "
                    "match evidence provenance."
                ),
            ),
        )

        for (
            actual,
            expected,
            code,
            message,
        ) in comparisons:
            if actual != expected:
                valid = False

                issues.append(
                    CitationValidator._error(
                        code,
                        message,
                        citation_number=(
                            citation.citation_number
                        ),
                        chunk_id=citation.chunk_id,
                    )
                )

        if citation.filing_type != FilingType.TEN_K:
            valid = False

            if not any(
                issue.code
                == CitationIssueCode.FILING_TYPE_MISMATCH
                and issue.citation_number
                == citation.citation_number
                for issue in issues
            ):
                issues.append(
                    CitationValidator._error(
                        CitationIssueCode
                        .FILING_TYPE_MISMATCH,
                        (
                            "Citation must reference "
                            "an SEC 10-K filing."
                        ),
                        citation_number=(
                            citation.citation_number
                        ),
                        chunk_id=citation.chunk_id,
                    )
                )

        return valid

    @staticmethod
    def _validate_claims_use_valid_citations(
        answer: GeneratedAnswer,
        valid_citation_numbers: set[int],
        issues: list[
            CitationValidationIssue
        ],
    ) -> None:
        """Ensure each claim has a structurally valid citation."""
        for claim in answer.claims:
            if (
                claim.citation_numbers
                and not any(
                    number
                    in valid_citation_numbers
                    for number
                    in claim.citation_numbers
                )
            ):
                issues.append(
                    CitationValidator._error(
                        CitationIssueCode
                        .CLAIM_WITHOUT_CITATION,
                        (
                            "Claim has no structurally "
                            "valid supporting citation."
                        ),
                        claim_number=(
                            claim.claim_number
                        ),
                    )
                )

    @staticmethod
    def _validate_coverage(
        *,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
        generated_answer: GeneratedAnswer,
        covered_tickers: tuple[str, ...],
        covered_years: tuple[int, ...],
        valid_cited_chunk_ids: frozenset[str],
        partition_statuses: tuple[
            RetrievalPartitionStatus,
            ...,
        ],
        issues: list[CitationValidationIssue],
    ) -> None:
        """
        Validate citation coverage for topic-qualified validated evidence.

        Retrieval-partition availability confirms corpus presence, while
        validated evidence confirms that topically relevant evidence
        survived retrieval, reranking, context selection, and evidence
        validation. A requested ticker or year requires citation coverage
        only when it is both retrieval-available and represented in
        validated evidence.
        """
        requested_tickers = frozenset(
            processed_query.metadata.tickers
        )
        requested_years = CitationValidator._allowed_years(
            processed_query
        )
        topic_qualified_tickers = frozenset(
            item.chunk.metadata.ticker
            for item in validated_evidence.valid_evidence_items
        )
        topic_qualified_years: frozenset[int] = frozenset(
            year
            for item in validated_evidence.valid_evidence_items
            for year in evidence_coverage_years(item)
        )

        if partition_statuses:
            available_tickers = CitationValidator._available_tickers(
                partition_statuses
            )
            available_years = CitationValidator._available_years(
                partition_statuses
            )
            required_tickers = frozenset(
                ticker for ticker in requested_tickers
                if ticker in available_tickers
                and ticker in topic_qualified_tickers
            )
            required_years = (
                None if requested_years is None else frozenset(
                    year for year in requested_years
                    if year in available_years
                    and year in topic_qualified_years
                )
            )
        else:
            required_tickers = frozenset(
                ticker for ticker in requested_tickers
                if ticker in topic_qualified_tickers
            )
            required_years = (
                None if requested_years is None else frozenset(
                    year for year in requested_years
                    if year in topic_qualified_years
                )
            )

        if generated_answer.insufficient_evidence:
            available_partitions = CitationValidator._available_partitions(
                partition_statuses
            )
            if partition_statuses and not available_partitions:
                return
            if (
                not partition_statuses
                and not required_tickers
                and not required_years
            ):
                return
            for ticker in sorted(required_tickers):
                issues.append(CitationValidator._error(
                    CitationIssueCode.MISSING_COMPANY_COVERAGE,
                    "Answer declares insufficient evidence even though "
                    "topic-qualified validated evidence exists for "
                    f"ticker '{ticker}'.",
                ))
            if required_years is not None:
                for year in sorted(required_years):
                    issues.append(CitationValidator._error(
                        CitationIssueCode.MISSING_FISCAL_YEAR_COVERAGE,
                        "Answer declares insufficient evidence even though "
                        "topic-qualified validated evidence exists for "
                        f"fiscal year {year}.",
                    ))

            CitationValidator._validate_metric_coverage(
                processed_query=processed_query,
                validated_evidence=validated_evidence,
                valid_cited_chunk_ids=(
                    valid_cited_chunk_ids
                ),
                issues=issues,
            )
            return

        for ticker in sorted(required_tickers):
            if ticker not in covered_tickers:
                issues.append(CitationValidator._error(
                    CitationIssueCode.MISSING_COMPANY_COVERAGE,
                    "Answer lacks citation coverage for topic-qualified "
                    f"requested ticker '{ticker}'.",
                ))
        if required_years is not None:
            for year in sorted(required_years):
                if year not in covered_years:
                    issues.append(CitationValidator._error(
                        CitationIssueCode.MISSING_FISCAL_YEAR_COVERAGE,
                        "Answer lacks citation coverage for topic-qualified "
                        f"requested fiscal year {year}.",
                    ))


    @staticmethod
    def _validate_metric_coverage(
        *,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
        valid_cited_chunk_ids: frozenset[str],
        issues: list[CitationValidationIssue],
    ) -> None:
        """
        Require citation coverage for every exact requested metric
        represented in topic-qualified validated evidence.

        The check is additive to existing ticker and fiscal-year
        coverage validation. Related metric evidence is not promoted
        to required metric coverage.
        """
        requested_metrics = requested_metric_families(
            processed_query.search_query
        )

        # Preserve the existing validation path for ordinary
        # zero-metric and single-metric questions.
        if len(requested_metrics) <= 1:
            return

        requested_tickers = frozenset(
            str(ticker).strip().upper()
            for ticker in (
                processed_query
                .metadata
                .tickers
            )
            if ticker
        )

        requested_years = (
            CitationValidator._allowed_years(
                processed_query
            )
        )

        evidence_by_target: dict[
            tuple[
                str,
                int,
                str,
            ],
            set[str],
        ] = {}

        for item in (
            validated_evidence
            .valid_evidence_items
        ):
            ticker = str(
                item.chunk.metadata.ticker
            ).strip().upper()

            if (
                requested_tickers
                and ticker
                not in requested_tickers
            ):
                continue

            candidate_text = " ".join(
                value
                for value in (
                    item.chunk.title,
                    item.chunk.content,
                )
                if value
            )

            evidence_years = frozenset(
                int(year)
                for year in evidence_coverage_years(
                    item
                )
            )

            if requested_years is None:
                filing_year = (
                    item.chunk.metadata.fiscal_year
                )

                applicable_years = (
                    frozenset(
                        {int(filing_year)}
                    )
                    if filing_year is not None
                    else frozenset()
                )
            else:
                applicable_years = (
                    evidence_years
                    & requested_years
                )

            if not applicable_years:
                continue

            for metric_family in requested_metrics:
                metric_score = metric_family_match(
                    metric_family,
                    candidate_text,
                )

                # Exact structured evidence is 1.00.
                # Exact unstructured evidence is 0.90.
                if metric_score < 0.90:
                    continue

                for fiscal_year in applicable_years:
                    target = (
                        ticker,
                        fiscal_year,
                        metric_family,
                    )

                    evidence_by_target.setdefault(
                        target,
                        set(),
                    ).add(
                        item.chunk_id
                    )

        for target in sorted(
            evidence_by_target
        ):
            (
                ticker,
                fiscal_year,
                metric_family,
            ) = target

            eligible_chunk_ids = (
                evidence_by_target[target]
            )

            if (
                eligible_chunk_ids
                & valid_cited_chunk_ids
            ):
                continue

            issues.append(
                CitationValidator._error(
                    CitationIssueCode
                    .MISSING_METRIC_COVERAGE,
                    (
                        "Answer lacks citation coverage "
                        "for available requested metric "
                        f"'{metric_family}' for ticker "
                        f"'{ticker}' and fiscal year "
                        f"{fiscal_year}. Eligible evidence "
                        "chunk IDs: "
                        f"{sorted(eligible_chunk_ids)}."
                    ),
                )
            )

    @staticmethod
    def _allowed_years(
        processed_query: ProcessedQuery,
    ) -> frozenset[int] | None:
        """Resolve effective years using shared query semantics."""
        years = resolve_requested_years(
            processed_query
        )

        if not years:
            return None

        return frozenset(years)

    @staticmethod
    def _error(
        code: CitationIssueCode,
        message: str,
        *,
        claim_number: int | None = None,
        citation_number: int | None = None,
        chunk_id: str | None = None,
    ) -> CitationValidationIssue:
        """Build one deterministic citation-validation error."""
        return CitationValidationIssue(
            severity=CitationIssueSeverity.ERROR,
            code=code,
            message=message,
            claim_number=claim_number,
            citation_number=citation_number,
            chunk_id=chunk_id,
        )

    @staticmethod
    def _warning(
        code: CitationIssueCode,
        message: str,
        *,
        claim_number: int | None = None,
        citation_number: int | None = None,
        chunk_id: str | None = None,
    ) -> CitationValidationIssue:
        """Build one deterministic citation-validation warning."""
        return CitationValidationIssue(
            severity=CitationIssueSeverity.WARNING,
            code=code,
            message=message,
            claim_number=claim_number,
            citation_number=citation_number,
            chunk_id=chunk_id,
        )