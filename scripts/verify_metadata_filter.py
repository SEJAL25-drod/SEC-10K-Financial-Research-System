"""Production-grade verifier for the MetadataFilterEngine."""

from __future__ import annotations

import logging
import sys
from copy import deepcopy
from typing import Final, NoReturn

from config.logger import get_logger
from retrieval.metadata_filter import (
    MetadataFilterEngine,
    MetadataFilterValidationError,
)
from schemas.chunk_metadata import ChunkMetadata
from schemas.chunk import NarrativeChunk
from schemas.common import Position, Provenance
from schemas.enums import ChunkType, FilingType
from schemas.metadata_filter import MetadataFilter
from schemas.retrieval_result import RetrievalResult


LOGGER: Final[logging.Logger] = get_logger(__name__)
BANNER: Final[str] = "=" * 60
TICKER_AAPL: Final[str] = "AAPL"
TICKER_MSFT: Final[str] = "MSFT"
YEAR_2021: Final[int] = 2021
YEAR_2022: Final[int] = 2022
SECTION_FINANCIAL: Final[str] = "financial_statements"
SECTION_BUSINESS: Final[str] = "business"
SECTION_RISK: Final[str] = "risk_factors"
NAME_FINANCIAL: Final[str] = "Financial Statements"
NAME_BUSINESS: Final[str] = "Business"
NAME_RISK: Final[str] = "Risk Factors"


class VerificationError(AssertionError):
    """Raised when a MetadataFilterEngine invariant is violated."""


class MetadataFilterVerifier:
    """Execute all MetadataFilterEngine verification stages."""

    def __init__(self) -> None:
        """Initialize the metadata filter verifier."""
        self.engine: MetadataFilterEngine | None = None
        self.results: list[RetrievalResult] = self._create_test_results()
        self.ticker_tests = 0
        self.fiscal_year_tests = 0
        self.chunk_type_tests = 0
        self.section_tests = 0
        self.combined_filter_tests = 0
        self.invalid_input_tests = 0
        self.last_output_count = 0

    def run(self) -> None:
        """Run the complete metadata filter verification workflow."""
        self._print_heading("METADATA FILTER VERIFICATION")
        stages = (
            self._stage_1_instantiate_engine,
            self._stage_2_verify_empty_input,
            self._stage_3_verify_none_filter,
            self._stage_4_verify_empty_filter,
            self._stage_5_verify_ticker_filter,
            self._stage_6_verify_fiscal_year_filter,
            self._stage_7_verify_chunk_type_filter,
            self._stage_8_verify_section_key_filter,
            self._stage_9_verify_section_name_filter,
            self._stage_10_verify_combined_filter,
            self._stage_11_verify_individual_filters,
            self._stage_12_verify_zero_match,
            self._stage_13_verify_order_preservation,
            self._stage_14_verify_identity_preservation,
            self._stage_15_verify_score_preservation,
            self._stage_16_verify_rank_preservation,
            self._stage_17_verify_chunk_preservation,
            self._stage_18_verify_no_mutation,
            self._stage_19_verify_ticker_normalization,
            self._stage_20_verify_section_normalization,
            self._stage_21_verify_none_results_rejection,
            self._stage_22_verify_invalid_results_type,
            self._stage_23_verify_invalid_result_element,
            self._stage_24_verify_invalid_filter_type,
            self._stage_25_verify_metadata_integrity,
            self._stage_26_verify_filter_combinations,
            self._stage_27_verify_all_constraints,
        )

        for number, stage in enumerate(stages, start=1):
            self._print_stage(number, stage.__doc__ or stage.__name__)
            stage()

        self._print_statistics()

    def _stage_1_instantiate_engine(self) -> None:
        """Verify that MetadataFilterEngine can be instantiated."""
        try:
            engine = MetadataFilterEngine()
        except Exception as exc:
            raise VerificationError(
                "MetadataFilterEngine initialization failed."
            ) from exc
        self._require(
            isinstance(engine, MetadataFilterEngine),
            "Engine is not a MetadataFilterEngine instance.",
        )
        self.engine = engine

    def _stage_2_verify_empty_input(self) -> None:
        """Verify empty input returns an empty list."""
        output = self._get_engine().filter([], None)
        self._require(output == [], "Empty input did not return an empty list.")
        self._require(isinstance(output, list), "Empty output is not a list.")
        self.last_output_count = len(output)

    def _stage_3_verify_none_filter(self) -> None:
        """Verify None metadata filter returns the original results."""
        output = self._get_engine().filter(self.results, None)
        self._require(
            output is self.results,
            "None filter did not return the original result list.",
        )
        self._compare_results(self.results, output)
        self.last_output_count = len(output)

    def _stage_4_verify_empty_filter(self) -> None:
        """Verify an empty MetadataFilter returns the original results."""
        metadata_filter = MetadataFilter()
        output = self._get_engine().filter(self.results, metadata_filter)
        self._require(
            output is self.results,
            "Empty MetadataFilter did not return the original result list.",
        )
        self._compare_results(self.results, output)
        self.last_output_count = len(output)

    def _stage_5_verify_ticker_filter(self) -> None:
        """Verify ticker filtering."""
        metadata_filter = MetadataFilter(ticker=TICKER_AAPL)
        output = self._verify_filter(metadata_filter)
        self._require(
            all(item.chunk.metadata.ticker == TICKER_AAPL for item in output),
            "Ticker filter returned a non-matching result.",
        )
        self.ticker_tests += 1

    def _stage_6_verify_fiscal_year_filter(self) -> None:
        """Verify fiscal-year filtering."""
        metadata_filter = MetadataFilter(fiscal_year=YEAR_2021)
        output = self._verify_filter(metadata_filter)
        self._require(
            all(
                item.chunk.metadata.fiscal_year == YEAR_2021
                for item in output
            ),
            "Fiscal-year filter returned a non-matching result.",
        )
        self.fiscal_year_tests += 1

    def _stage_7_verify_chunk_type_filter(self) -> None:
        """Verify chunk-type filtering."""
        metadata_filter = MetadataFilter(chunk_type=ChunkType.FINANCIAL)
        output = self._verify_filter(metadata_filter)
        self._require(
            all(
                item.chunk.metadata.chunk_type == ChunkType.FINANCIAL
                for item in output
            ),
            "Chunk-type filter returned a non-matching result.",
        )
        self.chunk_type_tests += 1

    def _stage_8_verify_section_key_filter(self) -> None:
        """Verify section-key filtering."""
        metadata_filter = MetadataFilter(section_key=SECTION_FINANCIAL)
        output = self._verify_filter(metadata_filter)
        self._require(
            all(
                item.chunk.metadata.section_key == SECTION_FINANCIAL
                for item in output
            ),
            "Section-key filter returned a non-matching result.",
        )
        self.section_tests += 1

    def _stage_9_verify_section_name_filter(self) -> None:
        """Verify section-name filtering."""
        metadata_filter = MetadataFilter(section_name=NAME_FINANCIAL)
        output = self._verify_filter(metadata_filter)
        self._require(
            all(
                item.chunk.metadata.section_name == NAME_FINANCIAL
                for item in output
            ),
            "Section-name filter returned a non-matching result.",
        )
        self.section_tests += 1

    def _stage_10_verify_combined_filter(self) -> None:
        """Verify combined filters use logical AND."""
        metadata_filter = MetadataFilter(
            ticker=TICKER_AAPL,
            fiscal_year=YEAR_2021,
            chunk_type=ChunkType.FINANCIAL,
        )
        output = self._verify_filter(metadata_filter)
        self._require(bool(output), "Combined filter returned no test result.")
        self._verify_active_constraints(output, metadata_filter)
        self.combined_filter_tests += 1

    def _stage_11_verify_individual_filters(self) -> None:
        """Verify every supported filter field independently."""
        filters = (
            MetadataFilter(ticker=TICKER_MSFT),
            MetadataFilter(fiscal_year=YEAR_2022),
            MetadataFilter(chunk_type=ChunkType.NARRATIVE),
            MetadataFilter(section_key=SECTION_BUSINESS),
            MetadataFilter(section_name=NAME_BUSINESS),
        )
        for metadata_filter in filters:
            output = self._verify_filter(metadata_filter)
            self._verify_active_constraints(output, metadata_filter)
        self.ticker_tests += 1
        self.fiscal_year_tests += 1
        self.chunk_type_tests += 1
        self.section_tests += 2

    def _stage_12_verify_zero_match(self) -> None:
        """Verify a valid non-matching filter returns an empty list."""
        metadata_filter = MetadataFilter(ticker="GOOG")
        output = self._get_engine().filter(self.results, metadata_filter)
        self._require(output == [], "Zero-match filtering did not return [].")
        self.last_output_count = len(output)
        self.ticker_tests += 1

    def _stage_13_verify_order_preservation(self) -> None:
        """Verify filtering preserves relative input order."""
        metadata_filter = MetadataFilter(ticker=TICKER_AAPL)
        output = self._get_engine().filter(self.results, metadata_filter)
        expected = self._expected_results(metadata_filter)
        self._verify_order(expected, output)

    def _stage_14_verify_identity_preservation(self) -> None:
        """Verify returned objects preserve original object identity."""
        metadata_filter = MetadataFilter(fiscal_year=YEAR_2021)
        output = self._get_engine().filter(self.results, metadata_filter)
        expected = self._expected_results(metadata_filter)
        self._require(len(output) == len(expected), "Identity test count mismatch.")
        for actual, original in zip(output, expected, strict=True):
            self._require(
                actual is original,
                "Metadata filtering reconstructed a RetrievalResult.",
            )

    def _stage_15_verify_score_preservation(self) -> None:
        """Verify filtering preserves similarity scores."""
        scores_before = {id(item): item.score for item in self.results}
        output = self._get_engine().filter(
            self.results,
            MetadataFilter(ticker=TICKER_AAPL),
        )
        for item in output:
            self._require(
                item.score == scores_before[id(item)],
                "Metadata filtering modified a similarity score.",
            )

    def _stage_16_verify_rank_preservation(self) -> None:
        """Verify filtering preserves existing ranks."""
        ranks_before = {id(item): item.rank for item in self.results}
        output = self._get_engine().filter(
            self.results,
            MetadataFilter(ticker=TICKER_AAPL),
        )
        for item in output:
            self._require(
                item.rank == ranks_before[id(item)],
                "Metadata filtering modified a result rank.",
            )

    def _stage_17_verify_chunk_preservation(self) -> None:
        """Verify chunk IDs and contents remain unchanged."""
        snapshot = {
            id(item): (item.chunk, item.chunk.chunk_id, item.chunk.content)
            for item in self.results
        }
        output = self._get_engine().filter(
            self.results,
            MetadataFilter(fiscal_year=YEAR_2021),
        )
        for item in output:
            chunk, chunk_id, content = snapshot[id(item)]
            self._require(item.chunk is chunk, "Filtering replaced a chunk object.")
            self._require(item.chunk.chunk_id == chunk_id, "Chunk ID changed.")
            self._require(item.chunk.content == content, "Chunk content changed.")

    def _stage_18_verify_no_mutation(self) -> None:
        """Verify filtering does not mutate the input results."""
        list_identity = id(self.results)
        object_identities = [id(item) for item in self.results]
        snapshots = [deepcopy(item.model_dump(mode="python")) for item in self.results]
        self._get_engine().filter(
            self.results,
            MetadataFilter(
                ticker=TICKER_AAPL,
                fiscal_year=YEAR_2021,
            ),
        )
        self._require(id(self.results) == list_identity, "Input list was replaced.")
        self._require(
            [id(item) for item in self.results] == object_identities,
            "Input result identities changed.",
        )
        self._require(
            [item.model_dump(mode="python") for item in self.results] == snapshots,
            "Input results were mutated.",
        )

    def _stage_19_verify_ticker_normalization(self) -> None:
        """Verify ticker normalization from MetadataFilter is respected."""
        metadata_filter = MetadataFilter(ticker="  aapl  ")
        self._require(
            metadata_filter.ticker == TICKER_AAPL,
            "MetadataFilter did not normalize ticker as expected.",
        )
        output = self._verify_filter(metadata_filter)
        self._require(
            all(item.chunk.metadata.ticker == TICKER_AAPL for item in output),
            "Normalized ticker filter returned an invalid result.",
        )
        self.ticker_tests += 1

    def _stage_20_verify_section_normalization(self) -> None:
        """Verify section string normalization is respected."""
        key_filter = MetadataFilter(section_key=f"  {SECTION_BUSINESS}  ")
        name_filter = MetadataFilter(section_name=f"  {NAME_BUSINESS}  ")
        self._require(
            key_filter.section_key == SECTION_BUSINESS,
            "MetadataFilter did not normalize section_key.",
        )
        self._require(
            name_filter.section_name == NAME_BUSINESS,
            "MetadataFilter did not normalize section_name.",
        )
        self._verify_filter(key_filter)
        self._verify_filter(name_filter)
        self.section_tests += 2

    def _stage_21_verify_none_results_rejection(self) -> None:
        """Verify None results raise MetadataFilterValidationError."""
        self._expect_validation_error(None, None)
        self.invalid_input_tests += 1

    def _stage_22_verify_invalid_results_type(self) -> None:
        """Verify non-list results raise MetadataFilterValidationError."""
        self._expect_validation_error(tuple(self.results), None)
        self.invalid_input_tests += 1

    def _stage_23_verify_invalid_result_element(self) -> None:
        """Verify an invalid result element raises the validation error."""
        self._expect_validation_error([object()], None)
        self.invalid_input_tests += 1

    def _stage_24_verify_invalid_filter_type(self) -> None:
        """Verify an invalid metadata filter raises the validation error."""
        self._expect_validation_error(self.results, "invalid")
        self.invalid_input_tests += 1

    def _stage_25_verify_metadata_integrity(self) -> None:
        """Verify all controlled test results contain valid metadata."""
        self._require(len(self.results) >= 6, "Test dataset has fewer than six results.")
        for index, result in enumerate(self.results):
            self._require(isinstance(result, RetrievalResult), f"Result {index} is invalid.")
            self._require(result.chunk is not None, f"Result {index} has no chunk.")
            metadata = result.chunk.metadata
            self._require(isinstance(metadata, ChunkMetadata), f"Result {index} metadata is invalid.")
            self._require(bool(metadata.ticker.strip()), f"Result {index} ticker is blank.")
            self._require(metadata.fiscal_year > 0, f"Result {index} fiscal year is invalid.")
            self._require(isinstance(metadata.chunk_type, ChunkType), f"Result {index} chunk type is invalid.")
            self._require(bool(metadata.section_key.strip()), f"Result {index} section_key is blank.")
            self._require(bool(metadata.section_name.strip()), f"Result {index} section_name is blank.")

    def _stage_26_verify_filter_combinations(self) -> None:
        """Verify representative multi-field filter combinations."""
        filters = (
            MetadataFilter(ticker=TICKER_AAPL, fiscal_year=YEAR_2021),
            MetadataFilter(ticker=TICKER_AAPL, chunk_type=ChunkType.FINANCIAL),
            MetadataFilter(fiscal_year=YEAR_2021, chunk_type=ChunkType.FINANCIAL),
            MetadataFilter(section_key=SECTION_FINANCIAL, section_name=NAME_FINANCIAL),
            MetadataFilter(
                ticker=TICKER_AAPL,
                fiscal_year=YEAR_2021,
                chunk_type=ChunkType.FINANCIAL,
            ),
        )
        for metadata_filter in filters:
            output = self._verify_filter(metadata_filter)
            self._verify_active_constraints(output, metadata_filter)
        self.combined_filter_tests += len(filters)

    def _stage_27_verify_all_constraints(self) -> None:
        """Verify every active constraint independently for all test filters."""
        filters = (
            MetadataFilter(ticker=TICKER_AAPL),
            MetadataFilter(fiscal_year=YEAR_2022),
            MetadataFilter(chunk_type=ChunkType.NARRATIVE),
            MetadataFilter(section_key=SECTION_RISK),
            MetadataFilter(section_name=NAME_FINANCIAL),
            MetadataFilter(
                ticker=TICKER_AAPL,
                fiscal_year=YEAR_2021,
                chunk_type=ChunkType.FINANCIAL,
                section_key=SECTION_RISK,
                section_name=NAME_RISK,
            ),
        )
        for metadata_filter in filters:
            output = self._get_engine().filter(self.results, metadata_filter)
            self._verify_active_constraints(output, metadata_filter)
            self._compare_results(self._expected_results(metadata_filter), output)

    def _verify_filter(
        self,
        metadata_filter: MetadataFilter,
    ) -> list[RetrievalResult]:
        """Run one filter and compare it with an independent expectation."""
        output = self._get_engine().filter(self.results, metadata_filter)
        expected = self._expected_results(metadata_filter)
        self._compare_results(expected, output)
        self._verify_active_constraints(output, metadata_filter)
        self.last_output_count = len(output)
        return output

    def _expected_results(
        self,
        metadata_filter: MetadataFilter,
    ) -> list[RetrievalResult]:
        """Independently calculate expected results using logical AND."""
        expected: list[RetrievalResult] = []
        for result in self.results:
            metadata = result.chunk.metadata
            if metadata_filter.ticker is not None and metadata.ticker != metadata_filter.ticker:
                continue
            if metadata_filter.fiscal_year is not None and metadata.fiscal_year != metadata_filter.fiscal_year:
                continue
            if metadata_filter.chunk_type is not None and metadata.chunk_type != metadata_filter.chunk_type:
                continue
            if metadata_filter.section_key is not None and metadata.section_key != metadata_filter.section_key:
                continue
            if metadata_filter.section_name is not None and metadata.section_name != metadata_filter.section_name:
                continue
            expected.append(result)
        return expected

    def _verify_active_constraints(
        self,
        results: list[RetrievalResult],
        metadata_filter: MetadataFilter,
    ) -> None:
        """Independently verify every active metadata constraint."""
        for result in results:
            metadata = result.chunk.metadata
            if metadata_filter.ticker is not None:
                self._require(metadata.ticker == metadata_filter.ticker, "Ticker constraint was not respected.")
            if metadata_filter.fiscal_year is not None:
                self._require(metadata.fiscal_year == metadata_filter.fiscal_year, "Fiscal-year constraint was not respected.")
            if metadata_filter.chunk_type is not None:
                self._require(metadata.chunk_type == metadata_filter.chunk_type, "Chunk-type constraint was not respected.")
            if metadata_filter.section_key is not None:
                self._require(metadata.section_key == metadata_filter.section_key, "Section-key constraint was not respected.")
            if metadata_filter.section_name is not None:
                self._require(metadata.section_name == metadata_filter.section_name, "Section-name constraint was not respected.")

    def _compare_results(
        self,
        expected: list[RetrievalResult],
        actual: list[RetrievalResult],
    ) -> None:
        """Compare expected and actual results by value and identity."""
        self._require(isinstance(actual, list), "Filter output is not a list.")
        self._require(len(actual) == len(expected), "Filtered result count mismatch.")
        for expected_item, actual_item in zip(expected, actual, strict=True):
            self._require(actual_item is expected_item, "Filtered result identity mismatch.")

    def _verify_order(
        self,
        expected: list[RetrievalResult],
        actual: list[RetrievalResult],
    ) -> None:
        """Verify relative result order is preserved."""
        self._require(
            [id(item) for item in actual] == [id(item) for item in expected],
            "Metadata filtering changed relative result order.",
        )

    def _expect_validation_error(
        self,
        results: object,
        metadata_filter: object,
    ) -> None:
        """Require MetadataFilterValidationError for invalid input."""
        try:
            self._get_engine().filter(  # type: ignore[arg-type]
                results,
                metadata_filter,
            )
        except MetadataFilterValidationError:
            return
        except Exception as exc:
            raise VerificationError(
                "Invalid metadata filter input raised "
                f"{type(exc).__name__}, expected "
                "MetadataFilterValidationError."
            ) from exc
        raise VerificationError(
            "Invalid metadata filter input did not raise "
            "MetadataFilterValidationError."
        )

    @classmethod
    def _create_test_results(cls) -> list[RetrievalResult]:
        """Create deterministic in-memory RetrievalResult test data."""
        specifications = (
            (TICKER_AAPL, YEAR_2021, ChunkType.FINANCIAL, SECTION_FINANCIAL, NAME_FINANCIAL),
            (TICKER_AAPL, YEAR_2022, ChunkType.FINANCIAL, SECTION_FINANCIAL, NAME_FINANCIAL),
            (TICKER_MSFT, YEAR_2021, ChunkType.FINANCIAL, SECTION_FINANCIAL, NAME_FINANCIAL),
            (TICKER_AAPL, YEAR_2021, ChunkType.NARRATIVE, SECTION_BUSINESS, NAME_BUSINESS),
            (TICKER_AAPL, YEAR_2021, ChunkType.FINANCIAL, SECTION_RISK, NAME_RISK),
            (TICKER_MSFT, YEAR_2022, ChunkType.NARRATIVE, SECTION_BUSINESS, NAME_BUSINESS),
        )
        results: list[RetrievalResult] = []
        for index, specification in enumerate(specifications, start=1):
            ticker, fiscal_year, chunk_type, section_key, section_name = specification
            embedding_id = f"embedding-{index}"
            chunk = NarrativeChunk(
                chunk_id=f"chunk-{index}",
                title=f"Test Chunk {index}",
                content=f"Deterministic retrieval content for test result {index}.",
                metadata=cls._create_chunk_metadata(
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    chunk_type=chunk_type,
                    section_key=section_key,
                    section_name=section_name,
                ),
                provenance=Provenance(
                    source_file=f"{ticker}-{fiscal_year}.json",
                    page_number=index,
                    section=section_name,
                    subsection=None,
                ),
                position=Position(
                    start_index=(index - 1) * 100,
                    end_index=index * 100,
                ),
                embedding_id=embedding_id,
                embedding_model="BAAI/bge-base-en-v1.5",
                score=None,
                rerank_score=None,
            )
            score = 1.0 - (index * 0.1)
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    embedding_id=embedding_id,
                    score=score,
                    distance=score,
                    rank=index,
                )
            )
        return results

    @staticmethod
    def _create_chunk_metadata(
        *,
        ticker: str,
        fiscal_year: int,
        chunk_type: ChunkType,
        section_key: str,
        section_name: str,
    ) -> ChunkMetadata:
        """Create valid deterministic ChunkMetadata."""
        return ChunkMetadata(
            ticker=ticker,
            company_name=f"{ticker} Corporation",
            fiscal_year=fiscal_year,
            filing_type=FilingType.TEN_K,
            chunk_type=chunk_type,
            parent_document=f"{ticker}-{fiscal_year}-10-K",
            parent_id=None,
            section_key=section_key,
            section_name=section_name,
            subsection=None,
            page_number=None,
            source_type="test",
            source_file=f"{ticker}-{fiscal_year}.json",
            table_type=None,
            table_subtype=None,
            semantic_label=None,
            row_index=None,
            statement_type=None,
            metric_name=None,
            word_count=7,
            token_count=9,
        )

    def _print_statistics(self) -> None:
        """Log final metadata filter verification statistics."""
        LOGGER.info("Input result count        : %d", len(self.results))
        LOGGER.info("Output result count       : %d", self.last_output_count)
        LOGGER.info("Number of ticker tests    : %d", self.ticker_tests)
        LOGGER.info("Number of fiscal tests    : %d", self.fiscal_year_tests)
        LOGGER.info("Number of chunk type tests: %d", self.chunk_type_tests)
        LOGGER.info("Number of section tests   : %d", self.section_tests)
        LOGGER.info("Number of combined tests  : %d", self.combined_filter_tests)
        LOGGER.info("Number of invalid tests   : %d", self.invalid_input_tests)

    def _get_engine(self) -> MetadataFilterEngine:
        """Return the initialized MetadataFilterEngine."""
        self._require(
            isinstance(self.engine, MetadataFilterEngine),
            "MetadataFilterEngine is unavailable.",
        )
        return self.engine

    @staticmethod
    def _require(condition: bool, message: str) -> None:
        """Raise VerificationError when an invariant is false."""
        if not condition:
            raise VerificationError(message)

    @staticmethod
    def _print_heading(text: str) -> None:
        """Print a top-level verification banner."""
        print(BANNER)
        print(text)
        print(BANNER)

    @staticmethod
    def _print_stage(number: int, title: str) -> None:
        """Print and log one verification stage."""
        message = f"Stage {number}: {title.strip()}"
        print(message)
        LOGGER.info(message)


def _fail(exc: BaseException) -> NoReturn:
    """Log failure, print the failure banner, and terminate nonzero."""
    LOGGER.exception("Metadata filter verification failed: %s", exc)
    MetadataFilterVerifier._print_heading(
        "METADATA FILTER VERIFICATION FAILED"
    )
    raise SystemExit(1) from exc


def main() -> int:
    """Run MetadataFilterEngine verification."""
    try:
        MetadataFilterVerifier().run()
    except Exception as exc:
        _fail(exc)

    MetadataFilterVerifier._print_heading(
        "METADATA FILTER VERIFICATION PASSED"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
