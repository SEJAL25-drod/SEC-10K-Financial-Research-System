"""Comprehensive verifier for the hybrid query-understanding layer."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Final, Mapping, NoReturn

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from query.deterministic_interpreter import DeterministicQueryInterpreter
from query.llm_interpreter import (
    LLMQueryInterpreter,
    LLMQueryInterpreterError,
)
from query.processor import QueryProcessor, QueryProcessingValidationError
from query.reconciler import QueryReconciler
from schemas.entity_scope import EntityScopeType
from schemas.enums import FilingType
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.temporal_scope import TemporalScopeType


class VerificationError(AssertionError):
    """Raised when a query-understanding invariant is violated."""


class FakeStructuredLLMClient:
    """Return a fixed structured response without network access."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        """Initialize the fake client with an immutable response source."""
        self._payload = dict(payload)
        self.call_count = 0

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Return the configured structured response."""
        self.call_count += 1
        return dict(self._payload)


class FailingStructuredLLMClient:
    """Simulate an unavailable LLM provider."""

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Raise a deterministic provider failure."""
        raise TimeoutError("Simulated LLM timeout.")


class FakeTickerValidator:
    """Validate tickers against a controlled authoritative set."""

    VALID_TICKERS: Final[frozenset[str]] = frozenset({"AAPL", "MSFT"})

    def is_valid_ticker(self, ticker: str) -> bool:
        """Return whether a ticker belongs to the controlled set."""
        return ticker in self.VALID_TICKERS


class QueryMetadataVerifier:
    """Execute all hybrid query-understanding verification cases."""

    def __init__(self) -> None:
        """Initialize reusable production components and counters."""
        self.deterministic = DeterministicQueryInterpreter()
        self.reconciler = QueryReconciler()
        self.executed = 0

    def run(self) -> None:
        """Run every verification case and print a final status."""
        tests: tuple[tuple[str, Callable[[], None]], ...] = (
            ("Explicit ticker extraction", self._test_explicit_ticker),
            ("Multiple ticker extraction", self._test_multiple_tickers),
            ("Fiscal year extraction", self._test_explicit_year),
            ("Multiple fiscal years", self._test_multiple_years),
            ("Temporal range", self._test_year_range),
            ("Over-time scope", self._test_over_time),
            ("Recent scope", self._test_recent),
            ("Historical scope", self._test_historical),
            ("LLM intent", self._test_llm_intent),
            ("LLM ticker without validator", self._test_ticker_without_validator),
            ("LLM ticker with validator", self._test_ticker_with_validator),
            ("Deterministic ticker precedence", self._test_ticker_precedence),
            ("Deterministic year precedence", self._test_year_precedence),
            ("Deterministic comparison precedence", self._test_comparison_precedence),
            ("Temporal precedence", self._test_temporal_precedence),
            ("Entity scope preservation", self._test_multi_company_scope),
            ("Single-company entity scope", self._test_single_company_scope),
            ("Cross-entity synthesis", self._test_cross_entity_synthesis),
            ("Industry scope", self._test_industry_scope),
            ("Insider trading intent", self._test_insider_trading),
            ("10-K enforcement", self._test_ten_k_enforcement),
            ("LLM failure fallback", self._test_llm_failure_fallback),
            ("Invalid LLM response", self._test_invalid_llm_response),
            ("UNKNOWN intent", self._test_unknown_intent),
            ("No ticker hallucination", self._test_no_ticker_hallucination),
            ("Empty query validation", self._test_empty_query),
            ("ProcessedQuery validation", self._test_processed_query),
            ("Original query preservation", self._test_original_query),
            ("No real network access", self._test_no_network_access),
            ("Entity information through reconciliation", self._test_entity_reconciliation),
        )

        for name, test in tests:
            try:
                test()
            except Exception as exc:
                print(f"[FAIL] {name}")
                print(f"       {type(exc).__name__}: {exc}")
                raise VerificationError(f"Verification failed: {name}") from exc
            self.executed += 1
            print(f"[PASS] {name}")

        self._require(self.executed == len(tests), "Not all tests executed.")
        print()
        print("QUERY METADATA VERIFICATION PASSED")

    def _test_explicit_ticker(self) -> None:
        result = self._deterministic_process("AAPL revenue")
        self._equal(result.metadata.tickers, ("AAPL",), "tickers")
        self._equal(result.metadata.entity_scope.scope_type, EntityScopeType.COMPANY, "scope_type")
        self._equal(result.metadata.entity_scope.entities, ("AAPL",), "entities")

    def _test_multiple_tickers(self) -> None:
        result = self._deterministic_process("Compare AAPL and MSFT revenue")
        self._equal(result.metadata.tickers, ("AAPL", "MSFT"), "tickers")
        self._equal(result.metadata.entity_scope.scope_type, EntityScopeType.MULTI_COMPANY, "scope_type")
        self._equal(result.metadata.entity_scope.entities, ("AAPL", "MSFT"), "entities")
        self._require(result.metadata.is_comparison is True, "Expected comparison=True.")

    def _test_explicit_year(self) -> None:
        result = self._deterministic_process("AAPL revenue in 2023")
        self._equal(result.metadata.fiscal_years, (2023,), "fiscal_years")
        self._equal(result.metadata.temporal_scope.scope_type, TemporalScopeType.SPECIFIC_YEAR, "temporal_scope")

    def _test_multiple_years(self) -> None:
        result = self._deterministic_process("Compare AAPL revenue in 2021, 2022 and 2023")
        self._equal(result.metadata.fiscal_years, (2021, 2022, 2023), "fiscal_years")
        self._equal(result.metadata.temporal_scope.scope_type, TemporalScopeType.MULTIPLE_YEARS, "temporal_scope")

    def _test_year_range(self) -> None:
        result = self._deterministic_process("Compare AAPL revenue from 2020 to 2024")
        scope = result.metadata.temporal_scope
        self._equal(result.metadata.fiscal_years, (2020, 2024), "fiscal_years")
        self._equal(scope.scope_type, TemporalScopeType.RANGE, "scope_type")
        self._equal(scope.start_year, 2020, "start_year")
        self._equal(scope.end_year, 2024, "end_year")

    def _test_over_time(self) -> None:
        result = self._deterministic_process("How has AAPL revenue changed over time?")
        self._equal(result.metadata.temporal_scope.scope_type, TemporalScopeType.OVER_TIME, "temporal_scope")

    def _test_recent(self) -> None:
        result = self._deterministic_process("What are the recent risk factors for AAPL?")
        self._equal(result.metadata.temporal_scope.scope_type, TemporalScopeType.RECENT, "temporal_scope")

    def _test_historical(self) -> None:
        result = self._deterministic_process("How has AAPL strategy changed historically?")
        self._equal(result.metadata.temporal_scope.scope_type, TemporalScopeType.HISTORICAL, "temporal_scope")

    def _test_llm_intent(self) -> None:
        result, _ = self._process_with_payload("AAPL revenue in 2023", self._base_payload())
        self._equal(result.intent, QueryIntent.REVENUE_AND_GROWTH, "intent")

    def _test_ticker_without_validator(self) -> None:
        interpreter = LLMQueryInterpreter(FakeStructuredLLMClient(self._base_payload()))
        interpretation = interpreter.interpret("AAPL revenue")
        self._equal(interpretation.tickers, ("AAPL",), "LLM tickers without validator")

    def _test_ticker_with_validator(self) -> None:
        payload = self._base_payload(tickers=["AAPL", "MSFT", "ZZZZ"])
        interpreter = LLMQueryInterpreter(
            FakeStructuredLLMClient(payload),
            FakeTickerValidator(),
        )
        interpretation = interpreter.interpret("AAPL MSFT ZZZZ")
        self._equal(interpretation.tickers, ("AAPL", "MSFT"), "validated tickers")

    def _test_ticker_precedence(self) -> None:
        payload = self._base_payload(tickers=["AAPL", "GOOG"])
        result, _ = self._process_with_payload(
            "Compare AAPL and MSFT revenue in 2023",
            payload,
        )
        self._equal(result.metadata.tickers, ("AAPL", "MSFT"), "tickers")

    def _test_year_precedence(self) -> None:
        payload = self._base_payload(fiscal_years=[2022])
        result, _ = self._process_with_payload("AAPL revenue in 2023", payload)
        self._equal(result.metadata.fiscal_years, (2023,), "fiscal_years")

    def _test_comparison_precedence(self) -> None:
        payload = self._base_payload(is_comparison=False)
        result, _ = self._process_with_payload("Compare AAPL and MSFT revenue", payload)
        self._require(result.metadata.is_comparison is True, "Explicit comparison was overwritten.")

    def _test_temporal_precedence(self) -> None:
        payload = self._base_payload(
            temporal_scope={
                "scope_type": "recent",
                "start_year": None,
                "end_year": None,
            }
        )
        result, _ = self._process_with_payload("AAPL revenue from 2020 to 2024", payload)
        scope = result.metadata.temporal_scope
        self._equal(scope.scope_type, TemporalScopeType.RANGE, "scope_type")
        self._equal(scope.start_year, 2020, "start_year")
        self._equal(scope.end_year, 2024, "end_year")

    def _test_multi_company_scope(self) -> None:
        result = self._deterministic_process("Compare AAPL and MSFT revenue")
        self._equal(result.metadata.entity_scope.scope_type, EntityScopeType.MULTI_COMPANY, "scope_type")
        self._equal(result.metadata.entity_scope.entities, ("AAPL", "MSFT"), "entities")

    def _test_single_company_scope(self) -> None:
        result = self._deterministic_process("AAPL revenue")
        self._equal(result.metadata.entity_scope.scope_type, EntityScopeType.COMPANY, "scope_type")
        self._equal(result.metadata.entity_scope.entities, ("AAPL",), "entities")

    def _test_cross_entity_synthesis(self) -> None:
        result = self._deterministic_process("What are the common risk factors across technology companies?")
        self._require(result.metadata.is_cross_entity_synthesis is True, "Cross-entity synthesis was not detected.")
        self._equal(result.metadata.tickers, (), "tickers")

    def _test_industry_scope(self) -> None:
        payload = self._base_payload(
            tickers=[],
            fiscal_years=[],
            is_cross_entity_synthesis=True,
            entity_scope={"scope_type": "industry", "entities": ["technology"]},
        )
        result, _ = self._process_with_payload(
            "What are the primary revenue drivers across technology companies?",
            payload,
        )
        self._equal(result.intent, QueryIntent.REVENUE_AND_GROWTH, "intent")
        self._equal(result.metadata.entity_scope.scope_type, EntityScopeType.INDUSTRY, "scope_type")
        self._equal(result.metadata.entity_scope.entities, ("technology",), "entities")
        self._equal(result.metadata.tickers, (), "tickers")

    def _test_insider_trading(self) -> None:
        payload = self._base_payload(
            intent="insider_trading",
            search_query="Apple executive insider trading",
            tickers=[],
            fiscal_years=[],
            entity_scope={"scope_type": "company", "entities": ["Apple"]},
        )
        result, _ = self._process_with_payload("Describe insider trading by Apple executives", payload)
        self._equal(result.intent, QueryIntent.INSIDER_TRADING, "intent")
        self._equal(result.metadata.tickers, (), "tickers")

    def _test_ten_k_enforcement(self) -> None:
        result, _ = self._process_with_payload("AAPL revenue", self._base_payload())
        self._equal(result.metadata.filing_type, FilingType.TEN_K, "filing_type")

    def _test_llm_failure_fallback(self) -> None:
        processor = QueryProcessor(
            deterministic_interpreter=self.deterministic,
            llm_interpreter=LLMQueryInterpreter(FailingStructuredLLMClient()),
            reconciler=self.reconciler,
        )
        result = processor.process("Compare AAPL and MSFT revenue in 2023")
        self._equal(result.metadata.tickers, ("AAPL", "MSFT"), "tickers")
        self._equal(result.metadata.fiscal_years, (2023,), "fiscal_years")
        self._require(result.metadata.is_comparison is True, "Fallback comparison failed.")
        self._equal(result.metadata.filing_type, FilingType.TEN_K, "filing_type")

    def _test_invalid_llm_response(self) -> None:
        payload = self._base_payload(intent="made_up_intent")
        interpreter = LLMQueryInterpreter(FakeStructuredLLMClient(payload))
        try:
            interpreter.interpret("AAPL revenue")
        except LLMQueryInterpreterError:
            pass
        else:
            raise VerificationError("Invalid intent was accepted by LLMQueryInterpreter.")

        processor = QueryProcessor(
            deterministic_interpreter=self.deterministic,
            llm_interpreter=interpreter,
            reconciler=self.reconciler,
        )
        result = processor.process("AAPL revenue")
        self._equal(result.intent, QueryIntent.UNKNOWN, "fallback intent")
        self._equal(result.metadata.tickers, ("AAPL",), "fallback tickers")

    def _test_unknown_intent(self) -> None:
        result = self._deterministic_process("Tell me something interesting about AAPL.")
        self._equal(result.intent, QueryIntent.UNKNOWN, "intent")

    def _test_no_ticker_hallucination(self) -> None:
        payload = self._base_payload(intent="insider_trading", tickers=[])
        result, _ = self._process_with_payload("Describe insider trading by Apple executives", payload)
        self._equal(result.metadata.tickers, (), "tickers")

    def _test_empty_query(self) -> None:
        processor = QueryProcessor()
        for value in ("", "   "):
            try:
                processor.process(value)
            except QueryProcessingValidationError:
                continue
            raise VerificationError(f"Invalid query {value!r} was accepted.")

    def _test_processed_query(self) -> None:
        result, _ = self._process_with_payload("AAPL revenue in 2023", self._base_payload())
        self._require(isinstance(result, ProcessedQuery), "Result is not ProcessedQuery.")
        self._require(bool(result.original_query), "original_query is blank.")
        self._require(bool(result.search_query), "search_query is blank.")
        self._require(isinstance(result.intent, QueryIntent), "intent is invalid.")
        validated = ProcessedQuery.model_validate(result.model_dump(mode="python"))
        self._equal(validated, result, "ProcessedQuery validation")

    def _test_original_query(self) -> None:
        result, _ = self._process_with_payload(
            "  Compare AAPL and MSFT revenue in 2023  ",
            self._base_payload(),
        )
        self._equal(result.original_query, "Compare AAPL and MSFT revenue in 2023", "original_query")

    def _test_no_network_access(self) -> None:
        payload = self._base_payload()
        result, client = self._process_with_payload("AAPL revenue", payload)
        self._require(client.call_count == 1, "Fake client was not used exactly once.")
        self._require(isinstance(result, ProcessedQuery), "Fake-client processing failed.")

    def _test_entity_reconciliation(self) -> None:
        payload = self._base_payload(
            tickers=["AAPL", "GOOG"],
            entity_scope={"scope_type": "multi_company", "entities": ["AAPL", "GOOG"]},
        )
        result, _ = self._process_with_payload("Compare AAPL and MSFT revenue", payload)
        self._equal(result.metadata.entity_scope.scope_type, EntityScopeType.MULTI_COMPANY, "scope_type")
        self._equal(result.metadata.entity_scope.entities, ("AAPL", "MSFT"), "entities")

    def _deterministic_process(self, query: str) -> ProcessedQuery:
        return QueryProcessor(
            deterministic_interpreter=self.deterministic,
            reconciler=self.reconciler,
        ).process(query)

    def _process_with_payload(
        self,
        query: str,
        payload: Mapping[str, Any],
        validator: FakeTickerValidator | None = None,
    ) -> tuple[ProcessedQuery, FakeStructuredLLMClient]:
        client = FakeStructuredLLMClient(payload)
        processor = QueryProcessor(
            deterministic_interpreter=self.deterministic,
            llm_interpreter=LLMQueryInterpreter(client, validator),
            reconciler=self.reconciler,
        )
        return processor.process(query), client

    @staticmethod
    def _base_payload(**overrides: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "intent": "revenue_and_growth",
            "search_query": "AAPL revenue growth 2023",
            "tickers": ["AAPL"],
            "fiscal_years": [2023],
            "temporal_scope": {
                "scope_type": "specific_year",
                "start_year": None,
                "end_year": None,
            },
            "is_comparison": False,
            "is_cross_entity_synthesis": False,
            "entity_scope": {
                "scope_type": "company",
                "entities": ["AAPL"],
            },
        }
        payload.update(overrides)
        return payload

    @staticmethod
    def _require(condition: bool, message: str) -> None:
        if not condition:
            raise VerificationError(message)

    @staticmethod
    def _equal(actual: object, expected: object, name: str) -> None:
        if actual != expected:
            raise VerificationError(
                f"{name} mismatch: actual={actual!r}, expected={expected!r}."
            )


def _fail(exc: BaseException) -> NoReturn:
    """Print the final failure status and terminate nonzero."""
    print()
    print("QUERY METADATA VERIFICATION FAILED")
    raise SystemExit(1) from exc


def main() -> int:
    """Run query metadata verification and return a process exit code."""
    try:
        QueryMetadataVerifier().run()
    except Exception as exc:
        _fail(exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
