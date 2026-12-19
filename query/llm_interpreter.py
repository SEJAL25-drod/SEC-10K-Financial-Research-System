"""Provider-neutral structured LLM interpretation for research queries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from exceptions.base import RetrievalError
from schemas.entity_scope import EntityScope, EntityScopeType
from schemas.query_intent import QueryIntent
from schemas.temporal_scope import TemporalScope, TemporalScopeType


class LLMQueryInterpreterError(RetrievalError):
    """Raised when structured LLM query interpretation fails."""


@dataclass(frozen=True, slots=True)
class LLMInterpretation:
    """Validated semantic interpretation returned by an LLM client."""

    intent: QueryIntent
    search_query: str | None
    tickers: tuple[str, ...]
    fiscal_years: tuple[int, ...]
    temporal_scope: TemporalScope
    is_comparison: bool | None
    is_cross_entity_synthesis: bool | None
    entity_scope: EntityScope


@runtime_checkable
class StructuredLLMClient(Protocol):
    """Provider-neutral client capable of structured query interpretation."""

    def generate_structured(self, *, system_prompt: str, user_prompt: str, response_schema: Mapping[str, Any]) -> Mapping[str, Any]:
        """Generate one structured response matching the supplied schema."""


@runtime_checkable
class TickerValidator(Protocol):
    """Authoritative validation contract for LLM-provided ticker symbols."""

    def is_valid_ticker(self, ticker: str) -> bool:
        """Return whether a ticker exists in an authoritative universe."""


class LLMQueryInterpreter:
    """Interpret query semantics through an injected structured LLM client."""

    SYSTEM_PROMPT = (
        "Interpret the question for an SEC 10-K-only research corpus. "
        "Do not answer the question. Return structured output only. "

        "Use only allowed intent and scope values. "
        "Identify temporal language, comparison, cross-entity synthesis, and entity scope. "

        "Never invent tickers, fiscal years, companies, groups, industries, or financial facts. "
        "Use unknown intent when ambiguous. "

        "TEMPORAL SCOPE RULES: "
        "For scope_type='specific_year', set start_year=null and end_year=null. "
        "Do NOT put the requested year into start_year or end_year. "
        "The requested fiscal year must instead be represented in the fiscal_years array. "

        "For scope_type='range', provide both start_year and end_year. "
        "For every non-range scope_type, start_year and end_year MUST both be null. "

        "For example, for a question asking about fiscal year 2022, "
        "use fiscal_years=[2022] and temporal_scope={"
        "'scope_type':'specific_year', "
        "'start_year':null, "
        "'end_year':null"
        "}. "

        "For a question asking about fiscal years 2020 through 2022, "
        "use temporal_scope={"
        "'scope_type':'range', "
        "'start_year':2020, "
        "'end_year':2022"
        "}. "

        "Unsupported-source intents such as insider trading must still be "
        "classified accurately so downstream systems can report corpus limitations."
    )

    def __init__(self, client: StructuredLLMClient, ticker_validator: TickerValidator | None = None) -> None:
        if not isinstance(client, StructuredLLMClient):
            raise TypeError("client must implement StructuredLLMClient.")
        if ticker_validator is not None and not isinstance(ticker_validator, TickerValidator):
            raise TypeError("ticker_validator must implement TickerValidator.")
        self._client = client
        self._ticker_validator = ticker_validator

    def interpret(self, query: str) -> LLMInterpretation:
        try:
            payload = self._client.generate_structured(system_prompt=self.SYSTEM_PROMPT, user_prompt=query, response_schema=self._response_schema())
            return self._validate_payload(payload)
        except LLMQueryInterpreterError:
            raise
        except Exception as exc:
            raise LLMQueryInterpreterError("Structured LLM query interpretation failed.") from exc

    @staticmethod
    def _response_schema() -> Mapping[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["intent", "search_query", "tickers", "fiscal_years", "temporal_scope", "is_comparison", "is_cross_entity_synthesis", "entity_scope"],
            "properties": {
                "intent": {"type": "string", "enum": [item.value for item in QueryIntent]},
                "search_query": {"type": ["string", "null"]},
                "tickers": {"type": "array", "items": {"type": "string"}},
                "fiscal_years": {"type": "array", "items": {"type": "integer", "minimum": 1900}},
                "temporal_scope": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["scope_type", "start_year", "end_year"],
                    "properties": {
                        "scope_type": {
                            "type": "string",
                            "enum": [item.value for item in TemporalScopeType],
                        },
                        "start_year": {
                            "type": ["integer", "null"],
                            "minimum": 1900,
                        },
                        "end_year": {
                            "type": ["integer", "null"],
                            "minimum": 1900,
                        },
                    },
                },
                "is_comparison": {"type": ["boolean", "null"]},
                "is_cross_entity_synthesis": {"type": ["boolean", "null"]},
                "entity_scope": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["scope_type", "entities"],
                    "properties": {
                        "scope_type": {"type": "string", "enum": [item.value for item in EntityScopeType]},
                        "entities": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
        }

    def _validate_payload(self, payload: Mapping[str, Any]) -> LLMInterpretation:
        if not isinstance(payload, Mapping):
            raise LLMQueryInterpreterError("LLM output must be a mapping.")
        try:
            intent = QueryIntent(payload.get("intent", QueryIntent.UNKNOWN.value))
            temporal_scope = TemporalScope.model_validate(payload.get("temporal_scope", {}))
            entity_scope = EntityScope.model_validate(payload.get("entity_scope", {}))
        except Exception as exc:
            raise LLMQueryInterpreterError("LLM output contains an invalid enum or scope model.") from exc
        search_query = payload.get("search_query")
        if search_query is not None:
            if not isinstance(search_query, str):
                raise LLMQueryInterpreterError("LLM search_query must be a string or null.")
            search_query = search_query.strip() or None
        comparison = payload.get("is_comparison")
        cross_entity = payload.get("is_cross_entity_synthesis")
        if comparison is not None and not isinstance(comparison, bool):
            raise LLMQueryInterpreterError("LLM is_comparison must be boolean or null.")
        if cross_entity is not None and not isinstance(cross_entity, bool):
            raise LLMQueryInterpreterError("LLM is_cross_entity_synthesis must be boolean or null.")
        return LLMInterpretation(
            intent=intent,
            search_query=search_query,
            tickers=self._validate_tickers(payload.get("tickers", ())),
            fiscal_years=self._validate_years(payload.get("fiscal_years", ())),
            temporal_scope=temporal_scope,
            is_comparison=comparison,
            is_cross_entity_synthesis=cross_entity,
            entity_scope=entity_scope,
        )

    def _validate_tickers(self, value: object) -> tuple[str, ...]:
        values = self._as_sequence(value, "tickers")
        result: list[str] = []
        for item in values:
            if not isinstance(item, str):
                raise LLMQueryInterpreterError("Every LLM ticker must be a string.")
            ticker = item.strip().upper()
            if not ticker or not ticker.isalpha() or len(ticker) > 5:
                raise LLMQueryInterpreterError("LLM returned invalid ticker syntax.")
            if self._ticker_validator is not None:
                if not self._ticker_validator.is_valid_ticker(ticker):
                    continue
            if ticker not in result:
                result.append(ticker)
        return tuple(result)

    def _validate_years(self, value: object) -> tuple[int, ...]:
        result: list[int] = []
        for item in self._as_sequence(value, "fiscal_years"):
            if isinstance(item, bool) or not isinstance(item, int) or item < 1900:
                raise LLMQueryInterpreterError("LLM returned an invalid fiscal year.")
            if item not in result:
                result.append(item)
        return tuple(result)

    @staticmethod
    def _as_sequence(value: object, name: str) -> Sequence[object]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise LLMQueryInterpreterError(f"LLM {name} must be an array.")
        return value
