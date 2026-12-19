"""
Generate structured answers grounded only in validated SEC 10-K evidence.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

from config.logger import get_logger
from exceptions.base import RetrievalError
from generation.answer_prompt import (
    SYSTEM_PROMPT,
    build_evidence_batch_prompt,
    build_evidence_synthesis_prompt,
    build_user_prompt,
)
from query.llm_interpreter import StructuredLLMClient
from schemas.answer import (
    AnswerCitation,
    AnswerClaim,
    GeneratedAnswer,
    GroundingStatus,
)
from schemas.citation_validation import (
    CitationIssueCode,
    CitationValidationResult,
)
from schemas.enums import ChunkType, FilingType
from schemas.evidence_validation import (
    ValidatedEvidencePackage,
)
from schemas.processed_query import ProcessedQuery
from utils.evidence_coverage import evidence_coverage_years
from utils.financial_metrics import (
    metric_family_match,
    requested_metric_families,
)
from validation.financial_fact_extractor import (
    normalize_claim_amounts,
    supported_claim_amounts,
)

logger = get_logger(__name__)

_INSUFFICIENT_TEXT = (
    "The provided 10-K evidence does not contain sufficient "
    "information to answer this question."
)

_MAX_GENERATION_ATTEMPTS = 2


class AnswerGenerationError(RetrievalError):
    """
    Raised when an evidence-grounded answer cannot be generated.
    """


class AnswerGenerationInputError(AnswerGenerationError):
    """
    Raised when answer-generator input is invalid or inconsistent.
    """


class AnswerOutputValidationError(AnswerGenerationError):
    """
    Raised when structured LLM output violates grounding constraints.
    """


class AnswerGenerator:
    """
    Generate validated structured answers from valid evidence only.

    The generator performs at most two structured-generation attempts:

    1. Normal evidence-grounded generation.
    2. One generation-only repair attempt when the first structured
       output violates the response or citation contract.

    Retrieval, reranking, context construction, and evidence validation
    are not repeated during the repair attempt.
    """

    _COMPACT_PROMPT_THRESHOLD_CHARS = 20_000
    _EVIDENCE_BATCH_CHAR_BUDGET = 12_000

    def __init__(
        self,
        client: StructuredLLMClient,
        evidence_matcher: Any | None = None,
        company_registry: Any | None = None,
    ) -> None:
        """
        Initialize with an injected provider-neutral structured client.
        """
        if not isinstance(
            client,
            StructuredLLMClient,
        ):
            raise AnswerGenerationInputError(
                "client must implement StructuredLLMClient."
            )

        self._client = client
        self._company_registry = company_registry
        if evidence_matcher is not None and not callable(getattr(evidence_matcher, "supported_amounts", None)):
            raise AnswerGenerationInputError("evidence_matcher must expose supported_amounts().")
        self._evidence_matcher = evidence_matcher

    def generate(
        self,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
    ) -> GeneratedAnswer:
        """
        Generate an answer using only valid evidence items.

        Empty valid evidence returns a deterministic
        insufficient-evidence answer without calling the LLM.

        When the initial structured response fails local output
        validation, one generation-only repair attempt is allowed.
        """
        self._validate_inputs(
            processed_query,
            validated_evidence,
        )

        if not validated_evidence.valid_evidence_items:
            return self._insufficient_answer(
                processed_query
            )

        # Single-call mode: corpus-wide discovery batching is disabled.

        logger.info(
            "Generating answer for intent '%s' from %d valid "
            "evidence item(s).",
            processed_query.intent.value,
            len(
                validated_evidence
                .valid_evidence_items
            ),
        )

        base_user_prompt = self._build_user_prompt_with_size_fallback(
            processed_query=processed_query,
            validated_evidence=validated_evidence,
        )

        if self._prompt_exceeds_single_call_budget(base_user_prompt):
            # First try the existing compact prompt representation. It keeps
            # every selected evidence passage and its citation provenance but
            # removes duplicated/internal metadata and the verbose validation
            # report. If it fits, use the normal single-call + repair path.
            compact_prompt = self._build_compact_user_prompt(
                processed_query=processed_query,
                validated_evidence=validated_evidence,
            )
            if not self._prompt_exceeds_single_call_budget(compact_prompt):
                logger.info(
                    "ANSWER_BATCHING avoided: compact prompt fits single-call "
                    "budget; using one-pass generation. chars=%d.",
                    len(compact_prompt),
                )
                base_user_prompt = compact_prompt
            else:
                # Do not split evidence into sequential LLM calls. Fail clearly
                # rather than silently switching to multi-call batch generation.
                raise AnswerGenerationError(
                    "The compact answer prompt exceeds the configured single-call "
                    "token budget. Single-call mode is enabled; reduce the selected "
                    "evidence/context size or increase the provider budget safely."
                )

        response_schema = self._response_schema()

        first_payload = self._generate_payload(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=base_user_prompt,
            response_schema=response_schema,
            attempt_number=1,
        )

        try:
            answer = self._build_answer(
                processed_query=processed_query,
                validated_evidence=validated_evidence,
                payload=first_payload,
            )

        except AnswerOutputValidationError as first_error:
            logger.warning(
                "Initial structured answer failed output validation: "
                "%s. Performing one generation-only repair attempt.",
                first_error,
            )

            repair_prompt = self._build_repair_prompt(
                original_prompt=base_user_prompt,
                validation_error=first_error,
                invalid_payload=first_payload,
                validated_evidence=validated_evidence,
            )

            repaired_payload = self._generate_payload(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=repair_prompt,
                response_schema=response_schema,
                attempt_number=2,
            )

            try:
                answer = self._build_answer(
                    processed_query=processed_query,
                    validated_evidence=validated_evidence,
                    payload=repaired_payload,
                )

            except AnswerOutputValidationError as second_error:
                logger.error(
                    "Structured answer repair failed output "
                    "validation: %s",
                    second_error,
                )

                raise AnswerOutputValidationError(
                    "Structured answer remained invalid after one "
                    "generation-only repair attempt. "
                    f"Initial error: {first_error}. "
                    f"Repair error: {second_error}."
                ) from second_error

            except Exception as second_error:
                logger.exception(
                    "Unexpected error while validating repaired "
                    "structured answer."
                )

                raise AnswerOutputValidationError(
                    "Malformed structured answer output after one "
                    "generation-only repair attempt."
                ) from second_error

        except AnswerGenerationError:
            raise

        except Exception as exc:
            logger.exception(
                "Unexpected structured answer validation failure."
            )

            raise AnswerOutputValidationError(
                "Malformed structured answer output."
            ) from exc

        logger.info(
            "Answer generation completed with %d claim(s), "
            "%d citation(s), and grounding_status='%s'.",
            len(answer.claims),
            len(answer.citations),
            answer.grounding_status.value,
        )

        return answer


    def _prompt_exceeds_single_call_budget(self, prompt: str) -> bool:
        """Estimate whether the standard prompt leaves room for completion.

        The Groq client currently uses the same conservative chars/3 estimate.
        Keep this routing check provider-neutral by using that estimator when
        exposed, with a conservative fallback for other StructuredLLMClient
        implementations.
        """
        budget = int(getattr(self._client, "_request_token_budget", 7600))
        estimator = getattr(self._client, "_estimate_request_tokens", None)
        system_message = SYSTEM_PROMPT + (
            "\nReturn one complete JSON object matching the supplied schema."
            "\nDo not use Markdown or JSON fences."
            "\nUse only the supplied evidence; never invent financial facts."
        )
        if callable(estimator):
            estimated = int(estimator(system_message, prompt))
        else:
            estimated = (len(system_message) + len(prompt) + 2) // 3
        logger.info(
            "ANSWER_BATCH_ROUTING estimated_input=%d budget=%d completion_reserve=256.",
            estimated, budget,
        )
        return budget - estimated < 256

    def _generate_batched_evidence_answer(
        self,
        *,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
    ) -> GeneratedAnswer:
        """Generate findings over bounded evidence batches, then synthesize.

        Each intermediate finding is restricted to IDs in its own batch. The
        original validated package remains the sole citation and amount authority.
        """
        items = list(validated_evidence.valid_evidence_items)
        budget = int(getattr(self._client, "_request_token_budget", 7600))
        # Reserve room for system instructions, schema, and completion. A batch
        # is deliberately kept well below the overall request budget.
        batch_char_budget = max(4500, min(self._EVIDENCE_BATCH_CHAR_BUDGET, (budget - 1800) * 3))
        batches: list[list[Any]] = []
        current: list[Any] = []
        current_chars = 0
        for item in items:
            metadata = item.chunk.metadata
            serialized = {
                "chunk_id": item.chunk_id,
                "ticker": getattr(metadata, "ticker", None),
                "filing_year": getattr(metadata, "fiscal_year", None),
                "section": getattr(metadata, "section_name", None),
                "metric": getattr(metadata, "metric_name", None),
                "title": item.chunk.title,
                "content": str(item.chunk.content or ""),
            }
            item_chars = len(json.dumps(serialized, ensure_ascii=False, separators=(",", ":")))
            if current and current_chars + item_chars > batch_char_budget:
                batches.append(current)
                current = []
                current_chars = 0
            current.append(item)
            current_chars += item_chars
        if current:
            batches.append(current)

        logger.info(
            "BATCHED_EVIDENCE started: evidence_items=%d batches=%d char_budget=%d.",
            len(items), len(batches), batch_char_budget,
        )
        summaries: list[dict[str, Any]] = []
        for batch_number, batch_items in enumerate(batches, start=1):
            batch_ids = {item.chunk_id for item in batch_items}
            evidence_rows = []
            for item in batch_items:
                metadata = item.chunk.metadata
                evidence_rows.append({
                    "chunk_id": item.chunk_id,
                    "ticker": getattr(metadata, "ticker", None),
                    "filing_year": getattr(metadata, "fiscal_year", None),
                    "section": getattr(metadata, "section_name", None),
                    "metric": getattr(metadata, "metric_name", None),
                    "title": item.chunk.title,
                    "content": str(item.chunk.content or ""),
                })
            batch_prompt = build_evidence_batch_prompt(
                original_query=processed_query.original_query,
                intent=str(getattr(processed_query.intent, "value", processed_query.intent)),
                evidence=evidence_rows,
                batch_number=batch_number,
            )
            batch_schema = self._evidence_batch_schema()
            last_error: Exception | None = None
            payload: Mapping[str, Any] | None = None
            for attempt in (1, 2):
                try:
                    payload = self._client.generate_structured(
                        system_prompt=(
                            "You are a careful SEC 10-K financial research analyst. "
                            "Extract evidence-grounded findings only; never invent facts or citations."
                        ),
                        user_prompt=batch_prompt,
                        response_schema=batch_schema,
                    )
                    self._validate_evidence_batch_payload(payload, batch_ids)
                    break
                except Exception as exc:
                    last_error = exc
                    payload = None
                    logger.warning(
                        "Evidence batch %d/%d failed attempt %d: %s",
                        batch_number, len(batches), attempt, exc,
                    )
            if payload is None:
                raise AnswerGenerationError(
                    f"Evidence batch {batch_number}/{len(batches)} failed after retry."
                ) from last_error
            summaries.extend(payload["findings"])
            logger.info(
                "BATCHED_EVIDENCE batch=%d/%d completed findings=%d.",
                batch_number, len(batches), len(payload["findings"]),
            )

        # The synthesis prompt contains compact findings, not repeated source
        # passages. Include a global allow-list; _build_answer still validates
        # every citation against the original validated evidence package.
        allowed_ids = [item.chunk_id for item in items]
        synthesis_prompt = build_evidence_synthesis_prompt(
            original_query=processed_query.original_query,
            intent=str(getattr(processed_query.intent, "value", processed_query.intent)),
            findings=summaries,
            valid_chunk_ids=allowed_ids,
        )
        if self._prompt_exceeds_single_call_budget(synthesis_prompt):
            synthesis_prompt = self._compact_synthesis_prompt(
                processed_query=processed_query, summaries=summaries, allowed_ids=allowed_ids
            )
        final_payload = self._generate_payload(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=synthesis_prompt,
            response_schema=self._response_schema(),
            attempt_number=1,
        )
        answer = self._build_answer(
            processed_query=processed_query,
            validated_evidence=validated_evidence,
            payload=final_payload,
        )
        logger.info(
            "BATCHED_EVIDENCE synthesis completed: batches=%d findings=%d claims=%d citations=%d.",
            len(batches), len(summaries), len(answer.claims), len(answer.citations),
        )
        return answer

    @staticmethod
    def _evidence_batch_schema() -> Mapping[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["findings"],
            "properties": {
                "findings": {
                    "type": "array",
                    "maxItems": 12,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["text", "evidence_chunk_ids"],
                        "properties": {
                            "text": {"type": "string", "maxLength": 500},
                            "evidence_chunk_ids": {
                                "type": "array", "minItems": 1, "maxItems": 5,
                                "items": {"type": "string"},
                            },
                        },
                    },
                }
            },
        }

    @staticmethod
    def _validate_evidence_batch_payload(
        payload: Mapping[str, Any], allowed_ids: set[str]
    ) -> None:
        if not isinstance(payload, Mapping) or not isinstance(payload.get("findings"), list):
            raise AnswerOutputValidationError("Evidence batch must return a findings array.")
        for finding in payload["findings"]:
            if not isinstance(finding, Mapping) or not isinstance(finding.get("text"), str):
                raise AnswerOutputValidationError("Evidence batch contains an invalid finding.")
            ids = finding.get("evidence_chunk_ids")
            if not isinstance(ids, list) or not ids:
                raise AnswerOutputValidationError("Every batch finding must cite evidence IDs.")
            if any(chunk_id not in allowed_ids for chunk_id in ids):
                raise AnswerOutputValidationError("Evidence batch cited a chunk outside its input batch.")

    def _compact_synthesis_prompt(
        self, *, processed_query: ProcessedQuery, summaries: Sequence[Mapping[str, Any]],
        allowed_ids: Sequence[str],
    ) -> str:
        """Compact batch findings into bounded intermediate summaries."""
        compact = []
        for finding in summaries:
            compact.append({
                "text": str(finding.get("text", ""))[:360],
                "evidence_chunk_ids": list(finding.get("evidence_chunk_ids", ()))[:5],
            })
        return json.dumps({
            "task": "Synthesize these concise evidence findings into the answer to the original question.",
            "original_question": processed_query.original_query,
            "intent": getattr(processed_query.intent, "value", processed_query.intent),
            "findings": compact,
            "valid_evidence_chunk_ids": list(allowed_ids),
            "rules": [
                "Use only the supplied findings; do not introduce outside facts.",
                "Every material claim must cite IDs from the supporting finding.",
                "Preserve all financial values, units, companies and fiscal years exactly.",
                "State evidence limitations where relevant.",
            ],
        }, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _should_use_batched_discovery(processed_query: ProcessedQuery) -> bool:
        """Use staged generation only for explicit corpus-wide company questions."""
        query = str(processed_query.original_query or "").casefold()
        patterns = (
            r"\ball\s+(?:the\s+)?(?:\d+\s+)?(?:indexed\s+)?companies\b",
            r"\ball\s+companies\s+in\s+the\s+(?:indexed\s+)?(?:corpus|database)\b",
            r"\bacross\s+(?:all\s+)?(?:the\s+)?companies\b",
            r"\bevery\s+(?:indexed\s+)?company\b",
        )
        return any(re.search(pattern, query) for pattern in patterns)

    def _generate_batched_discovery_answer(
        self,
        *,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
    ) -> GeneratedAnswer:
        """
        Research the indexed company universe in three bounded batches,
        then synthesize the compact results into the normal answer contract.

        The original validated evidence package remains the citation authority.
        Batch outputs can reference only chunk IDs from their own input batch.
        """
        if self._company_registry is None:
            logger.warning(
                "Batched discovery requested without CompanyRegistry; "
                "falling back to ordinary answer generation."
            )
            return self._generate_standard_answer(
                processed_query, validated_evidence
            )

        tickers = sorted(
            str(t).strip().upper()
            for t in self._company_registry.tickers
            if str(t).strip()
        )
        if len(tickers) < 6:
            return self._generate_standard_answer(
                processed_query, validated_evidence
            )

        evidence_by_ticker: dict[str, list[Any]] = {ticker: [] for ticker in tickers}
        for item in validated_evidence.valid_evidence_items:
            ticker = str(
                getattr(item.chunk.metadata, "ticker", "") or ""
            ).strip().upper()
            if ticker in evidence_by_ticker:
                evidence_by_ticker[ticker].append(item)

        batches = [tickers[i:i + 5] for i in range(0, len(tickers), 5)]
        logger.info(
            "BATCHED_ENTITY_DISCOVERY started: companies=%d batches=%d batch_size=5.",
            len(tickers), len(batches),
        )

        summaries: list[dict[str, Any]] = []
        for batch_number, batch_tickers in enumerate(batches, start=1):
            batch_items = [
                item
                for ticker in batch_tickers
                for item in evidence_by_ticker[ticker]
            ]
            batch_prompt = self._build_company_batch_prompt(
                processed_query=processed_query,
                batch_number=batch_number,
                batch_tickers=batch_tickers,
                batch_items=batch_items,
            )
            batch_schema = self._company_batch_schema(batch_tickers)

            # Retry only the failed batch once; completed batches are retained.
            last_error: Exception | None = None
            batch_payload: Mapping[str, Any] | None = None
            for attempt in (1, 2):
                try:
                    batch_payload = self._client.generate_structured(
                        system_prompt=(
                            "You are a careful SEC 10-K research analyst. "
                            "Use only supplied filing evidence. Never infer "
                            "a growth driver from a revenue figure alone."
                        ),
                        user_prompt=batch_prompt,
                        response_schema=batch_schema,
                    )
                    self._validate_company_batch_payload(
                        batch_payload,
                        batch_tickers=batch_tickers,
                        allowed_ids_by_ticker={
                    ticker: {
                        item.chunk_id
                        for item in evidence_by_ticker[ticker]
                    }
                    for ticker in batch_tickers
                },
                    )
                    break
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "Company research batch %d/%d failed on attempt %d: %s",
                        batch_number, len(batches), attempt, exc,
                    )
            if batch_payload is None:
                raise AnswerGenerationError(
                    f"Company research batch {batch_number} failed after retry."
                ) from last_error

            summaries.extend(batch_payload["company_summaries"])
            logger.info(
                "BATCHED_ENTITY_DISCOVERY batch=%d/%d completed companies=%s.",
                batch_number, len(batches), batch_tickers,
            )

        final_prompt = self._build_synthesis_prompt(
            processed_query=processed_query,
            tickers=tickers,
            summaries=summaries,
            validated_evidence=validated_evidence,
        )
        final_payload = self._generate_payload(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=final_prompt,
            response_schema=self._response_schema(),
            attempt_number=1,
        )
        answer = self._build_answer(
            processed_query=processed_query,
            validated_evidence=validated_evidence,
            payload=final_payload,
        )
        logger.info(
            "BATCHED_ENTITY_DISCOVERY synthesis completed: summaries=%d claims=%d citations=%d.",
            len(summaries), len(answer.claims), len(answer.citations),
        )
        return answer

    @staticmethod
    def _company_batch_schema(batch_tickers: Sequence[str]) -> Mapping[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["company_summaries"],
            "properties": {
                "company_summaries": {
                    "type": "array",
                    "minItems": len(batch_tickers),
                    "maxItems": len(batch_tickers),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "ticker", "evidence_status", "summary",
                            "findings", "evidence_chunk_ids",
                        ],
                        "properties": {
                            "ticker": {"type": "string", "enum": list(batch_tickers)},
                            "evidence_status": {
                                "type": "string",
                                "enum": ["supported", "insufficient"],
                            },
                            "summary": {"type": "string", "maxLength": 700},
                            "findings": {
                                "type": "array",
                                "maxItems": 3,
                                "items": {
                                    "type": "string",
                                    "maxLength": 280,
                                },
                            },
                            "evidence_chunk_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                    },
                }
            },
        }

    @staticmethod
    def _validate_company_batch_payload(
        payload: Mapping[str, Any],
        *,
        batch_tickers: Sequence[str],
        allowed_ids_by_ticker: Mapping[str, set[str]],
    ) -> None:
        if not isinstance(payload, Mapping):
            raise AnswerOutputValidationError("Batch output must be an object.")
        rows = payload.get("company_summaries")
        if not isinstance(rows, list):
            raise AnswerOutputValidationError("Batch output is missing company_summaries.")
        by_ticker: dict[str, Mapping[str, Any]] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                raise AnswerOutputValidationError("Batch company summary must be an object.")
            ticker = str(row.get("ticker", "")).strip().upper()
            if ticker not in batch_tickers or ticker in by_ticker:
                raise AnswerOutputValidationError(
                    f"Unexpected or duplicate company summary ticker: {ticker!r}."
                )
            if row.get("evidence_status") not in {"supported", "insufficient"}:
                raise AnswerOutputValidationError(
                    f"Invalid evidence_status for {ticker}."
                )
            if not isinstance(row.get("summary"), str):
                raise AnswerOutputValidationError(f"Invalid summary for {ticker}.")
            ids = row.get("evidence_chunk_ids")
            if not isinstance(ids, list):
                raise AnswerOutputValidationError(f"Invalid evidence IDs for {ticker}.")
            for chunk_id in ids:
                if chunk_id not in allowed_ids_by_ticker.get(ticker, set()):
                    raise AnswerOutputValidationError(
                        f"Batch {ticker} cited an ID outside that company's evidence: {chunk_id!r}."
                    )
            by_ticker[ticker] = row
        missing = set(batch_tickers) - set(by_ticker)
        if missing:
            raise AnswerOutputValidationError(
                f"Batch omitted company summaries: {sorted(missing)}."
            )

    @staticmethod
    def _build_company_batch_prompt(
        *,
        processed_query: ProcessedQuery,
        batch_number: int,
        batch_tickers: Sequence[str],
        batch_items: Sequence[Any],
    ) -> str:
        evidence = []
        for item in batch_items:
            metadata = item.chunk.metadata
            evidence.append({
                "chunk_id": item.chunk_id,
                "ticker": str(getattr(metadata, "ticker", "") or "").upper(),
                "filing_year": getattr(metadata, "fiscal_year", None),
                "chunk_type": getattr(
                    getattr(metadata, "chunk_type", None),
                    "value",
                    getattr(metadata, "chunk_type", None),
                ),
                "content": str(item.chunk.content or "")[:2200],
            })
        request = {
            "task": "Analyze revenue growth drivers for the companies in this batch using only their supplied latest-indexed-filing evidence.",
            "original_question": processed_query.original_query,
            "batch_number": batch_number,
            "batch_tickers": list(batch_tickers),
            "latest_indexed_fiscal_years": {
                ticker: getattr(
                    getattr(processed_query, "metadata", None),
                    "fiscal_years",
                    None,
                )
                for ticker in batch_tickers
            },
            "evidence": evidence,
            "rules": [
                "Return exactly one summary for every ticker in batch_tickers, including companies with insufficient evidence.",
                "Only state a revenue growth driver when the supplied filing text explicitly supports a causal, contribution, segment, volume, pricing, mix, demand, acquisition, or foreign-exchange explanation.",
                "A financial table containing revenue alone is not evidence of a growth driver.",
                "Do not invent missing filing content, figures, comparisons, or causes.",
                "Use evidence_chunk_ids copied exactly from the evidence provided for that ticker.",
                "If evidence is absent or not explanatory, set evidence_status to insufficient and explain the limitation.",
                "Keep summaries concise; findings should each express one supported point.",
            ],
        }
        return json.dumps(request, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _build_synthesis_prompt(
        *,
        processed_query: ProcessedQuery,
        tickers: Sequence[str],
        summaries: Sequence[Mapping[str, Any]],
        validated_evidence: ValidatedEvidencePackage,
    ) -> str:
        latest_years: dict[str, int] = {}
        for item in validated_evidence.valid_evidence_items:
            metadata = item.chunk.metadata
            ticker = str(getattr(metadata, "ticker", "") or "").upper()
            year = getattr(metadata, "fiscal_year", None)
            if ticker and year is not None:
                latest_years[ticker] = max(latest_years.get(ticker, 0), int(year))
        allowed_ids = {
            item.chunk_id for item in validated_evidence.valid_evidence_items
        }
        compact_summaries = []
        for row in summaries:
            compact_summaries.append({
                "ticker": row["ticker"],
                "evidence_status": row["evidence_status"],
                "summary": row["summary"],
                "findings": row["findings"],
                "evidence_chunk_ids": row["evidence_chunk_ids"],
            })
        request = {
            "task": "Synthesize a comparative research answer across the full indexed company universe.",
            "original_question": processed_query.original_query,
            "expected_companies": list(tickers),
            "latest_indexed_fiscal_years": latest_years,
            "company_research_summaries": compact_summaries,
            "valid_evidence_chunk_ids": sorted(allowed_ids),
            "rules": [
                "Account for every expected company in answer_text, either with a supported finding or an explicit company-specific insufficient-evidence disclosure.",
                "Compare the economic nature of growth drivers; distinguish technology/cloud/advertising, financial services, healthcare, consumer staples/retail, automotive, and energy only where supported by the supplied summaries.",
                "Do not introduce facts or figures not present in the summaries and validated evidence.",
                "Every material claim must cite one or more exact valid evidence_chunk_ids from the summaries.",
                "Do not cite an evidence ID for a company unless that ID was supplied in that company's summary.",
                "A company marked insufficient must be disclosed as such; do not invent its drivers.",
                "Keep the synthesis concise and analytical, not 15 disconnected mini-reports.",
                "Set insufficient_evidence=true only if the overall evidence is insufficient to answer the question; partial company gaps must be explicitly disclosed.",
            ],
        }
        return json.dumps(request, ensure_ascii=False, separators=(",", ":"))

    def _build_user_prompt_with_size_fallback(
        self,
        *,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
    ) -> str:
        """Use the original prompt normally; compact only oversized requests.

        Compact mode preserves every selected evidence passage and its
        citation provenance. It removes only duplicated/internal metadata
        and the verbose validation report. Batched corpus discovery has a
        separate path and does not call this helper.
        """
        prompt_kwargs = {
            "expected_tickers": (
                tuple(sorted(self._company_registry.tickers))
                if self._company_registry is not None else ()
            ),
            "latest_fiscal_years": (
                self._company_registry.latest_fiscal_years
                if self._company_registry is not None else {}
            ),
        }
        full_prompt = build_user_prompt(
            processed_query,
            validated_evidence,
            **prompt_kwargs,
        )
        full_prompt = self._append_comparison_guidance(
            base_user_prompt=full_prompt,
            processed_query=processed_query,
            validated_evidence=validated_evidence,
        )
        if len(full_prompt) <= self._COMPACT_PROMPT_THRESHOLD_CHARS:
            logger.info(
                "ANSWER_PROMPT mode=full chars=%d threshold=%d.",
                len(full_prompt),
                self._COMPACT_PROMPT_THRESHOLD_CHARS,
            )
            return full_prompt

        compact_prompt = build_user_prompt(
            processed_query,
            validated_evidence,
            compact=True,
            **prompt_kwargs,
        )
        compact_prompt = self._append_comparison_guidance(
            base_user_prompt=compact_prompt,
            processed_query=processed_query,
            validated_evidence=validated_evidence,
        )
        logger.warning(
            "ANSWER_PROMPT mode=compact original_chars=%d compact_chars=%d "
            "evidence_items=%d evidence_content_preserved=true.",
            len(full_prompt),
            len(compact_prompt),
            len(validated_evidence.valid_evidence_items),
        )
        return compact_prompt

    def _build_compact_user_prompt(
        self,
        *,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
    ) -> str:
        """Build the compact single-call prompt without dropping evidence."""
        prompt_kwargs = {
            "expected_tickers": (
                tuple(sorted(self._company_registry.tickers))
                if self._company_registry is not None else ()
            ),
            "latest_fiscal_years": (
                self._company_registry.latest_fiscal_years
                if self._company_registry is not None else {}
            ),
        }
        prompt = build_user_prompt(
            processed_query,
            validated_evidence,
            compact=True,
            **prompt_kwargs,
        )
        return self._append_comparison_guidance(
            base_user_prompt=prompt,
            processed_query=processed_query,
            validated_evidence=validated_evidence,
        )

    def _generate_standard_answer(
        self,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
    ) -> GeneratedAnswer:
        """Run the original single-call path for non-discovery queries."""
        prompt = self._build_user_prompt_with_size_fallback(
            processed_query=processed_query,
            validated_evidence=validated_evidence,
        )
        first_payload = self._generate_payload(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            response_schema=self._response_schema(),
            attempt_number=1,
        )
        try:
            return self._build_answer(
                processed_query=processed_query,
                validated_evidence=validated_evidence,
                payload=first_payload,
            )
        except AnswerOutputValidationError as first_error:
            repair_prompt = self._build_repair_prompt(
                original_prompt=prompt,
                validation_error=first_error,
                invalid_payload=first_payload,
                validated_evidence=validated_evidence,
            )
            repaired = self._generate_payload(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=repair_prompt,
                response_schema=self._response_schema(),
                attempt_number=2,
            )
            return self._build_answer(
                processed_query=processed_query,
                validated_evidence=validated_evidence,
                payload=repaired,
            )

    def repair_citation_coverage(
        self,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
        previous_answer: GeneratedAnswer,
        citation_validation: CitationValidationResult,
    ) -> GeneratedAnswer:
        """
        Regenerate once when required citation coverage exists in the
        validated evidence but was omitted from the generated answer.

        Retrieval, reranking, context construction, and evidence
        validation are not repeated.
        """
        self._validate_inputs(
            processed_query,
            validated_evidence,
        )

        if citation_validation.is_valid:
            raise AnswerGenerationInputError(
                "Citation repair requires an invalid citation result."
            )

        if not validated_evidence.valid_evidence_items:
            raise AnswerGenerationInputError(
                "Citation repair requires validated evidence."
            )

        repair_prompt = self._build_citation_repair_prompt(
            processed_query=processed_query,
            validated_evidence=validated_evidence,
            previous_answer=previous_answer,
            citation_validation=citation_validation,
        )

        # Citation repair should add only missing coverage cells, not
        # regenerate a long narrative. Keep the constrained output compact.
        repair_schema = dict(self._response_schema())
        repair_properties = dict(repair_schema.get("properties", {}))

        answer_text_schema = dict(repair_properties.get("answer_text", {}))
        answer_text_schema["maxLength"] = 1500
        repair_properties["answer_text"] = answer_text_schema

        tickers = tuple(processed_query.metadata.tickers or ())
        years = tuple(processed_query.metadata.fiscal_years or ())
        missing_target_capacity = max(1, len(tickers)) * max(1, len(years))
        claim_capacity = min(
            10,
            max(4, min(missing_target_capacity, 8) + min(len(previous_answer.claims), 2)),
        )

        claims_schema = dict(repair_properties.get("claims", {}))
        claims_schema["maxItems"] = claim_capacity
        claim_item_schema = dict(claims_schema.get("items", {}))
        claim_item_properties = dict(claim_item_schema.get("properties", {}))
        claim_text_schema = dict(claim_item_properties.get("text", {}))
        claim_text_schema["maxLength"] = 300
        claim_item_properties["text"] = claim_text_schema
        evidence_ids_schema = dict(claim_item_properties.get("evidence_chunk_ids", {}))
        evidence_ids_schema["maxItems"] = 3
        claim_item_properties["evidence_chunk_ids"] = evidence_ids_schema
        claim_item_schema["properties"] = claim_item_properties
        claims_schema["items"] = claim_item_schema
        repair_properties["claims"] = claims_schema
        repair_schema["properties"] = repair_properties

        try:
            repaired_payload = self._generate_payload(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=repair_prompt,
                response_schema=repair_schema,
                attempt_number=1,
            )
        except AnswerGenerationError as exc:
            provider_error = str(exc.__cause__ or exc).casefold()
            token_exhaustion = (
                "max completion tokens" in provider_error
                or "completion tokens" in provider_error
                or "json_validate_failed" in provider_error
            )
            if not token_exhaustion:
                raise

            # One constrained retry for provider structured-output token caps.
            compact_schema = dict(repair_schema)
            compact_properties = dict(compact_schema.get("properties", {}))
            compact_answer = dict(compact_properties.get("answer_text", {}))
            compact_answer["maxLength"] = 900
            compact_properties["answer_text"] = compact_answer
            compact_claims = dict(compact_properties.get("claims", {}))
            compact_claims["maxItems"] = min(6, claim_capacity)
            compact_item = dict(compact_claims.get("items", {}))
            compact_item_properties = dict(compact_item.get("properties", {}))
            compact_text = dict(compact_item_properties.get("text", {}))
            compact_text["maxLength"] = 180
            compact_item_properties["text"] = compact_text
            compact_ids = dict(compact_item_properties.get("evidence_chunk_ids", {}))
            compact_ids["maxItems"] = 2
            compact_item_properties["evidence_chunk_ids"] = compact_ids
            compact_item["properties"] = compact_item_properties
            compact_claims["items"] = compact_item
            compact_properties["claims"] = compact_claims
            compact_schema["properties"] = compact_properties

            compact_payload = json.loads(repair_prompt)
            compact_payload["previous_answer"]["answer_text"] = (
                compact_payload["previous_answer"]["answer_text"][:900]
            )
            compact_payload["previous_answer"]["claims"] = (
                compact_payload["previous_answer"]["claims"][:6]
            )
            compact_prompt = json.dumps(
                compact_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            logger.warning(
                "Citation repair hit the provider completion-token cap; "
                "retrying once with a smaller structured response schema."
            )
            repaired_payload = self._generate_payload(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=compact_prompt,
                response_schema=compact_schema,
                attempt_number=1,
            )

        answer = self._build_answer(
            processed_query=processed_query,
            validated_evidence=validated_evidence,
            payload=repaired_payload,
        )

        logger.info(
            "Citation-coverage repair completed with %d claim(s) "
            "and %d citation(s).",
            len(answer.claims),
            len(answer.citations),
        )

        return answer

    def validate_financial_grounding(
        self,
        generated_answer: GeneratedAnswer,
        validated_evidence: ValidatedEvidencePackage,
    ) -> None:
        """Re-check every final claim's financial amounts against its citations.

        This is a separate publication gate. It intentionally runs after any
        citation-focused repair, even though structured generation also checks
        numeric precision while building the answer.
        """
        if not isinstance(generated_answer, GeneratedAnswer):
            raise AnswerGenerationInputError(
                "generated_answer must be a GeneratedAnswer instance."
            )
        if not isinstance(validated_evidence, ValidatedEvidencePackage):
            raise AnswerGenerationInputError(
                "validated_evidence must be a ValidatedEvidencePackage."
            )

        evidence_by_chunk = {
            item.chunk_id: item
            for item in validated_evidence.valid_evidence_items
        }
        citation_by_number = {
            citation.citation_number: citation
            for citation in generated_answer.citations
        }

        for claim in generated_answer.claims:
            cited_items = []
            for citation_number in claim.citation_numbers:
                citation = citation_by_number.get(citation_number)
                if citation is None:
                    continue
                evidence_item = evidence_by_chunk.get(citation.chunk_id)
                if evidence_item is not None:
                    cited_items.append(evidence_item)

            self._validate_claim_financial_amount_precision(
                claim_text=claim.text,
                cited_items=tuple(cited_items),
            )

        logger.info(
            "Final financial grounding validation passed for %d claim(s).",
            len(generated_answer.claims),
        )

    @staticmethod
    def _append_comparison_guidance(
        *,
        base_user_prompt: str,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
    ) -> str:
        """Add explicit year-by-year coverage instructions for financial comparisons.

        This changes generation guidance only. It does not create evidence,
        change citations, relax numeric grounding, or override downstream
        requirement-completeness validation.
        """
        years = tuple(
            sorted(
                {
                    int(year)
                    for year in (processed_query.metadata.fiscal_years or ())
                    if str(year).strip()
                }
            )
        )
        intent = getattr(processed_query.intent, "value", processed_query.intent)
        if len(years) < 2 or intent not in {
            "financial_performance",
            "revenue_and_growth",
        }:
            return base_user_prompt

        requested_tickers = tuple(
            sorted(
                {
                    str(ticker).strip().upper()
                    for ticker in (processed_query.metadata.tickers or ())
                    if str(ticker).strip()
                }
            )
        )

        evidence_map: list[dict[str, Any]] = []
        requested_year_set = set(years)
        for item in validated_evidence.valid_evidence_items:
            metadata = item.chunk.metadata
            coverage_years = sorted(
                int(year)
                for year in evidence_coverage_years(item)
                if int(year) in requested_year_set
            )
            ticker = str(getattr(metadata, "ticker", "") or "").strip().upper()
            if not coverage_years or (
                requested_tickers and ticker not in requested_tickers
            ):
                continue

            evidence_map.append(
                {
                    "evidence_chunk_id": item.chunk_id,
                    "ticker": ticker,
                    "filing_year": getattr(metadata, "fiscal_year", None),
                    "coverage_years": coverage_years,
                    "chunk_type": getattr(
                        getattr(metadata, "chunk_type", None),
                        "value",
                        getattr(metadata, "chunk_type", None),
                    ),
                    "content_excerpt": str(item.chunk.content or "")[:1200],
                }
            )

        guidance = {
            "additional_comparative_answer_instructions": {
                "requested_fiscal_years": list(years),
                "requested_tickers": list(requested_tickers),
                "available_year_specific_evidence": evidence_map,
                "rules": [
                    (
                        "For every requested company and fiscal year for which "
                        "validated evidence is available, explicitly report the "
                        "requested financial metric and its value for that year."
                    ),
                    (
                        "For a year-over-year increase, decrease, change, or "
                        "difference question, state both the earlier-year and "
                        "later-year input values before stating the result."
                    ),
                    (
                        "Show the arithmetic for a requested absolute change. "
                        "Use only input values and units explicitly supported by "
                        "the supplied evidence. Do not invent or estimate inputs."
                    ),
                    (
                        "If the filing evidence gives values in different units, "
                        "convert only when the scale is explicit; state the "
                        "resulting unit and preserve the source precision."
                    ),
                    (
                        "If an input for a requested company-year is unavailable "
                        "in validated evidence, disclose that gap instead of "
                        "substituting a comparative-year value from another filing."
                    ),
                    (
                        "Cite each company-year input and the resulting "
                        "calculation with the exact evidence_chunk_id or IDs "
                        "that support it."
                    ),
                    (
                        "Keep answer_text and claims consistent. The claims must "
                        "cover the same year-specific values and calculation "
                        "reported in answer_text."
                    ),
                    (
                        "Do not omit a supported year merely because the final "
                        "change amount is already stated in narrative evidence."
                    ),
                ],
            }
        }

        logger.info(
            "Added year-by-year comparative guidance for tickers=%s, years=%s, "
            "with %d matching evidence item(s).",
            requested_tickers,
            years,
            len(evidence_map),
        )
        return (
            base_user_prompt
            + "\\n\\n"
            + json.dumps(
                guidance,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )

    def _generate_payload(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
        attempt_number: int,
    ) -> Mapping[str, Any]:
        """
        Execute one provider call and return its structured payload.

        Provider failures such as HTTP 413 or HTTP 429 are not repaired
        here. They are propagated to the evaluation runner so existing
        provider retry and request-size classification remains active.
        """
        if (
            attempt_number < 1
            or attempt_number > _MAX_GENERATION_ATTEMPTS
        ):
            raise AnswerGenerationInputError(
                "attempt_number is outside the configured "
                "generation-attempt range."
            )

        try:
            payload = self._client.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_schema=response_schema,
            )

        except Exception as exc:
            logger.exception(
                "Structured answer generation failed on attempt %d.",
                attempt_number,
            )

            raise AnswerGenerationError(
                "Failed to generate an evidence-grounded answer "
                f"on attempt {attempt_number}."
            ) from exc

        if not isinstance(
            payload,
            Mapping,
        ):
            raise AnswerOutputValidationError(
                "Structured LLM output must be a mapping."
            )

        return payload

    @staticmethod
    def _build_citation_repair_prompt(
        *,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
        previous_answer: GeneratedAnswer,
        citation_validation: CitationValidationResult,
    ) -> str:
        """
        Build one compact, focused repair prompt for citation omissions.

        The repair prompt identifies exact available evidence for omitted
        company, fiscal-year, and multi-metric coverage. Retrieval,
        reranking, context selection, and evidence validation are not
        repeated.
        """
        validation_errors = [
            {
                "code": issue.code.value,
                "message": issue.message,
            }
            for issue in citation_validation.errors
        ]

        previous_claims = [
            {
                "claim_number": claim.claim_number,
                "text": claim.text,
                "citation_numbers": list(
                    claim.citation_numbers
                ),
            }
            for claim in previous_answer.claims
        ]

        previous_citations = [
            {
                "citation_number": citation.citation_number,
                "evidence_chunk_id": citation.chunk_id,
                "ticker": citation.ticker,
                "fiscal_year": citation.fiscal_year,
            }
            for citation in previous_answer.citations
        ]

        # --------------------------------------------------------------
        # Compact metadata for all valid evidence.
        #
        # Full content is not repeated for every evidence item because
        # doing so previously caused Groq JSON completion exhaustion.
        # --------------------------------------------------------------
        evidence_entries: list[dict[str, Any]] = []

        for item in (
            validated_evidence
            .valid_evidence_items
        ):
            evidence_entries.append(
                {
                    "evidence_chunk_id": item.chunk_id,
                    "ticker": (
                        item.chunk.metadata.ticker
                    ),
                    "filing_year": (
                        item.chunk.metadata.fiscal_year
                    ),
                    "coverage_years": sorted(
                        evidence_coverage_years(
                            item
                        )
                    ),
                    "chunk_type": (
                        item.chunk
                        .metadata
                        .chunk_type
                        .value
                    ),
                }
            )

        # --------------------------------------------------------------
        # Missing company coverage. Keep this separate from year and metric
        # coverage: a ticker can be absent even when its year appears elsewhere.
        # Include the actual evidence IDs and short excerpts so repair can cite
        # the missing company without guessing from metadata alone.
        # --------------------------------------------------------------
        requested_tickers = {
            str(value).strip().upper()
            for value in (processed_query.metadata.tickers or ())
            if str(value).strip()
        }
        cited_tickers = {
            str(citation.ticker).strip().upper()
            for citation in previous_answer.citations
            if citation.ticker
        }
        missing_tickers = requested_tickers - cited_tickers

        # Company coverage must be checked per requested ticker-year cell.
        # A citation for one year cannot stand in for another year.
        cited_chunk_ids = {citation.chunk_id for citation in previous_answer.citations}
        cited_company_years: set[tuple[str, int]] = set()
        for item in validated_evidence.valid_evidence_items:
            if item.chunk_id not in cited_chunk_ids:
                continue
            item_ticker = str(item.chunk.metadata.ticker or "").strip().upper()
            if item_ticker:
                cited_company_years.update(
                    (item_ticker, int(year)) for year in evidence_coverage_years(item)
                )

        requested_years_for_company = {
            int(value) for value in (processed_query.metadata.fiscal_years or ())
        }
        missing_company_years = sorted(
            (ticker, year)
            for ticker in requested_tickers
            for year in requested_years_for_company
            if (ticker, year) not in cited_company_years
        )
        required_company_year_evidence: list[dict[str, Any]] = []
        for ticker, fiscal_year in missing_company_years:
            candidates = []
            for item in validated_evidence.valid_evidence_items:
                item_ticker = str(item.chunk.metadata.ticker or "").strip().upper()
                if item_ticker != ticker or fiscal_year not in evidence_coverage_years(item):
                    continue
                score = float(item.rerank_score) if item.rerank_score is not None else 0.0
                candidates.append((-score, int(item.context_position), item))
            candidates.sort(key=lambda row: (row[0], row[1], row[2].chunk_id))
            required_company_year_evidence.append({
                "ticker": ticker,
                "fiscal_year": fiscal_year,
                "eligible_evidence": [
                    {
                        "evidence_chunk_id": item.chunk_id,
                        "ticker": ticker,
                        "coverage_years": sorted(int(y) for y in evidence_coverage_years(item)),
                        "content_excerpt": str(item.chunk.content or "")[:450],
                    }
                    for _, _, item in candidates[:2]
                ],
            })

        required_company_evidence: dict[str, list[dict[str, Any]]] = {}
        for ticker in sorted(missing_tickers):
            candidates = []
            for item in validated_evidence.valid_evidence_items:
                item_ticker = str(item.chunk.metadata.ticker or "").strip().upper()
                if item_ticker != ticker:
                    continue
                coverage_years = {int(value) for value in evidence_coverage_years(item)}
                if requested_years_for_company and not (coverage_years & requested_years_for_company):
                    continue
                rerank_score = float(item.rerank_score) if item.rerank_score is not None else 0.0
                candidates.append((
                    -rerank_score,
                    int(item.context_position),
                    item,
                    coverage_years,
                ))

            candidates.sort(key=lambda row: (row[0], row[1], row[2].chunk_id))
            required_company_evidence[ticker] = [
                {
                    "evidence_chunk_id": item.chunk_id,
                    "ticker": ticker,
                    "filing_year": item.chunk.metadata.fiscal_year,
                    "coverage_years": sorted(coverage_years),
                    "chunk_type": item.chunk.metadata.chunk_type.value,
                    "content_excerpt": str(item.chunk.content or "")[:450],
                }
                for _, _, item, coverage_years in candidates[:2]
            ]

        # --------------------------------------------------------------
        # Missing fiscal-year coverage.
        # --------------------------------------------------------------
        missing_years: set[int] = set()

        for issue in citation_validation.errors:
            if (
                issue.code
                != CitationIssueCode
                .MISSING_FISCAL_YEAR_COVERAGE
            ):
                continue

            for item in (
                validated_evidence
                .valid_evidence_items
            ):
                for year in evidence_coverage_years(
                    item
                ):
                    if str(year) in issue.message:
                        missing_years.add(
                            int(year)
                        )

        required_year_evidence: dict[
            str,
            list[dict[str, Any]],
        ] = {}

        for year in sorted(missing_years):
            year_candidates: list[
                dict[str, Any]
            ] = []

            for item in (
                validated_evidence
                .valid_evidence_items
            ):
                coverage_years = {
                    int(value)
                    for value in evidence_coverage_years(
                        item
                    )
                }

                if year not in coverage_years:
                    continue

                # Prefer direct structured financial evidence for year
                # repair. Other valid evidence remains available through
                # available_evidence_metadata.
                if (
                    item.chunk.metadata.chunk_type
                    != ChunkType.FINANCIAL
                ):
                    continue

                year_candidates.append(
                    {
                        "evidence_chunk_id": (
                            item.chunk_id
                        ),
                        "ticker": (
                            item.chunk.metadata.ticker
                        ),
                        "filing_year": (
                            item.chunk.metadata.fiscal_year
                        ),
                        "coverage_years": sorted(
                            coverage_years
                        ),
                        "content_excerpt": (
                            item.chunk.content[:500]
                        ),
                    }
                )

            required_year_evidence[
                str(year)
            ] = year_candidates[:2]

        # --------------------------------------------------------------
        # Missing metric coverage.
        # --------------------------------------------------------------
        requested_metrics = requested_metric_families(
            processed_query.search_query
        )

        missing_metric_targets: set[
            tuple[str, int, str]
        ] = set()

        for issue in citation_validation.errors:
            if (
                issue.code
                != CitationIssueCode
                .MISSING_METRIC_COVERAGE
            ):
                continue

            message = issue.message

            for item in (
                validated_evidence
                .valid_evidence_items
            ):
                ticker = str(
                    item.chunk.metadata.ticker
                ).strip().upper()

                if ticker not in message:
                    continue

                coverage_years = {
                    int(year)
                    for year in evidence_coverage_years(
                        item
                    )
                }

                for metric_family in requested_metrics:
                    if metric_family not in message:
                        continue

                    for fiscal_year in coverage_years:
                        if (
                            str(fiscal_year)
                            not in message
                        ):
                            continue

                        missing_metric_targets.add(
                            (
                                ticker,
                                fiscal_year,
                                metric_family,
                            )
                        )

        required_metric_evidence: list[
            dict[str, Any]
        ] = []

        for (
            ticker,
            fiscal_year,
            metric_family,
        ) in sorted(missing_metric_targets):
            eligible_items: list[
                tuple[
                    float,
                    float,
                    int,
                    Any,
                ]
            ] = []

            for item in (
                validated_evidence
                .valid_evidence_items
            ):
                item_ticker = str(
                    item.chunk.metadata.ticker
                ).strip().upper()

                if item_ticker != ticker:
                    continue

                coverage_years = {
                    int(year)
                    for year in evidence_coverage_years(
                        item
                    )
                }

                if fiscal_year not in coverage_years:
                    continue

                candidate_text = " ".join(
                    value
                    for value in (
                        item.chunk.title,
                        item.chunk.content,
                    )
                    if value
                )

                metric_score = metric_family_match(
                    metric_family,
                    candidate_text,
                )

                # Exact structured evidence is 1.00.
                # Exact unstructured evidence is 0.90.
                if metric_score < 0.90:
                    continue

                rerank_score = (
                    float(item.rerank_score)
                    if item.rerank_score
                    is not None
                    else 0.0
                )

                context_position = int(
                    item.context_position
                )

                eligible_items.append(
                    (
                        metric_score,
                        rerank_score,
                        context_position,
                        item,
                    )
                )

            if not eligible_items:
                continue

            _, _, _, winner = min(
                eligible_items,
                key=lambda candidate: (
                    -candidate[0],
                    -candidate[1],
                    candidate[2],
                    candidate[3].chunk_id,
                ),
            )

            required_metric_evidence.append(
                {
                    "ticker": ticker,
                    "fiscal_year": fiscal_year,
                    "metric": metric_family,
                    "required_evidence_chunk_id": (
                        winner.chunk_id
                    ),
                    "content_excerpt": (
                        winner.chunk.content[:500]
                    ),
                }
            )

        required_evidence_ids = set(cited_chunk_ids)
        for cell in required_company_year_evidence:
            for entry in cell["eligible_evidence"]:
                required_evidence_ids.add(entry["evidence_chunk_id"])
        for entries in required_company_evidence.values():
            for entry in entries:
                required_evidence_ids.add(entry["evidence_chunk_id"])
        for entries in required_year_evidence.values():
            for entry in entries:
                required_evidence_ids.add(entry["evidence_chunk_id"])
        for entry in required_metric_evidence:
            required_evidence_ids.add(entry["required_evidence_chunk_id"])
        evidence_entries = [
            entry for entry in evidence_entries
            if entry["evidence_chunk_id"] in required_evidence_ids
        ]

        payload = {
            "task": (
                "Return a complete replacement structured answer that "
                "corrects the citation-validation errors. Do not return "
                "an explanation, patch, or commentary."
            ),
            "original_query": (
                processed_query.original_query
            ),
            "citation_validation_errors": (
                validation_errors
            ),
            "required_missing_company_coverage": {
                "tickers": sorted(missing_tickers),
                "eligible_evidence": required_company_evidence,
            },
            "required_missing_company_year_coverage": required_company_year_evidence,
            "required_missing_year_coverage": {
                "years": sorted(
                    missing_years
                ),
                "eligible_evidence": (
                    required_year_evidence
                ),
            },
            "required_missing_metric_coverage": (
                required_metric_evidence
            ),
            "previous_answer": {
                "answer_text": (
                    previous_answer.answer_text
                ),
                "grounding_status": (
                    previous_answer
                    .grounding_status
                    .value
                ),
                "insufficient_evidence": (
                    previous_answer
                    .insufficient_evidence
                ),
                "claims": previous_claims,
                "citations": previous_citations,
            },
            "available_evidence_metadata": (
                evidence_entries
            ),
            "repair_rules": [
                (
                    "Return exactly one valid JSON object matching "
                    "the supplied response schema."
                ),
                (
                    "Return the complete replacement answer, not an "
                    "explanation of the repair."
                ),
                (
                    "Correct every error listed in "
                    "citation_validation_errors."
                ),
                (
                    "For every ticker listed in "
                    "required_missing_company_coverage.tickers, include "
                    "at least one supported factual claim about that "
                    "company and cite an exact evidence_chunk_id from "
                    "required_missing_company_coverage.eligible_evidence "
                    "for that ticker. If the eligible list is empty, "
                    "state that the available evidence is insufficient."
                ),
                (
                    "For every entry in required_missing_company_year_coverage, "
                    "include a supported claim for that exact ticker and fiscal "
                    "year, citing an exact evidence_chunk_id from its "
                    "eligible_evidence list. If that list is empty, state that the evidence is "
                    "insufficient for that company-year cell."
                ),
                (
                    "For every fiscal year listed in "
                    "required_missing_year_coverage.years, at least "
                    "one supported factual claim must cite an exact "
                    "evidence_chunk_id from the eligible_evidence list "
                    "for that year."
                ),
                (
                    "For every entry in "
                    "required_missing_metric_coverage, include a "
                    "supported factual claim for the listed ticker, "
                    "fiscal year, and metric."
                ),
                (
                    "Each repaired metric claim must cite the exact "
                    "required_evidence_chunk_id listed for that metric."
                ),
                (
                    "Do not use evidence for one financial metric to "
                    "support a different financial metric."
                ),
                (
                    "Use only complete evidence_chunk_ids present in "
                    "available_evidence_metadata."
                ),
                (
                    "Copy every evidence_chunk_id exactly and "
                    "character-for-character."
                ),
                (
                    "Never shorten, truncate, reconstruct, normalize, "
                    "modify, or invent an evidence_chunk_id."
                ),
                (
                    "Every material factual claim must cite at least "
                    "one supporting evidence_chunk_id."
                ),
                (
                    "If required evidence does not support a value "
                    "from the previous answer, remove or qualify that "
                    "value rather than attaching a false citation."
                ),
                (
                    "Do not cite evidence solely to satisfy coverage. "
                    "Every citation must support its associated claim."
                ),
                (
                    "The repair is invalid if it repeats the previous "
                    "citation set while omitting a required year or "
                    "required metric evidence_chunk_id."
                ),
                (
                    "Do not fabricate an unavailable company, year, "
                    "metric, value, or comparison."
                ),
                (
                    "Preserve correct supported claims from the "
                    "previous answer where possible."
                ),
                (
                    "Keep the replacement answer concise. Use only the "
                    "claims needed to answer the query and satisfy the "
                    "listed company, year, and metric coverage targets; "
                    "do not exceed the response schema limits."
                ),
            ],
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _build_repair_prompt(
        *,
        original_prompt: str,
        validation_error: AnswerOutputValidationError,
        invalid_payload: Mapping[str, Any],
        validated_evidence: ValidatedEvidencePackage,
    ) -> str:
        """
        Build one compact repair prompt for invalid structured output.

        The repair attempt receives the same query and validated
        evidence. It is also given the exact local validation error and
        a complete allow-list of valid evidence chunk IDs.
        """
        valid_chunk_ids = [
            item.chunk_id
            for item in (
                validated_evidence
                .valid_evidence_items
            )
        ]

        repair_payload = {
            "task": (
                "Regenerate the complete structured answer "
                "using only the supplied validated evidence."
            ),
            "validation_error": str(validation_error),
            "valid_evidence_chunk_ids": valid_chunk_ids,
            "original_generation_request": original_prompt,
            "repair_rules": [
                "Return one valid JSON object.",
                "Follow the supplied response schema.",
                "Use only exact evidence_chunk_ids.",
                "Every factual claim must cite supporting evidence.",
                "Preserve supported company and fiscal-year coverage.",
                "Copy billion-denominated financial values exactly from cited structured financial evidence.",
                "Do not add decimal places or use remembered figures. Any stated change must be the exact difference of cited values.",
                "Do not invent unavailable facts.",
            ],
        }

        return json.dumps(
            repair_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _validate_inputs(
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
    ) -> None:
        """
        Validate input types, consistency, and SEC Form 10-K scope.
        """
        if not isinstance(
            processed_query,
            ProcessedQuery,
        ):
            raise AnswerGenerationInputError(
                "processed_query must be a ProcessedQuery instance."
            )

        if not isinstance(
            validated_evidence,
            ValidatedEvidencePackage,
        ):
            raise AnswerGenerationInputError(
                "validated_evidence must be a "
                "ValidatedEvidencePackage."
            )

        if (
            processed_query
            .metadata
            .filing_type
            != FilingType.TEN_K
        ):
            raise AnswerGenerationInputError(
                "AnswerGenerator supports SEC 10-K queries only."
            )

        context = validated_evidence.context

        if context.filing_type != FilingType.TEN_K:
            raise AnswerGenerationInputError(
                "Validated evidence must preserve SEC 10-K scope."
            )

        if (
            context.original_query
            != processed_query.original_query
        ):
            raise AnswerGenerationInputError(
                "ProcessedQuery does not match the validated "
                "evidence context."
            )

        if context.intent != processed_query.intent:
            raise AnswerGenerationInputError(
                "Query intent does not match the validated "
                "evidence context."
            )

    def _build_answer(
        self,
        *,
        processed_query: ProcessedQuery,
        validated_evidence: ValidatedEvidencePackage,
        payload: Mapping[str, Any],
    ) -> GeneratedAnswer:
        """
        Validate the LLM payload and derive trusted citation metadata.
        """
        if not isinstance(
            payload,
            Mapping,
        ):
            raise AnswerOutputValidationError(
                "Structured LLM output must be a mapping."
            )

        answer_text = payload.get(
            "answer_text"
        )

        if (
            not isinstance(answer_text, str)
            or not answer_text.strip()
        ):
            raise AnswerOutputValidationError(
                "answer_text must be non-empty."
            )

        stripped_answer = answer_text.strip()

        if (
            stripped_answer.endswith(":")
            and len(
                stripped_answer.split()
            ) < 40
        ):
            raise AnswerOutputValidationError(
                "answer_text appears incomplete."
            )

        insufficient = payload.get(
            "insufficient_evidence"
        )

        if not isinstance(
            insufficient,
            bool,
        ):
            raise AnswerOutputValidationError(
                "insufficient_evidence must be boolean."
            )

        try:
            status = GroundingStatus(
                payload.get(
                    "grounding_status"
                )
            )

        except (
            TypeError,
            ValueError,
        ) as exc:
            raise AnswerOutputValidationError(
                "grounding_status is invalid."
            ) from exc

        if (
            insufficient
            and status
            != GroundingStatus.INSUFFICIENT_EVIDENCE
        ):
            raise AnswerOutputValidationError(
                "insufficient_evidence=true requires "
                "grounding_status='insufficient_evidence'."
            )

        if (
            not insufficient
            and status
            == GroundingStatus.INSUFFICIENT_EVIDENCE
        ):
            raise AnswerOutputValidationError(
                "grounding_status='insufficient_evidence' requires "
                "insufficient_evidence=true."
            )

        evidence_by_chunk = {
            item.chunk_id: item
            for item in (
                validated_evidence
                .valid_evidence_items
            )
        }

        claims_payload = self._require_sequence(
            payload.get(
                "claims"
            ),
            "claims",
        )

        claim_drafts: list[
            tuple[
                int,
                str,
                tuple[str, ...],
            ]
        ] = []

        cited_chunk_ids: list[str] = []

        for claim_number, raw_claim in enumerate(
            claims_payload,
            start=1,
        ):
            if not isinstance(
                raw_claim,
                Mapping,
            ):
                raise AnswerOutputValidationError(
                    "Every claim must be an object."
                )

            text = raw_claim.get(
                "text"
            )

            if (
                not isinstance(text, str)
                or not text.strip()
            ):
                raise AnswerOutputValidationError(
                    "Every claim text must be non-empty."
                )

            chunk_ids = self._require_sequence(
                raw_claim.get(
                    "evidence_chunk_ids"
                ),
                "evidence_chunk_ids",
            )

            if not chunk_ids:
                raise AnswerOutputValidationError(
                    "Every material claim must cite validated "
                    "evidence."
                )

            normalized_ids: list[str] = []

            for value in chunk_ids:
                if (
                    not isinstance(value, str)
                    or not value.strip()
                ):
                    raise AnswerOutputValidationError(
                        "Claim chunk IDs must be non-empty strings."
                    )

                chunk_id = value.strip()

                if chunk_id not in evidence_by_chunk:
                    raise AnswerOutputValidationError(
                        "Claim references unknown chunk_id "
                        f"'{chunk_id}'. Valid chunk IDs must be "
                        "copied exactly and completely."
                    )

                if chunk_id not in normalized_ids:
                    normalized_ids.append(
                        chunk_id
                    )

                if chunk_id not in cited_chunk_ids:
                    cited_chunk_ids.append(
                        chunk_id
                    )

            claim_text = text.strip()
            linked_items = tuple(evidence_by_chunk[chunk_id] for chunk_id in normalized_ids)
            self._validate_claim_financial_amount_precision(
                claim_text=claim_text,
                cited_items=linked_items,
            )

            claim_drafts.append(
                (
                    claim_number,
                    claim_text,
                    tuple(
                        normalized_ids
                    ),
                )
            )

        if (
            insufficient
            and claim_drafts
        ):
            raise AnswerOutputValidationError(
                "An insufficient-evidence answer must not contain "
                "factual claims."
            )

        if (
            not insufficient
            and not claim_drafts
        ):
            raise AnswerOutputValidationError(
                "A grounded answer must contain at least one "
                "cited claim."
            )

        # Validate the user-visible prose independently of the structured
        # claims so an unsupported number cannot be hidden in answer_text.
        answer_evidence = tuple(
            evidence_by_chunk[chunk_id]
            for chunk_id in cited_chunk_ids
        )
        self._validate_claim_financial_amount_precision(
            claim_text=answer_text.strip(),
            cited_items=answer_evidence,
        )

        citations = self._build_citations(
            cited_chunk_ids,
            evidence_by_chunk,
        )

        citation_number_by_chunk = {
            citation.chunk_id: (
                citation.citation_number
            )
            for citation in citations
        }

        numbered_claims = tuple(
            AnswerClaim(
                claim_number=claim_number,
                text=claim_text,
                citation_numbers=tuple(
                    citation_number_by_chunk[
                        chunk_id
                    ]
                    for chunk_id in chunk_ids
                ),
            )
            for (
                claim_number,
                claim_text,
                chunk_ids,
            ) in claim_drafts
        )

        return GeneratedAnswer(
            original_query=(
                processed_query
                .original_query
            ),
            answer_text=(
                answer_text.strip()
            ),
            intent=(
                processed_query.intent
            ),
            grounding_status=status,
            insufficient_evidence=(
                insufficient
            ),
            claims=numbered_claims,
            citations=tuple(
                citations
            ),
        )

    def _validate_claim_financial_amount_precision(
        self,
        *,
        claim_text: str,
        cited_items: Sequence[Any],
    ) -> None:
        """Validate amounts from deterministic facts in the cited SEC evidence.

        Narrative disclosures and scaled table values are supported. An LLM
        verifier is deliberately not allowed to authorize financial numbers.
        """
        self._validate_financial_amount_precision(
            claim_text=claim_text,
            cited_items=cited_items,
        )

    @staticmethod
    def _validate_financial_amount_precision(
        *,
        claim_text: str,
        cited_items: Sequence[Any],
        additional_supported_values: Sequence[Decimal] = (),
    ) -> None:
        """Check every stated amount against facts extracted from its citations.

        Values are normalized to billions. Derived changes are permitted only
        when the cited evidence supports the same ticker/metric across years.
        Model-proposed values are ignored.
        """
        del additional_supported_values
        answer_amounts = normalize_claim_amounts(claim_text)
        if not answer_amounts:
            return

        allowed_values = supported_claim_amounts(
            claim_text=claim_text,
            cited_items=cited_items,
        )
        for amount in answer_amounts:
            if amount not in allowed_values:
                logger.warning(
                    "Rejected unsupported financial amount %s (billions). "
                    "Claim=%r cited_chunks=%s",
                    amount,
                    claim_text,
                    [getattr(item, "chunk_id", None) for item in cited_items],
                )
                raise AnswerOutputValidationError(
                    f"Unsupported financial amount/precision '{amount}' in claim. "
                    "The amount must be present in cited evidence, or be a "
                    "difference between values for the same company and metric "
                    "across distinct fiscal years."
                )
    @staticmethod
    def _build_citations(
        cited_chunk_ids: list[str],
        evidence_by_chunk: Mapping[str, Any],
    ) -> list[AnswerCitation]:
        """
        Build trusted citations in valid-evidence order.
        """
        citation_ids = set(
            cited_chunk_ids
        )

        ordered_items = [
            item
            for item in (
                evidence_by_chunk
                .values()
            )
            if item.chunk_id in citation_ids
        ]

        citations: list[
            AnswerCitation
        ] = []

        for number, item in enumerate(
            ordered_items,
            start=1,
        ):
            metadata = item.chunk.metadata
            provenance = item.chunk.provenance

            citations.append(
                AnswerCitation(
                    citation_number=number,
                    chunk_id=item.chunk_id,
                    embedding_id=item.embedding_id,
                    ticker=metadata.ticker,
                    fiscal_year=(
                        metadata.fiscal_year
                    ),
                    filing_type=(
                        metadata.filing_type
                    ),
                    source_file=(
                        provenance.source_file
                    ),
                    page_number=(
                        provenance.page_number
                    ),
                    section=(
                        provenance.section
                    ),
                    subsection=(
                        provenance.subsection
                    ),
                )
            )

        return citations

    @staticmethod
    def _require_sequence(
        value: object,
        name: str,
    ) -> Sequence[object]:
        """
        Require a non-string structured-output array.
        """
        if (
            isinstance(
                value,
                (
                    str,
                    bytes,
                ),
            )
            or not isinstance(
                value,
                Sequence,
            )
        ):
            raise AnswerOutputValidationError(
                f"{name} must be an array."
            )

        return value

    @staticmethod
    def _insufficient_answer(
        processed_query: ProcessedQuery,
    ) -> GeneratedAnswer:
        """
        Return a deterministic answer when valid evidence is empty.
        """
        return GeneratedAnswer(
            original_query=(
                processed_query
                .original_query
            ),
            answer_text=(
                _INSUFFICIENT_TEXT
            ),
            intent=(
                processed_query.intent
            ),
            grounding_status=(
                GroundingStatus
                .INSUFFICIENT_EVIDENCE
            ),
            insufficient_evidence=True,
            claims=(),
            citations=(),
        )

    @staticmethod
    def _response_schema() -> Mapping[str, Any]:
        """
        Return the provider-neutral structured response contract.
        """
        return {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "answer_text",
                "grounding_status",
                "insufficient_evidence",
                "claims",
            ],
            "properties": {
                "answer_text": {
                    "type": "string",
                    "minLength": 1,
                },
                "grounding_status": {
                    "type": "string",
                    "enum": [
                        status.value
                        for status in GroundingStatus
                    ],
                },
                "insufficient_evidence": {
                    "type": "boolean",
                },
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "text",
                            "evidence_chunk_ids",
                        ],
                        "properties": {
                            "text": {
                                "type": "string",
                                "minLength": 1,
                            },
                            "evidence_chunk_ids": {
                                "type": "array",
                                "minItems": 1,
                                "items": {
                                    "type": "string",
                                    "minLength": 1,
                                },
                            },
                        },
                    },
                },
            },
        }