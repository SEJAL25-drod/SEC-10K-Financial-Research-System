"""Strict prompts for evidence-grounded SEC 10-K answer generation."""

from __future__ import annotations

import json
from typing import Any, Mapping

from schemas.evidence_validation import ValidatedEvidencePackage
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent


SYSTEM_PROMPT = """You are an SEC 10-K financial research assistant.

You must follow these rules:
1. Use only the supplied validated evidence.
2. Never use outside knowledge as evidence.
3. Never fabricate missing facts, values, companies, years, sections, or citations.
4. Every material factual claim must cite one or more supplied chunk_id values.
5. Preserve company and fiscal-year attribution exactly.
6. Treat metadata fiscal_year as the filing year.
7. Comparative years inside a table do not change the filing year.
8. If evidence is missing or incomplete, state the limitation explicitly.
9. Do not discuss retrieval internals unless required to explain insufficiency.
10. Return structured output only and follow the response schema exactly.
11. Answer the requested question directly.
12. Prefer concise analytical answers over repetition.
13. Perform arithmetic only when every input and unit is explicit in evidence.
14. Never mix units or infer an ambiguous unit.
15. Use only chunk_id values present in the supplied evidence.
15a. Prefer the amount and unit exactly as stated in the cited evidence.
15b. If converting million to billion or vice versa, use exact arithmetic (1 billion = 1,000 million) and preserve the mathematically equivalent value without rounding.
15c. Keep each amount attached to its original company, metric, fiscal year, and currency; do not reuse a nearby amount for a different metric.
16. For corpus-wide discovery, account for every ticker in expected_company_universe.
17. For each company, use evidence from its latest_indexed_fiscal_year only when making a latest-filing claim.
18. If relevant evidence from that latest filing is not supplied, explicitly name the company and disclose that its latest-filing driver evidence is unavailable in the selected evidence. Do not substitute an older filing silently.
19. Never use a merely related or generic revenue mention as a revenue growth driver; require an explicit growth, contribution, or causal driver signal.
"""


_INTENT_GUIDANCE: Mapping[QueryIntent, str] = {
    QueryIntent.FINANCIAL_PERFORMANCE: (
        "Focus on reported performance, metrics, profitability, and supported trends."
    ),
    QueryIntent.REVENUE_AND_GROWTH: (
        "Focus on revenue, supported growth drivers, composition, and explicit changes."
    ),
    QueryIntent.RISK: (
        "Focus on identified risks and implications stated in the evidence."
    ),
    QueryIntent.AI_AND_TECHNOLOGY: (
        "Focus on AI and technology discussion explicitly present in evidence."
    ),
    QueryIntent.COMPETITIVE_POSITION: (
        "Focus on competition, positioning, and supported advantages or disadvantages."
    ),
    QueryIntent.M_AND_A: (
        "Focus only on supported acquisitions, mergers, and divestitures."
    ),
    QueryIntent.GOVERNANCE_AND_COMPENSATION: (
        "Focus on supported governance and executive-compensation disclosures."
    ),
    QueryIntent.WORKING_CAPITAL: (
        "Focus on supported receivables, inventory, payables, and working-capital changes."
    ),
    QueryIntent.GENERAL: "Answer directly from evidence without forcing a special format.",
    QueryIntent.UNKNOWN: "Answer only what the evidence clearly supports.",
}


def _enum_value(value: object) -> object:
    """Return an enum value while preserving already-normalized values.

    Some project metadata fields may contain Enum members while others may
    already contain their serialized string values. Prompt serialization must
    safely support both representations without modifying source evidence.
    """
    if value is None:
        return None
    return getattr(value, "value", value)


def build_user_prompt(
    processed_query: ProcessedQuery,
    validated_evidence: ValidatedEvidencePackage,
    *,
    expected_tickers: tuple[str, ...] | list[str] = (),
    latest_fiscal_years: Mapping[str, int] | None = None,
    compact: bool = False,
) -> str:
    """Serialize the query and valid evidence into a deterministic prompt."""
    evidence: list[dict[str, Any]] = []
    for item in validated_evidence.valid_evidence_items:
        metadata = item.chunk.metadata
        evidence_item = {
            "chunk_id": item.chunk_id,
            "ticker": metadata.ticker,
            "fiscal_year": metadata.fiscal_year,
            "section_key": metadata.section_key,
            "section_name": metadata.section_name,
            "subsection": metadata.subsection,
            "page_number": item.chunk.provenance.page_number,
            "source_file": item.chunk.provenance.source_file,
            "title": item.chunk.title,
            "content": item.chunk.content,
            "table_type": _enum_value(metadata.table_type),
            "table_subtype": metadata.table_subtype,
            "semantic_label": metadata.semantic_label,
            "row_index": metadata.row_index,
            "statement_type": _enum_value(metadata.statement_type),
            "metric_name": metadata.metric_name,
        }
        if not compact:
            evidence_item.update({
                "context_position": item.context_position,
                "retrieval_rank": item.retrieval_rank,
                "embedding_id": item.embedding_id,
                "score": item.score,
                "rerank_score": item.rerank_score,
                "company_name": metadata.company_name,
                "filing_type": _enum_value(metadata.filing_type),
                "chunk_type": _enum_value(metadata.chunk_type),
            })
        evidence.append(evidence_item)
    payload = {
        "original_query": processed_query.original_query,
        "intent": processed_query.intent.value,
        "intent_guidance": _INTENT_GUIDANCE.get(
            processed_query.intent,
            "Answer only what the evidence clearly supports.",
        ),
        "query_metadata": processed_query.metadata.model_dump(mode="json"),
        "validated_evidence": evidence,
    }
    if not compact:
        payload["search_query"] = processed_query.search_query
        payload["validation_report"] = validated_evidence.report.model_dump(mode="json")
    entity_discovery = any(
        getattr(getattr(requirement, "requirement_type", None), "value",
                getattr(requirement, "requirement_type", None)) == "entity_discovery"
        for requirement in (getattr(getattr(processed_query, "requirements", None), "requirements", ()) or ())
    )
    original_lower = processed_query.original_query.casefold()
    latest_requested = any(term in original_lower for term in ("latest", "most recent", "newest", "current"))
    revenue_driver_requested = (
        "revenue" in original_lower or "sales" in original_lower
    ) and any(term in original_lower for term in ("driver", "factor", "drove", "driven"))
    if entity_discovery and expected_tickers:
        latest_map = {
            str(ticker).strip().upper(): int(year)
            for ticker, year in (latest_fiscal_years or {}).items()
        }
        selected_years: dict[str, set[int]] = {}
        selected_chunk_ids: dict[str, list[str]] = {}
        for item in validated_evidence.valid_evidence_items:
            ticker = str(item.chunk.metadata.ticker or "").strip().upper()
            if not ticker:
                continue
            year = getattr(item.chunk.metadata, "fiscal_year", None)
            if year is not None:
                selected_years.setdefault(ticker, set()).add(int(year))
            selected_chunk_ids.setdefault(ticker, []).append(str(item.chunk_id))
        payload["expected_company_universe"] = [
            {
                "ticker": ticker,
                "latest_indexed_fiscal_year": latest_map.get(ticker),
                "selected_filing_years": sorted(selected_years.get(ticker, set())),
                "selected_chunk_ids": selected_chunk_ids.get(ticker, []),
                "latest_filing_evidence_selected": (
                    latest_map.get(ticker) in selected_years.get(ticker, set())
                    if latest_map.get(ticker) is not None else False
                ),
            }
            for ticker in sorted({str(value).strip().upper() for value in expected_tickers})
        ]
        if latest_requested and revenue_driver_requested:
            payload["company_coverage_instruction"] = (
                "Address every ticker in expected_company_universe. For each, either provide "
                "a revenue-growth-driver finding supported by a cited chunk from that ticker's "
                "latest indexed fiscal year, or explicitly name the ticker and state that the "
                "selected evidence does not contain relevant driver evidence from its latest filing. "
                "Do not use older filing evidence as if it were the latest."
            )
        elif latest_requested:
            payload["company_coverage_instruction"] = (
                "Address every ticker in expected_company_universe using its latest indexed filing. "
                "If relevant latest-filing evidence is not selected for a company, explicitly name "
                "the company and disclose that limitation; do not silently substitute an older filing."
            )
        else:
            payload["company_coverage_instruction"] = (
                "Address every ticker in expected_company_universe. For each, provide a finding "
                "only when a supplied cited evidence chunk supports it; otherwise explicitly name "
                "the company and disclose that the selected evidence does not support a finding."
            )
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)



def build_evidence_batch_prompt(
    original_query: str,
    intent: str,
    evidence: list[Mapping[str, Any]],
    *,
    batch_number: int,
) -> str:
    """Build a compact, intent-neutral prompt for one validated evidence batch."""
    payload = {
        "task": "Analyze this evidence batch for the original SEC 10-K question. Extract only material findings directly supported by the supplied evidence.",
        "original_question": original_query,
        "intent": intent,
        "batch_number": batch_number,
        "evidence": evidence,
        "rules": [
            "Use only supplied evidence; do not use outside knowledge.",
            "Preserve company, fiscal-year, metric, unit and direction attribution.",
            "Prefer source units; if converting millions and billions, use exact arithmetic and preserve precision.",
            "Keep every financial amount attached to the exact company, metric, year and currency in its source chunk.",
            "Do not calculate unless every input and unit is explicitly supported.",
            "Every finding must cite exact chunk IDs from this batch.",
            "Do not invent a finding when evidence is irrelevant or insufficient.",
            "Keep findings concise while retaining material figures and explanations.",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_evidence_synthesis_prompt(
    original_query: str,
    intent: str,
    findings: list[Mapping[str, Any]],
    valid_chunk_ids: list[str],
) -> str:
    """Build a compact final-synthesis prompt from validated batch findings."""
    payload = {
        "task": "Answer the original question by synthesizing findings from all evidence batches.",
        "original_question": original_query,
        "intent": intent,
        "batch_findings": findings,
        "valid_evidence_chunk_ids": valid_chunk_ids,
        "rules": [
            "Use only facts and figures present in batch findings.",
            "Every material factual claim must cite exact valid evidence_chunk_ids.",
            "Do not cite an ID unless it appears on a finding that supports the claim.",
            "Preserve ticker, fiscal year, metric, unit and financial precision.",
            "Prefer source units; any million/billion conversion must be mathematically exact and must not change the underlying metric.",
            "Disclose important evidence gaps; do not infer missing facts.",
            "Do not add facts, calculations or causal explanations absent from findings.",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
