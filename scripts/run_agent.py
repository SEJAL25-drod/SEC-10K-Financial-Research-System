"""
Run the complete Financial Research Agent end-to-end.

Pipeline:

    User Query
        ↓
    QueryProcessor
        ↓
    RetrievalRouter
        ↓
    HybridReranker
        ↓
    ContextBuilder
        ↓
    EvidenceValidator
        ↓
    AnswerGenerator
        ↓
    CitationValidator
        ↓
    Final Answer

The orchestration is performed by the existing LangGraph
ResearchAgentGraph.

Run:

    python -m scripts.run_agent

or:

    python -m scripts.run_agent "What was Apple's total revenue in fiscal year 2021?"
    python -m scripts.run_agent --all-questions
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# EXISTING AGENT COMPONENTS
# ============================================================

from agent.config import AgentGraphConfig
from agent.graph import ResearchAgentGraph
from agent.nodes import ResearchAgentNodes

from context.context_builder import ContextBuilder

from embeddings.embedder import EmbeddingModel

from generation.answer_generator import AnswerGenerator

from query.company_registry import CompanyRegistry
from query.processor import QueryProcessor
from query.llm_interpreter import LLMQueryInterpreter

from reranking.reranker import HybridReranker

from retrieval.metadata_filter import MetadataFilterEngine
from retrieval.retrieval_router import RetrievalRouter
from retrieval.retriever import Retriever

from schemas.retrieval_config import RetrievalConfig

from validation.citation_validator import CitationValidator
from validation.evidence_validator import EvidenceValidator
from validation.requirement_completeness_validator import RequirementCompletenessValidator

from vector_store.faiss_loader import FAISSLoader


# ============================================================
# CONFIGURATION
# ============================================================

INDEX_DIRECTORY = Path("vector_index")

EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"


# ============================================================
# IMPORTANT:
# REAL LLM CLIENT
# ============================================================

def create_llm_client():
    """
    Create the real Groq StructuredLLMClient using the existing
    GROQ_API_KEY from companies.py.
    """

    from llm.groq_client import GroqStructuredLLMClient

    client = GroqStructuredLLMClient()

    print(
        "      Groq StructuredLLMClient created successfully."
    )

    return client


# ============================================================
# CREATE REAL AGENT
# ============================================================

def create_agent() -> ResearchAgentGraph:
    """
    Construct the complete production Financial Research Agent.

    Every dependency here is a REAL implementation.
    """

    print("=" * 80)
    print("INITIALIZING FINANCIAL RESEARCH AGENT")
    print("=" * 80)

    # --------------------------------------------------------
    # 1. LOAD FAISS INDEX
    # --------------------------------------------------------

    print("\n[1/9] Loading FAISS index...")

    faiss_loader = FAISSLoader(
        INDEX_DIRECTORY
    )

    loaded_index = faiss_loader.load()

    print(
        f"      Loaded vectors : "
        f"{loaded_index.vector_count}"
    )

    print(
        f"      Dimension      : "
        f"{loaded_index.dimension}"
    )

    # --------------------------------------------------------
    # 1B. BUILD COMPANY REGISTRY
    # --------------------------------------------------------

    print(
        "\n[1B/9] Building corpus-scoped "
        "Company Registry..."
    )

    company_registry = (
        CompanyRegistry
        .from_embedding_metadata(
            INDEX_DIRECTORY
            / "embedding_metadata.json"
        )
    )

    print(
        f"      Companies indexed : "
        f"{len(company_registry.tickers)}"
    )

    print(
        f"      Tickers           : "
        f"{sorted(company_registry.tickers)}"
    )

    # --------------------------------------------------------
    # 2. EMBEDDING MODEL
    # --------------------------------------------------------

    print(
        "\n[2/9] Loading embedding model..."
    )

    embedding_model = EmbeddingModel(
        model_name=EMBEDDING_MODEL_NAME
    )

    print(
        f"      Model : "
        f"{EMBEDDING_MODEL_NAME}"
    )

    # --------------------------------------------------------
    # 3. RETRIEVAL CONFIGURATION
    # --------------------------------------------------------

    print(
        "\n[3/9] Creating retrieval configuration..."
    )

    retrieval_config = RetrievalConfig(
        candidate_k=100,
        top_k=30,
        max_results=12,
        max_branches=50,
        score_threshold=0.30,
    )

    # --------------------------------------------------------
    # 4. REAL SEMANTIC RETRIEVER
    # --------------------------------------------------------

    print(
        "\n[4/9] Creating semantic Retriever..."
    )

    retriever = Retriever(
        loaded_index=loaded_index,
        config=retrieval_config,
        embedding_model=embedding_model,
    )

    # --------------------------------------------------------
    # 5. RETRIEVAL ROUTER
    # --------------------------------------------------------

    print(
        "\n[5/9] Creating RetrievalRouter..."
    )

    metadata_filter_engine = MetadataFilterEngine()

    retrieval_router = RetrievalRouter(
        retriever=retriever,
        metadata_filter_engine=metadata_filter_engine,
        config=retrieval_config,
        company_registry=company_registry,
    )

    # --------------------------------------------------------
    # 6. QUERY / RERANK / CONTEXT / VALIDATION
    # --------------------------------------------------------

    print(
        "\n[6/9] Creating query and evidence components..."
    )

    # --------------------------------------------------------
    # LLM query interpreter
    #
    # The CompanyRegistry is used as the authoritative
    # ticker validator.
    # --------------------------------------------------------

    llm_interpreter = LLMQueryInterpreter(
        client=create_llm_client(),
        ticker_validator=company_registry,
    )

    # --------------------------------------------------------
    # Query processor
    #
    # The SAME CompanyRegistry is passed into the processor.
    #
    # QueryProcessor will use it to construct:
    #
    #   DeterministicQueryInterpreter
    #   QueryReconciler
    #
    # when those dependencies are not explicitly supplied.
    # --------------------------------------------------------

    query_processor = QueryProcessor(
        company_registry=company_registry,
        llm_interpreter=llm_interpreter,
    )

    reranker = HybridReranker(
        config=retrieval_config,
        company_registry=company_registry,
    )

    context_builder = ContextBuilder(company_registry=company_registry)

    evidence_validator = EvidenceValidator()

    citation_validator = CitationValidator()

    # --------------------------------------------------------
    # 7. REAL LLM CLIENT
    # --------------------------------------------------------

    print(
        "\n[7/9] Creating REAL LLM client..."
    )

    llm_client = create_llm_client()

    answer_generator = AnswerGenerator(
        client=llm_client,
        company_registry=company_registry,
    )

    # --------------------------------------------------------
    # 8. LANGGRAPH NODES
    # --------------------------------------------------------

    print(
        "\n[8/9] Creating LangGraph nodes..."
    )

    nodes = ResearchAgentNodes(
        query_processor=query_processor,
        retrieval_router=retrieval_router,
        reranker=reranker,
        context_builder=context_builder,
        evidence_validator=evidence_validator,
        answer_generator=answer_generator,
        citation_validator=citation_validator,
        completeness_validator=RequirementCompletenessValidator(
            company_registry=company_registry,
        ),
    )

    # --------------------------------------------------------
    # 9. LANGGRAPH GRAPH
    # --------------------------------------------------------

    print(
        "\n[9/9] Compiling LangGraph agent..."
    )

    graph_config = AgentGraphConfig(
        max_answer_retries=1
    )

    agent = ResearchAgentGraph(
        nodes=nodes,
        config=graph_config,
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "AGENT INITIALIZED SUCCESSFULLY"
    )

    print(
        "=" * 80
    )

    return agent


# ============================================================
# DISPLAY HELPERS
# ============================================================

def safe_get(
    obj: Any,
    attribute: str,
    default: Any = None,
) -> Any:
    """Safely retrieve an attribute from an object."""

    if obj is None:
        return default

    return getattr(
        obj,
        attribute,
        default,
    )


def print_retrieval_results(
    title: str,
    results: list[Any],
) -> None:
    """Print concise retrieval metadata."""

    print(
        f"\n{title}"
    )

    print(
        "-" * 80
    )

    if not results:
        print("No results.")
        return

    for index, result in enumerate(
        results,
        start=1,
    ):

        chunk = safe_get(
            result,
            "chunk",
        )

        metadata = safe_get(
            chunk,
            "metadata",
        )

        chunk_id = safe_get(
            chunk,
            "chunk_id",
            "N/A",
        )

        ticker = safe_get(
            metadata,
            "ticker",
            "N/A",
        )

        fiscal_year = safe_get(
            metadata,
            "fiscal_year",
            "N/A",
        )

        chunk_type = safe_get(
            metadata,
            "chunk_type",
            "N/A",
        )

        section = safe_get(
            metadata,
            "section_name",
            "N/A",
        )

        score = safe_get(
            result,
            "score",
            None,
        )

        rerank_score = safe_get(
            chunk,
            "rerank_score",
            None,
        )

        print(
            f"{index:>2}. "
            f"chunk={chunk_id} | "
            f"ticker={ticker} | "
            f"year={fiscal_year} | "
            f"type={chunk_type} | "
            f"section={section} | "
            f"score={score} | "
            f"rerank={rerank_score}"
        )


def print_processed_query(
    processed_query: Any,
) -> None:
    """Print the structured query."""

    print(
        "\nPROCESSED QUERY"
    )

    print(
        "-" * 80
    )

    if processed_query is None:
        print("None")
        return

    print(
        f"Original query : "
        f"{safe_get(processed_query, 'original_query', 'N/A')}"
    )

    print(
        f"Search query   : "
        f"{safe_get(processed_query, 'search_query', 'N/A')}"
    )

    intent = safe_get(
        processed_query,
        "intent",
    )

    print(
        f"Intent         : "
        f"{safe_get(intent, 'value', intent)}"
    )

    metadata = safe_get(
        processed_query,
        "metadata",
    )

    print(
        f"Tickers        : "
        f"{safe_get(metadata, 'tickers', 'N/A')}"
    )

    print(
        f"Fiscal years   : "
        f"{safe_get(metadata, 'fiscal_years', 'N/A')}"
    )

    # Keep the original behavior of this helper.
    print(
        f"Comparison     : "
        f"{safe_get(processed_query, 'is_comparison', 'N/A')}"
    )


def print_evidence(
    evidence: Any,
) -> None:
    """Print validated evidence information."""

    print(
        "\nVALIDATED EVIDENCE"
    )

    print(
        "-" * 80
    )

    if evidence is None:
        print("None")
        return

    items = safe_get(
        evidence,
        "valid_evidence_items",
        (),
    )

    print(
        f"Valid evidence items : "
        f"{len(items)}"
    )

    for index, item in enumerate(
        items,
        start=1,
    ):

        chunk_id = safe_get(
            item,
            "chunk_id",
            "N/A",
        )

        chunk = safe_get(
            item,
            "chunk",
        )

        metadata = safe_get(
            chunk,
            "metadata",
        )

        ticker = safe_get(
            metadata,
            "ticker",
            "N/A",
        )

        fiscal_year = safe_get(
            metadata,
            "fiscal_year",
            "N/A",
        )

        print(
            f"{index:>2}. "
            f"chunk={chunk_id} | "
            f"ticker={ticker} | "
            f"year={fiscal_year}"
        )


def print_answer(
    answer: Any,
) -> None:
    """Print final generated answer."""

    print(
        "\n" + "=" * 80
    )

    print(
        "FINAL ANSWER"
    )

    print(
        "=" * 80
    )

    if answer is None:
        print(
            "No final answer was produced."
        )
        return

    answer_text = safe_get(
        answer,
        "answer_text",
    )

    print(
        answer_text
        if answer_text
        else answer
    )

    grounding_status = safe_get(
        answer,
        "grounding_status",
    )

    if grounding_status is not None:
        print(
            f"\nGrounding status: "
            f"{safe_get(grounding_status, 'value', grounding_status)}"
        )

    claims = safe_get(
        answer,
        "claims",
        (),
    )

    citations = safe_get(
        answer,
        "citations",
        (),
    )

    print(
        f"Claims    : {len(claims)}"
    )

    print(
        f"Citations : {len(citations)}"
    )

    if citations:

        print(
            "\nCITATIONS"
        )

        print(
            "-" * 80
        )

        for index, citation in enumerate(
            citations,
            start=1,
        ):

            print(
                f"{index}. "
                f"chunk={safe_get(citation, 'chunk_id', 'N/A')} | "
                f"source={safe_get(citation, 'source_file', 'N/A')} | "
                f"embedding={safe_get(citation, 'embedding_id', 'N/A')}"
            )


def print_citation_validation(
    validation: Any,
) -> None:
    """Print citation validation result."""

    print(
        "\nCITATION VALIDATION"
    )

    print(
        "-" * 80
    )

    if validation is None:
        print(
            "No citation validation result."
        )
        return

    is_valid = safe_get(
        validation,
        "is_valid",
        False,
    )

    print(
        f"Valid : {is_valid}"
    )

    errors = safe_get(
        validation,
        "errors",
        (),
    )

    print(
        f"Errors: {len(errors)}"
    )

    for error in errors:

        code = safe_get(
            safe_get(
                error,
                "code",
            ),
            "value",
            safe_get(
                error,
                "code",
                "N/A",
            ),
        )

        message = safe_get(
            error,
            "message",
            "N/A",
        )

        print(
            f"  - {code}: {message}"
        )


# ============================================================
# RUN ONE QUESTION
# ============================================================

def run_question(
    agent: ResearchAgentGraph,
    question: str,
) -> dict[str, Any]:

    print(
        "\n\n"
    )

    print(
        "=" * 80
    )

    print(
        "RUNNING REAL AGENT"
    )

    print(
        "=" * 80
    )

    print(
        f"\nQUESTION:\n{question}"
    )

    try:

        # ====================================================
        # THIS IS THE REAL END-TO-END CALL
        # ====================================================

        state = agent.invoke(
            question
        )

    except Exception as exc:

        print(
            "\n" + "=" * 80
        )

        print(
            "AGENT INITIALIZATION FAILED"
        )

        print(
            "=" * 80
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        traceback.print_exc()

        print(
            f"\nError type    : "
            f"{type(exc).__name__}"
        )

        print(
            f"Error message : "
            f"{exc}"
        )

        traceback.print_exc()

        return {
            "status": "failed",
            "error": str(exc),
            "error_type": type(exc).__name__,
        }

    # ========================================================
    # INSPECT LANGGRAPH STATE
    # ========================================================

    print_processed_query(
        state.get(
            "processed_query"
        )
    )

    print_retrieval_results(
        "RETRIEVAL RESULTS",
        state.get(
            "retrieval_results",
            [],
        ),
    )

    print_retrieval_results(
        "RERANKED RESULTS",
        state.get(
            "reranked_results",
            [],
        ),
    )

    validated_evidence = state.get(
        "validated_evidence"
    )

    print_evidence(
        validated_evidence
    )

    print(
        "\n========== METADATA DEBUG =========="
    )

    if validated_evidence is not None:

        for item in (
            validated_evidence
            .valid_evidence_items
        ):

            print(
                "chunk_id:",
                item.chunk_id,
            )

            print(
                "ticker:",
                item.chunk.metadata.ticker,
            )

            print(
                "fiscal_year:",
                item.chunk.metadata.fiscal_year,
            )

            print(
                "chunk_type:",
                item.chunk.metadata.chunk_type,
            )

            print(
                "content:",
                item.chunk.content,
            )

            print(
                "-----------------------------------"
            )

    print_answer(
        state.get(
            "final_answer"
        )
        or state.get(
            "generated_answer"
        )
    )

    print_citation_validation(
        state.get(
            "citation_validation"
        )
    )

    # ========================================================
    # REQUIREMENT COMPLETENESS DEBUG
    # ========================================================

    print("\nEXTRACTED REQUIREMENTS:")
    requirements = getattr(state.get("processed_query"), "requirements", None)

    for i, req in enumerate(
        getattr(requirements, "requirements", ()) or (), 1
    ):
        print(f"\nRequirement {i}:")
        print(repr(req))

    print("\n" + "=" * 80)
    print("REQUIREMENT COMPLETENESS DEBUG")
    print("=" * 80)

    completeness = state.get("requirement_completeness")

    if completeness is None:
        print("No completeness result found in graph state.")
    else:
        for field in (
            "status",
            "is_complete",
            "citation_grounded",
            "applicable_requirement_ids",
            "evidence_supported_requirement_ids",
            "answer_covered_requirement_ids",
            "unsupported_requirement_ids",
            "omitted_available_requirement_ids",
        ):
            print(f"{field}: {getattr(completeness, field, 'N/A')}")

        print("\nCOMPLETENESS ERRORS:")
        for issue in getattr(completeness, "errors", ()):
            code = getattr(issue, "code", "N/A")
            code = getattr(code, "value", code)
            print(f"- {code}: {getattr(issue, 'message', issue)}")

        print("\nCOMPLETENESS WARNINGS:")
        for issue in getattr(completeness, "warnings", ()):
            code = getattr(issue, "code", "N/A")
            code = getattr(code, "value", code)
            print(f"- {code}: {getattr(issue, 'message', issue)}")

    print("\nGRAPH STATE ERRORS:")
    for error in state.get("errors", ()):
        print("-", error)

    print("\nGENERATED CLAIMS:")
    answer = state.get("generated_answer")
    for i, claim in enumerate(getattr(answer, "claims", ()), 1):
        print(f"Claim {i}: {claim!r}")

    print("\nGENERATED CITATIONS:")
    for i, citation in enumerate(getattr(answer, "citations", ()), 1):
        print(f"Citation {i}: {citation!r}")

    # ========================================================
    # GRAPH STATUS
    # ========================================================

    print(
        "\nAGENT EXECUTION"
    )

    print(
        "-" * 80
    )

    print(
        f"Status       : "
        f"{state.get('status', 'N/A')}"
    )

    print(
        f"Retry count  : "
        f"{state.get('retry_count', 0)}"
    )

    print(
        f"Original     : "
        f"{state.get('original_query', question)}"
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "END-TO-END AGENT RUN COMPLETE"
    )

    print(
        "=" * 80
    )

    return state


# ============================================================
# JSON SERIALIZATION FOR SAVING AGENT OUTPUTS
# ============================================================

def make_json_serializable(value: Any) -> Any:
    """Convert LangGraph state and nested objects into JSON-safe values."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, Enum):
        return make_json_serializable(value.value)

    if isinstance(value, Path):
        return str(value)

    # NumPy-like scalar and array support without requiring NumPy here.
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return make_json_serializable(value.tolist())
        except Exception:
            pass

    if hasattr(value, "item") and callable(value.item):
        try:
            return make_json_serializable(value.item())
        except Exception:
            pass

    if isinstance(value, dict):
        return {
            str(key): make_json_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [make_json_serializable(item) for item in value]

    # Pydantic v2 / v1 support.
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return make_json_serializable(value.model_dump(mode="python"))
        except TypeError:
            return make_json_serializable(value.model_dump())

    if hasattr(value, "dict") and callable(value.dict):
        try:
            return make_json_serializable(value.dict())
        except Exception:
            pass

    # Dataclasses and ordinary objects.
    if hasattr(value, "__dict__"):
        try:
            return make_json_serializable(vars(value))
        except Exception:
            pass

    return repr(value)


def get_answer_text(state: dict[str, Any]) -> Any:
    """Extract the human-readable answer while retaining the full state too."""

    answer = state.get("final_answer") or state.get("generated_answer")
    if answer is None:
        return None

    answer_text = safe_get(answer, "answer_text")
    if answer_text is not None:
        return answer_text

    if isinstance(answer, str):
        return answer

    return make_json_serializable(answer)


# ============================================================
# RUN ALL QUESTIONS AND SAVE QUESTION + OUTPUT
# ============================================================

def run_all_questions(
    agent: ResearchAgentGraph,
    questions_file: Path,
    output_file: Path,
) -> int:
    """Run every question in a JSON list and save one JSONL record per question."""

    if not questions_file.exists():
        print(f"Questions file not found: {questions_file}")
        return 1

    try:
        with questions_file.open("r", encoding="utf-8") as file:
            questions = json.load(file)
    except Exception as exc:
        print(f"Could not read questions file: {type(exc).__name__}: {exc}")
        return 1

    if not isinstance(questions, list):
        print("Invalid questions file: expected a JSON list.")
        return 1

    for index, case in enumerate(questions, start=1):
        if not isinstance(case, dict) or not isinstance(case.get("question"), str):
            print(
                f"Invalid question entry at position {index}. "
                "Each entry must be an object containing a string 'question'."
            )
            return 1

    output_file.parent.mkdir(parents=True, exist_ok=True)

    successful = 0
    failed = 0

    print("\n" + "=" * 80)
    print(f"BATCH RUN: {len(questions)} QUESTIONS")
    print(f"Questions: {questions_file}")
    print(f"Saving to: {output_file}")
    print("=" * 80)

    # A new batch run creates a fresh output file. Each record is flushed
    # immediately so completed questions remain saved if a later run fails.
    with output_file.open("w", encoding="utf-8") as output:
        for index, case in enumerate(questions, start=1):
            question_id = case.get("id", f"question_{index}")
            category = case.get("category")
            question = case["question"]

            print(f"\n\nBATCH PROGRESS: {index}/{len(questions)}")
            print(f"QUESTION ID: {question_id}")

            started_at = datetime.now(timezone.utc)
            try:
                # This invokes the existing production agent and all its
                # existing detailed display/debug output.
                state = run_question(agent, question)
                status = state.get("status", "unknown")
                if status == "failed":
                    failed += 1
                else:
                    successful += 1

                record = {
                    "id": question_id,
                    "category": category,
                    "question": question,
                    "started_at": started_at.isoformat(),
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "execution_status": status,
                    "answer": get_answer_text(state),
                    "state": make_json_serializable(state),
                }

            except Exception as exc:
                failed += 1
                traceback.print_exc()
                record = {
                    "id": question_id,
                    "category": category,
                    "question": question,
                    "started_at": started_at.isoformat(),
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "execution_status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }

            output.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )
            output.flush()
            print(f"SAVED: {question_id}")

    print("\n" + "=" * 80)
    print("BATCH RUN FINISHED")
    print("=" * 80)
    print(f"Total questions : {len(questions)}")
    print(f"Successful      : {successful}")
    print(f"Failed          : {failed}")
    print(f"Saved output    : {output_file}")

    return 0 if failed == 0 else 1


def run_one_question_by_id(
    agent: ResearchAgentGraph,
    question_id: str,
    questions_file: Path,
    output_file: Path,
    force: bool = False,
) -> int:
    """Run one evaluation question by ID and append its full result to JSONL."""

    if not questions_file.exists():
        print(f"Questions file not found: {questions_file}")
        return 1

    try:
        with questions_file.open("r", encoding="utf-8") as file:
            questions = json.load(file)
    except Exception as exc:
        print(f"Could not read questions file: {type(exc).__name__}: {exc}")
        return 1

    if not isinstance(questions, list):
        print("Invalid questions file: expected a JSON list.")
        return 1

    case = next(
        (
            item for item in questions
            if isinstance(item, dict) and str(item.get("id")) == question_id
        ),
        None,
    )

    if case is None:
        print(f"Question ID not found: {question_id}")
        return 1

    question = case.get("question")
    if not isinstance(question, str) or not question.strip():
        print(f"Invalid question entry for ID {question_id}: missing question text.")
        return 1

    # Avoid accidental duplicate runs. --force explicitly permits a rerun.
    existing_ids = set()
    if output_file.exists():
        try:
            with output_file.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        saved_record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        print(
                            f"Cannot safely append: invalid JSON on line {line_number} "
                            f"of {output_file}: {exc}"
                        )
                        return 1
                    if isinstance(saved_record, dict) and saved_record.get("id") is not None:
                        existing_ids.add(str(saved_record["id"]))
        except OSError as exc:
            print(f"Could not read existing output file: {exc}")
            return 1

    if question_id in existing_ids and not force:
        print(f"{question_id} is already present in {output_file}.")
        print("Use --force if you intentionally want to run and append it again.")
        return 1

    print("\n" + "=" * 80)
    print(f"RUNNING QUESTION ID: {question_id}")
    print(f"Category: {case.get('category')}")
    print(f"Question: {question}")
    print("=" * 80)

    started_at = datetime.now(timezone.utc)
    try:
        # Uses the same production LangGraph execution path as normal runs.
        state = run_question(agent, question)
        status = state.get("status", "unknown") if isinstance(state, dict) else "unknown"
        record = {
            "id": question_id,
            "category": case.get("category"),
            "question": question,
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "execution_status": status,
            "answer": get_answer_text(state),
            "state": make_json_serializable(state),
        }
    except Exception as exc:
        traceback.print_exc()
        status = "error"
        record = {
            "id": question_id,
            "category": case.get("category"),
            "question": question,
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "execution_status": status,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Append mode preserves all previously saved JSONL records.
        with output_file.open("a", encoding="utf-8") as output:
            output.write(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            )
            output.flush()
    except Exception as exc:
        print(f"Could not save result to {output_file}: {type(exc).__name__}: {exc}")
        return 1

    print("\n" + "=" * 80)
    print(f"SAVED: {question_id}")
    print(f"Execution status: {status}")
    print(f"Output file: {output_file}")
    print("=" * 80)
    return 0 if status not in {"failed", "error"} else 1


# ============================================================
# CLI
# ============================================================

def parse_arguments() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Run the complete Financial Research Agent "
            "using the production LangGraph."
        )
    )

    parser.add_argument(
        "question",
        nargs="*",
        help="Financial research question.",
    )

    parser.add_argument(
        "--all-questions",
        action="store_true",
        help="Run all questions from evaluation/questions.json and save outputs.",
    )

    parser.add_argument(
        "--run-id",
        type=str,
        help="Run one evaluation question by its ID and append the result.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow rerunning an ID that already exists in the output JSONL file.",
    )

    parser.add_argument(
        "--questions-file",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "questions.json",
        help="JSON file containing the batch questions.",
    )

    parser.add_argument(
        "--output-file",
        type=Path,
        default=PROJECT_ROOT / "agent_runs" / "all_64_agent_runs.jsonl",
        help="JSONL file where questions and agent outputs will be saved.",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main() -> int:

    args = parse_arguments()

    try:

        agent = create_agent()

    except Exception as exc:

        print(
            "\n" + "=" * 80
        )

        print(
            "AGENT INITIALIZATION FAILED"
        )

        print(
            "=" * 80
        )

        print(
            f"\n{type(exc).__name__}: {exc}"
        )

        return 1

    # --------------------------------------------------------
    # Run one selected evaluation question by ID
    # --------------------------------------------------------

    if args.run_id:
        if args.all_questions or args.question:
            print("Use --run-id by itself; do not combine it with batch or free-text mode.")
            return 1

        return run_one_question_by_id(
            agent=agent,
            question_id=args.run_id,
            questions_file=args.questions_file,
            output_file=args.output_file,
            force=args.force,
        )

    if args.force:
        print("--force can only be used together with --run-id.")
        return 1

    # --------------------------------------------------------
    # Batch mode: run every question and save question + output
    # --------------------------------------------------------

    if args.all_questions:
        return run_all_questions(
            agent=agent,
            questions_file=args.questions_file,
            output_file=args.output_file,
        )

    # --------------------------------------------------------
    # Single question mode
    # --------------------------------------------------------

    if args.question:

        question = " ".join(
            args.question
        ).strip()

        run_question(
            agent,
            question,
        )

        return 0

    # --------------------------------------------------------
    # Interactive mode
    # --------------------------------------------------------

    print(
        "\nFinancial Research Agent"
    )

    print(
        "Type 'exit' or 'quit' to stop."
    )

    while True:

        try:

            question = input(
                "\nQuestion: "
            ).strip()

        except (
            EOFError,
            KeyboardInterrupt,
        ):

            print(
                "\nExiting."
            )

            return 0

        if not question:
            continue

        if question.lower() in {
            "exit",
            "quit",
        }:

            print(
                "Exiting."
            )

            return 0

        run_question(
            agent,
            question,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )