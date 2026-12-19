"""Verify LangGraph orchestration with deterministic local component doubles."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.config import AgentGraphConfig
from agent.graph import ResearchAgentGraph
from agent.nodes import ResearchAgentNodes


class FakeQueryProcessor:
    def process(self, query: str):
        return SimpleNamespace(original_query=query, intent=SimpleNamespace(value="general"))


class FakeRetrievalRouter:
    def __init__(self, results: list[object]) -> None:
        self.results = results

    def route(self, processed_query: object) -> list[object]:
        return list(self.results)


class FakeReranker:
    def rerank(self, processed_query: object, results: list[object]) -> list[object]:
        return list(results)


class FakeContextBuilder:
    def build(self, processed_query: object, results: list[object]):
        return SimpleNamespace(results=tuple(results))


class FakeEvidenceValidator:
    def validate(self, context: object):
        items = tuple(context.results)
        return SimpleNamespace(valid_evidence_items=items)


class FakeAnswerGenerator:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, processed_query: object, evidence: object):
        self.calls += 1
        return SimpleNamespace(
            answer_text=(
                "grounded answer"
                if evidence.valid_evidence_items
                else "insufficient evidence"
            ),
            generation=self.calls,
        )


class FakeCitationValidator:
    def __init__(self, invalid_attempts: int = 0) -> None:
        self.invalid_attempts = invalid_attempts
        self.calls = 0

    def validate(self, processed_query: object, evidence: object, answer: object):
        self.calls += 1
        is_valid = self.calls > self.invalid_attempts
        error = SimpleNamespace(
            code=SimpleNamespace(value="fake_citation_error"),
            message="simulated citation failure",
        )
        return SimpleNamespace(
            is_valid=is_valid,
            validated_answer=answer,
            errors=() if is_valid else (error,),
        )


def build_graph(
    *,
    results: list[object],
    invalid_attempts: int,
    max_retries: int,
):
    answer_generator = FakeAnswerGenerator()
    citation_validator = FakeCitationValidator(invalid_attempts)
    nodes = ResearchAgentNodes(
        query_processor=FakeQueryProcessor(),
        retrieval_router=FakeRetrievalRouter(results),
        reranker=FakeReranker(),
        context_builder=FakeContextBuilder(),
        evidence_validator=FakeEvidenceValidator(),
        answer_generator=answer_generator,
        citation_validator=citation_validator,
    )
    graph = ResearchAgentGraph(
        nodes=nodes,
        config=AgentGraphConfig(max_answer_retries=max_retries),
    )
    return graph, answer_generator, citation_validator


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_tests() -> None:
    graph, answer_generator, citation_validator = build_graph(
        results=[SimpleNamespace(id="evidence-1")],
        invalid_attempts=0,
        max_retries=2,
    )
    state = graph.invoke("What does the 10-K evidence say?")
    require(state["status"] == "completed", "Success path did not complete.")
    require("final_answer" in state, "Final answer was not published.")
    require(answer_generator.calls == 1, "Answer generator call count is wrong.")
    require(citation_validator.calls == 1, "Citation validator call count is wrong.")
    print("[PASS] Successful end-to-end orchestration")

    graph, answer_generator, _ = build_graph(
        results=[],
        invalid_attempts=0,
        max_retries=2,
    )
    state = graph.invoke("Question with no evidence")
    require(state["status"] == "completed", "Empty-evidence path did not complete.")
    require(state["final_answer"].answer_text == "insufficient evidence", "Insufficient answer missing.")
    require(answer_generator.calls == 1, "Empty evidence called generator incorrectly.")
    print("[PASS] Deterministic insufficient-evidence route")

    graph, answer_generator, citation_validator = build_graph(
        results=[SimpleNamespace(id="evidence-1")],
        invalid_attempts=1,
        max_retries=2,
    )
    state = graph.invoke("Retry once")
    require(state["status"] == "completed", "Retry path did not recover.")
    require(state["retry_count"] == 1, "Retry counter is incorrect.")
    require(answer_generator.calls == 2, "Answer was not regenerated once.")
    require(citation_validator.calls == 2, "Citations were not revalidated.")
    print("[PASS] Controlled retry then success")

    graph, answer_generator, citation_validator = build_graph(
        results=[SimpleNamespace(id="evidence-1")],
        invalid_attempts=99,
        max_retries=2,
    )
    state = graph.invoke("Always invalid citations")
    require(state["status"] == "citation_validation_failed", "Failure path did not terminate.")
    require("final_answer" not in state, "Invalid answer was published.")
    require(state["retry_count"] == 2, "Retry bound was not enforced.")
    require(answer_generator.calls == 3, "Initial attempt plus two retries expected.")
    require(citation_validator.calls == 3, "Citation validation count is wrong.")
    print("[PASS] Bounded retry exhaustion")

    first = graph.invoke("Deterministic failure")
    second = graph.invoke("Deterministic failure")
    require(first["status"] == second["status"], "Status is nondeterministic.")
    require(first["retry_count"] == second["retry_count"], "Retry state is nondeterministic.")
    print("[PASS] Deterministic graph routing")


def main() -> int:
    try:
        run_tests()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("AGENT GRAPH VERIFICATION FAILED")
        return 1
    print("AGENT GRAPH VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
