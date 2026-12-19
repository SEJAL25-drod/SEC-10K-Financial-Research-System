"""Focused regression tests for dual company/question coverage changes.

Run from the project root with: python -m pytest scripts/test_dual_coverage_regression.py
"""
from types import SimpleNamespace

from query.requirements_extractor import extract_requirements


def _has_entity_discovery(question: str) -> bool:
    extracted = extract_requirements(question)
    return any(
        getattr(item.requirement_type, "value", item.requirement_type) == "entity_discovery"
        for item in extracted.requirements
    )


def test_entity_discovery_phrasings_are_detected():
    for question in (
        "Identify all 15 indexed companies.",
        "Identify all15 indexed companies.",
        "Analyze all indexed companies.",
        "List all companies.",
        "Which companies reported revenue growth?",
        "Which companies disclosed material business combinations in their 10-K filings?",
    ):
        assert _has_entity_discovery(question), question


def test_company_specific_question_is_not_corpus_discovery():
    assert not _has_entity_discovery(
        "What were Apple's revenue growth drivers in FY2023?"
    )


def test_revenue_driver_query_is_extracted_as_explanatory():
    extracted = extract_requirements(
        "What were the primary revenue drivers for Apple, Microsoft and Alphabet in FY2023?"
    )
    kinds = {getattr(item.requirement_type, "value", item.requirement_type) for item in extracted.requirements}
    assert "explanatory" in kinds
