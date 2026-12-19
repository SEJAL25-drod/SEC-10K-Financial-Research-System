"""ContextBuilder public API contract checks.

The previous contract test depended on a local context_builder_original.py
snapshot that is not part of the repository. This replacement verifies the
stable public API directly and does not require a missing historical file.
"""
import inspect

from context.context_builder import ContextBuilder


def test_context_builder_public_methods_exist():
    required = {
        "__init__", "build", "_validate_inputs", "_deduplicate",
        "_select_results", "_select_by_budget", "_build_evidence_items",
        "_build_statistics", "_estimate_tokens", "_truncate_content",
    }
    assert required <= set(dir(ContextBuilder))


def test_context_builder_constructor_and_build_signatures():
    constructor = inspect.signature(ContextBuilder.__init__)
    build = inspect.signature(ContextBuilder.build)
    assert "config" in constructor.parameters
    assert "company_registry" in constructor.parameters
    assert list(build.parameters) == ["self", "processed_query", "results"]
