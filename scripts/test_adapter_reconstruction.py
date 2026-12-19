"""Synthetic tests for read-only reconstruction; not SEC accuracy tests."""
import copy
import importlib.util
import sys
import types
from pathlib import Path

import evaluation.requirement_completeness_adapter as adapter

def test_missing_extractor_reports_unmeasured(monkeypatch):
    monkeypatch.setenv('EVALUATION_REQUIREMENTS_EXTRACTOR', 'nonexistent_xyz_module:extract_requirements')
    result, reason = adapter.evaluate_completeness({'processed_query': {'metadata': {}}, 'original_query': 'Compare revenue'})
    assert result is None and 'not found' in reason


def test_reconstructs_without_mutating_saved_record(monkeypatch):
    module = types.ModuleType('synthetic_existing_extractor')
    calls = []
    def extract_requirements(question, *, is_comparison=False):
        calls.append((question, is_comparison))
        return {'requirements': [{'requirement_type': 'comparative'}]}
    module.extract_requirements = extract_requirements
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv('EVALUATION_REQUIREMENTS_EXTRACTOR', 'synthetic_existing_extractor:extract_requirements')
    record = {'original_query': 'Compare revenue', 'processed_query': {'metadata': {'is_comparison': True}}}
    before = copy.deepcopy(record)
    result, reason = adapter.evaluate_completeness(record)
    assert result is None and 'Validated evidence' in reason
    assert calls == [('Compare revenue', True)]
    assert record == before


def test_empty_extraction_is_not_a_pass(monkeypatch):
    module = types.ModuleType('synthetic_empty_extractor')
    module.extract_requirements = lambda question, *, is_comparison=False: {'requirements': []}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv('EVALUATION_REQUIREMENTS_EXTRACTOR', 'synthetic_empty_extractor:extract_requirements')
    result, reason = adapter.evaluate_completeness({'processed_query': {'metadata': {}}, 'original_query': 'General question'})
    assert result is None and 'not evaluated' in reason
