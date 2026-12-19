"""Static compatibility checks; not a substitute for project integration tests."""
import ast
from pathlib import Path

ORIGINAL = Path(__file__).with_name('context_builder.py')
UPDATED = Path(__file__).with_name('context_builder_requirement_aware.py')

def methods(path):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ContextBuilder')
    return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

def test_all_original_methods_preserved():
    assert set(methods(ORIGINAL)) <= set(methods(UPDATED))

def test_public_signatures_preserved():
    before, after = methods(ORIGINAL), methods(UPDATED)
    for name in ('build', '__init__', '_select_results', '_reserve_additional_metric_evidence', '_candidate_cost'):
        assert ast.dump(before[name].args) == ast.dump(after[name].args)

def test_requirement_evaluator_reused():
    text = UPDATED.read_text()
    assert 'evaluate_requirement_coverage(' in text
    assert 'required_coverage_keys(' in text
    assert 'match_financial_metric(' in text

def test_no_removed_evidence_package_building():
    text = UPDATED.read_text()
    for marker in ('ContextPackage(', 'EvidenceItem(', 'ContextStatistics(', 'model_copy(', 'evidence_coverage_years('):
        assert marker in text
