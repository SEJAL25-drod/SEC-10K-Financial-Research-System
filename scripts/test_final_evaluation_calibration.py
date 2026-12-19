"""Synthetic-only regression tests for minimal evaluation calibration."""
from query.requirements_extractor import extract_requirements
from utils.financial_metrics import match_financial_metric


def kinds(question, *, comparison=False):
    return {r.requirement_type.value for r in extract_requirements(question, is_comparison=comparison).requirements}


def test_reported_change_does_not_force_calculation():
    assert 'calculation' not in kinds('How did accounts receivable change in 2023?')


def test_explicit_cagr_still_requires_calculation():
    assert 'calculation' in kinds('Calculate revenue CAGR from 2021 to 2023.')


def test_why_requires_explanation_without_forced_calculation():
    result = kinds('Why did operating cash flow decrease?')
    assert 'explanatory' in result and 'calculation' not in result


def test_qualitative_comparison_is_retained():
    result = kinds('Compare Apple and Microsoft AI strategies.', comparison=True)
    assert 'comparative' in result and 'strategy' in result


def test_metric_alias_is_recognized():
    assert match_financial_metric('net_income', 'Net income was $100 million.').satisfies_numerical_requirement


def test_wrong_metric_does_not_satisfy():
    assert not match_financial_metric('net_income', 'Revenue was $100 million.').satisfies_numerical_requirement


def test_change_in_metric_phrase_still_requires_calculation():
    assert 'calculation' in kinds('What was the change in revenue and why?')


def test_temporal_metric_change_still_requires_calculation():
    assert 'calculation' in kinds('How did operating income change from 2021 to 2023?')
