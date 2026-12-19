from types import SimpleNamespace as NS

import pytest

from query.requirements_extractor import extract_requirements as ex
from schemas.evidence_requirements import RequirementType as T


def meta(tickers=(), years=(), scope="unspecified"):
    return NS(tickers=tickers, fiscal_years=years,
              temporal_scope=NS(scope_type=NS(value=scope)))


def test_single_company_numerical():
    r = ex("What was Apple's total revenue in fiscal 2023?")
    assert r.types == {T.NUMERICAL}
    assert r.targets(meta(("AAPL",), (2023,))) == (("AAPL", 2023, "revenue"),)


def test_multi_company_comparison():
    r = ex("Compare net income for Microsoft and Alphabet in 2022.")
    assert {T.NUMERICAL, T.COMPARATIVE} <= r.types
    assert len(r.targets(meta(("MSFT", "GOOGL"), (2022,)))) == 2


def test_multi_year():
    r = ex("How did operating income change from 2021 to 2023?")
    assert {T.NUMERICAL, T.CALCULATION} <= r.types
    assert len(r.targets(meta(("KO",), (2021, 2023)))) == 2


def test_multi_metric():
    r = ex("Report revenue, net income and cash flow from operations.")
    assert r.metric_families == ("revenue", "net_income", "operating_cash_flow")


def test_numerical_with_explanation():
    r = ex("What was the change in revenue and why?")
    assert {T.NUMERICAL, T.CALCULATION, T.EXPLANATORY} <= r.types


def test_rnd_drivers():
    r = ex("What drove the increase in R&D expense?")
    assert {T.NUMERICAL, T.EXPLANATORY} <= r.types
    assert r.metric_families == ("research_and_development",)


def test_working_capital_calculation():
    r = ex("Calculate working capital for 2022.")
    assert T.CALCULATION in r.types
    assert r.metric_families == ("current_assets", "current_liabilities")


def test_working_capital_explanation_only():
    r = ex("Explain how the company manages working capital.")
    assert r.types == {T.EXPLANATORY}


def test_ai_cloud_strategy_comparison():
    r = ex("Compare the AI-cloud strategies of Amazon and Microsoft.")
    assert r.types == {T.COMPARATIVE, T.STRATEGY}
    assert r.topics == ("artificial_intelligence", "cloud")
    assert r.targets(meta(("AMZN", "MSFT"))) == ()


def test_risk_category_mapping():
    r = ex("Classify the main risks into regulatory and operational categories.")
    assert r.types == {T.CATEGORY_MAPPING}


def test_product_category_is_not_risk_mapping():
    assert T.CATEGORY_MAPPING not in ex("What was revenue by product category?").types


def test_missing_year_is_not_inferred():
    r = ex("What was total revenue?")
    m = meta(("WMT",))
    assert r.targets(m) == (("WMT", None, "revenue"),)
    assert r.missing_constraints(m) == ("fiscal_year",)
    assert r.missing_constraints(meta(("WMT",), scope="range")) == ()


@pytest.mark.parametrize("text,form", [
    ("Summarize the latest 10-Q.", "10-Q"),
    ("What did the 8-K disclose?", "8-K"),
    ("What pay is shown in the proxy statement?", "DEF 14A"),
    ("What trades were filed on Form 4?", "Forms 3/4/5"),
])
def test_unsupported_forms(text, form):
    assert ex(text).unsupported_forms == (form,)


def test_10k_is_supported():
    assert ex("What does the 10-K say about risk?").unsupported_forms == ()


@pytest.mark.parametrize("text", ["What was deferred revenue?", "What was cost of revenue?"])
def test_lookalike_metrics_not_revenue(text):
    assert "revenue" not in ex(text).metric_families



def test_revenue_growth_drivers_are_qualitative_not_automatic_calculation():
    r = ex(
        "Analyze the latest annual filings of all 15 indexed companies. "
        "Identify their revenue growth drivers, compare the companies, "
        "and explain the important differences."
    )
    assert T.ENTITY_DISCOVERY in r.types
    assert T.EXPLANATORY in r.types
    assert T.COMPARATIVE in r.types
    assert T.NUMERICAL not in r.types
    assert T.CALCULATION not in r.types


def test_revenue_growth_rate_still_requests_numeric_calculation():
    r = ex("Compare the year-over-year revenue growth rate for 2024 and 2025.")
    assert T.NUMERICAL in r.types
    assert T.CALCULATION in r.types
    assert any(
        "percentage_change" in requirement.operations
        for requirement in r.requirements
    )


def test_revenue_growth_drivers_with_explicit_percentage_request_is_numeric():
    r = ex("Explain the revenue growth drivers and calculate the percentage change.")
    assert T.EXPLANATORY in r.types
    assert T.NUMERICAL in r.types
    assert T.CALCULATION in r.types

def test_risk_factors_is_not_an_explanation_request():
    assert T.EXPLANATORY not in ex("List the risk factors.").types

def test_report_verb_extracts_multiple_financial_metrics():
    r = ex("Report revenue, net income and cash flow from operations.")
    assert r.metric_families == ("revenue", "net_income", "operating_cash_flow")
    assert T.NUMERICAL in r.types


def test_metric_change_with_explanation_keeps_value_and_calculation_needs():
    r = ex("What was the change in revenue and why?")
    assert {T.NUMERICAL, T.CALCULATION, T.EXPLANATORY} <= r.types


def test_rnd_increase_with_explanation_keeps_metric_value_need():
    r = ex("What drove the increase in R&D expense?")
    assert {T.NUMERICAL, T.EXPLANATORY} <= r.types
    assert r.metric_families == ("research_and_development",)


def test_qualitative_revenue_driver_comparison_has_no_numeric_metric_cells():
    r = ex(
        "Identify revenue growth drivers, compare the companies, and explain the differences."
    )
    assert T.EXPLANATORY in r.types
    assert T.COMPARATIVE in r.types
    assert T.NUMERICAL not in r.types
    assert T.CALCULATION not in r.types
    comparative = [x for x in r.requirements if x.requirement_type == T.COMPARATIVE]
    assert len(comparative) == 1
    assert comparative[0].metric_families == ()
