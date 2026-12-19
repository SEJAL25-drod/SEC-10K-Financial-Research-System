from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.financial_fact_extractor import extract_financial_facts, supported_claim_amounts
from validation.xbrl_runtime_resolver import XBRLRuntimeResolver


def _item(content: str, year: int, ticker: str = "AAPL"):
    chunk = SimpleNamespace(
        content=content,
        metadata=SimpleNamespace(ticker=ticker, fiscal_year=year, metric_name=""),
        chunk_id="test-table-row",
    )
    return SimpleNamespace(chunk=chunk, chunk_id="test-table-row")


def test_apple_regional_revenue_uses_existing_filing_html():
    # Point this at the repository's existing sec_data directory.
    repo_root = Path(__file__).resolve().parents[1]
    resolver = XBRLRuntimeResolver(repo_root / "sec_data")
    if not resolver.filing_path("AAPL", 2021).is_file():
        pytest.skip("Run this integration test from the project root with sec_data present.")
    item = _item("Net sales by geographic segment\nFiscal years 2021 2020\nAmericas | 153,306 | 137,006", 2021)
    facts = extract_financial_facts([item], xbrl_resolver=resolver)
    values = {(f.fiscal_year, f.value_billions) for f in facts if f.metric == "revenue"}
    assert (2021, Decimal("153.306")) in values


def test_no_html_match_does_not_guess_units(tmp_path):
    resolver = XBRLRuntimeResolver(tmp_path / "sec_data")
    item = _item("Americas | 2023: 162,560 | 2022: 169,658", 2023)
    facts = extract_financial_facts([item], xbrl_resolver=resolver)
    assert facts == []


def test_explicitly_scaled_table_still_works():
    item = _item("Amounts in millions\nYears: 2023 2022\nNet sales 162,560 169,658", 2023)
    facts = extract_financial_facts([item], xbrl_resolver=XBRLRuntimeResolver("/missing"))
    assert Decimal("162.560") in {f.value_billions for f in facts}
    assert Decimal("169.658") in {f.value_billions for f in facts}


def test_supported_claim_amounts_includes_runtime_resolved_values():
    repo_root = Path(__file__).resolve().parents[1]
    resolver = XBRLRuntimeResolver(repo_root / "sec_data")
    if not resolver.filing_path("AAPL", 2021).is_file():
        pytest.skip("Run this integration test from the project root with sec_data present.")
    item = _item("Net sales by geographic segment\nFiscal years 2021 2020\nAmericas | 153,306 | 137,006", 2021)
    allowed = supported_claim_amounts(
        "Americas net sales were $153.306 billion in FY2021.",
        [item],
        xbrl_resolver=resolver,
    )
    assert Decimal("153.306") in allowed
