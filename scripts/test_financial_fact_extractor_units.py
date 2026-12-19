from decimal import Decimal
from types import SimpleNamespace

from validation.financial_fact_extractor import (
    _to_billions, normalize_claim_amounts, extract_financial_facts,
    supported_claim_amounts,
)

def item(content, ticker="AAPL", year=2023, metric_name="", unit=None):
    metadata = {"ticker": ticker, "fiscal_year": year, "metric_name": metric_name}
    if unit:
        metadata["unit"] = unit
    chunk = SimpleNamespace(content=content, metadata=metadata, chunk_id="test-chunk")
    return SimpleNamespace(chunk=chunk, chunk_id="test-chunk")

def test_million_billion_trillion_conversion():
    assert _to_billions(Decimal("153306"), "millions") == Decimal("153.306")
    assert _to_billions(Decimal("153.306"), "billions") == Decimal("153.306")
    assert _to_billions(Decimal("0.153306"), "trillions") == Decimal("153.306")

def test_claim_amount_normalizes_units():
    assert normalize_claim_amounts("Revenue was $153.306 billion") == [Decimal("153.306")]
    assert normalize_claim_amounts("Revenue was $153,306 million") == [Decimal("153.306")]

def test_scaled_sec_table_extracts_millions():
    evidence = item("Amounts in millions\nFiscal year 2023 2022\nNet sales 153306 148000", metric_name="net sales")
    facts = extract_financial_facts([evidence])
    assert any(f.metric == "revenue" and f.value_billions == Decimal("153.306") for f in facts)

def test_metadata_scale_and_metric_are_used_for_flattened_row():
    evidence = item("Fiscal year 2023 2022\n153306 148000", metric_name="net sales", unit="USD millions")
    facts = extract_financial_facts([evidence])
    assert any(f.metric == "revenue" and f.value_billions == Decimal("153.306") for f in facts)

def test_claim_supported_by_cited_scaled_table():
    evidence = item("Amounts in millions\nFiscal year 2023 2022\nNet sales 153306 148000", metric_name="net sales")
    allowed = supported_claim_amounts("Apple revenue was $153.306 billion in 2023.", [evidence])
    assert Decimal("153.306") in allowed

def test_wrong_amount_is_not_supported():
    evidence = item("Amounts in millions\nFiscal year 2023 2022\nNet sales 153306 148000", metric_name="net sales")
    allowed = supported_claim_amounts("Apple revenue was $160 billion in 2023.", [evidence])
    assert Decimal("160") not in allowed
