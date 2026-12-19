from decimal import Decimal

from validation.financial_fact_extractor import (
    extract_financial_facts,
    supported_claim_amounts,
)

def _item(ticker, year, content, chunk_id="test"):
    return {"chunk": {"metadata": {"ticker": ticker, "fiscal_year": year}, "content": content}, "chunk_id": chunk_id}


def test_microsoft_acquisition_amounts_are_extracted_with_years():
    content = (
        "For example, in March 2021 we completed our acquisition of ZeniMax Media Inc. for $8.1 billion, "
        "and in March 2022 we completed our acquisition of Nuance Communications, Inc. for $18.8 billion. "
        "In January 2023 we announced a definitive agreement to acquire Activision Blizzard, Inc. for $68.7 billion."
    )
    facts = extract_financial_facts([_item("MSFT", 2023, content)])
    observed = {(f.fiscal_year, f.value_billions) for f in facts}
    assert (2021, Decimal("8.1")) in observed
    assert (2022, Decimal("18.8")) in observed
    assert (2023, Decimal("68.7")) in observed


def test_walmart_working_capital_values_are_supported_but_unseen_amount_is_not():
    content = (
        "Our working capital deficit was $16.5 billion and $6.3 billion as of January 31, 2023 and 2022, respectively."
    )
    item = _item("WMT", 2023, content)
    assert Decimal("16.5") in supported_claim_amounts("working capital deficit was $16.5 billion", [item])
    assert Decimal("6.3") in supported_claim_amounts("working capital deficit was $6.3 billion", [item])
    assert Decimal("2.8") not in supported_claim_amounts("working capital deficit was $2.8 billion", [item])
