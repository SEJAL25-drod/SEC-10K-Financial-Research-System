from __future__ import annotations
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import sys
from pathlib import Path

VALIDATION_DIR = Path(__file__).resolve().parent

if str(VALIDATION_DIR) not in sys.path:
    sys.path.insert(0, str(VALIDATION_DIR))

MODULE = Path(__file__).with_name("financial_fact_extractor.py")
spec = importlib.util.spec_from_file_location("financial_fact_extractor_tested", MODULE)
mod = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

def evidence(ticker, year, content, chunk_id):
    chunk = NS(content=content, metadata=NS(ticker=ticker, fiscal_year=year), chunk_id=chunk_id)
    return NS(chunk=chunk, chunk_id=chunk_id)

class FinancialFactExtractorTests(unittest.TestCase):
    def test_structured_financial_chunk(self):
        item = evidence("AAPL", 2021, "Metric: Net sales Unit: Billions 2021: 365.817 2020: 274.515", "a")
        allowed = mod.supported_claim_amounts("Apple net sales were $365.817 billion in FY2021.", [item])
        self.assertIn(mod.Decimal("365.817"), allowed)

    def test_narrative_respectively_year_mapping(self):
        item = evidence("WMT", 2023, "Our working capital deficit was $16.5 billion and $6.3 billion as of January 31, 2023 and 2022, respectively.", "w")
        facts = mod.extract_financial_facts([item])
        values = {(f.fiscal_year, f.value_billions) for f in facts}
        self.assertIn((2023, mod.Decimal("16.5")), values)
        self.assertIn((2022, mod.Decimal("6.3")), values)

    def test_same_metric_year_difference(self):
        item = evidence("WMT", 2023, "Our working capital deficit was $16.5 billion and $6.3 billion as of January 31, 2023 and 2022, respectively.", "w")
        allowed = mod.supported_claim_amounts("Working capital deficit increased by $10.2 billion.", [item])
        self.assertIn(mod.Decimal("10.2"), allowed)

    def test_does_not_authorize_difference_without_change_language(self):
        item = evidence("AAPL", 2021, "Metric: Net sales Unit: Billions 2021: 365.817 2020: 274.515", "a")
        allowed = mod.supported_claim_amounts("Apple net sales were $91.302 billion in FY2021.", [item])
        self.assertNotIn(mod.Decimal("91.302"), allowed)

    def test_table_millions_normalized_to_billions(self):
        item = evidence("WMT", 2023, "Context: January 31, (Amounts in millions) 2023 2022 Accrued liabilities 3,312 2,752", "t")
        allowed = mod.supported_claim_amounts("Accrued liabilities were $3.312 billion in FY2023 and $2.752 billion in FY2022.", [item])
        self.assertIn(mod.Decimal("3.312"), allowed)
        self.assertIn(mod.Decimal("2.752"), allowed)

    def test_cross_company_values_not_combined(self):
        a = evidence("AAPL", 2022, "Metric: Net sales Unit: Billions 2022: 394", "a")
        m = evidence("MSFT", 2022, "Metric: Revenue Unit: Billions 2022: 198.2", "m")
        allowed = mod.supported_claim_amounts("Revenue increased by $195.8 billion.", [a, m])
        self.assertNotIn(mod.Decimal("195.8"), allowed)

    def test_million_and_billion_are_equivalent(self):
        million = evidence("AAPL", 2021, "Total net sales were $365,817 million in fiscal year 2021.", "m1")
        billion = evidence("AAPL", 2021, "Total net sales were $365.817 billion in fiscal year 2021.", "b1")
        from_million = mod.supported_claim_amounts("Apple net sales were $365.817 billion in FY2021.", [million])
        from_billion = mod.supported_claim_amounts("Apple net sales were $365,817 million in FY2021.", [billion])
        self.assertIn(mod.Decimal("365.817"), from_million)
        self.assertIn(mod.Decimal("365.817"), from_billion)

    def test_short_unit_suffixes(self):
        item = evidence("META", 2023, "Business acquisitions had total purchase consideration of $467M in 2023.", "meta")
        allowed = mod.supported_claim_amounts("Meta purchase consideration was $0.467B in 2023.", [item])
        self.assertIn(mod.Decimal("0.467"), allowed)

    def test_acquisition_cash_flow_metric(self):
        item = evidence("MSFT", 2023, "Cash used for acquisitions, net of cash acquired, was $1.67 billion in fiscal year 2023.", "msft")
        allowed = mod.supported_claim_amounts("Microsoft cash used for acquisitions was $1.670 billion in FY2023.", [item])
        self.assertIn(mod.Decimal("1.67"), allowed)

    def test_claim_amount_must_be_cited(self):
        item = evidence("META", 2023, "Business acquisitions had total purchase consideration of $467 million in 2023.", "meta")
        allowed = mod.supported_claim_amounts("Meta purchase consideration was $0.500 billion in 2023.", [item])
        self.assertNotIn(mod.Decimal("0.5"), allowed)

    def test_metadata_mapping_is_supported(self):
        item = {
            "chunk_id": "dict1",
            "chunk": {
                "content": "Revenue was $12.5 billion in fiscal year 2023.",
                "metadata": {"ticker": "ABC", "fiscal_year": 2023},
            },
        }
        allowed = mod.supported_claim_amounts("Revenue was $12.5 billion in FY2023.", [item])
        self.assertIn(mod.Decimal("12.5"), allowed)


if __name__ == "__main__":
    unittest.main()
