"""Focused regression tests for numeric precision and completeness status.

Run from the project root after copying the replacement files:
    python -m unittest tests.test_numeric_precision_guard -v
"""
import unittest
from types import SimpleNamespace as NS

from generation.answer_generator import AnswerGenerator, AnswerOutputValidationError
from schemas.requirement_completeness import CompletenessStatus
from validation.requirement_completeness_validator import RequirementCompletenessValidator


def financial_item(chunk_id, ticker, year, metric, value):
    content = (
        f"Statement: Income Statement Section: Financial Statements "
        f"Metric: {metric} Unit: Billions {year}: {value}"
    )
    return NS(
        chunk_id=chunk_id,
        chunk=NS(
            content=content,
            metadata=NS(ticker=ticker, fiscal_year=year),
        ),
    )


class NumericPrecisionGuardTests(unittest.TestCase):
    def setUp(self):
        self.items = (
            financial_item("a22", "AAPL", 2022, "Net sales", "394"),
            financial_item("a23", "AAPL", 2023, "Net sales", "383"),
            financial_item("m22", "MSFT", 2022, "Revenue", "198.2"),
            financial_item("m23", "MSFT", 2023, "Revenue", "211.9"),
        )

    def test_exact_source_values_and_exact_changes_pass(self):
        AnswerGenerator._validate_financial_amount_precision(
            claim_text=(
                "Apple reported 394 billion and 383 billion; "
                "Microsoft reported 198.2 billion and 211.9 billion. "
                "The changes were 11 billion and 13.7 billion."
            ),
            cited_items=self.items,
        )

    def test_added_decimal_precision_fails(self):
        with self.assertRaises(AnswerOutputValidationError):
            AnswerGenerator._validate_financial_amount_precision(
                claim_text="Apple reported 394.328 billion in FY2022.",
                cited_items=self.items,
            )

    def test_incorrect_change_fails(self):
        with self.assertRaises(AnswerOutputValidationError):
            AnswerGenerator._validate_financial_amount_precision(
                claim_text="Microsoft revenue increased by 13.6 billion.",
                cited_items=self.items,
            )


    def test_difference_between_companies_is_rejected(self):
        with self.assertRaises(AnswerOutputValidationError):
            AnswerGenerator._validate_financial_amount_precision(
                claim_text="Revenue changed by 195.8 billion.",
                cited_items=(self.items[0], self.items[2]),
            )

    def test_difference_between_different_metrics_is_rejected(self):
        revenue = financial_item("a22", "AAPL", 2022, "Revenue", "394")
        net_income = financial_item("a23", "AAPL", 2023, "Net income", "99")
        with self.assertRaises(AnswerOutputValidationError):
            AnswerGenerator._validate_financial_amount_precision(
                claim_text="Revenue changed by 295 billion.",
                cited_items=(revenue, net_income),
            )

    def test_same_company_and_metric_across_years_allows_exact_change(self):
        AnswerGenerator._validate_financial_amount_precision(
            claim_text="Revenue decreased by 11 billion.",
            cited_items=(self.items[0], self.items[1]),
        )

    def test_answer_text_amounts_are_checked_by_same_guard(self):
        with self.assertRaises(AnswerOutputValidationError):
            AnswerGenerator._validate_financial_amount_precision(
                claim_text=(
                    "Apple revenue was 394 billion. "
                    "An unsupported figure was 999 billion."
                ),
                cited_items=(self.items[0],),
            )


    def test_conservative_partial_label_does_not_fail_full_coverage(self):
        self.assertFalse(
            RequirementCompletenessValidator._grounding_inconsistent(
                grounding="partially_grounded",
                insufficient=False,
                expected=CompletenessStatus.FULLY_GROUNDED_COMPLETE,
            )
        )


if __name__ == "__main__":
    unittest.main()
