"""Regression tests for the final financial-grounding publication gate."""

import unittest
from types import SimpleNamespace

from generation.answer_generator import AnswerGenerator, AnswerOutputValidationError
from schemas.answer import AnswerCitation, AnswerClaim, GeneratedAnswer, GroundingStatus
from schemas.evidence_validation import ValidatedEvidencePackage


class FinalNumericGateTests(unittest.TestCase):
    def _build(self, claim_text, evidence_values):
        evidence_items = []
        citations = []
        citation_numbers = []
        for index, (chunk_id, ticker, year, content) in enumerate(evidence_values, start=1):
            evidence_items.append(
                SimpleNamespace(
                    chunk_id=chunk_id,
                    chunk=SimpleNamespace(
                        content=content,
                        metadata=SimpleNamespace(ticker=ticker, fiscal_year=year),
                    ),
                )
            )
            citations.append(
                AnswerCitation.model_construct(
                    citation_number=index,
                    chunk_id=chunk_id,
                    embedding_id=f"emb-{index}",
                    ticker=ticker,
                    fiscal_year=year,
                    filing_type=None,
                    source_file="test",
                )
            )
            citation_numbers.append(index)

        claim = AnswerClaim.model_construct(
            claim_number=1,
            text=claim_text,
            citation_numbers=tuple(citation_numbers),
        )
        answer = GeneratedAnswer.model_construct(
            original_query="test query",
            answer_text=claim_text,
            intent=None,
            grounding_status=GroundingStatus.GROUNDED,
            insufficient_evidence=False,
            claims=(claim,),
            citations=tuple(citations),
        )
        package = ValidatedEvidencePackage.model_construct(
            context=None,
            valid_evidence_items=tuple(evidence_items),
            report=None,
        )
        return answer, package

    def _validate(self, answer, package):
        generator = object.__new__(AnswerGenerator)
        generator.validate_financial_grounding(answer, package)

    def test_repaired_answer_with_added_precision_is_rejected(self):
        answer, package = self._build(
            "Microsoft reported revenue of $198.27\u202fbillion in fiscal 2022.",
            [("msft-2022", "MSFT", 2022,
              "Metric: Revenue Unit: Billions 2022: 198.2")],
        )
        with self.assertRaises(AnswerOutputValidationError):
            self._validate(answer, package)

    def test_exact_source_value_passes(self):
        answer, package = self._build(
            "Microsoft reported revenue of $198.2 billion in fiscal 2022.",
            [("msft-2022", "MSFT", 2022,
              "Metric: Revenue Unit: Billions 2022: 198.2")],
        )
        self._validate(answer, package)

    def test_exact_change_passes(self):
        answer, package = self._build(
            "Microsoft revenue increased by $13.7 billion.",
            [
                ("msft-2022", "MSFT", 2022,
                 "Metric: Revenue Unit: Billions 2022: 198.2"),
                ("msft-2023", "MSFT", 2023,
                 "Metric: Revenue Unit: Billions 2023: 211.9"),
            ],
        )
        self._validate(answer, package)

    def test_unsupported_change_precision_is_rejected(self):
        answer, package = self._build(
            "Microsoft revenue increased by $13.645 billion.",
            [
                ("msft-2022", "MSFT", 2022,
                 "Metric: Revenue Unit: Billions 2022: 198.2"),
                ("msft-2023", "MSFT", 2023,
                 "Metric: Revenue Unit: Billions 2023: 211.9"),
            ],
        )
        with self.assertRaises(AnswerOutputValidationError):
            self._validate(answer, package)


if __name__ == "__main__":
    unittest.main()
