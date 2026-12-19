"""Regression tests for opt-in corpus-wide company discovery.

Run from the project root after applying the overlay:
    python -m unittest tests.test_entity_discovery_additive -v
"""
import unittest

from query.requirements_extractor import extract_requirements


class EntityDiscoveryRequirementTests(unittest.TestCase):
    def test_explicit_company_discovery_adds_new_requirement(self):
        result = extract_requirements(
            "Which companies disclosed material business combinations in their 10-K filings?"
        )
        kinds = {item.requirement_type.value for item in result.requirements}
        self.assertIn("entity_discovery", kinds)

    def test_company_specific_ma_question_does_not_activate_discovery(self):
        result = extract_requirements(
            "What acquisitions did Microsoft disclose in its 2025 10-K?"
        )
        kinds = {item.requirement_type.value for item in result.requirements}
        self.assertNotIn("entity_discovery", kinds)

    def test_regular_financial_question_does_not_activate_discovery(self):
        result = extract_requirements(
            "What was Apple's total revenue in fiscal year 2023?"
        )
        kinds = {item.requirement_type.value for item in result.requirements}
        self.assertNotIn("entity_discovery", kinds)
        self.assertIn("numerical", kinds)


if __name__ == "__main__":
    unittest.main()
