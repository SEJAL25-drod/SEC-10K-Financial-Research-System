from evaluation.scoring import _topic_matches, _topic_result
from schemas.requirement_completeness import (
    CompletenessStatus,
    RequirementCompletenessIssue,
    RequirementCompletenessResult,
)


def _result(status, *, errors=(), omitted=(), grounded=True):
    applicable = ("r1", "r2")
    supported = ("r1",)
    covered = ("r1",)
    unsupported = ("r2",)
    return RequirementCompletenessResult(
        status=status,
        is_complete=(status == CompletenessStatus.FULLY_GROUNDED_COMPLETE and grounded and not errors),
        citation_grounded=grounded,
        applicable_requirement_ids=applicable,
        evidence_supported_requirement_ids=supported,
        answer_covered_requirement_ids=covered,
        unsupported_requirement_ids=unsupported,
        omitted_available_requirement_ids=omitted,
        errors=errors,
    )


def test_partial_answer_can_be_published_without_being_complete():
    result = _result(CompletenessStatus.PARTIALLY_GROUNDED)
    assert result.is_publishable is True
    assert result.is_complete is False


def test_omitted_available_requirement_is_never_publishable():
    issue = RequirementCompletenessIssue(
        code="available_evidence_omitted",
        message="A supported requirement was omitted.",
        requirement_id="r1",
        supported_by_available_evidence=True,
    )
    # Consistent sets: r1 is supported but not covered.
    result = RequirementCompletenessResult(
        status=CompletenessStatus.INCOMPLETE_AVAILABLE_EVIDENCE,
        is_complete=False,
        citation_grounded=True,
        applicable_requirement_ids=("r1",),
        evidence_supported_requirement_ids=("r1",),
        answer_covered_requirement_ids=(),
        unsupported_requirement_ids=(),
        omitted_available_requirement_ids=("r1",),
        errors=(issue,),
    )
    assert result.is_publishable is False


def test_invalid_citations_are_never_publishable():
    result = _result(CompletenessStatus.PARTIALLY_GROUNDED, grounded=False)
    assert result.is_publishable is False


def test_explanatory_topic_aliases_accept_equivalent_wording():
    assert _topic_matches("Cash holdings declined while accrued expenses increased.", "cash and cash equivalents")
    assert _topic_matches("Cloud infrastructure and generative AI investments expanded.", "artificial intelligence")


def test_topic_scoring_checks_across_answer_lines():
    ok, failures = _topic_result(
        {"expected_topics": ["cash and cash equivalents", "accrued liabilities"], "minimum_topic_matches": 2},
        "Cash balance declined.\nAccrued expenses rose.",
    )
    assert ok is True
    assert failures == []
