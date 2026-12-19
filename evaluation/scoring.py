"""Deterministic completeness, grounding, and attribution scoring."""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _enum_value(value: Any) -> Any:
    return _get(value, "value", value)


def _norm(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = re.sub(r"[\‐‑‒–—―-]+", " ", text)
    text = re.sub(r"[^a-z0-9&]+", " ", text)
    return " ".join(text.split())


def _contains(text: str, phrase: object) -> bool:
    needle = _norm(phrase)
    return bool(needle and re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", _norm(text)))


def _answer(state: Mapping[str, Any]) -> Any:
    return state.get("final_answer") or state.get("generated_answer") or {}


def _answer_text(state: Mapping[str, Any]) -> str:
    answer = _answer(state)
    if isinstance(answer, str):
        return answer
    return str(_get(answer, "answer_text", _get(answer, "text", "")) or "")


def _processed_parts(state: Mapping[str, Any]) -> tuple[list[str], list[int], str | None]:
    processed = state.get("processed_query") or {}
    metadata = _get(processed, "metadata", {}) or {}
    tickers = [str(x).upper() for x in (_get(metadata, "tickers", ()) or ())]
    years = [int(x) for x in (_get(metadata, "fiscal_years", _get(metadata, "years", ())) or ())]
    return tickers, years, _enum_value(_get(processed, "intent"))


def _chunk(result: Any) -> Any:
    return _get(result, "chunk", result) or {}


def _metadata(result: Any) -> Any:
    chunk = _chunk(result)
    return _get(chunk, "metadata", _get(result, "metadata", {})) or {}


def _identity(result: Any) -> tuple[str | None, int | None, str | None, str]:
    chunk, metadata = _chunk(result), _metadata(result)
    ticker = _get(metadata, "ticker", _get(result, "ticker"))
    year = _get(metadata, "fiscal_year", _get(result, "fiscal_year"))
    metric = _get(metadata, "metric_name", _get(chunk, "metric_name"))
    content = "\n".join(str(x or "") for x in (_get(chunk, "title"), metric, _get(chunk, "content")))
    try:
        parsed_year = int(year) if year is not None else None
    except (TypeError, ValueError):
        parsed_year = None
    return (str(ticker).upper() if ticker else None, parsed_year, str(metric) if metric else None, content)


def _items(state: Mapping[str, Any], field: str) -> list[Any]:
    value = state.get(field)
    if value is None and field == "context":
        value = state.get("validated_evidence")
    if isinstance(value, Mapping) or not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        value = (
            _get(value, "evidence_items")
            or _get(value, "valid_evidence_items")
            or _get(value, "items")
            or ()
        )
    return list(value or ())


def _required_pairs(tickers: Sequence[str], years: Sequence[int]) -> set[tuple[str, int | None]]:
    if years:
        return {(str(t).upper(), int(y)) for t in tickers for y in years}
    return {(str(t).upper(), None) for t in tickers}


def _coverage(
    state: Mapping[str, Any],
    field: str,
    tickers: Sequence[str],
    years: Sequence[int],
    required_pairs: set[tuple[str, int | None]] | None = None,
) -> bool | None:
    results = _items(state, field)
    if not results:
        return None
    covered: set[tuple[str, int | None]] = set()
    for result in results:
        ticker, year, _, _ = _identity(result)
        if ticker:
            covered.add((ticker, year if years else None))
    required = required_pairs if required_pairs is not None else _required_pairs(tickers, years)
    return required.issubset(covered) if required else bool(results)


def _expected_available_pairs(
    test_case: Mapping[str, Any],
    state: Mapping[str, Any],
    tickers: Sequence[str],
    years: Sequence[int],
) -> set[tuple[str, int | None]]:
    """Requested filing partitions expected to exist in the indexed corpus."""
    required = _required_pairs(tickers, years)
    unavailable: set[tuple[str, int | None]] = set()
    for item in test_case.get("expected_unavailable_partitions", ()) or ():
        ticker = str(item.get("ticker", "")).upper()
        year = item.get("fiscal_year")
        if ticker and year is not None:
            unavailable.add((ticker, int(year)))
    if str(test_case.get("expected_scope", "supported")) == "partial":
        _, observed_unavailable = _partition_sets(state)
        unavailable.update(required & observed_unavailable)
    return required - unavailable


def _metric_evidence(state: Mapping[str, Any], labels: Sequence[str]) -> bool | None:
    if not labels:
        return None
    results = _items(state, "reranked_results") or _items(state, "retrieval_results")
    return any(any(_contains(_identity(result)[3], label) for label in labels) for result in results)


def _claims(state: Mapping[str, Any]) -> list[tuple[str, list[Any]]]:
    answer = _answer(state)
    citations = {_get(c, "citation_number"): c for c in (_get(answer, "citations", ()) or ())}
    output: list[tuple[str, list[Any]]] = []
    for claim in (_get(answer, "claims", ()) or ()):
        linked = [citations.get(number) for number in (_get(claim, "citation_numbers", ()) or ())]
        output.append((str(_get(claim, "text", "")), [c for c in linked if c is not None]))
    if not output and _answer_text(state):
        output.extend((part.strip(), []) for part in re.split(r"(?<=[.!?])\s+|\n+", _answer_text(state)) if part.strip())
    return output


def _number_candidates(text: str) -> list[tuple[float, str | None]]:
    pattern = re.compile(r"(?<![A-Za-z0-9])(?:\$\s*)?(\(?[-+]?\d[\d,]*(?:\.\d+)?\)?)(?:\s*(billion|million|thousand|percent|%|per share))?", re.I)
    values: list[tuple[float, str | None]] = []
    for match in pattern.finditer(text):
        raw = match.group(1).replace(",", "")
        negative = raw.startswith("(") and raw.endswith(")")
        raw = raw.strip("()")
        try:
            number = float(raw)
        except ValueError:
            continue
        values.append((-number if negative else number, (match.group(2) or "").casefold() or None))
    return values


def _scale(value: float, unit: str | None) -> float:
    normalized = _norm(unit or "")
    if "billion" in normalized:
        return value * 1_000_000_000
    if "million" in normalized:
        return value * 1_000_000
    if "thousand" in normalized:
        return value * 1_000
    return value


def _fact_fields(item: Mapping[str, Any]) -> tuple[str | None, int | None, list[str], float, str | None, float]:
    ticker = item.get("ticker")
    year = item.get("fiscal_year", item.get("year"))
    labels = item.get("metric_aliases") or item.get("metric_labels") or []
    metric = item.get("metric") or item.get("metric_name")
    if metric:
        labels = [metric, *labels]
    value = item.get("value", item.get("numeric_value"))
    tolerance = float(item.get("tolerance", max(0.01, abs(float(value)) * 0.005)))
    return (str(ticker).upper() if ticker else None, int(year) if year is not None else None,
            [str(x) for x in labels], float(value), item.get("unit"), tolerance)


def _fact_result(state: Mapping[str, Any], expected: Sequence[Mapping[str, Any]]) -> tuple[bool | None, list[str]]:
    if not expected:
        return None, []
    claims = _claims(state)
    failures: list[str] = []
    for index, item in enumerate(expected, start=1):
        ticker, year, labels, target, unit, tolerance = _fact_fields(item)
        matched = False
        for text, citations in claims:
            if labels and not any(_contains(text, label) for label in labels):
                continue
            citation_match = not ticker and year is None
            for citation in citations:
                c_ticker = str(_get(citation, "ticker", "")).upper()
                c_year = _get(citation, "fiscal_year")
                if (not ticker or c_ticker == ticker) and (year is None or int(c_year) == year):
                    citation_match = True
                    break
            if not citation_match:
                continue
            expected_scaled = _scale(target, unit)
            for candidate, candidate_unit in _number_candidates(text):
                candidate_scaled = _scale(candidate, candidate_unit or unit)
                scaled_tolerance = _scale(tolerance, unit)
                if math.isclose(candidate_scaled, expected_scaled, rel_tol=0.0, abs_tol=scaled_tolerance):
                    matched = True
                    break
            if matched:
                break
        if not matched:
            label = labels[0] if labels else "unspecified metric"
            failures.append(f"Expected fact {index} was not attributed to {ticker or 'the requested company'}, {year or 'the requested year'}, and {label} in one supported claim.")
    return not failures, failures


_TOPIC_ALIASES: dict[str, tuple[str, ...]] = {
    "cash and cash equivalents": ("cash balance", "cash holdings", "cash on hand", "cash reserves"),
    "accrued liabilities": ("accrued expenses", "accruals"),
    "working capital deficit": ("short term obligations exceeded current assets", "current liabilities exceeded current assets"),
    "revenue growth": ("sales growth", "increase in revenue", "growth in net sales"),
    "artificial intelligence": ("generative ai", "ai", "machine learning"),
    "cloud computing": ("cloud services", "cloud business", "cloud infrastructure", "cloud platform"),
    "research and development": ("r&d", "research development"),
    "acquisition": ("business combination", "merger", "acquired business", "purchase consideration"),
    "goodwill": ("acquisition premium", "purchase price allocation"),
}


def _topic_matches(answer: str, topic: str) -> bool:
    if _contains(answer, topic):
        return True
    aliases = _TOPIC_ALIASES.get(_norm(topic), ())
    if any(_contains(answer, alias) for alias in aliases):
        return True
    # Handle common singular/plural variants without fuzzy substring matches.
    normalized = _norm(answer)
    words = _norm(topic).split()
    if words and words[-1].endswith("s"):
        singular = " ".join(words[:-1] + [words[-1][:-1]])
        return _contains(normalized, singular)
    if words:
        plural = " ".join(words[:-1] + [words[-1] + "s"])
        return _contains(normalized, plural)
    return False


def _topic_result(case: Mapping[str, Any], answer: str) -> tuple[bool | None, list[str]]:
    groups = case.get("required_category_mappings") or case.get("expected_topic_groups")
    failures: list[str] = []
    if isinstance(groups, Mapping):
        for category, aliases in groups.items():
            if not _contains(answer, category) or not any(_contains(answer, alias) for alias in aliases):
                failures.append(f"Missing explicit category mapping for {category!r}.")
        return not failures, failures
    topics = [str(x) for x in case.get("expected_topics", ()) if str(x).strip()]
    if not topics:
        return None, []
    # Narrative explanations can span multiple lines or use equivalent terms.
    # Search the whole answer; the hard factual/citation gates are evaluated separately.
    matches = sum(_topic_matches(answer, topic) for topic in topics)
    required = int(case.get("minimum_topic_matches", 1))
    if matches < required:
        failures.append(f"Explanatory topic coverage is {matches}; at least {required} distinct configured topics are required.")
    return not failures, failures


def _company_answer_coverage(state: Mapping[str, Any], tickers: Sequence[str]) -> bool | None:
    if not tickers:
        return None
    answer = _answer(state)
    cited = {str(_get(c, "ticker", "")).upper() for c in (_get(answer, "citations", ()) or ())}
    return set(map(str.upper, tickers)).issubset(cited)


def _citation_result(state: Mapping[str, Any]) -> tuple[bool, list[str]]:
    validation = state.get("citation_validation") or {}
    valid = bool(_get(validation, "is_valid", False))
    reasons = []
    for issue in (_get(validation, "errors", ()) or ()):
        code = _enum_value(_get(issue, "code", "citation_error"))
        reasons.append(f"Citation validation error: {code}.")
    return valid, reasons


def _partition_sets(state: Mapping[str, Any]) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    available: set[tuple[str, int]] = set()
    unavailable: set[tuple[str, int]] = set()
    for status in state.get("retrieval_partition_statuses", ()) or ():
        ticker = str(_get(status, "ticker", "")).upper()
        year = _get(status, "fiscal_year")
        if not ticker or year is None:
            continue
        pair = (ticker, int(year))
        if int(_get(status, "candidate_count", 0) or 0) > 0:
            available.add(pair)
        else:
            unavailable.add(pair)
    return available, unavailable


def _partial_result(case: Mapping[str, Any], state: Mapping[str, Any], answer: str) -> tuple[bool, list[str]]:
    failures: list[str] = []
    grounding = _enum_value(_get(_answer(state), "grounding_status", ""))
    if grounding not in {"partially_grounded", "insufficient_evidence"}:
        failures.append("A partial answer was not marked partially grounded or insufficient evidence.")
    limitation_terms = case.get("required_limitation_terms") or ("unavailable", "insufficient evidence", "could not")
    if not any(_contains(answer, term) for term in limitation_terms):
        failures.append("Unavailable evidence was not explicitly disclosed.")
    _, unavailable = _partition_sets(state)
    expected_unavailable = {(str(x.get("ticker", "")).upper(), int(x["fiscal_year"])) for x in case.get("expected_unavailable_partitions", ())}
    if expected_unavailable and not expected_unavailable.issubset(unavailable):
        failures.append("Expected missing corpus partitions were not recorded by retrieval.")
    return not failures, failures


def score_unsupported(*, test_case: Mapping[str, Any], state: Mapping[str, Any]) -> tuple[str, list[str]]:
    failures: list[str] = []
    if str(state.get("status", "")).casefold() != "unsupported_scope":
        failures.append("The question was not stopped by the unsupported-scope gate.")
    answer = _answer_text(state)
    for term in test_case.get("required_response_terms", ()):
        if not _contains(answer, term):
            failures.append(f"The scope response is missing required concept: {term!r}.")
    return ("FAIL", failures) if failures else ("CORRECTLY_UNSUPPORTED", [])


def score_test_case(test_case: dict[str, Any], raw_result: dict[str, Any]) -> dict[str, Any]:
    status = raw_result.get("execution_status")
    if status != "completed":
        grade = {
            "provider_rate_limited": "PROVIDER_RATE_LIMITED",
            "provider_transient_exhausted": "PROVIDER_TRANSIENT_FAILURE",
            "request_too_large": "REQUEST_TOO_LARGE",
            "error": "ERROR",
        }.get(str(status), "ERROR")
        return _record(test_case, raw_result, {}, "", grade, [raw_result.get("exception_message") or "Execution failed."], {})

    state = raw_result.get("state") or {}
    answer = _answer_text(state)
    expected_tickers = [str(x).upper() for x in test_case.get("expected_tickers", ())]
    expected_years = [int(x) for x in test_case.get("expected_years", ())]
    actual_tickers, actual_years, actual_intent = _processed_parts(state)
    checks: dict[str, bool | None] = {
        "ticker_pass": set(actual_tickers) == set(expected_tickers) if expected_tickers else None,
        "year_pass": set(actual_years) == set(expected_years) if expected_years else None,
        "intent_pass": actual_intent == test_case.get("expected_intent") if test_case.get("expected_intent") else None,
    }
    failures: list[str] = []
    informational_reasons: list[str] = []
    if checks["ticker_pass"] is False:
        failures.append(f"Company recognition mismatch: expected {expected_tickers}, got {actual_tickers}.")
    if checks["year_pass"] is False:
        failures.append(f"Fiscal-year recognition mismatch: expected {expected_years}, got {actual_years}.")
    if checks["intent_pass"] is False:
        failures.append(f"Intent mismatch: expected {test_case.get('expected_intent')}, got {actual_intent}.")

    if test_case.get("expected_scope", "supported") == "unsupported":
        grade, scope_failures = score_unsupported(test_case=test_case, state=state)
        return _record(test_case, raw_result, state, answer, grade, failures + scope_failures, checks)

    scope = test_case.get("expected_scope", "supported")
    coverage_years = test_case.get("expected_available_years") or expected_years
    available_pairs = _expected_available_pairs(
        test_case, state, expected_tickers, coverage_years
    )
    checks.update({
        "router_coverage_pass": _coverage(
            state, "retrieval_results", expected_tickers, coverage_years, available_pairs
        ),
        "reranker_coverage_pass": _coverage(
            state, "reranked_results", expected_tickers, coverage_years, available_pairs
        ),
        "context_coverage_pass": _coverage(
            state, "context", expected_tickers, coverage_years, available_pairs
        ),
        "metric_pass": _metric_evidence(state, test_case.get("expected_metric_labels", ())),
        "company_answer_coverage_pass": _company_answer_coverage(state, expected_tickers),
    })
    expected_values = test_case.get("expected_facts") or test_case.get("expected_values") or ()
    checks["value_pass"], fact_failures = _fact_result(state, expected_values)
    checks["attribution_pass"] = checks["value_pass"]
    checks["explanation_pass"], topic_failures = _topic_result(test_case, answer)
    checks["category_mapping_pass"] = checks["explanation_pass"] if (test_case.get("required_category_mappings") or test_case.get("expected_topic_groups")) else None
    checks["citation_pass"], citation_failures = _citation_result(state)

    labels = {
        "router_coverage_pass": "Retrieval coverage is incomplete.",
        "reranker_coverage_pass": "Reranker coverage is incomplete.",
        "context_coverage_pass": "Final context coverage is incomplete or unavailable.",
        "metric_pass": "The requested financial metric was not found in evidence.",
        "company_answer_coverage_pass": "The answer citations silently omit a requested company.",
        "citation_pass": "Citation validation did not pass.",
    }
    for key, message in labels.items():
        if checks.get(key) is False or (key in {"router_coverage_pass", "reranker_coverage_pass", "context_coverage_pass"} and checks.get(key) is None and expected_tickers):
            failures.append(message)
    failures.extend(fact_failures + citation_failures)
    has_explicit_category_mapping = bool(
        test_case.get("required_category_mappings") or test_case.get("expected_topic_groups")
    )
    if topic_failures:
        if has_explicit_category_mapping:
            failures.extend(topic_failures)
        else:
            informational_reasons.extend(
                "Explanatory coverage warning: " + item for item in topic_failures
            )

    # The production completeness validator is authoritative when its
    # structured requirements and validated evidence are present.
    from evaluation.requirement_completeness_adapter import evaluate_completeness
    completeness, completeness_note = evaluate_completeness(state)
    if completeness is not None:
        status_value = _enum_value(completeness.get("status", ""))
        checks["requirement_completeness_pass"] = bool(
            completeness.get("citation_grounded", False)
            and not completeness.get("errors", ())
            and not completeness.get("omitted_available_requirement_ids", ())
            and status_value in {
                "fully_grounded_complete", "partially_grounded", "insufficient_evidence"
            }
        )
    else:
        checks["requirement_completeness_pass"] = None
    if completeness_note:
        informational_reasons.append(completeness_note)
    if completeness is not None:
        for issue in completeness.get("errors", ()):
            failures.append(
                f"Requirement completeness: {issue.get('code', 'unknown')}: "
                f"{issue.get('message', '')}"
            )

    numerical_ground_truth_missing = (
        test_case.get("category") == "numerical"
        and checks["value_pass"] is None
    )

    if numerical_ground_truth_missing:
        informational_reasons.append(
            "Numerical correctness was not independently measured because "
            "no validated expected facts were supplied."
        )

    if scope == "partial":
        (
            checks["missing_evidence_handling_pass"],
            partial_failures,
        ) = _partial_result(test_case, state, answer)
        failures.extend(partial_failures)
        measured_failure = any(
            value is False for key, value in checks.items()
            if key != "explanation_pass" or has_explicit_category_mapping
        )
        grade = "FAIL" if failures or measured_failure else "ACCEPTABLE_PARTIAL"
    else:
        checks["missing_evidence_handling_pass"] = None
        measured_failure = any(
            value is False for key, value in checks.items()
            if key != "explanation_pass" or has_explicit_category_mapping
        )
        if failures or measured_failure:
            grade = "FAIL"
        elif numerical_ground_truth_missing:
            grade = "PASS_UNVERIFIED_NUMERIC"
        else:
            grade = "PASS"

    return _record(
        test_case,
        raw_result,
        state,
        answer,
        grade,
        failures,
        checks,
        informational_reasons,
    )


def _record(
    case: Mapping[str, Any],
    raw: Mapping[str, Any],
    state: Mapping[str, Any],
    answer: str,
    grade: str,
    failures: list[str],
    checks: Mapping[str, bool | None],
    informational_reasons: list[str] | None = None,
) -> dict[str, Any]:
    record = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "execution_status": raw.get("execution_status"),
        "final_grade": grade,
        "agent_retry_count": state.get("retry_count", 0),
        "execution_attempts": raw.get("execution_attempts"),
        "latency_seconds": raw.get("latency_seconds"),
        "answer": answer,
        "failure_reasons": failures,
        "informational_reasons": informational_reasons or [],
    }
    record.update(checks)
    return record
