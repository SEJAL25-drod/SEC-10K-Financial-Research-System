"""Read-only adapter: reconstruct missing requirements using an existing extractor."""
from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any


def _get(value: Any, field: str, default: Any = None) -> Any:
    return value.get(field, default) if isinstance(value, Mapping) else getattr(value, field, default)


def _object(value: Any) -> Any:
    if isinstance(value, Mapping):
        return SimpleNamespace(**{k: _object(v) for k, v in value.items() if isinstance(k, str) and k.isidentifier()})
    if isinstance(value, (list, tuple)):
        return tuple(_object(v) for v in value)
    return value


def _extractor():
    configured = os.getenv("EVALUATION_REQUIREMENTS_EXTRACTOR", "").strip()
    candidates = [configured] if configured else [
        "utils.evidence_requirement_extractor:extract_requirements",
        "utils.evidence_requirements_extractor:extract_requirements",
        "utils.requirement_extractor:extract_requirements",
        "validation.evidence_requirement_extractor:extract_requirements",
    ]
    for candidate in candidates:
        module_name, separator, function_name = candidate.partition(":")
        if not separator:
            continue
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name or module_name.startswith((exc.name or "") + "."):
                continue
            return None, f"Extractor dependency missing: {exc}"
        function = getattr(module, function_name, None)
        if callable(function):
            return function, None
    return None, ("Existing extract_requirements function not found. Set "
                  "EVALUATION_REQUIREMENTS_EXTRACTOR=actual.module:extract_requirements; "
                  "completeness not evaluated.")


def evaluate_completeness(state: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Return completeness result or explicit unmeasured reason; never mutate state."""
    processed = state.get("processed_query")
    if not processed:
        return None, "Processed query unavailable; completeness not evaluated."
    requirements = _get(processed, "requirements")
    if not _get(requirements, "requirements"):
        question = state.get("original_query") or _get(processed, "original_query")
        if not isinstance(question, str) or not question.strip():
            return None, "Original question unavailable; completeness not evaluated."
        extractor, reason = _extractor()
        if extractor is None:
            return None, reason
        try:
            requirements = extractor(question, is_comparison=bool(_get(_get(processed, "metadata"), "is_comparison", False)))
        except Exception as exc:
            return None, f"Requirements extraction failed: {type(exc).__name__}: {exc}"
        if not _get(requirements, "requirements"):
            return None, "No structured requirements extracted; completeness not evaluated."
    evidence = state.get("validated_evidence")
    answer = state.get("final_answer") or state.get("generated_answer")
    citation = state.get("citation_validation")
    if not evidence or not answer or not citation:
        return None, "Validated evidence, generated answer, or citation result unavailable."
    adapted = dict(processed) if isinstance(processed, Mapping) else (
        processed.model_dump(mode="python") if hasattr(processed, "model_dump") else vars(processed).copy()
    )
    adapted["requirements"] = requirements
    from validation.requirement_completeness_validator import RequirementCompletenessValidator
    result = RequirementCompletenessValidator().validate(
        processed_query=_object(adapted),
        validated_evidence=_object(evidence),
        generated_answer=_object(answer),
        citation_validation=_object(citation),
        partition_statuses=_object(state.get("retrieval_partition_statuses") or ()),
    )
    return result.model_dump(mode="json"), None
