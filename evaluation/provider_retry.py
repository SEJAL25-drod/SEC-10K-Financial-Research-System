"""Provider-error classification and bounded evaluation retry handling."""
from __future__ import annotations

import random
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TypeVar

T = TypeVar("T")


class ProviderRetryError(RuntimeError):
    """Base error for evaluation-level provider handling."""


class RequestTooLargeError(ProviderRetryError):
    """An unchanged request is too large and must not be retried."""


class ProviderAttemptsExhaustedError(ProviderRetryError):
    """Temporary provider failures persisted through the retry limit."""

    def __init__(self, message: str, *, classification: str, attempts: int) -> None:
        super().__init__(message)
        self.classification = classification
        self.attempts = attempts


@dataclass(frozen=True, slots=True)
class ProviderFailure:
    classification: str
    retryable: bool
    status_code: int | None


def walk_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield the exception and every cause/context exactly once."""
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if current.__context__ is not None:
            pending.append(current.__context__)
        if current.__cause__ is not None:
            pending.append(current.__cause__)


def exception_chain_text(exc: BaseException) -> str:
    return "\n".join(
        f"{type(item).__name__}: {item}" for item in walk_exception_chain(exc)
    ).casefold()


def _status_code(exc: BaseException) -> int | None:
    for item in walk_exception_chain(exc):
        for candidate in (item, getattr(item, "response", None)):
            raw = getattr(candidate, "status_code", None)
            try:
                if raw is not None:
                    return int(raw)
            except (TypeError, ValueError):
                continue
    text = exception_chain_text(exc)
    match = re.search(r"(?:error|status) code:\s*(\d{3})", text)
    return int(match.group(1)) if match else None


def classify_provider_failure(exc: BaseException) -> ProviderFailure:
    """Classify size, rate-limit, transient, and non-provider failures."""
    status = _status_code(exc)
    text = exception_chain_text(exc)
    size_terms = (
        "estimated request exceeds configured budget",
        "request exceeds configured budget",
        "request too large",
        "prompt too large",
        "reduce your message size",
        "context length exceeded",
        "maximum context length",
        "requested tokens exceed",
    )
    if any(
        isinstance(item, RequestTooLargeError)
        or type(item).__name__ == "GroqRequestBudgetError"
        for item in walk_exception_chain(exc)
    ) or status == 413 or any(term in text for term in size_terms):
        return ProviderFailure("provider_request_too_large", False, status or 413)

    rate_terms = (
        "rate limit reached",
        "too many requests",
        "tokens per minute",
        "requests per minute",
    )
    if status == 429 or any(term in text for term in rate_terms):
        return ProviderFailure("provider_rate_limited", True, status or 429)

    transient_terms = (
        "temporarily unavailable",
        "timeout",
        "timed out",
        "connection reset",
        "connection error",
        "service unavailable",
        "bad gateway",
        "gateway timeout",
        "internal server error",
    )
    if status in {500, 502, 503, 504} or any(term in text for term in transient_terms):
        return ProviderFailure("provider_transient", True, status)
    return ProviderFailure("agent_error", False, status)


def is_request_too_large(exc: BaseException) -> bool:
    return classify_provider_failure(exc).classification == "provider_request_too_large"


def is_transient_provider_error(exc: BaseException) -> bool:
    return classify_provider_failure(exc).retryable


def extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Read numeric/date Retry-After headers or provider delay text."""
    for item in walk_exception_chain(exc):
        response = getattr(item, "response", None)
        headers = getattr(response, "headers", None)
        if headers is not None:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw is not None:
                try:
                    return max(0.0, float(raw))
                except (TypeError, ValueError):
                    try:
                        when = parsedate_to_datetime(str(raw))
                        if when.tzinfo is None:
                            when = when.replace(tzinfo=timezone.utc)
                        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        pass
        match = re.search(
            r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*"
            r"(milliseconds?|ms|seconds?|s)?",
            str(item),
            flags=re.IGNORECASE,
        )
        if match:
            delay = float(match.group(1))
            if (match.group(2) or "s").casefold().startswith("m"):
                delay /= 1000.0
            return max(0.0, delay)
    return None


def execute_with_backoff(
    operation: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay_seconds: float = 5.0,
    maximum_delay_seconds: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[float, float], float] = random.uniform,
    on_retry: Callable[[int, float, ProviderFailure], None] | None = None,
) -> tuple[T, int]:
    """Retry only transient provider failures using bounded backoff."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")
    if base_delay_seconds < 0 or maximum_delay_seconds < 0:
        raise ValueError("Retry delays must be non-negative.")
    last_error: Exception | None = None
    last_failure: ProviderFailure | None = None
    for attempt_index in range(max_attempts):
        attempt = attempt_index + 1
        try:
            return operation(), attempt
        except Exception as exc:
            failure = classify_provider_failure(exc)
            last_error, last_failure = exc, failure
            if failure.classification == "provider_request_too_large":
                raise RequestTooLargeError(
                    "The provider request is too large. Reduce the prompt or evidence context."
                ) from exc
            if not failure.retryable:
                raise
            if attempt == max_attempts:
                break
            suggested = extract_retry_after_seconds(exc) or 0.0
            delay = max(suggested, base_delay_seconds * (2**attempt_index))
            delay = min(maximum_delay_seconds, delay + jitter(0.0, 2.0))
            if on_retry is not None:
                on_retry(attempt, delay, failure)
            else:
                print(f"Transient provider error on attempt {attempt}; waiting {delay:.1f}s.")
            sleep(delay)
    classification = (last_failure.classification if last_failure else "provider_transient")
    raise ProviderAttemptsExhaustedError(
        f"Temporary provider failures persisted after {max_attempts} attempts.",
        classification=classification,
        attempts=max_attempts,
    ) from last_error
