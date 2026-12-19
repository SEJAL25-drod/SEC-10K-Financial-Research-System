"""Real Groq implementation of the project's provider-neutral StructuredLLMClient.

Uses GROQ_API_KEY from the environment or config.companies.
Uses Groq strict structured outputs with a provider-compatible schema copy.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import time
from typing import Any, Mapping

from groq import Groq

from config.companies import GROQ_API_KEY, GROQ_MODEL
from query.llm_interpreter import StructuredLLMClient

logger = logging.getLogger(__name__)


class GroqRequestBudgetError(RuntimeError):
    """The request exceeds the configured token budget."""


class GroqStructuredOutputError(RuntimeError):
    """The provider could not produce valid structured JSON."""


def _make_groq_strict_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Make a strict-provider schema without mutating application constraints.

    Length and array-size constraints remain in the original application
    schema, where local validation can continue to enforce them.
    """
    result = copy.deepcopy(dict(schema))
    unsupported_constraints = {"minLength", "maxLength", "minItems", "maxItems"}

    def clean(node: Any) -> None:
        if isinstance(node, dict):
            for key in list(node):
                if key in unsupported_constraints:
                    del node[key]
                else:
                    clean(node[key])
        elif isinstance(node, list):
            for item in node:
                clean(item)

    clean(result)
    return result


class GroqStructuredLLMClient:
    """Real Groq client implementing StructuredLLMClient."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        request_token_budget: int | None = None,
    ) -> None:
        key = api_key or os.getenv("GROQ_API_KEY") or GROQ_API_KEY
        if not isinstance(key, str) or not key.strip():
            raise RuntimeError(
                "GROQ_API_KEY is empty. Set the GROQ_API_KEY environment "
                "variable or configure it in companies.py."
            )

        resolved_model = model or os.getenv("GROQ_MODEL") or GROQ_MODEL
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise RuntimeError("GROQ_MODEL must be a non-empty string.")

        # Preserve the existing organization-wide TPM safety guard.
        resolved_completion_tokens = (
            max_completion_tokens
            if max_completion_tokens is not None
            else int(os.getenv("GROQ_MAX_COMPLETION_TOKENS", "2400"))
        )
        configured_request_budget = (
            request_token_budget
            if request_token_budget is not None
            else int(os.getenv("GROQ_REQUEST_TOKEN_BUDGET", "6800"))
        )
        provider_tpm_limit = int(os.getenv("GROQ_PROVIDER_TPM_LIMIT", "8000"))
        provider_safety_margin = int(
            os.getenv("GROQ_PROVIDER_SAFETY_MARGIN", "400")
        )
        if provider_tpm_limit < 1024 or provider_safety_margin < 0:
            raise ValueError("Invalid Groq provider TPM limit or safety margin.")
        provider_safe_budget = provider_tpm_limit - provider_safety_margin
        if provider_safe_budget < 512:
            raise ValueError("Groq provider-safe request budget must be at least 512.")
        resolved_request_budget = min(configured_request_budget, provider_safe_budget)

        if resolved_completion_tokens < 256:
            raise ValueError("max_completion_tokens must be at least 256.")
        if resolved_request_budget < 512:
            raise ValueError("request_token_budget must be at least 512.")

        self._model = resolved_model.strip()
        self._max_completion_tokens = resolved_completion_tokens
        self._request_token_budget = resolved_request_budget
        logger.info(
            "Groq request guard model=%s budget=%d completion_cap=%d "
            "provider_tpm=%d safety_margin=%d.",
            self._model,
            self._request_token_budget,
            self._max_completion_tokens,
            provider_tpm_limit,
            provider_safety_margin,
        )
        # Keep provider retries bounded and visible. The previous SDK default
        # could retry a slow request multiple times before control returned.
        sdk_max_retries = max(0, int(os.getenv("GROQ_SDK_MAX_RETRIES", "1")))
        api_timeout_seconds = max(10.0, float(os.getenv("GROQ_API_TIMEOUT_SECONDS", "90")))
        self._client = Groq(
            api_key=key.strip(),
            max_retries=sdk_max_retries,
            timeout=api_timeout_seconds,
        )
        logger.info(
            "Groq transport configured max_retries=%d timeout_seconds=%.1f",
            sdk_max_retries,
            api_timeout_seconds,
        )

    @property
    def model(self) -> str:
        """Return the configured Groq model."""
        return self._model

    @property
    def max_completion_tokens(self) -> int:
        """Return the maximum structured-response size."""
        return self._max_completion_tokens

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Call Groq strict structured outputs and return one parsed JSON object."""
        self._validate_inputs(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
        )

        provider_schema = _make_groq_strict_schema(response_schema)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "sec_financial_answer",
                "strict": True,
                "schema": provider_schema,
            },
        }

        # Schema is supplied as an API constraint; do not duplicate it in text.
        system_message = "\n".join(
            (
                system_prompt.strip(),
                "",
                "Return one complete JSON object matching the supplied schema.",
                "Do not use Markdown or JSON fences.",
                "Use only the supplied evidence; never invent financial facts.",
            )
        )

        estimated_input_tokens = self._estimate_request_tokens(
            system_message, user_prompt
        )
        remaining_tokens = self._request_token_budget - estimated_input_tokens
        if remaining_tokens < 256:
            raise GroqRequestBudgetError(
                "Estimated prompt leaves fewer than 256 completion tokens: "
                f"input={estimated_input_tokens}, budget={self._request_token_budget}."
            )
        request_completion_tokens = min(
            self._max_completion_tokens, remaining_tokens
        )
        estimated_total_tokens = estimated_input_tokens + request_completion_tokens
        logger.info(
            "Groq strict request estimate input=%d completion_cap=%d "
            "total=%d budget=%d.",
            estimated_input_tokens,
            request_completion_tokens,
            estimated_total_tokens,
            self._request_token_budget,
        )

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt},
        ]

        # Retry at most once for provider-side JSON-generation failures.
        response = None
        last_json_error: Exception | None = None
        for attempt in range(2):
            try:
                logger.warning(
                    "GROQ_DIAGNOSTIC input_chars=%d "
                    "estimated_input_tokens=%d "
                    "completion_cap=%d "
                    "request_budget=%d "
                    "reasoning_effort=low",
                    len(system_message) + len(user_prompt),
                    estimated_input_tokens,
                    request_completion_tokens,
                    self._request_token_budget,
                )
                response = self._create_completion(
                    model=self._model,
                    messages=messages,
                    reasoning_effort="low",
                    max_completion_tokens=request_completion_tokens,
                    response_format=response_format,
                )
                break
            except Exception as exc:
                error_text = str(exc).casefold()
                is_json_error = (
                    "json_validate_failed" in error_text
                    or "failed to validate json" in error_text
                    or "failed to generate json" in error_text
                )
                if not is_json_error:
                    raise RuntimeError(
                        f"Groq request failed using model '{self._model}': {exc}"
                    ) from exc

                last_json_error = exc
                if attempt == 0:
                    logger.warning(
                        "Groq strict JSON generation failed for model %s; "
                        "retrying once. Error: %s",
                        self._model,
                        exc,
                    )
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                system_message
                                + "\n\n"
                                + "RETRY REQUIREMENT: Produce one complete "
                                "JSON object matching every required field "
                                "and value type in the supplied schema. "
                                "Do not include commentary or Markdown."
                            ),
                        },
                        {"role": "user", "content": user_prompt},
                    ]
                    continue
                raise GroqStructuredOutputError(
                    "Groq strict structured JSON generation failed after one retry."
                ) from exc

        if response is None:
            raise GroqStructuredOutputError(
                "Groq strict structured JSON generation failed."
            ) from last_json_error

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "Groq returned an unexpected response structure."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Groq returned an empty response.")

        try:
            return self._parse_json(content)
        except RuntimeError:
            logger.warning(
                "Groq returned malformed JSON for model %s; retrying once.",
                self._model,
            )
            retry_messages = [
                {
                    "role": "system",
                    "content": (
                        system_message
                        + "\n\n"
                        + "RETRY REQUIREMENT: Return exactly one complete "
                        "JSON object matching the supplied schema."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ]
            try:
                logger.warning(
                    "GROQ_DIAGNOSTIC input_chars=%d "
                    "estimated_input_tokens=%d "
                    "completion_cap=%d "
                    "request_budget=%d "
                    "reasoning_effort=low",
                    len(system_message) + len(user_prompt),
                    estimated_input_tokens,
                    request_completion_tokens,
                    self._request_token_budget,
                )
                retry_response = self._create_completion(
                    model=self._model,
                    messages=retry_messages,
                    reasoning_effort="low",
                    max_completion_tokens=request_completion_tokens,
                    response_format=response_format,
                )
                retry_content = retry_response.choices[0].message.content
                if not isinstance(retry_content, str) or not retry_content.strip():
                    raise RuntimeError("Groq returned an empty retry response.")
                return self._parse_json(retry_content)
            except Exception as retry_exc:
                raise GroqStructuredOutputError(
                    "Groq returned invalid structured JSON after one retry."
                ) from retry_exc

    def _create_completion(self, **kwargs: Any) -> Any:
        """Call Groq once and log actual provider latency and token usage."""
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            logger.exception(
                "GROQ_API_FAILURE model=%s elapsed_seconds=%.3f error_type=%s",
                self._model,
                elapsed,
                type(exc).__name__,
            )
            raise

        elapsed = time.perf_counter() - started
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)
        finish_reason = None
        try:
            finish_reason = response.choices[0].finish_reason
        except (AttributeError, IndexError, TypeError):
            pass
        logger.info(
            "GROQ_API_SUCCESS model=%s elapsed_seconds=%.3f "
            "prompt_tokens=%s completion_tokens=%s total_tokens=%s finish_reason=%s",
            self._model,
            elapsed,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            finish_reason,
        )
        return response

    @staticmethod
    def _validate_inputs(
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> None:
        """Validate structured-call inputs."""
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must be a non-empty string.")
        if not isinstance(response_schema, Mapping) or not response_schema:
            raise ValueError("response_schema must be a non-empty mapping.")

    @staticmethod
    def _parse_json(content: str) -> Mapping[str, Any]:
        """Parse JSON while tolerating accidental fences (legacy behavior)."""
        text = content.strip()
        try:
            payload = json.loads(text)
            if isinstance(payload, Mapping):
                return payload
        except json.JSONDecodeError:
            pass

        fenced = re.search(
            r"```(?:json)?\s*(\{.*\})\s*```",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if fenced is not None:
            try:
                payload = json.loads(fenced.group(1))
                if isinstance(payload, Mapping):
                    return payload
            except json.JSONDecodeError:
                pass

        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(text[start:end + 1])
                if isinstance(payload, Mapping):
                    return payload
            except json.JSONDecodeError:
                pass

        raise RuntimeError(
            "Groq response was not valid JSON. "
            "Response begins with: "
            f"{text[:300]!r}"
        )

    @staticmethod
    def _estimate_request_tokens(system_message: str, user_prompt: str) -> int:
        """Conservative local estimate, not an exact model tokenizer."""
        combined = system_message + user_prompt
        return max(1, (len(combined) + 2) // 3)


'''"""
Real Groq implementation of the project's provider-neutral
StructuredLLMClient.

Uses GROQ_API_KEY from the environment or config.companies.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Mapping

from groq import Groq

from config.companies import (
    GROQ_API_KEY,
    GROQ_MODEL,
)
from query.llm_interpreter import (
    StructuredLLMClient,
)

logger = logging.getLogger(__name__)

class GroqRequestBudgetError(RuntimeError):
    """The request exceeds the configured token budget."""


class GroqStructuredOutputError(RuntimeError):
    """The provider could not produce valid structured JSON."""

class GroqStructuredLLMClient:
    """Real Groq client implementing StructuredLLMClient."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        request_token_budget: int | None = None,
    ) -> None:
        key = (
            api_key
            or os.getenv("GROQ_API_KEY")
            or GROQ_API_KEY
        )

        if (
            not isinstance(key, str)
            or not key.strip()
        ):
            raise RuntimeError(
                "GROQ_API_KEY is empty. Set the "
                "GROQ_API_KEY environment variable "
                "or configure it in companies.py."
            )

        resolved_model = (
            model
            or os.getenv("GROQ_MODEL")
            or GROQ_MODEL
        )

        if (
            not isinstance(resolved_model, str)
            or not resolved_model.strip()
        ):
            raise RuntimeError(
                "GROQ_MODEL must be a non-empty string."
            )

        # Groq's 8K TPM ceiling is organization-wide for the configured
        # model/tier. Keep a safety margin because this local estimator is
        # approximate and provider accounting can differ. A larger legacy
        # GROQ_REQUEST_TOKEN_BUDGET value is intentionally capped here.
        resolved_completion_tokens = (
            max_completion_tokens
            if max_completion_tokens is not None
            else int(os.getenv("GROQ_MAX_COMPLETION_TOKENS", "2400"))
        )
        configured_request_budget = (
            request_token_budget
            if request_token_budget is not None
            else int(os.getenv("GROQ_REQUEST_TOKEN_BUDGET", "6800"))
        )
        provider_tpm_limit = int(os.getenv("GROQ_PROVIDER_TPM_LIMIT", "8000"))
        provider_safety_margin = int(os.getenv("GROQ_PROVIDER_SAFETY_MARGIN", "1200"))
        if provider_tpm_limit < 1024 or provider_safety_margin < 0:
            raise ValueError("Invalid Groq provider TPM limit or safety margin.")
        provider_safe_budget = provider_tpm_limit - provider_safety_margin
        if provider_safe_budget < 512:
            raise ValueError("Groq provider-safe request budget must be at least 512.")
        resolved_request_budget = min(configured_request_budget, provider_safe_budget)

        if resolved_completion_tokens < 256:
            raise ValueError(
                "max_completion_tokens must be at least 256."
            )

        self._model = resolved_model.strip()
        self._max_completion_tokens = resolved_completion_tokens

        if resolved_request_budget < 512:
            raise ValueError(
                "request_token_budget must be at least 512."
            )

        self._request_token_budget = resolved_request_budget
        logger.info(
            "Groq request guard model=%s budget=%d completion_cap=%d "
            "provider_tpm=%d safety_margin=%d.",
            self._model, self._request_token_budget, self._max_completion_tokens,
            provider_tpm_limit, provider_safety_margin,
        )

        self._client = Groq(
            api_key=key.strip()
        )

    @property
    def model(self) -> str:
        """Return the configured Groq model."""
        return self._model

    @property
    def max_completion_tokens(self) -> int:
        """Return the maximum structured-response size."""
        return self._max_completion_tokens

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Call Groq and return one parsed JSON object."""
        self._validate_inputs(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
        )

        schema_text = json.dumps(
            response_schema,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        system_message = "\n".join(
            (
                system_prompt.strip(),
                "",
                "Return only one valid JSON object.",
                "Do not use Markdown or JSON fences.",
                (
                    "Do not add text before or after "
                    "the JSON object."
                ),
                (
                    "The output must conform to this "
                    "compact JSON schema:"
                ),
                schema_text,
            )
        )

        estimated_input_tokens = (
            self._estimate_request_tokens(
                system_message,
                user_prompt,
            )
        )

        remaining_tokens = self._request_token_budget - estimated_input_tokens
        if remaining_tokens < 256:
            raise GroqRequestBudgetError(
                "Estimated prompt leaves fewer than 256 completion tokens: "
                f"input={estimated_input_tokens}, budget={self._request_token_budget}."
            )
        request_completion_tokens = min(
            self._max_completion_tokens,
            remaining_tokens,
        )
        estimated_total_tokens = estimated_input_tokens + request_completion_tokens
        logger.info(
            "Groq request estimate input=%d completion_cap=%d total=%d budget=%d.",
            estimated_input_tokens,
            request_completion_tokens,
            estimated_total_tokens,
            self._request_token_budget,
        )

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt},
        ]

        # Retry exactly once for known JSON-generation failures only.
        response = None
        last_json_error = None

        for attempt in range(2):
            try:
                response = (
                    self._client.chat.completions.create(
                        model=self._model,
                        messages=messages,
                        temperature=0,
                        max_completion_tokens=request_completion_tokens,
                        response_format={"type": "json_object"},
                    )
                )
                break

            except Exception as exc:
                message = str(exc).casefold()
                is_json_error = (
                    "json_validate_failed" in message
                    or "failed to validate json" in message
                    or "failed to generate json" in message
                )

                if not is_json_error:
                    raise RuntimeError(
                        "Groq request failed using model "
                        f"'{self._model}': {exc}"
                    ) from exc

                last_json_error = exc
                if attempt == 0:
                    logger.warning(
                        "Groq JSON generation failed for model %s; "
                        "retrying once with stricter JSON instructions.",
                        self._model,
                    )
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                system_message
                                + "\n\n"
                                + "RETRY REQUIREMENT: Return one complete, "
                                "syntactically valid JSON object only. Use "
                                "double quotes for keys and string values. "
                                "Do not include trailing commas, comments, "
                                "Markdown, or text outside the JSON object. "
                                "Include every required schema field using "
                                "the specified JSON value types."
                            ),
                        },
                        {"role": "user", "content": user_prompt},
                    ]
                    continue

                raise GroqStructuredOutputError(
                    "Groq structured JSON generation failed after one retry."
                ) from exc

        if response is None:
            raise GroqStructuredOutputError(
                "Groq structured JSON generation failed."
            ) from last_json_error

        try:
            content = (
                response
                .choices[0]
                .message
                .content
            )

        except (
            AttributeError,
            IndexError,
            TypeError,
        ) as exc:
            raise RuntimeError(
                "Groq returned an unexpected "
                "response structure."
            ) from exc

        if (
            not isinstance(content, str)
            or not content.strip()
        ):
            raise RuntimeError(
                "Groq returned an empty response."
            )

        try:
            return self._parse_json(content)
        except RuntimeError:
            logger.warning(
                "Groq returned malformed JSON for model %s; retrying once.",
                self._model,
            )
            retry_messages = [
                {
                    "role": "system",
                    "content": (
                        system_message
                        + "\n\n"
                        + "RETRY REQUIREMENT: Return one complete, "
                        "syntactically valid JSON object only. Use double "
                        "quotes, no trailing commas, no comments, no "
                        "Markdown, and no text outside the object. Include "
                        "every required schema field with the correct type."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ]
            try:
                retry_response = self._client.chat.completions.create(
                    model=self._model,
                    messages=retry_messages,
                    temperature=0,
                    max_completion_tokens=request_completion_tokens,
                    response_format={"type": "json_object"},
                )
                retry_content = retry_response.choices[0].message.content
                if not isinstance(retry_content, str) or not retry_content.strip():
                    raise RuntimeError("Groq returned an empty retry response.")
                return self._parse_json(retry_content)
            except Exception as retry_exc:
                raise GroqStructuredOutputError(
                    "Groq returned invalid structured JSON after one retry."
                ) from retry_exc

    @staticmethod
    def _validate_inputs(
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> None:
        """Validate structured-call inputs."""
        if (
            not isinstance(system_prompt, str)
            or not system_prompt.strip()
        ):
            raise ValueError(
                "system_prompt must be a non-empty string."
            )

        if (
            not isinstance(user_prompt, str)
            or not user_prompt.strip()
        ):
            raise ValueError(
                "user_prompt must be a non-empty string."
            )

        if (
            not isinstance(response_schema, Mapping)
            or not response_schema
        ):
            raise ValueError(
                "response_schema must be a "
                "non-empty mapping."
            )

    @staticmethod
    def _parse_json(
        content: str,
    ) -> Mapping[str, Any]:
        """Parse JSON while tolerating accidental fences."""
        text = content.strip()

        try:
            payload = json.loads(
                text
            )

            if isinstance(
                payload,
                Mapping,
            ):
                return payload

        except json.JSONDecodeError:
            pass

        fenced = re.search(
            r"```(?:json)?\s*(\{.*\})\s*```",
            text,
            flags=(
                re.DOTALL
                | re.IGNORECASE
            ),
        )

        if fenced is not None:
            try:
                payload = json.loads(
                    fenced.group(1)
                )

                if isinstance(
                    payload,
                    Mapping,
                ):
                    return payload

            except json.JSONDecodeError:
                pass

        start = text.find("{")
        end = text.rfind("}")

        if start >= 0 and end > start:
            try:
                payload = json.loads(
                    text[start:end + 1]
                )

                if isinstance(
                    payload,
                    Mapping,
                ):
                    return payload

            except json.JSONDecodeError:
                pass

        raise RuntimeError(
            "Groq response was not valid JSON. "
            "Response begins with: "
            f"{text[:300]!r}"
        )

    @staticmethod
    def _estimate_request_tokens(
        system_message: str,
        user_prompt: str,
    ) -> int:
        """
        Conservative local estimate.

        This is not an exact model tokenizer.
        """
        combined = system_message + user_prompt

        return max(
            1,
            (len(combined) + 2) // 3,
        )'''

