"""Groq LLM client (architecture §5.6).

One call per request, with strict structured output: Groq guarantees the reply
matches the JSON schema, and the schema only allows the ids of the candidates that
were sent. Every failure becomes `LLMUnavailable`, so the caller has one thing to
catch before using the deterministic fallback.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from typing import Any

import groq
from pydantic import BaseModel, ValidationError

from restaurant_recs.config import Settings, get_settings
from restaurant_recs.models import FallbackReason, LLMRecommendation, LLMUsage
from restaurant_recs.prompting import UserMessage

log = logging.getLogger(__name__)

SCHEMA_NAME = "restaurant_recommendations"


class LLMUnavailable(Exception):
    """The LLM gave no usable answer. `reason` says why, for logs and the UI notice."""

    def __init__(self, reason: FallbackReason, message: str, request_id: str | None = None):
        super().__init__(message)
        self.reason = reason
        self.request_id = request_id


@dataclass(frozen=True)
class LLMResponse:
    recommendation: LLMRecommendation
    model: str
    usage: LLMUsage
    latency_ms: int
    request_id: str | None


# ---------------------------------------------------------------------- schema


def _inline_refs(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:
            return _inline_refs(defs[node["$ref"].split("/")[-1]], defs)
        return {k: _inline_refs(v, defs) for k, v in node.items() if k not in ("title", "$defs")}
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    return node


def strict_schema(
    model: type[BaseModel] = LLMRecommendation, candidate_ids: tuple[str, ...] = ()
) -> dict[str, Any]:
    """JSON schema for Groq's strict mode: refs inlined, and, when ids are given,
    restaurant_id limited to them so the model can't return an unknown id."""
    raw = model.model_json_schema()
    schema = _inline_refs(raw, raw.get("$defs", {}))
    if candidate_ids:
        schema = copy.deepcopy(schema)
        id_field = schema["properties"]["picks"]["items"]["properties"]["restaurant_id"]
        id_field["enum"] = list(candidate_ids)
    return schema


# ---------------------------------------------------------------------- client


def _request_id(exc: Exception) -> str | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    return headers.get("x-request-id") if headers is not None else None


def _usage(response: Any) -> LLMUsage:
    """Token counts, tolerating any of them being missing (E3.33)."""
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    return LLMUsage(
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
        reasoning_tokens=getattr(details, "reasoning_tokens", None),
    )


GENERATION_FAILURE_CODES = {"json_validate_failed"}
GENERATION_FAILURE_TEXT = ("failed to generate json", "failed to validate json")


def is_generation_failure(exc: Exception) -> bool:
    """Groq's 400 when the model's output broke the JSON schema. It depends on the
    sampled output, not the request, so asking again usually works."""
    if getattr(exc, "status_code", None) != 400:
        return False
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    return code in GENERATION_FAILURE_CODES or any(
        text in str(exc).casefold() for text in GENERATION_FAILURE_TEXT
    )


class GroqRanker:
    """Ranks candidates with a Groq model. Pass `client` to use a stand-in in tests."""

    def __init__(self, settings: Settings | None = None, client: Any = None) -> None:
        self.settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            key = self.settings.groq_api_key
            if key is None:
                raise LLMUnavailable(
                    "config", "No Groq API key: set GROQ_API_KEY in .env or the environment."
                )
            self._client = groq.Groq(
                api_key=key.get_secret_value(),
                timeout=self.settings.llm_timeout_seconds,
                max_retries=self.settings.llm_max_retries,
            )
        return self._client

    def rank(self, system_prompt: str, message: UserMessage) -> LLMResponse:
        s = self.settings
        started = time.perf_counter()
        attempts = 1 + s.llm_generation_retries
        for attempt in range(1, attempts + 1):
            try:
                response = self._create(system_prompt, message)
                break
            except groq.BadRequestError as exc:
                if not is_generation_failure(exc):
                    raise self._unavailable(exc) from exc
                if attempt == attempts:
                    log.error(
                        "LLM output failed Groq's JSON check %d times (request %s)",
                        attempts,
                        _request_id(exc),
                    )
                    raise LLMUnavailable("invalid_output", str(exc), _request_id(exc)) from exc
                log.warning("LLM output failed Groq's JSON check; asking again (E3.27)")
            except groq.GroqError as exc:
                raise self._unavailable(exc) from exc

        latency_ms = round((time.perf_counter() - started) * 1000)
        return self._parse(response, latency_ms)

    def _create(self, system_prompt: str, message: UserMessage) -> Any:
        s = self.settings
        return self._get_client().chat.completions.create(
            model=s.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message.text},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": SCHEMA_NAME,
                    "strict": True,
                    "schema": strict_schema(candidate_ids=message.candidate_ids),
                },
            },
            reasoning_effort=s.llm_reasoning_effort,
            include_reasoning=False,
            max_completion_tokens=s.llm_max_completion_tokens,
        )

    @staticmethod
    def _unavailable(exc: Exception) -> LLMUnavailable:
        """Map a Groq error to one LLMUnavailable. Most specific first: auth and
        permission problems need an operator, not a retry."""
        if isinstance(
            exc, (groq.AuthenticationError, groq.PermissionDeniedError, groq.NotFoundError)
        ):
            log.error("Groq configuration error (check key and LLM_MODEL): %s", exc)
            return LLMUnavailable("config", str(exc), _request_id(exc))
        if isinstance(exc, groq.RateLimitError):
            log.warning("Groq rate limit after retries: %s", exc)
            return LLMUnavailable("rate_limit", str(exc), _request_id(exc))
        if isinstance(exc, groq.APIStatusError):
            log.error("Groq API error %s (request %s): %s", exc.status_code, _request_id(exc), exc)
            return LLMUnavailable("api_error", str(exc), _request_id(exc))
        if isinstance(exc, groq.APIConnectionError):  # includes timeouts
            log.warning("Groq connection failed: %s", exc)
            return LLMUnavailable("connection", str(exc))
        log.error("Groq client error: %s", exc)
        return LLMUnavailable("config", str(exc))

    def _parse(self, response: Any, latency_ms: int) -> LLMResponse:
        s = self.settings
        request_id = getattr(response, "id", None)
        choice = response.choices[0] if response.choices else None
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason != "stop":  # e.g. "length": cut off, JSON incomplete (E3.29)
            log.warning(
                "LLM stopped early: finish_reason=%s (request %s)", finish_reason, request_id
            )
            raise LLMUnavailable("truncated", f"finish_reason={finish_reason}", request_id)
        try:
            recommendation = LLMRecommendation.model_validate_json(choice.message.content or "")
        except ValidationError as exc:  # should not happen in strict mode (E3.27, E3.28)
            log.error("LLM output did not match the schema (request %s): %s", request_id, exc)
            raise LLMUnavailable("invalid_output", str(exc), request_id) from exc

        return LLMResponse(
            recommendation=recommendation,
            model=getattr(response, "model", None) or s.llm_model,
            usage=_usage(response),
            latency_ms=latency_ms,
            request_id=request_id,
        )
