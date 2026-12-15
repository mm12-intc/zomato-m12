"""LLM client tests with a stand-in Groq client: no network, no key."""

import json
from types import SimpleNamespace

import groq
import httpx
import pytest

from factories import settings
from restaurant_recs.llm import GroqRanker, LLMUnavailable, strict_schema
from restaurant_recs.prompting import UserMessage

MESSAGE = UserMessage(
    text="<candidates>...</candidates>", candidate_ids=("aaa", "bbb"), top_n=2, review_level=0
)
GOOD = json.dumps(
    {
        "picks": [
            {"restaurant_id": "aaa", "explanation": "Great pasta.", "caveats": None},
            {"restaurant_id": "bbb", "explanation": "Cheap.", "caveats": "Busy at lunch."},
        ],
        "summary": "Two solid options.",
    }
)
REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def completion(content=GOOD, finish="stop", usage=True):
    return SimpleNamespace(
        id="chatcmpl-1",
        model="openai/gpt-oss-120b",
        choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=50,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
        )
        if usage
        else None,
    )


class FakeClient:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def rank(outcome):
    client = FakeClient(outcome)
    return GroqRanker(settings(), client=client).rank("system", MESSAGE), client


# ------------------------------------------------------------------ schema


def _objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from _objects(value)
    elif isinstance(node, list):
        for item in node:
            yield from _objects(item)


def test_schema_meets_strict_mode_rules():
    schema = strict_schema()
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema
    objects = list(_objects(schema))
    assert len(objects) == 2
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert sorted(obj["required"]) == sorted(obj["properties"])


def test_schema_limits_ids_to_the_candidates():
    schema = strict_schema(candidate_ids=("aaa", "bbb"))
    assert schema["properties"]["picks"]["items"]["properties"]["restaurant_id"]["enum"] == [
        "aaa",
        "bbb",
    ]
    assert "enum" not in json.dumps(strict_schema())  # the shared schema isn't changed


# ------------------------------------------------------------------ success


def test_successful_call():
    response, client = rank(completion())
    assert [p.restaurant_id for p in response.recommendation.picks] == ["aaa", "bbb"]
    assert response.recommendation.picks[1].caveats == "Busy at lunch."
    assert response.usage.prompt_tokens == 100 and response.usage.reasoning_tokens == 30
    assert response.request_id == "chatcmpl-1"

    call = client.calls[0]
    assert call["model"] == "openai/gpt-oss-20b"
    assert call["reasoning_effort"] == "medium"
    assert call["include_reasoning"] is False
    assert call["response_format"]["json_schema"]["strict"] is True
    assert [m["role"] for m in call["messages"]] == ["system", "user"]


def test_missing_usage_is_fine():  # E3.33
    response, _ = rank(completion(usage=False))
    assert response.usage.prompt_tokens is None


# ------------------------------------------------------------------ failures


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        (completion(finish="length"), "truncated"),  # E3.29
        (completion(content="not json"), "invalid_output"),  # E3.27
        (completion(content='{"picks": []}'), "invalid_output"),  # E3.28
        (completion(content=None), "invalid_output"),
    ],
)
def test_bad_replies(outcome, reason):
    with pytest.raises(LLMUnavailable) as caught:
        rank(outcome)
    assert caught.value.reason == reason


def status_error(cls, code):
    response = httpx.Response(code, request=REQUEST, headers={"x-request-id": "req_123"})
    return cls("boom", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (status_error(groq.AuthenticationError, 401), "config"),  # E3.25
        (status_error(groq.PermissionDeniedError, 403), "config"),
        (status_error(groq.NotFoundError, 404), "config"),  # wrong LLM_MODEL
        (status_error(groq.RateLimitError, 429), "rate_limit"),  # E3.22
        (status_error(groq.InternalServerError, 503), "api_error"),  # E3.23
        (status_error(groq.BadRequestError, 400), "api_error"),  # E3.26
        (groq.APIConnectionError(request=REQUEST), "connection"),  # E3.24
        (groq.APITimeoutError(request=REQUEST), "connection"),  # E3.32
    ],
)
def test_api_errors_become_llm_unavailable(error, reason):
    with pytest.raises(LLMUnavailable) as caught:
        rank(error)
    assert caught.value.reason == reason
    if isinstance(error, groq.APIStatusError):
        assert caught.value.request_id == "req_123"


def test_no_key_is_a_config_problem_not_a_crash():
    with pytest.raises(LLMUnavailable) as caught:
        GroqRanker(settings()).rank("system", MESSAGE)
    assert caught.value.reason == "config"
    assert "GROQ_API_KEY" in str(caught.value)


# ------------------------------------------------------------------ bad JSON from the model


def json_failure():
    response = httpx.Response(400, request=REQUEST, headers={"x-request-id": "req_json"})
    body = {
        "error": {
            "message": "Failed to validate JSON. Please adjust your prompt.",
            "type": "invalid_request_error",
            "code": "json_validate_failed",
        }
    }
    return groq.BadRequestError("Error code: 400", response=response, body=body)


class SequenceClient(FakeClient):
    """Returns (or raises) each outcome in turn."""

    def __init__(self, *outcomes):
        super().__init__(None)
        self.outcomes = list(outcomes)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_rejected_json_is_asked_again_once():
    client = SequenceClient(json_failure(), completion())
    response = GroqRanker(settings(), client=client).rank("system", MESSAGE)
    assert len(client.calls) == 2
    assert [p.restaurant_id for p in response.recommendation.picks] == ["aaa", "bbb"]


def test_rejected_json_twice_is_invalid_output():
    client = SequenceClient(json_failure(), json_failure())
    with pytest.raises(LLMUnavailable) as caught:
        GroqRanker(settings(), client=client).rank("system", MESSAGE)
    assert caught.value.reason == "invalid_output" and caught.value.request_id == "req_json"
    assert len(client.calls) == 2


def test_no_second_try_when_switched_off():
    client = SequenceClient(json_failure())
    with pytest.raises(LLMUnavailable):
        GroqRanker(settings(llm_generation_retries=0), client=client).rank("system", MESSAGE)
    assert len(client.calls) == 1


def test_other_bad_requests_are_not_retried():  # E3.26
    client = SequenceClient(status_error(groq.BadRequestError, 400))
    with pytest.raises(LLMUnavailable) as caught:
        GroqRanker(settings(), client=client).rank("system", MESSAGE)
    assert caught.value.reason == "api_error" and len(client.calls) == 1
