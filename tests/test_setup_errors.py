"""
Tests for the messages someone sees when they first clone the project: no key, the
placeholder key, a rejected key, no credits, or an empty search index.
"""

import httpx
import pytest
from openai import AuthenticationError, OpenAIError, RateLimitError

from test_api import make_client  # noqa: F401  (pytest fixture)
from vector_store import BUILD_HELP, check_api_key, explain_openai_error

FAKE_KEY = "sk-proj-THIS-IS-A-FAKE-KEY-1234"


def openai_error(cls, status, code=None):
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    body = {"error": {"message": f"Incorrect API key provided: {FAKE_KEY}", "code": code}}
    return cls(body["error"]["message"], response=response, body=body["error"])


@pytest.mark.parametrize("key", ["", "   ", "sk-...", "paste-your-key-here"])
def test_missing_or_placeholder_key_stops_with_setup_help(key):
    with pytest.raises(SystemExit) as stop:
        check_api_key(key)
    assert ".env.example" in str(stop.value)


def test_a_real_looking_key_passes():
    check_api_key(FAKE_KEY)  # no exception


def test_rejected_key_message_never_contains_the_key():
    message = explain_openai_error(openai_error(AuthenticationError, 401, "invalid_api_key"))
    assert "rejected the API key" in message
    assert FAKE_KEY not in message


def test_no_credits_and_rate_limits_get_their_own_messages():
    assert "no credits" in explain_openai_error(openai_error(RateLimitError, 429, "insufficient_quota"))
    assert "Wait a minute" in explain_openai_error(openai_error(RateLimitError, 429, "rate_limit_exceeded"))
    assert "unavailable" in explain_openai_error(OpenAIError("network down"))


def test_api_returns_the_rejected_key_message_without_the_key(make_client):  # noqa: F811
    class RejectingLLM:
        def invoke(self, messages):
            raise openai_error(AuthenticationError, 401, "invalid_api_key")

    client, _ = make_client(llm=RejectingLLM())
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 502
    assert "rejected the API key" in response.json()["detail"]
    assert FAKE_KEY not in response.text


def test_api_explains_an_empty_index_instead_of_saying_i_dont_know(make_client):  # noqa: F811
    client, llm = make_client(chunks=0)
    response = client.post("/ask", json={"question": "How long is the digital nomad permit?"})
    assert response.status_code == 503
    assert response.json()["detail"] == BUILD_HELP
    assert llm.calls == []  # no paid call
