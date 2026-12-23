"""
Tests for the web API. TestClient calls the app in memory (like supertest for Express), and
dependency_overrides swaps in a fake model and database, so there is no server, key or cost.
"""

import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError

from api import MAX_BODY_BYTES, MAX_HISTORY, Services, app, count_chunks_file, get_origins, get_services, split_languages
from ask import HISTORY_TURNS, group_sources
from test_ask import AnyQueryStore, FakeKeywordIndex, ScriptedLLM, make_doc

ANSWER = "## English\nYou need X [1]\n\n## Español\nNecesitas X [1]"


class FakeCollection:
    def __init__(self, count):
        self._count = count

    def count(self):
        return self._count


@pytest.fixture
def make_client():
    """Build a client with a scripted model. Cleans up after each test, like afterEach()."""
    def build(replies=(), results=None, llm=None, chunks=3, keyword_index=None, expected_chunks=None):
        store = AnyQueryStore(results if results is not None else [(make_doc("a#0", "p1"), 0.2)])
        store._collection = FakeCollection(chunks)
        llm = llm or ScriptedLLM(replies)
        app.dependency_overrides[get_services] = lambda: Services(store, llm, keyword_index, expected_chunks)
        return TestClient(app, base_url="http://127.0.0.1"), llm  # not used as a context manager, so lifespan doesn't run
    yield build
    app.dependency_overrides.clear()


def test_health_reports_chunks(make_client):
    client, _ = make_client(chunks=3)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks": 3, "expected_chunks": None}


def test_health_flags_an_empty_index(make_client):
    client, _ = make_client(chunks=0)
    assert client.get("/health").json() == {"status": "empty_index", "chunks": 0, "expected_chunks": None}


def test_health_flags_a_half_built_index(make_client):
    # A build that stopped halfway (for example on a rate limit) left 300 of 1,080 chunks.
    client, _ = make_client(chunks=300, expected_chunks=1080)
    assert client.get("/health").json() == {"status": "incomplete_index", "chunks": 300, "expected_chunks": 1080}


def test_health_is_ok_when_the_index_has_every_chunk(make_client):
    client, _ = make_client(chunks=1080, expected_chunks=1080)
    assert client.get("/health").json()["status"] == "ok"


def test_count_chunks_file(tmp_path):
    path = tmp_path / "chunks.jsonl"
    assert count_chunks_file(path) is None
    path.write_text('{"a": 1}\n{"a": 2}\n\n', encoding="utf-8")
    assert count_chunks_file(path) == 2


def test_ask_returns_both_languages_and_grouped_sources(make_client):
    client, llm = make_client(
        ["consulta", ANSWER],
        results=[(make_doc("a#0", "p1"), 0.25), (make_doc("b#0", "p2"), 0.5), (make_doc("a#1", "p1"), 0.6)],
    )
    response = client.post("/ask", json={"question": "  What do I need?  "})
    assert response.status_code == 200
    assert len(llm.calls) == 2  # no condense call without history
    assert response.json() == {
        "question": "What do I need?",
        "standalone_question": "What do I need?",
        "answer": ANSWER,
        "answer_en": "You need X [1]",
        "answer_es": "Necesitas X [1]",
        "sources": [
            {"numbers": [1, 3], "title": "Title p1", "url": "https://example.gob.es/p1", "similarity": 0.75, "downloaded": None},
            {"numbers": [2], "title": "Title p2", "url": "https://example.gob.es/p2", "similarity": 0.5, "downloaded": None},
        ],
        "status": "answered",
        "confidence": 0.75,
    }


def test_ask_uses_the_keyword_index(make_client):
    keywords = FakeKeywordIndex({"consulta": [make_doc("kw", "modelo-149")]})
    client, _ = make_client(["consulta", ANSWER], results=[], keyword_index=keywords)
    sources = client.post("/ask", json={"question": "Modelo 149?"}).json()["sources"]
    assert [(s["title"], s["similarity"]) for s in sources] == [("Title modelo-149", None)]


def test_ask_uses_history_for_follow_ups(make_client):
    client, llm = make_client(["What are the taxes for an autónomo?", "consulta", ANSWER])
    history = [{"question": "Requirements for autónomo?", "answer": "You need ..."}]
    data = client.post("/ask", json={"question": "what about taxes?", "history": history}).json()
    assert data["question"] == "what about taxes?"
    assert data["standalone_question"] == "What are the taxes for an autónomo?"
    assert "Requirements for autónomo?" in llm.calls[0][1].content


def test_ask_only_uses_the_last_turns(make_client):
    client, llm = make_client(["standalone", "consulta", ANSWER])
    history = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(HISTORY_TURNS + 1)]
    client.post("/ask", json={"question": "more?", "history": history})
    sent = llm.calls[0][1].content
    assert "q0" not in sent
    assert f"q{HISTORY_TURNS}" in sent


@pytest.mark.parametrize("body", [
    {},
    {"question": ""},
    {"question": "   "},
    {"question": "x" * 1001},
    {"question": "ok", "history": [{"question": "no answer"}]},
    {"question": "ok", "history": [{"question": "q", "answer": "a"}] * (MAX_HISTORY + 1)},
    {"question": "ok", "history": [{"question": "x" * 4001, "answer": "a"}]},
])
def test_bad_requests_are_rejected_before_calling_the_model(make_client, body):
    client, llm = make_client()
    assert client.post("/ask", json=body).status_code == 422
    assert llm.calls == []


def test_a_long_rewritten_question_in_history_is_accepted(make_client):
    # The rewrite step can turn a ~930-character question into a longer standalone question,
    # and the web app sends that back as history. A short follow-up must still work.
    client, llm = make_client(replies=["and for my spouse, too?", "queries", ANSWER])
    body = {"question": "and for my spouse?", "history": [{"question": "x" * 1077, "answer": "a"}]}
    assert client.post("/ask", json=body).status_code == 200


def test_422_names_the_field_without_echoing_the_input(make_client):
    client, _ = make_client()
    response = client.post("/ask", json={"question": "x" * 50_000})
    assert response.status_code == 422
    assert len(response.content) < 1000
    assert response.json()["detail"][0]["loc"] == ["body", "question"]


def test_invalid_unicode_is_a_422_not_a_500(make_client):
    client, _ = make_client()
    response = client.post("/ask", content='{"question": "a\\ud800b"}', headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_oversized_requests_are_refused_before_reading(make_client):
    client, llm = make_client()
    response = client.post("/ask", content="x" * (MAX_BODY_BYTES + 1), headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert llm.calls == []


def test_unknown_host_names_are_refused(make_client):
    # Blocks DNS rebinding: a web page pointing its own domain at 127.0.0.1.
    client, _ = make_client()
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/health", headers={"Host": "localhost:8000"}).status_code == 200


def test_missing_key_gives_a_clear_503_not_a_crash(monkeypatch):
    import api

    def no_key():
        raise SystemExit("No OpenAI API key found.")

    monkeypatch.setattr(api, "get_vector_store", no_key)
    with TestClient(app, base_url="http://127.0.0.1") as client:  # runs the startup step
        response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 503
    assert response.json()["detail"] == "No OpenAI API key found."


def test_openai_failure_becomes_502_without_leaking_details(make_client):
    class BrokenLLM:
        def invoke(self, messages):
            raise OpenAIError("secret details")

    client, _ = make_client(llm=BrokenLLM())
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 502
    assert "secret" not in response.text


def preflight(client, origin):
    return client.options("/ask", headers={
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })


def test_cors_allows_the_local_react_dev_server(make_client):
    client, _ = make_client()
    response = preflight(client, "http://localhost:5173")
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_rejects_other_sites(make_client):
    client, _ = make_client()
    assert "access-control-allow-origin" not in preflight(client, "https://evil.example").headers


def test_cors_origins_can_be_set_with_an_environment_variable(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://a.com, https://b.com")
    assert get_origins() == ["https://a.com", "https://b.com"]


def test_split_languages_falls_back_to_english():
    assert split_languages(ANSWER) == ("You need X [1]", "Necesitas X [1]")
    assert split_languages("No headings here") == ("No headings here", "")


def test_group_sources_keeps_keyword_only_pages_without_similarity():
    assert group_sources([(make_doc("a#0", "p1"), None)])[0]["similarity"] is None


def test_ask_says_dont_know_for_an_off_topic_question(make_client):
    client, llm = make_client(["OUT_OF_SCOPE"])
    body = client.post("/ask", json={"question": "Best paella recipe?"}).json()
    assert len(llm.calls) == 1  # only the rewrite call: no search, no answer call
    assert body["status"] == "out_of_scope"
    assert body["answer_en"].startswith("I don't know.")
    assert body["answer_es"].startswith("No lo sé.")
    assert body["sources"] == [] and body["confidence"] is None


def test_ask_says_dont_know_when_matches_are_weak(make_client):
    client, llm = make_client(["consulta"], results=[(make_doc("a#0", "p1"), 0.7)])  # similarity 0.3
    body = client.post("/ask", json={"question": "How do I register a car?"}).json()
    assert len(llm.calls) == 1  # the expensive answer call is skipped
    assert body["status"] == "weak_match"
    assert body["confidence"] == 0.3
    assert body["answer_en"].startswith("I don't know.")
    assert len(body["sources"]) == 1  # the closest pages are still listed


def test_ask_flags_the_models_own_dont_know(make_client):
    reply = "## English\nI don't know. The sources don't cover this.\n\n## Español\nNo lo sé."
    client, _ = make_client(["consulta", reply])
    assert client.post("/ask", json={"question": "Something odd"}).json()["status"] == "model"


def test_group_sources_passes_on_the_download_date():
    doc = make_doc("a#0", "p1")
    doc.metadata["downloaded"] = "2026-11-23"
    assert group_sources([(doc, 0.2)])[0]["downloaded"] == "2026-11-23"


def test_a_chunked_body_over_the_limit_is_refused(make_client):
    client, llm = make_client()

    def chunks():
        for _ in range(MAX_BODY_BYTES // 100_000 + 2):
            yield b"x" * 100_000

    response = client.post("/ask", content=chunks(), headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert llm.calls == []


def test_a_small_chunked_body_still_works(make_client):
    client, _ = make_client(["consulta", ANSWER])

    def chunks():
        yield b'{"question": '
        yield b'"What is the Beckham regime?"}'

    response = client.post("/ask", content=chunks(), headers={"Content-Type": "application/json"})
    assert response.status_code == 200
