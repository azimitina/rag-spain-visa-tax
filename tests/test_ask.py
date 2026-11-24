"""
Unit tests for ask.py. They use a fake vector store instead of Chroma and OpenAI,
like mocking fetch() in a Jest test, so they are free, fast and need no API key.

Run from the project folder:
    pytest
"""

from langchain_core.documents import Document

from ask import MAX_CHUNKS_PER_PAGE, MAX_SPANISH_QUERIES, QUIT_WORDS, TOP_K, build_context, condense_question, parse_queries, retrieve


def make_doc(chunk_id: str, source_id: str = "page") -> Document:
    return Document(
        page_content=f"text of {chunk_id}",
        metadata={"chunk_id": chunk_id, "source_id": source_id,
                  "title": f"Title {source_id}", "url": f"https://example.gob.es/{source_id}"},
    )


class FakeStore:
    """Returns canned (doc, distance) results per query, like a mocked API."""

    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.queries = []

    def similarity_search_with_score(self, query, k):
        self.queries.append(query)
        return self.results_by_query[query][:k]


def test_retrieve_searches_english_and_every_spanish_query():
    store = FakeStore({"english": [], "es1": [], "es2": []})
    retrieve("english", ["es1", "es2"], store)
    assert store.queries == ["english", "es1", "es2"]


def test_retrieve_merges_dedupes_and_keeps_best_distance():
    a, b, c = make_doc("a", "pa"), make_doc("b", "pb"), make_doc("c", "pc")
    store = FakeStore({
        "english": [(a, 0.5), (b, 0.6)],
        "spanish": [(a, 0.2), (c, 0.4)],  # "a" again, but closer this time
    })
    results = retrieve("english", ["spanish"], store)
    assert results[0] == (a, 0.2)  # #1 in both lists, best distance kept
    assert {doc.metadata["chunk_id"] for doc, _ in results[1:]} == {"b", "c"}
    assert len(results) == 3  # no duplicates


class FakeKeywordIndex:
    def __init__(self, results_by_query):
        self.results_by_query = results_by_query

    def search(self, query, k):
        return self.results_by_query.get(query, [])[:k]


def test_retrieve_adds_keyword_only_hits_without_distance():
    a, kw = make_doc("a", "pa"), make_doc("kw", "modelo-149")
    store = FakeStore({"english": [(a, 0.3)], "spanish": []})
    keywords = FakeKeywordIndex({"spanish": [kw]})
    results = retrieve("english", ["spanish"], store, keywords)
    assert (kw, None) in results


def test_retrieve_ranks_chunks_found_by_both_searches_first():
    a, b = make_doc("a", "pa"), make_doc("b", "pb")
    store = FakeStore({"english": [(a, 0.2), (b, 0.25)]})
    keywords = FakeKeywordIndex({"english": [b]})  # keyword search also likes b
    results = retrieve("english", [], store, keywords)
    assert [doc.metadata["chunk_id"] for doc, _ in results] == ["b", "a"]


def test_retrieve_returns_at_most_top_k():
    english = [(make_doc(f"e{i}", f"page-e{i}"), 0.1 * i) for i in range(TOP_K)]
    spanish = [(make_doc(f"s{i}", f"page-s{i}"), 0.1 * i + 0.05) for i in range(TOP_K)]
    results = retrieve("english", ["spanish"], FakeStore({"english": english, "spanish": spanish}))
    assert len(results) == TOP_K


def test_build_context_numbers_sources_from_one():
    context = build_context([(make_doc("a", "p1"), 0.1), (make_doc("b", "p2"), 0.2)])
    assert context.startswith("[1] Title p1")
    assert "[2] Title p2" in context
    assert "URL: https://example.gob.es/p2" in context


def test_quit_words():
    assert {"quit", "exit"} <= QUIT_WORDS


def test_parse_queries_one_per_line_and_strips_list_markers():
    text = "1. visado de teletrabajador\n\n- trabajo por cuenta propia\n"
    assert parse_queries(text) == ["visado de teletrabajador", "trabajo por cuenta propia"]


def test_parse_queries_caps_the_number_of_queries():
    text = "\n".join(f"consulta {i}" for i in range(10))
    assert len(parse_queries(text)) == MAX_SPANISH_QUERIES


class FailingLLM:
    def invoke(self, messages):
        raise AssertionError("should not call the model")


def test_condense_skips_the_model_when_there_is_no_history():
    assert condense_question("What is the Beckham law?", [], FailingLLM()) == "What is the Beckham law?"


class FakeLLM:
    """Records what it was asked and returns a canned reply, like a mocked API."""

    def __init__(self, reply):
        self.reply = reply
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return type("Response", (), {"content": self.reply})()


def test_condense_uses_history_for_follow_ups():
    llm = FakeLLM("What are the differences between the digital nomad and autónomo permits?")
    history = [("Requirements for the digital nomad permit?", "You need ...")]
    result = condense_question("what are the differences with autónomo?", history, llm)
    assert result.startswith("What are the differences")
    assert "digital nomad permit" in llm.messages[1].content  # the history was sent


def test_retrieve_caps_chunks_from_the_same_page():
    same_page = [(make_doc(f"a{i}", "long-page"), 0.1 + i * 0.01) for i in range(6)]
    other = [(make_doc("b0", "other-page"), 0.5)]
    results = retrieve("english", ["spanish"], FakeStore({"english": same_page, "spanish": other}))
    pages = [doc.metadata["source_id"] for doc, _ in results]
    assert pages.count("long-page") == MAX_CHUNKS_PER_PAGE
    assert "other-page" in pages


# --- the whole ask() flow, with a fake model and store ---------------------------------

from ask import ask, format_history, print_sources, HISTORY_TURNS


class ScriptedLLM:
    """Returns canned replies in order and records every call, like a mocked API."""
    model_name = "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return type("Response", (), {"content": self.replies.pop(0)})()


class AnyQueryStore:
    def __init__(self, results):
        self.results = results

    def similarity_search_with_score(self, query, k):
        return self.results[:k]


def test_ask_without_history_rewrites_retrieves_and_answers(capsys):
    llm = ScriptedLLM(["requisitos cuenta propia", "## English\nAnswer [1]\n\n## Español\nRespuesta [1]"])
    store = AnyQueryStore([(make_doc("h14#0", "visa-hoja-14"), 0.2)])

    answer = ask("Requirements for autónomo?", store, llm)

    assert answer.startswith("## English")
    assert len(llm.calls) == 2  # no condense call without history
    assert "[1] Title visa-hoja-14" in llm.calls[1][1].content  # the chunk was sent to the model
    out = capsys.readouterr().out
    assert "Searched in Spanish as: requisitos cuenta propia" in out
    assert "Understood as" not in out


def test_ask_with_history_condenses_and_remembers(capsys):
    llm = ScriptedLLM([
        "What are the taxes for an autónomo?",  # condense
        "tributación autónomo",                 # Spanish query
        "## English\nTaxes [1]\n\n## Español\nImpuestos [1]",
    ])
    store = AnyQueryStore([(make_doc("t#0", "tax-autonomos"), 0.2)])
    history = [("Requirements for autónomo?", "You need ...")]

    ask("what about taxes?", store, llm, history)

    assert len(llm.calls) == 3
    assert "Understood as: What are the taxes for an autónomo?" in capsys.readouterr().out
    assert history[-1][0] == "What are the taxes for an autónomo?"  # the standalone question is saved


def test_format_history_keeps_only_the_last_turns():
    history = [(f"q{i}", f"a{i}") for i in range(HISTORY_TURNS + 2)]
    text = format_history(history)
    assert "q0" not in text
    assert f"User: q{HISTORY_TURNS + 1}" in text


def test_print_sources_lists_each_page_once_with_its_numbers(capsys):
    print_sources([(make_doc("a#0", "p1"), 0.2), (make_doc("b#0", "p2"), 0.3), (make_doc("a#1", "p1"), 0.4)])
    out = capsys.readouterr().out
    assert "[1][3] Title p1" in out
    assert "[2] Title p2" in out
    assert out.count("https://example.gob.es/p1") == 1


def test_print_sources_marks_keyword_only_pages(capsys):
    print_sources([(make_doc("a#0", "p1"), None)])
    assert "keyword match" in capsys.readouterr().out


def test_rewrite_prompt_keeps_switch_and_topic_rules():
    # These rules decide which pages a switch or a two-topic question can find.
    from ask import REWRITE_PROMPT as prompt
    assert "requirements of permit B on its own" in prompt
    assert "one query per topic" in prompt
    assert "tramos de rendimientos netos" in prompt


def test_system_prompt_asks_for_figures():
    from ask import SYSTEM_PROMPT
    assert "base x total rate" in SYSTEM_PROMPT
