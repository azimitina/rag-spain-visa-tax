"""
Unit tests for ask.py. They use a fake vector store instead of Chroma and OpenAI,
like mocking fetch() in a Jest test, so they are free, fast and need no API key.

Run from the project folder:
    pytest
"""

from langchain_core.documents import Document

from ask import QUIT_WORDS, TOP_K, build_context, retrieve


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


def test_retrieve_searches_both_queries():
    store = FakeStore({"english": [], "spanish": []})
    retrieve("english", "spanish", store)
    assert store.queries == ["english", "spanish"]


def test_retrieve_merges_dedupes_and_keeps_best_distance():
    a, b, c = make_doc("a"), make_doc("b"), make_doc("c")
    store = FakeStore({
        "english": [(a, 0.5), (b, 0.6)],
        "spanish": [(a, 0.2), (c, 0.4)],  # "a" again, but closer this time
    })
    results = retrieve("english", "spanish", store)
    assert [(doc.metadata["chunk_id"], d) for doc, d in results] == [("a", 0.2), ("c", 0.4), ("b", 0.6)]


def test_retrieve_returns_at_most_top_k():
    english = [(make_doc(f"e{i}"), 0.1 * i) for i in range(TOP_K)]
    spanish = [(make_doc(f"s{i}"), 0.1 * i + 0.05) for i in range(TOP_K)]
    results = retrieve("english", "spanish", FakeStore({"english": english, "spanish": spanish}))
    assert len(results) == TOP_K


def test_build_context_numbers_sources_from_one():
    context = build_context([(make_doc("a", "p1"), 0.1), (make_doc("b", "p2"), 0.2)])
    assert context.startswith("[1] Title p1")
    assert "[2] Title p2" in context
    assert "URL: https://example.gob.es/p2" in context


def test_quit_words():
    assert {"quit", "exit"} <= QUIT_WORDS
