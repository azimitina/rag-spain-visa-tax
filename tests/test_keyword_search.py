"""Unit tests for keyword_search.py (BM25). Pure Python, no API calls."""

from langchain_core.documents import Document

from keyword_search import KeywordIndex, tokenize


def doc(chunk_id, text):
    return Document(page_content=text, metadata={"chunk_id": chunk_id})


def test_tokenize_lowercases_removes_accents_and_stopwords():
    assert tokenize("Tributación de los Autónomos: modelo 130") == ["tributacion", "autonomos", "modelo", "130"]


def test_search_finds_the_exact_form_number():
    index = KeywordIndex([
        doc("a", "Modelo 151 declaración del régimen especial"),
        doc("b", "Modelo 149 comunicación de la opción por el régimen especial"),
        doc("c", "Requisitos del visado de estudios"),
    ])
    assert [d.metadata["chunk_id"] for d in index.search("modelo 149", k=3)][0] == "b"


def test_rare_words_count_more_than_common_ones():
    docs = [doc(f"common{i}", "régimen especial régimen") for i in range(5)]
    docs.append(doc("rare", "régimen RETA autónomos"))
    index = KeywordIndex(docs)
    assert index.search("régimen RETA", k=1)[0].metadata["chunk_id"] == "rare"


def test_accents_dont_matter():
    index = KeywordIndex([doc("a", "tributacion de actividades economicas")])
    assert index.search("tributación económicas", k=1)


def test_no_match_returns_nothing():
    index = KeywordIndex([doc("a", "visado de estudios")])
    assert index.search("modelo 303", k=5) == []


def test_k_limits_results():
    index = KeywordIndex([doc(str(i), "renta renta") for i in range(10)])
    assert len(index.search("renta", k=3)) == 3


def test_get_returns_a_chunk_by_id():
    doc = Document(page_content="modelo 130", metadata={"chunk_id": "tax#3"})
    index = KeywordIndex([doc])
    assert index.get("tax#3") is doc
    assert index.get("tax#4") is None
