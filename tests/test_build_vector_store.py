"""Unit tests for build_vector_store.py: loading chunks and swapping in a new index (no OpenAI calls)."""

import json

import pytest
from langchain_core.documents import Document
from openai import OpenAIError

import build_vector_store
import vector_store
from build_vector_store import build, load_chunks
from vector_store import get_vector_store


def test_load_chunks_puts_page_title_on_top_of_each_chunk(tmp_path):
    path = tmp_path / "chunks.jsonl"
    rows = [
        {"text": "Requisitos: no tener antecedentes.", "metadata": {"title": "Hoja 14", "chunk_id": "h14#0"}},
        {"text": "Plazo de 3 meses.", "metadata": {"title": "Hoja 55", "chunk_id": "h55#0"}},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    docs = load_chunks(path)

    assert [d.page_content for d in docs] == [
        "Hoja 14\n\nRequisitos: no tener antecedentes.",
        "Hoja 55\n\nPlazo de 3 meses.",
    ]
    assert docs[0].metadata["chunk_id"] == "h14#0"


class FakeEmbeddings:
    """Turns text into a tiny vector without calling OpenAI. fail_after makes it break midway."""

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def embed_documents(self, texts):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise OpenAIError("rate limited")
        return [[float(len(t)), 1.0, 0.5] for t in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.5]


def make_docs(n, prefix="d"):
    return [Document(page_content=f"text {i}", metadata={"chunk_id": f"{prefix}#{i}", "source_id": prefix}) for i in range(n)]


@pytest.fixture
def chroma_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_store, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(build_vector_store, "BATCH_SIZE", 2)
    return tmp_path


def test_build_replaces_the_old_index_when_complete(chroma_dir):
    build(make_docs(3, "old"), FakeEmbeddings())
    assert build(make_docs(5, "new"), FakeEmbeddings()) == 5
    ids = get_vector_store(embeddings=FakeEmbeddings())._collection.get()["ids"]
    assert sorted(ids) == [f"new#{i}" for i in range(5)]


def test_a_build_that_fails_halfway_keeps_the_old_index(chroma_dir):
    build(make_docs(3, "old"), FakeEmbeddings())
    with pytest.raises(OpenAIError):
        build(make_docs(5, "new"), FakeEmbeddings(fail_after=1))  # the 2nd batch fails
    ids = get_vector_store(embeddings=FakeEmbeddings())._collection.get()["ids"]
    assert sorted(ids) == ["old#0", "old#1", "old#2"]


def test_the_section_goes_on_top_of_the_chunk(tmp_path):
    import json

    from build_vector_store import load_chunks
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps({"text": "El importe...", "metadata": {"title": "Pagos", "section": "Modelo 131"}}), encoding="utf-8")
    assert load_chunks(path)[0].page_content == "Pagos — Modelo 131\n\nEl importe..."
