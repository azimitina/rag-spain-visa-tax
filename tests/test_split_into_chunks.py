"""Unit tests for split_into_chunks.py: reading the raw file header and chunk ids."""

from langchain_core.documents import Document

from split_into_chunks import CHUNK_SIZE, HEADER_SEPARATOR, load_document, make_chunks


def write_raw_file(tmp_path, name="visa-hoja-14", text="Requisitos del permiso."):
    path = tmp_path / f"{name}.txt"
    path.write_text(
        "TITLE: Hoja 14: cuenta propia\n"
        "AREA: visa\n"
        "URL: https://inclusion.gob.es/hoja-14\n"
        "DOWNLOADED: 2026-11-23\n"
        f"{HEADER_SEPARATOR}\n"
        f"{text}\n",
        encoding="utf-8",
    )
    return path


def test_load_document_reads_header_into_metadata(tmp_path):
    doc = load_document(write_raw_file(tmp_path))
    assert doc.page_content == "Requisitos del permiso."
    assert doc.metadata == {
        "source_id": "visa-hoja-14",
        "title": "Hoja 14: cuenta propia",
        "area": "visa",
        "url": "https://inclusion.gob.es/hoja-14",
        "downloaded": "2026-11-23",
    }


def make_doc(source_id, text):
    return Document(page_content=text, metadata={"source_id": source_id})


def test_make_chunks_gives_stable_ids_per_source():
    long_text = "\n\n".join(f"Párrafo {i}. " + "texto " * 150 for i in range(4))
    chunks = make_chunks([make_doc("a", long_text), make_doc("b", "Corto.")])
    a_ids = [c.metadata["chunk_id"] for c in chunks if c.metadata["source_id"] == "a"]
    assert a_ids == [f"a#{i}" for i in range(len(a_ids))]
    assert len(a_ids) > 1
    assert [c.metadata["chunk_id"] for c in chunks if c.metadata["source_id"] == "b"] == ["b#0"]


def test_make_chunks_respects_chunk_size_and_keeps_metadata():
    chunks = make_chunks([make_doc("a", "palabra " * 1000)])
    assert all(len(c.page_content) <= CHUNK_SIZE for c in chunks)
    assert all(c.metadata["source_id"] == "a" for c in chunks)
    assert all("start_index" in c.metadata for c in chunks)
