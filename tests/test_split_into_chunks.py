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


def test_find_source_files_includes_hand_saved_pages(tmp_path):
    from split_into_chunks import find_source_files
    raw, manual = tmp_path / "raw", tmp_path / "manual"
    raw.mkdir()
    manual.mkdir()
    (raw / "visa-b.txt").write_text("x")
    (manual / "tax-a.txt").write_text("x")
    (manual / "README.md").write_text("not a source")
    assert [p.name for p in find_source_files(raw, manual)] == ["tax-a.txt", "visa-b.txt"]


def test_manual_files_have_a_valid_header():
    from pathlib import Path
    from split_into_chunks import MANUAL_DIR
    files = list(Path(MANUAL_DIR).glob("*.txt"))
    assert files, "expected hand-saved Seguridad Social pages in data/manual/"
    for path in files:
        doc = load_document(path)
        assert doc.metadata["title"] and doc.metadata["url"].startswith("https://"), path.name
        assert doc.metadata["area"] in {"visa", "tax"}, path.name
        assert len(doc.page_content) > 500, path.name


def test_missing_downloads_lists_sources_without_a_file(tmp_path):
    import json

    from split_into_chunks import missing_downloads
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("x", encoding="utf-8")
    sources = tmp_path / "sources.json"
    sources.write_text(json.dumps([{"id": "a"}, {"id": "b"}, {"id": "c"}]), encoding="utf-8")
    assert missing_downloads(raw, sources) == ["b", "c"]


def test_main_stops_when_nothing_was_downloaded(tmp_path, monkeypatch):
    import pytest

    import split_into_chunks
    monkeypatch.setattr(split_into_chunks, "RAW_DIR", tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        split_into_chunks.main()
    assert "No downloaded pages" in str(exit_info.value)


def test_the_title_in_sources_json_wins_over_the_saved_header(tmp_path):
    # The modelo 130 page also covers modelo 131: its clearer title in sources.json applies
    # to the chunks without downloading the page again.
    doc = load_document(write_raw_file(tmp_path, name="tax-autonomos-pagos-fraccionados-130"))
    assert "modelo 131" in doc.metadata["title"]
