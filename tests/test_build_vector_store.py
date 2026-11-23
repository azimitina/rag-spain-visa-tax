"""Unit tests for build_vector_store.py: loading chunks (no OpenAI calls)."""

import json

from build_vector_store import load_chunks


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
