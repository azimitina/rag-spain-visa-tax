"""
Embed every chunk and store it in a local Chroma database.

What this script does:
  1. Reads data/chunks/chunks.jsonl (made by split_into_chunks.py)
  2. Sends the chunk texts to OpenAI in batches; each comes back as a vector (embedding)
  3. Saves text + metadata + vector into a temporary collection in data/chroma/, using
     chunk_id as the id (each chunk's text starts with its page title, so every chunk knows its topic)
  4. Only when every chunk is in: deletes the old collection and renames the new one in its
     place. If OpenAI fails halfway (say, a rate limit), the old index is still there, whole.
     Like building into a temp folder and swapping it in, instead of emptying dist/ first.

Run it from the project folder (needs OPENAI_API_KEY in .env):
    python scripts/build_vector_store.py

Cost: about 1,200 chunks is roughly 300,000 tokens, under $0.01 with text-embedding-3-small.
"""

import json

from langchain_core.documents import Document
from openai import OpenAIError

from vector_store import (
    BUILDING_COLLECTION_NAME, CHROMA_DIR, CHUNKS_FILE, COLLECTION_NAME, PROJECT_ROOT, explain_openai_error,
    get_vector_store,
)

# How many chunks to send to OpenAI per request. Like paginating API calls instead of
# sending one giant request: smaller requests are less likely to hit size limits.
BATCH_SIZE = 100


def chunk_heading(metadata: dict) -> str:
    """The line on top of a chunk: "page title — section", or just the title if the section isn't known."""
    section = metadata.get("section")
    return f"{metadata['title']} — {section}" if section else metadata["title"]


def load_chunks(path=CHUNKS_FILE) -> list[Document]:
    documents = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            # Put the page title on top of every chunk before embedding it. A chunk from the
            # middle of a page ("Requisitos: ...") often doesn't say which permit it is
            # about; with the title it does, so searches for that permit find it.
            # Like adding a section heading back onto a paragraph you cut out of an article.
            # The section does the same inside a page: two parts of one page can start with the same words.
            text = f"{chunk_heading(row['metadata'])}\n\n{row['text']}"
            documents.append(Document(page_content=text, metadata=row["metadata"]))
    return documents


def main() -> None:
    if not CHUNKS_FILE.exists():
        raise SystemExit("No chunks yet. Run python scripts/download_sources.py, then python scripts/split_into_chunks.py first.")
    try:
        build()
    except OpenAIError as error:
        raise SystemExit(f"{explain_openai_error(error)}\nThe build stopped; the previous index (if any) is unchanged.")


def build(documents: list[Document] | None = None, embeddings=None) -> int:
    """Embed every chunk into a fresh collection, then swap it in. Returns the chunk count."""
    if documents is None:
        documents = load_chunks()
        print(f"Loaded {len(documents)} chunks from {CHUNKS_FILE.relative_to(PROJECT_ROOT)}")

    # Start the new collection from a clean slate (a failed earlier build may have left one).
    store = get_vector_store(BUILDING_COLLECTION_NAME, embeddings)
    store.delete_collection()
    store = get_vector_store(BUILDING_COLLECTION_NAME, embeddings)

    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start : start + BATCH_SIZE]
        # add_documents embeds the texts (one OpenAI call) and saves them.
        # Using chunk_id as the id means the same chunk always has the same key,
        # like a stable React `key` prop.
        store.add_documents(batch, ids=[doc.metadata["chunk_id"] for doc in batch])
        print(f"  embedded and saved chunks {start + 1}-{start + len(batch)}")

    count = store._collection.count()
    if count != len(documents):
        raise SystemExit(f"Only {count} of {len(documents)} chunks were saved; the previous index is unchanged. Run this again.")

    # Complete: replace the old collection with the new one.
    get_vector_store(COLLECTION_NAME, embeddings).delete_collection()
    store._collection.modify(name=COLLECTION_NAME)
    print(f"Done. {count} chunks in the vector store at {CHROMA_DIR.relative_to(PROJECT_ROOT)}/")
    return count


if __name__ == "__main__":
    main()
