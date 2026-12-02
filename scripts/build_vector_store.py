"""
Embed every chunk and store it in a local Chroma database.

What this script does:
  1. Reads data/chunks/chunks.jsonl (made by split_into_chunks.py)
  2. Deletes the old collection, so a rebuild never leaves stale or duplicate chunks
  3. Sends the chunk texts to OpenAI in batches; each comes back as a vector (embedding)
  4. Saves text + metadata + vector into data/chroma/, using chunk_id as the id
     (each chunk's text starts with its page title, so every chunk knows its topic)

Run it from the project folder (needs OPENAI_API_KEY in .env):
    python scripts/build_vector_store.py

Cost: 178 chunks is about 45,000 tokens, which is well under $0.01 with text-embedding-3-small.
"""

import json

from langchain_core.documents import Document
from openai import OpenAIError

from vector_store import CHROMA_DIR, CHUNKS_FILE, PROJECT_ROOT, explain_openai_error, get_vector_store

# How many chunks to send to OpenAI per request. Like paginating API calls instead of
# sending one giant request: smaller requests are less likely to hit size limits.
BATCH_SIZE = 100


def load_chunks(path=CHUNKS_FILE) -> list[Document]:
    documents = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            # Put the page title on top of every chunk before embedding it. A chunk from the
            # middle of a page ("Requisitos: ...") often doesn't say which permit it is
            # about; with the title it does, so searches for that permit find it.
            # Like adding a section heading back onto a paragraph you cut out of an article.
            text = f"{row['metadata']['title']}\n\n{row['text']}"
            documents.append(Document(page_content=text, metadata=row["metadata"]))
    return documents


def main() -> None:
    if not CHUNKS_FILE.exists():
        raise SystemExit("No chunks yet. Run python scripts/download_sources.py, then python scripts/split_into_chunks.py first.")
    try:
        build()
    except OpenAIError as error:
        raise SystemExit(explain_openai_error(error))


def build() -> None:
    documents = load_chunks()
    print(f"Loaded {len(documents)} chunks from {CHUNKS_FILE.relative_to(PROJECT_ROOT)}")

    store = get_vector_store()
    # Start from a clean slate: drop the old collection, then reopen an empty one.
    store.delete_collection()
    store = get_vector_store()

    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start : start + BATCH_SIZE]
        # add_documents embeds the texts (one OpenAI call) and saves them.
        # Using chunk_id as the id means the same chunk always has the same key,
        # like a stable React `key` prop.
        store.add_documents(batch, ids=[doc.metadata["chunk_id"] for doc in batch])
        print(f"  embedded and saved chunks {start + 1}-{start + len(batch)}")

    count = store._collection.count()
    print(f"Done. {count} chunks in the vector store at {CHROMA_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
