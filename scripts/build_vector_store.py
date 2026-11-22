"""
Embed every chunk and store it in a local Chroma database.

What this script does:
  1. Reads data/chunks/chunks.jsonl (made by split_into_chunks.py)
  2. Deletes the old collection, so a rebuild never leaves stale or duplicate chunks
  3. Sends the chunk texts to OpenAI in batches; each comes back as a vector (embedding)
  4. Saves text + metadata + vector into data/chroma/, using chunk_id as the id

Run it from the project folder (needs OPENAI_API_KEY in .env):
    python scripts/build_vector_store.py

Cost: 178 chunks is about 45,000 tokens, which is well under $0.01 with text-embedding-3-small.
"""

import json

from langchain_core.documents import Document

from vector_store import CHROMA_DIR, CHUNKS_FILE, PROJECT_ROOT, get_vector_store

# How many chunks to send to OpenAI per request. Like paginating API calls instead of
# sending one giant request: smaller requests are less likely to hit size limits.
BATCH_SIZE = 100


def load_chunks() -> list[Document]:
    documents = []
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            documents.append(Document(page_content=row["text"], metadata=row["metadata"]))
    return documents


def main() -> None:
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
