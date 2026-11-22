"""
Try the vector store with a few sample questions and print the best-matching chunks.

No LLM yet: this only shows what RETRIEVAL finds. If the right chunks come back here,
an LLM can later write a good answer from them. If they don't, no LLM can fix it.

Run it from the project folder (after build_vector_store.py):
    python scripts/search_samples.py
    python scripts/search_samples.py "¿Cuánto cuesta la tasa de la residencia inicial?"
"""

import sys
import textwrap

from vector_store import get_vector_store

TOP_K = 4  # how many chunks to fetch per question

SAMPLE_QUESTIONS = [
    "What are the requirements for the digital nomad visa?",
    "Who can apply for the Beckham regime (special tax regime for impatriates)?",
    "How much is the fee for an initial residence permit?",
]


def search(question: str) -> None:
    store = get_vector_store()
    # Embeds the question, then returns the TOP_K closest chunks with their distance.
    results = store.similarity_search_with_score(question, k=TOP_K)

    print("=" * 80)
    print(f"Q: {question}")
    for rank, (doc, distance) in enumerate(results, start=1):
        meta = doc.metadata
        similarity = 1 - distance  # cosine distance -> similarity (1.0 = same meaning)
        preview = textwrap.shorten(doc.page_content.replace("\n", " "), width=220)
        print(f"\n  #{rank}  similarity {similarity:.3f}  [{meta['area']}] {meta['chunk_id']}")
        print(f"      {meta['title']}")
        print(f"      {meta['url']}")
        print(f"      \"{preview}\"")
    print()


def main() -> None:
    questions = sys.argv[1:] or SAMPLE_QUESTIONS
    for question in questions:
        search(question)


if __name__ == "__main__":
    main()
