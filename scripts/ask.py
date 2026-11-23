"""
Ask a question in English and get an answer in English and Spanish, with sources.

This is the "G" in RAG (Retrieval-Augmented Generation):

  1. Retrieve  Our pages are in Spanish but questions are in English, so first the
               chat model turns the question into a short Spanish search query using
               official terms ("Beckham regime" -> "régimen especial de impatriados").
               We search Chroma with BOTH the English question and the Spanish query
               and keep the best chunks from either search.
  2. Augment   Paste those chunks into the prompt, numbered [1], [2], ...
  3. Generate  An OpenAI chat model writes the answer using ONLY those chunks,
               and cites them by number.

Frontend analogy: retrieval is the data fetch, the prompt is the template, and the
chat model is the render step. The model never "knows" the answer by itself here;
we hand it the props (chunks) and tell it to render only from those props.

Run it from the project folder (needs OPENAI_API_KEY in .env and the Chroma DB):
    python scripts/ask.py "What are the requirements for the digital nomad visa?"
    python scripts/ask.py            # interactive: type questions, "quit" or empty line to stop

Cost: each question sends about 6 chunks (~2,000 tokens) to the chat model, which is
well under $0.01 per question with a "mini" model.
"""

import os
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from vector_store import get_vector_store

TOP_K = 8  # how many chunks to give the model per question

QUIT_WORDS = {"quit", "exit", "q", "salir"}  # typed in interactive mode to stop

# OpenAI's current small, cheap chat model. Override without editing code by adding
# OPENAI_CHAT_MODEL=some-other-model to .env.
DEFAULT_CHAT_MODEL = "gpt-5.4-mini"

# The system prompt is the model's "house rules". It is sent with every question.
SYSTEM_PROMPT = """You are an assistant for questions about Spanish visas, residence permits and personal taxes.

Rules:
- Answer ONLY from the numbered sources provided. Do not use outside knowledge.
- Give the most useful answer the sources support. If they answer only part of the question, answer that part, then add one short line at the end saying what the sources don't cover.
- Do not apologise and do not start with what is missing.
- Only if none of the sources is relevant, say in one sentence that the official sources here don't cover it, and suggest how to rephrase.
- Cite sources inline with their numbers, like [1] or [2][3], after each claim they support.
- The sources are official Spanish pages. Keep official Spanish terms (for example the name of a permit or a tax form) and explain them in English.
- Be concise and practical. Use short bullet points where they help.

Answer format (exactly these two headings):
## English
<the answer in English>

## Español
<the same answer in Spanish, with the same citations>"""


# Used to turn the English question into a Spanish search query.
REWRITE_PROMPT = """Translate the user's question into Spanish, as it would be phrased on an official Spanish government page.
- Translate only what the question asks. Do not add topics, places, forms, fees, agencies or keywords that are not in the question.
- Use the official Spanish name when the question uses a nickname or English name. Only apply these if the question mentions them:
  digital nomad visa -> visado de teletrabajador de carácter internacional
  Beckham law / Beckham regime -> régimen especial de impatriados (art. 93 Ley IRPF)
  highly qualified professional -> profesional altamente cualificado
  income tax return -> declaración de la renta (IRPF)
- No search operators (no "site:", "OR", quotes).
Reply with the Spanish question only."""


def get_chat_model() -> ChatOpenAI:
    # get_vector_store() has already loaded .env, so OPENAI_API_KEY is in the environment.
    model = os.environ.get("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    return ChatOpenAI(model=model)


def build_context(results) -> str:
    """Turn the retrieved chunks into a numbered list the model can cite."""
    blocks = []
    for number, (doc, _distance) in enumerate(results, start=1):
        meta = doc.metadata
        blocks.append(
            f"[{number}] {meta['title']}\nURL: {meta['url']}\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def print_sources(results) -> None:
    """List each source page once, with the chunk numbers that came from it."""
    pages: dict[str, dict] = {}  # url -> {title, numbers}; dicts keep insertion order
    for number, (doc, distance) in enumerate(results, start=1):
        meta = doc.metadata
        page = pages.setdefault(meta["url"], {"title": meta["title"], "numbers": [], "best": 0.0})
        page["numbers"].append(number)
        page["best"] = max(page["best"], 1 - distance)  # cosine distance -> similarity

    print("\nSources (official pages):")
    for url, page in pages.items():
        numbers = "".join(f"[{n}]" for n in page["numbers"])
        print(f"  {numbers} {page['title']}")
        print(f"      {url}  (similarity {page['best']:.2f})")


def to_spanish_query(question: str, llm) -> str:
    response = llm.invoke([SystemMessage(REWRITE_PROMPT), HumanMessage(question)])
    return response.content.strip()


def retrieve(question: str, spanish_query: str, store):
    """Search with both queries and keep each chunk once, with its best (lowest) distance.

    Like merging two API responses into one list, de-duplicated by id and sorted by score.
    """
    best: dict[str, tuple] = {}  # chunk_id -> (doc, distance)
    for query in (question, spanish_query):
        for doc, distance in store.similarity_search_with_score(query, k=TOP_K):
            chunk_id = doc.metadata["chunk_id"]
            if chunk_id not in best or distance < best[chunk_id][1]:
                best[chunk_id] = (doc, distance)
    return sorted(best.values(), key=lambda pair: pair[1])[:TOP_K]


def ask(question: str, store, llm) -> None:
    # 1. Retrieve
    spanish_query = to_spanish_query(question, llm)
    results = retrieve(question, spanish_query, store)

    # 2. Augment
    user_message = (
        f"Sources:\n\n{build_context(results)}\n\n"
        f"Question: {question}"
    )

    # 3. Generate
    response = llm.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(user_message)])

    print("=" * 80)
    print(f"Q: {question}  (model: {llm.model_name})")
    print(f"Searched in Spanish as: {spanish_query}\n")
    print(response.content)
    print_sources(results)
    print()


def main() -> None:
    store = get_vector_store()
    llm = get_chat_model()

    questions = sys.argv[1:]
    if questions:
        for question in questions:
            ask(question, store, llm)
        return

    print('Ask a question about Spanish visas or taxes. Type "quit" (or press Enter) to stop.')
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in QUIT_WORDS:
            break
        ask(question, store, llm)


if __name__ == "__main__":
    main()
