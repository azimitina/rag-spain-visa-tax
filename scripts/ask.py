"""
Ask a question in English and get an answer in English and Spanish, with sources.

This is the "G" in RAG (Retrieval-Augmented Generation):

  0. Condense  In interactive mode the script remembers the conversation. A follow-up
               like "what are the main differences?" is first rewritten into a full
               question using the earlier turns, so search knows what you mean.
  1. Retrieve  Our pages are in Spanish but questions are in English, so the chat
               model turns the question into 1-3 short Spanish search queries using
               official terms ("Beckham regime" -> "régimen especial de impatriados").
               A comparison gets one query per side ("digital nomad" AND "autónomo").
               We search Chroma with the English question and every Spanish query,
               and keep the best chunks from all searches.
  2. Augment   Paste those chunks into the prompt, numbered [1], [2], ...
  3. Generate  An OpenAI chat model writes the answer using ONLY those chunks,
               and cites them by number.

Frontend analogy: retrieval is the data fetch, the prompt is the template, and the
chat model is the render step. The conversation history is like app state: each
request is still stateless, so we pass the state along with it.

Run it from the project folder (needs OPENAI_API_KEY in .env and the Chroma DB):
    python scripts/ask.py "What are the requirements for the digital nomad visa?"
    python scripts/ask.py            # interactive: follow-ups work, "quit" to stop

Cost: each question sends about 10 chunks (~3,000 tokens) to the chat model, which is
well under $0.01 per question with a "mini" model.
"""

import os
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from vector_store import get_vector_store

TOP_K = 10  # how many chunks to give the model per question

MAX_SPANISH_QUERIES = 3  # a comparison of two permits needs one search per permit

MAX_CHUNKS_PER_PAGE = 3  # stop one long page from filling every slot

HISTORY_TURNS = 3  # how many earlier question/answer pairs to remember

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
- Sources often give general rules rather than your exact case. Apply them: if a source gives the requirements of a permit, or the general rules for switching (modificación), use them for the user's situation and say which source each rule comes from. Don't call something "not covered" just because the user's exact situation isn't named.
- Only if none of the sources is relevant, say in one sentence that the official sources here don't cover it, and suggest how to rephrase.
- Cite sources inline with their numbers, like [1] or [2][3], after each claim they support.
- The sources are official Spanish pages. Keep official Spanish terms (for example the name of a permit or a tax form) and explain them in English.
- Be concise and practical. Use short bullet points where they help.
- For a comparison, or a question about switching from one permit to another, use these parts where the sources support them: requirements for the new permit; what changes (work allowed, clients, Social Security, taxes, duration); how to apply for the switch (modificación). A short table is fine for a comparison.

Answer format (exactly these two headings):
## English
<the answer in English>

## Español
<the same answer in Spanish, with the same citations>"""


# Turns a follow-up into a question that makes sense on its own.
CONDENSE_PROMPT = """Rewrite the user's latest message as one standalone question in English, using the conversation so far to fill in what "it", "that", "the differences" etc. refer to.
If the message already makes sense on its own, return it unchanged.
Reply with the question only."""

# Turns the English question into Spanish search queries.
REWRITE_PROMPT = f"""Turn the user's question into Spanish search queries, phrased as on an official Spanish government page.
- Usually write ONE query.
- If the question compares two or more permits, regimes or situations, write one query per item (at most {MAX_SPANISH_QUERIES}). Every query MUST include the question's topic (taxes, requirements, duration, family...), not just the permit name. Example: "tax differences between digital nomad and autónomo" -> "tributación IRPF teletrabajador de carácter internacional" and "tributación IRPF trabajador autónomo por cuenta propia".
- If the question is about switching from permit A to permit B, write: one query about the switch (modificación from A to B), and one about the requirements of permit B.
- Translate only what the question asks. Do not add topics, places, forms, fees, agencies or keywords that are not in the question.
- Use the official Spanish name when the question uses a nickname or English name. Only apply these if the question mentions them:
  digital nomad visa -> visado de teletrabajador de carácter internacional
  self-employed / autónomo permit -> autorización de residencia temporal y trabajo por cuenta propia
  switch / change permit -> modificación de la autorización
  Beckham law / Beckham regime -> régimen especial de impatriados (art. 93 Ley IRPF)
  highly qualified professional -> profesional altamente cualificado
  income tax return -> declaración de la renta (IRPF)
  taxes as a self-employed person -> tributación IRPF actividades económicas, pagos fraccionados (modelo 130)
  Social Security as self-employed -> cotización Régimen Especial de Trabajadores Autónomos (RETA)
- No search operators (no "site:", "OR", quotes).
Reply with the queries only, one per line, no numbering."""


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


def format_history(history: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-HISTORY_TURNS:])


def condense_question(question: str, history: list[tuple[str, str]], llm) -> str:
    """Make a follow-up stand on its own. No history means nothing to do (and no API call)."""
    if not history:
        return question
    message = f"Conversation so far:\n\n{format_history(history)}\n\nLatest message: {question}"
    response = llm.invoke([SystemMessage(CONDENSE_PROMPT), HumanMessage(message)])
    return response.content.strip() or question


def parse_queries(text: str) -> list[str]:
    """One query per line; drop blanks and any list markers the model adds anyway."""
    queries = [line.strip().lstrip("-*•0123456789.) ").strip() for line in text.splitlines()]
    return [q for q in queries if q][:MAX_SPANISH_QUERIES]


def to_spanish_queries(question: str, llm) -> list[str]:
    response = llm.invoke([SystemMessage(REWRITE_PROMPT), HumanMessage(question)])
    return parse_queries(response.content) or [question]


def retrieve(question: str, spanish_queries: list[str], store):
    """Search with every query and keep each chunk once, with its best (lowest) distance.

    Like merging several API responses into one list, de-duplicated by id and sorted by score.
    """
    best: dict[str, tuple] = {}  # chunk_id -> (doc, distance)
    for query in [question, *spanish_queries]:
        for doc, distance in store.similarity_search_with_score(query, k=TOP_K):
            chunk_id = doc.metadata["chunk_id"]
            if chunk_id not in best or distance < best[chunk_id][1]:
                best[chunk_id] = (doc, distance)
    # Best first, but at most MAX_CHUNKS_PER_PAGE from the same page, so a question about
    # "switching AND taxes" gets both the switching page and the tax pages.
    # Like a feed that shows at most 3 posts from the same author in a row.
    results, per_page = [], {}
    for doc, distance in sorted(best.values(), key=lambda pair: pair[1]):
        page = doc.metadata["source_id"]
        if per_page.get(page, 0) < MAX_CHUNKS_PER_PAGE:
            results.append((doc, distance))
            per_page[page] = per_page.get(page, 0) + 1
        if len(results) == TOP_K:
            break
    return results


def ask(question: str, store, llm, history: list[tuple[str, str]] | None = None) -> str:
    history = history if history is not None else []

    # 0. Condense (only does something for follow-ups)
    standalone = condense_question(question, history, llm)

    # 1. Retrieve
    spanish_queries = to_spanish_queries(standalone, llm)
    results = retrieve(standalone, spanish_queries, store)

    # 2. Augment
    user_message = (
        f"Sources:\n\n{build_context(results)}\n\n"
        f"Question: {standalone}"
    )

    # 3. Generate
    response = llm.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(user_message)])
    answer = response.content

    print("=" * 80)
    print(f"Q: {question}  (model: {llm.model_name})")
    if standalone != question:
        print(f"Understood as: {standalone}")
    for query in spanish_queries:
        print(f"Searched in Spanish as: {query}")
    print()
    print(answer)
    print_sources(results)
    print()

    history.append((standalone, answer))
    return answer


def main() -> None:
    store = get_vector_store()
    llm = get_chat_model()

    questions = sys.argv[1:]
    if questions:
        for question in questions:  # each command-line question stands alone
            ask(question, store, llm)
        return

    print('Ask a question about Spanish visas or taxes. Follow-up questions work. Type "quit" to stop.')
    history: list[tuple[str, str]] = []  # the conversation "state"
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in QUIT_WORDS:
            break
        ask(question, store, llm, history)


if __name__ == "__main__":
    main()
