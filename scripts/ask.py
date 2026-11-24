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
               We search Chroma (meaning) AND a keyword index (exact words, BM25) with
               the English question and every Spanish query, then merge all the result
               lists into one ranking ("hybrid search", see keyword_search.py).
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

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from build_vector_store import load_chunks
from keyword_search import KeywordIndex
from vector_store import CHUNKS_FILE, get_vector_store

TOP_K = 10  # how many chunks to give the model per question

MAX_SPANISH_QUERIES = 3  # a comparison of two permits needs one search per permit

RRF_K = 60  # standard constant for Reciprocal Rank Fusion (see retrieve)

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
- If the sources give figures (a table of amounts, rates or thresholds), show the figures that answer the question. For a Social Security payment, show the relevant bases and rates and how the monthly amount is worked out (base x total rate), with an example from the table.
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
- If the question is about switching from permit A to permit B, write: one query about the switch (modificación from A to B), and one about the requirements of permit B on its own (no permit A and no "modificación" in that one). Example: "switch from digital nomad to autónomo, requirements?" -> "modificación de la autorización de teletrabajador de carácter internacional a residencia y trabajo por cuenta propia" and "requisitos autorización de residencia temporal y trabajo por cuenta propia".
- If the question asks about two topics (for example taxes AND Social Security), write one query per topic, each naming the permit or situation it is about, and leave out "modificación" unless the question is about the switch procedure itself. Example: "taxes and Social Security after switching to autónomo" -> "tributación IRPF actividades económicas trabajador autónomo pagos fraccionados modelo 130" and "cotización Régimen Especial de Trabajadores Autónomos (RETA) trabajador por cuenta propia".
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
  how much is the self-employed / RETA monthly payment -> bases mínima y máxima de cotización RETA por tramos de rendimientos netos y tipos de cotización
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
        page = pages.setdefault(meta["url"], {"title": meta["title"], "numbers": [], "best": None})
        page["numbers"].append(number)
        if distance is not None:  # None = found by keyword search only
            similarity = 1 - distance  # cosine distance -> similarity
            page["best"] = similarity if page["best"] is None else max(page["best"], similarity)

    print("\nSources (official pages):")
    for url, page in pages.items():
        numbers = "".join(f"[{n}]" for n in page["numbers"])
        print(f"  {numbers} {page['title']}")
        how = f"similarity {page['best']:.2f}" if page["best"] is not None else "keyword match"
        print(f"      {url}  ({how})")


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


def get_keyword_index() -> KeywordIndex | None:
    """Build the keyword index from the same chunks as the vector database."""
    if not CHUNKS_FILE.exists():
        return None
    return KeywordIndex(load_chunks())


def retrieve(question: str, spanish_queries: list[str], store, keyword_index=None):
    """Hybrid search: every query goes to the vector store and (if given) the keyword index.

    The result lists are merged with Reciprocal Rank Fusion (RRF): each chunk gets
    1 / (60 + its rank) from every list it appears in, and we sort by the total. A chunk
    that is #1 for meaning AND #3 for keywords beats one that only one search liked.
    Like merging several sorted API responses by "how high did it rank anywhere".

    Returns (doc, distance) pairs, best first. distance is the best vector distance, or
    None for a chunk that only the keyword search found.
    """
    fused: dict[str, float] = {}          # chunk_id -> RRF score
    docs: dict[str, Document] = {}        # chunk_id -> the chunk
    distances: dict[str, float] = {}      # chunk_id -> best vector distance

    def add(ranked_docs):
        for rank, doc in enumerate(ranked_docs, start=1):
            chunk_id = doc.metadata["chunk_id"]
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1 / (RRF_K + rank)
            docs.setdefault(chunk_id, doc)

    for query in [question, *spanish_queries]:
        vector_results = store.similarity_search_with_score(query, k=TOP_K)
        for doc, distance in vector_results:
            chunk_id = doc.metadata["chunk_id"]
            distances[chunk_id] = min(distance, distances.get(chunk_id, distance))
        add([doc for doc, _ in vector_results])
        if keyword_index is not None:
            add(keyword_index.search(query, k=TOP_K))

    # Best first, but at most MAX_CHUNKS_PER_PAGE from the same page, so a question about
    # "switching AND taxes" gets both the switching page and the tax pages.
    # Like a feed that shows at most 3 posts from the same author in a row.
    results, per_page = [], {}
    for chunk_id in sorted(fused, key=fused.get, reverse=True):
        doc = docs[chunk_id]
        page = doc.metadata["source_id"]
        if per_page.get(page, 0) < MAX_CHUNKS_PER_PAGE:
            results.append((doc, distances.get(chunk_id)))
            per_page[page] = per_page.get(page, 0) + 1
        if len(results) == TOP_K:
            break
    return results


def ask(question: str, store, llm, history: list[tuple[str, str]] | None = None, keyword_index=None) -> str:
    history = history if history is not None else []

    # 0. Condense (only does something for follow-ups)
    standalone = condense_question(question, history, llm)

    # 1. Retrieve
    spanish_queries = to_spanish_queries(standalone, llm)
    results = retrieve(standalone, spanish_queries, store, keyword_index)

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
    keyword_index = get_keyword_index()

    questions = sys.argv[1:]
    if questions:
        for question in questions:  # each command-line question stands alone
            ask(question, store, llm, keyword_index=keyword_index)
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
        ask(question, store, llm, history, keyword_index)


if __name__ == "__main__":
    main()
