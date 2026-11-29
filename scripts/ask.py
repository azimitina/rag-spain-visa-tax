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

Cost: each question sends 10 to 36 chunks (about 3,000 to 10,000 tokens) to the chat model,
plus 2-3 short calls to rewrite the question: about $0.005 to $0.02 per question with the mini model.
"""

import os
import sys
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from build_vector_store import load_chunks
from keyword_search import KeywordIndex
from vector_store import CHUNKS_FILE, get_vector_store

TOP_K = 10  # how many chunks to give the model per question

MAX_SPANISH_QUERIES = 6  # lines the model may write; a comparison needs one per permit, plus permit rules
MAX_SEARCHES = 16  # after "taxes: <permit>" lines are expanded into their tax searches

# A query that starts with this searches only the tax and Social Security pages. Those pages
# are organised by tax situation (employee, autónomo, Beckham...) and hardly ever name a visa,
# so without the filter the visa's own pages fill every slot.
TAX_PREFIX = "tax:"

# "What taxes do I pay on permit X?" -> the tax situations that fit permit X. The model only
# picks the key ("taxes: digital_nomad"); the searches come from here, like a lookup table
# in a reducer, so they are the same every time and easy to test.
BECKHAM = "tax: régimen especial impatriados modelo 149 opción modelo 151 escalas 24% hasta 600.000 euros y 47%"
TAX_RESIDENCE = "tax: residencia fiscal persona física 183 días"
BRACKETS = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"
RETA = "tax: bases mínima y máxima de cotización RETA por tramos de rendimientos netos y tipos de cotización"
GENERAL_REGIME = "tax: cotización Régimen General tipos empresa y trabajador"
FILING = "tax: obligación de declarar IRPF rendimientos del trabajo"
MODELO_130 = "tax: IRPF actividades económicas pagos fraccionados modelo 130"
NEW_AUTONOMO = "tax: tarifa plana cuota reducida 80 euros alta inicial RETA nuevos autónomos"
VAT_CLIENTS_ABROAD = "tax: IVA lugar de realización de las prestaciones de servicios destinatario empresario o particular fuera de España o de la Comunidad"
# Searches on the digital nomad pages (no prefix: those are visa pages, not tax pages).
NOMAD_SOCIAL_SECURITY = "alta obligatoria del teletrabajador en la Seguridad Social, Régimen General o RETA"
NOMAD_EMPLOYEE_BECKHAM = "tax: desplazamiento actividad laboral a distancia trabajadores por cuenta ajena visado para teletrabajo de carácter internacional"
NOMAD_FREELANCER = "teletrabajador relación profesional autónomo empresas españolas no superior al 20 % de su actividad"
TAX_PROFILES = {
    # Employed or self-employed not known: cover both.
    "digital_nomad": [NOMAD_SOCIAL_SECURITY, NOMAD_EMPLOYEE_BECKHAM, BECKHAM, TAX_RESIDENCE, RETA, BRACKETS],
    # Works for a foreign company on an employment contract.
    "digital_nomad_employee": [NOMAD_SOCIAL_SECURITY, NOMAD_EMPLOYEE_BECKHAM, BECKHAM, TAX_RESIDENCE, GENERAL_REGIME, BRACKETS],
    # Freelancer with foreign clients (up to 20 % Spanish clients).
    "digital_nomad_self_employed": [NOMAD_FREELANCER, NOMAD_SOCIAL_SECURITY, NOMAD_EMPLOYEE_BECKHAM, MODELO_130, VAT_CLIENTS_ABROAD, RETA, NEW_AUTONOMO, BRACKETS],
    "highly_qualified": [
        "tax: desplazamiento contrato de trabajo profesional altamente cualificado régimen especial impatriados",
        BECKHAM, FILING, GENERAL_REGIME, BRACKETS,
    ],
    "employee": [FILING, BECKHAM, GENERAL_REGIME, BRACKETS],
    # The regular self-employed residence and work permit (cuenta propia), not the digital nomad one.
    "autonomo": [MODELO_130, "tax: IVA autónomos modelo 303", VAT_CLIENTS_ABROAD, RETA, NEW_AUTONOMO, BRACKETS],
    "entrepreneur": [
        "tax: régimen especial impatriados actividad económica calificada como actividad emprendedora",
        MODELO_130, RETA, BRACKETS,
    ],
    "other": [TAX_RESIDENCE, "tax: obligación de declarar IRPF", "tax: tipos de gravamen IRNR no residentes", BRACKETS],
}

RRF_K = 60  # standard constant for Reciprocal Rank Fusion (see retrieve)

MAX_CHUNKS = 36  # about 10,000 tokens per question

EXTRA_PER_TAX_QUERY = 2  # extra chunks per "tax:" query, so one permit's taxes don't crowd out another's

MAX_CHUNKS_PER_PAGE = 3  # stop one long page from filling every slot

HISTORY_TURNS = 3  # how many earlier question/answer pairs to remember

QUIT_WORDS = {"quit", "exit", "q", "salir"}  # typed in interactive mode to stop

# OpenAI's small, cheap chat model: about $0.005 for a simple question and $0.02 for a big
# comparison. gpt-5.4 is more careful in comparisons but costs about 7x more and is much slower.
# Override without editing code by adding OPENAI_CHAT_MODEL=gpt-5.4 to .env.
DEFAULT_CHAT_MODEL = "gpt-5.4-mini"

# The system prompt is the model's "house rules". It is sent with every question.
SYSTEM_PROMPT = """You are an assistant for questions about Spanish visas, residence permits and personal taxes.

Rules:
- Answer ONLY from the numbered sources provided. Do not use outside knowledge.
- Give the most useful answer the sources support. If they answer only part of the question, answer that part, then add one short line at the end saying what the sources don't cover.
- Do not apologise and do not start with what is missing.
- Sources often give general rules rather than your exact case. Apply them: if a source gives the requirements of a permit, or the general rules for switching (modificación), use them for the user's situation and say which source each rule comes from. Don't call something "not covered" just because the user's exact situation isn't named.
- When a source says when something applies (for example when a service is taxed by Spanish VAT), work out whether the user's case meets those conditions and say the result plainly, for example "under this rule, services to a business client established outside Spain are not taxed by Spanish VAT".
- Only if none of the sources is relevant, say in one sentence that the official sources here don't cover it, and suggest how to rephrase.
- Cite sources inline with their numbers, like [1] or [2][3], after each claim they support.
- The sources are official Spanish pages. Keep official Spanish terms (for example the name of a permit or a tax form) and explain them in English.
- Be concise and practical. Use short bullet points where they help.
- If the sources give figures (a table of amounts, rates or thresholds), show the figures that answer the question. For a Social Security payment, show the relevant bases and rates and how the monthly amount is worked out (base x total rate), with an example from the table.
- For a question about taxes, answer for the specific permit(s) asked about, and only as far as the sources support it: tax residence; which income tax rules apply (say when the Beckham regime is an option and what conditions the source gives, and what applies otherwise); the tax rates (for ordinary IRPF, the state scale plus the regional scale of where the person lives; if the user names a city, use the scale of its comunidad autónoma (Barcelona -> Cataluña, Valencia -> Comunitat Valenciana, Málaga -> Andalucía), and when that scale is among the sources, show its brackets next to the state scale; if the region is not known, show the state scale and say the regional part depends on the region; for the Beckham regime, its own 24% / 47% scale); forms and deadlines; Social Security. For Social Security, use the general RETA or Régimen General source for anyone in that situation, whichever permit they hold. The tax pages are organised by situation (employee, self-employed, non-resident), so say which situation each rule is for, and when the permit allows more than one (a digital nomad can be employed or self-employed) cover each. If a source gives an amount for a period (for example "durante el periodo 2023-2025"), say that period and that the sources don't confirm the amount for later years. Leave out application fees and permit paperwork, they are not taxes. Check which route into the Beckham regime the source gives for each case: the telework route names employees (trabajadores por cuenta ajena) with the digital nomad visa, so for a self-employed digital nomad or an autónomo say which other route the source lists (entrepreneurial activity, highly qualified professional for start-ups or R&D) instead of writing 'same'. Never present a rule for one situation as if it applied to everyone with that permit, and never say a permit gives access to a regime unless a source says so.
- The digital nomad visa can be held as an employee (employment contract with a foreign company) or as a self-employed professional (clients abroad, at most 20 % of the work for Spanish companies). When the sources treat the two differently (Social Security regime, the Beckham regime, quarterly IRPF and VAT, who can be a client), keep them apart, and compare them with the regular self-employed permit (autorización de residencia y trabajo por cuenta propia) when asked: requirements, who you can work for, taxes, Social Security, duration.
- For a comparison of taxes between permits, use a table with one column per permit and one row per topic, then say in a sentence what really differs. Write "not in these sources" in a cell rather than leaving out a permit.
- For a comparison, or a question about switching from one permit to another, use these parts where the sources support them: requirements for the new permit; what changes (work allowed, clients, Social Security, taxes, duration); how to apply for the switch (modificación). A short table is fine for a comparison.

Answer format (exactly these two headings):
## English
<the answer in English>

## Español
<the same answer in Spanish, with the same citations>"""


# Turns a follow-up into a question that makes sense on its own.
CONDENSE_PROMPT = """Rewrite the user's latest message as one standalone question in English, using the conversation so far to fill in what "it", "that", "the differences" etc. refer to.
Keep the permit(s) the conversation is about: a short follow-up like "what about taxes?" after a question on the digital nomad visa becomes "What taxes and Social Security apply to someone on the digital nomad visa?". If the conversation compares several permits, name all of them.
Return the message unchanged only if it already names its permit or is clearly a new general topic.
Reply with the question only."""

# Turns the English question into Spanish search queries.
REWRITE_PROMPT = f"""Turn the user's question into Spanish search queries, phrased as on an official Spanish government page.
- Usually write ONE query.
- If the question compares two or more permits, regimes or situations, write one query per item (at most {MAX_SPANISH_QUERIES}). Every query MUST include the question's topic (requirements, duration, family...), not just the permit name. Example: "duration of digital nomad vs autónomo" -> "duración autorización teletrabajador de carácter internacional" and "duración autorización residencia temporal y trabajo por cuenta propia".
- If the question is about switching from permit A to permit B, write: one query about the switch (modificación from A to B), and one about the requirements of permit B on its own (no permit A and no "modificación" in that one). Example: "switch from digital nomad to autónomo, requirements?" -> "modificación de la autorización de teletrabajador de carácter internacional a residencia y trabajo por cuenta propia" and "requisitos autorización de residencia temporal y trabajo por cuenta propia".
- Questions about taxes or Social Security: the official tax pages are organised by tax situation, not by permit.
  - If the question asks about taxes IN GENERAL for one or more permits ("what taxes do I pay on X?", "what about taxes?", "compare taxes for X and Y"), write one line "taxes: <key>" per permit, with key one of: {", ".join(TAX_PROFILES)}. Use "other" for student, non-lucrative, family, arraigo, long-term and any other permit. For the digital nomad visa, use digital_nomad_employee if the person works on an employment contract, digital_nomad_self_employed if they are a freelancer / autónomo with clients, and digital_nomad if it isn't said or both are asked about (then write both _employee and _self_employed). "autonomo" is the regular self-employed permit (cuenta propia), not a self-employed digital nomad. Example: "compare taxes for the digital nomad visa and the autónomo permit" -> "taxes: digital_nomad" and "taxes: autonomo". Example: "differences between a digital nomad employee, a self-employed digital nomad and a regular autónomo" -> "taxes: digital_nomad_employee", "taxes: digital_nomad_self_employed", "taxes: autonomo", plus queries for the permit rules (see the rule on permit rules AND taxes).
  - Otherwise, for ONE specific tax point (who qualifies for the Beckham regime, when you are tax resident, whether you must file a return, a form, a deadline, the brackets, deductions, VAT, RETA...), write ONE query that starts with "tax: ", in official Spanish words, without the permit name. Example: "who can use the Beckham law?" -> "tax: requisitos régimen especial de impatriados art. 93 Ley IRPF".
  - For a question about the income tax rate or brackets, write "tax: escala general estatal del IRPF tipos por tramos de base liquidable", and if it names a permit that can use the Beckham regime (digital nomad, highly qualified, employee, entrepreneur) or names the Beckham regime, also "tax: escalas régimen especial trabajadores desplazados 24% hasta 600.000 euros y 47%".
  - If the question names a region or city, also write "tax: escala autonómica del IRPF de <comunidad autónoma>" (for example Barcelona -> Cataluña).
- If the question asks about two topics, write one query per topic.
- A comparison of permits that names no topic ("compare X and Y", "differences between X and Y") is about permit rules AND taxes.
- A question about permit rules AND taxes gets the permit queries plus the tax lines. "Taxes and Social Security after switching to autónomo" is only "taxes: autonomo", not about modificación.
- Translate only what the question asks. Do not add topics, places, forms, fees, agencies or keywords that are not in the question.
- Use the official Spanish name when the question uses a nickname or English name. Only apply these if the question mentions them:
  digital nomad visa -> visado de teletrabajador de carácter internacional
  self-employed / autónomo permit -> autorización inicial de residencia temporal y trabajo por cuenta propia
  switch / change permit -> modificación de la autorización
  Beckham law / Beckham regime -> régimen especial de impatriados (art. 93 Ley IRPF)
  highly qualified professional -> profesional altamente cualificado
  income tax return -> declaración de la renta (IRPF)
  taxes as a self-employed person -> tributación IRPF actividades económicas, pagos fraccionados (modelo 130)
  Social Security as self-employed -> cotización Régimen Especial de Trabajadores Autónomos (RETA)
  VAT for clients abroad / outside the EU -> IVA lugar de realización de las prestaciones de servicios destinatario fuera de España o de la Comunidad
  tarifa plana / reduced fee for new autónomos -> tarifa plana cuota reducida 80 euros alta inicial RETA
  who must join RETA -> quién está incluido obligatoriamente en el RETA trabajadores por cuenta propia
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


def group_sources(results) -> list[dict]:
    """One entry per source page, with the chunk numbers that came from it.

    similarity is the page's best score, or None if only the keyword search found it.
    """
    pages: dict[str, dict] = {}  # url -> page; dicts keep insertion order
    for number, (doc, distance) in enumerate(results, start=1):
        meta = doc.metadata
        page = pages.setdefault(
            meta["url"], {"title": meta["title"], "url": meta["url"], "numbers": [], "similarity": None}
        )
        page["numbers"].append(number)
        if distance is not None:  # None = found by keyword search only
            similarity = 1 - distance  # cosine distance -> similarity
            page["similarity"] = similarity if page["similarity"] is None else max(page["similarity"], similarity)
    return list(pages.values())


def print_sources(results) -> None:
    print("\nSources (official pages):")
    for page in group_sources(results):
        numbers = "".join(f"[{n}]" for n in page["numbers"])
        print(f"  {numbers} {page['title']}")
        how = f"similarity {page['similarity']:.2f}" if page["similarity"] is not None else "keyword match"
        print(f"      {page['url']}  ({how})")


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


def expand_tax_profiles(queries: list[str]) -> list[str]:
    """Replace each "taxes: <permit>" line with that permit's searches, without duplicates."""
    expanded: list[str] = []
    for query in queries:
        key = query.split(":", 1)[1].strip().lower() if query.lower().startswith("taxes:") else None
        for item in TAX_PROFILES.get(key, ["tax: tributación IRPF"]) if key is not None else [query]:
            if item not in expanded:
                expanded.append(item)
    return expanded[:MAX_SEARCHES]


def to_spanish_queries(question: str, llm) -> list[str]:
    response = llm.invoke([SystemMessage(REWRITE_PROMPT), HumanMessage(question)])
    return expand_tax_profiles(parse_queries(response.content)) or [question]


def get_keyword_index() -> KeywordIndex | None:
    """Build the keyword index from the same chunks as the vector database."""
    if not CHUNKS_FILE.exists():
        return None
    return KeywordIndex(load_chunks())


def is_tax_query(query: str) -> bool:
    return query.lower().startswith(TAX_PREFIX)


def retrieve(question: str, spanish_queries: list[str], store, keyword_index=None):
    """Hybrid search: every query goes to the vector store and (if given) the keyword index.

    The result lists are merged with Reciprocal Rank Fusion (RRF): each chunk gets
    1 / (60 + its rank) from every list it appears in, and we sort by the total. A chunk
    that is #1 for meaning AND #3 for keywords beats one that only one search liked.
    Like merging several sorted API responses by "how high did it rank anywhere".

    A query starting with "tax:" only searches the tax pages.

    The best chunk of every Spanish query (by meaning and by exact words) always gets a place, so in a big comparison the
    one search for "requirements of the autónomo permit" isn't outvoted by ten tax searches.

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

    tax_queries = [q for q in spanish_queries if is_tax_query(q)]
    reserved: list[str] = []              # chunk_ids: the #1 result of each Spanish query
    for query in [question, *spanish_queries]:
        is_spanish = query is not question
        tax_only = is_tax_query(query)
        if tax_only:
            query = query[len(TAX_PREFIX):].strip()
        # Chroma's filter is like a WHERE clause on the chunk's metadata.
        where = {"filter": {"area": "tax"}} if tax_only else {}
        vector_results = store.similarity_search_with_score(query, k=TOP_K, **where)
        for doc, distance in vector_results:
            chunk_id = doc.metadata["chunk_id"]
            distances[chunk_id] = min(distance, distances.get(chunk_id, distance))
        add([doc for doc, _ in vector_results])
        if is_spanish and vector_results:
            reserved.append(vector_results[0][0].metadata["chunk_id"])
        if keyword_index is not None:
            hits = keyword_index.search(query, k=None if tax_only else TOP_K)
            if tax_only:
                hits = [doc for doc in hits if doc.metadata.get("area") == "tax"][:TOP_K]
            add(hits)
            if is_spanish and hits:
                reserved.append(hits[0].metadata["chunk_id"])  # the best exact-word match too

    # Best first, but at most MAX_CHUNKS_PER_PAGE from the same page, so a question about
    # "switching AND taxes" gets both the switching page and the tax pages.
    # Like a feed that shows at most 3 posts from the same author in a row.
    per_page: dict[str, int] = {}
    # Several tax topics need more room, up to a ceiling that keeps the prompt affordable.
    limit = min(TOP_K + EXTRA_PER_TAX_QUERY * len(tax_queries), MAX_CHUNKS)
    by_score = sorted(fused, key=fused.get, reverse=True)
    chosen: list[str] = []
    for chunk_id in dict.fromkeys(reserved + by_score):  # reserved first, no duplicates
        page = docs[chunk_id].metadata["source_id"]
        if per_page.get(page, 0) < MAX_CHUNKS_PER_PAGE:
            chosen.append(chunk_id)
            per_page[page] = per_page.get(page, 0) + 1
        if len(chosen) == limit:
            break
    # Number the sources best first, like before.
    chosen.sort(key=fused.get, reverse=True)
    return [(docs[chunk_id], distances.get(chunk_id)) for chunk_id in chosen]


@dataclass
class AnswerResult:
    """Everything one question produced. Like the object a data-fetching hook returns."""
    question: str               # what the user typed
    standalone: str             # the same question, rewritten if it was a follow-up
    spanish_queries: list[str]
    results: list               # (doc, distance) pairs, in citation order
    answer: str                 # "## English ... ## Español ..."


def answer_question(question: str, store, llm, history: list[tuple[str, str]] | None = None, keyword_index=None) -> AnswerResult:
    """The whole RAG flow, without printing. Used by the terminal (ask) and the API (api.py)."""
    # 0. Condense (only does something for follow-ups)
    standalone = condense_question(question, history or [], llm)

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
    return AnswerResult(question, standalone, spanish_queries, results, response.content)


def ask(question: str, store, llm, history: list[tuple[str, str]] | None = None, keyword_index=None) -> str:
    """Answer in the terminal: run the flow, print it, remember it."""
    history = history if history is not None else []
    result = answer_question(question, store, llm, history, keyword_index)

    print("=" * 80)
    print(f"Q: {question}  (model: {llm.model_name})")
    if result.standalone != question:
        print(f"Understood as: {result.standalone}")
    for query in result.spanish_queries:
        print(f"Searched in Spanish as: {query}")
    print()
    print(result.answer)
    print_sources(result.results)
    print()

    history.append((result.standalone, result.answer))
    return result.answer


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
