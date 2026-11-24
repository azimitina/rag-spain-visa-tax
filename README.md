# Spain Visa & Tax Assistant (RAG)

Ask a question in English about moving to or living in Spain, and get an answer in **English and Spanish**, built only from official government pages, with a link to the exact page behind each claim.

It is built around the questions you actually face when you move to Spain on a visa:

| What you want to know | Example question |
|---|---|
| **Which visa fits me, and what it requires** | "What are the requirements for the digital nomad visa?" |
| **Switching from one visa to another**: can I, what changes, what I need, how long it takes | "I'm a self-employed digital nomad. Can I switch to a regular autónomo permit, and what changes?" |
| **Taxes and Social Security under that visa** | "As an autónomo, what taxes and Social Security do I pay?" / "How much is RETA in 2026?" |
| **Bringing my family** | "Can my spouse and children come with me on a digital nomad visa?" |
| **How long it lasts and how to renew** | "How long is the digital nomad permit, and how long after a switch?" |

It is a chat, so follow-up questions work: ask about a switch, then just type "what about taxes?".

> Not legal or tax advice. Always check the official page linked in each answer.

## How the pages are chunked

Before search, every page is cut into small pieces ("chunks") so the model gets just the relevant paragraphs, not whole 40-page PDFs.

| Setting | Value | Why |
|---|---|---|
| Splitter | LangChain `RecursiveCharacterTextSplitter` | Cuts at natural boundaries instead of every N characters |
| Chunk size | 1,000 characters (about a paragraph or two) | Small enough to be precise, big enough to keep a rule and its conditions together |
| Overlap | 150 characters | The end of one chunk repeats at the start of the next, so a sentence cut in two isn't lost |
| Cut points, in order | blank line → new line → end of sentence → space | Prefers paragraph breaks and only falls back to smaller cuts when a paragraph is too long |
| Page title on every chunk | e.g. "Hoja 14: Autorización inicial … por cuenta propia" | A chunk from the middle of a page still says which visa it is about |
| Source details on every chunk | page id, title, URL, area | Used for the [1], [2] citations and links in each answer |

The result is about 1,030 chunks (average about 810 characters). Each chunk gets a stable id (`source-id#number`), so rebuilding the database replaces chunks instead of duplicating them.

## How a question is answered

1. **Understand the follow-up.** In chat mode, a short follow-up ("what about taxes?") is rewritten into a full question using the last few turns.
2. **Translate into official Spanish.** The English question becomes 1–3 Spanish search queries using the terms the government pages use (for example *digital nomad* → *teletrabajador de carácter internacional*, *switch* → *modificación*). A switch gets one query for the switch and one for the new visa's requirements.
3. **Search two ways.** Every query searches by meaning (OpenAI embeddings in a local Chroma database) and by exact words (keyword search, good for terms like "modelo 130" or "RETA").
4. **Merge and balance.** The two result lists are merged (Reciprocal Rank Fusion), with at most 3 pieces from the same page so one long page can't crowd out the rest.
5. **Answer.** The chat model answers only from those pieces, in English and Spanish, citing each one as [1], [2]… and listing the official pages at the end. If the sources cover only part of the question, it says what is missing.

## Official sources

49 pages and PDFs, listed in [`data/sources.json`](data/sources.json), plus 3 hand-saved pages in [`data/manual/`](data/manual/):

| Source | What it covers |
|---|---|
| Ministerio de Inclusión, immigration sheets (*hojas informativas*) | Requirements, switches (*modificación*), renewals and family permits (reagrupación, family of EU citizens, long-term residents) |
| Unidad de Grandes Empresas (UGE) | Digital nomad and highly qualified professional permits (Ley 14/2013), document lists for applicants and family, FAQs |
| Agencia Tributaria | Income tax return (Renta 2025), the Beckham regime, tax residence, non-residents, self-employed taxes (modelo 130, IVA) |
| Seguridad Social | 2026 contribution rates for the self-employed (RETA) and employees, and who must join RETA |
| BOE | Ley 14/2013 (full consolidated text) |

[`docs/coverage.md`](docs/coverage.md) shows which official page answers each visa × requirements, switching, family, taxes and duration, and what is still missing.

## Results

Search is measured on 40 questions with a known right answer (`scripts/eval_retrieval.py`):

| | English search only | Spanish queries + meaning and keyword search (current) |
|---|---|---|
| Right page ranked first | 70% | **68–75%** |
| Right page in the top 10 | 95% | **98–100%** |
| MRR (1.0 = always first) | 0.78 | **0.80–0.84** |

Ranges are shown because the Spanish queries are written by the model and vary slightly between runs. By topic, requirements and switching score best; family questions are the weakest.

## Run it

Needs Python 3.10+ (developed with 3.12) and an OpenAI API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env     # your key; .env is never committed
```

Build the search index (once, and again after changing the sources):

| Command | What it does |
|---|---|
| `python scripts/download_sources.py` | Downloads the official pages and PDFs into `data/raw/` |
| `python scripts/split_into_chunks.py` | Cuts them into small pieces (plus the hand-saved pages) |
| `python scripts/build_vector_store.py` | Embeds the pieces into a local Chroma database |

Ask questions:

```bash
python scripts/ask.py                                              # chat: follow-ups work, type "quit" to stop
python scripts/ask.py "How much is the monthly RETA payment in 2026?"  # one question
```

The chat model is `gpt-5.4-mini` by default; set `OPENAI_CHAT_MODEL=...` in `.env` to use another.

## Run the tests

| Command | What it checks | Needs API key? |
|---|---|---|
| `pytest` | Unit tests for every script: search merging, keyword search, chunking, the sources list and the coverage grid. Uses a fake model and database. | No |
| `python scripts/eval_retrieval.py` | Search quality on the 40 known questions (table above), per topic | Yes (a few cents) |

```bash
pytest          # 65 tests, about 2 seconds
pytest -v       # one line per test
```

## Adding sources

- **A page that can be downloaded:** add it to `data/sources.json` (id, area, title, URL), then run the three build commands.
- **A page that blocks scripts** (seg-social.es does): save its text in `data/manual/` with the same header as the downloaded files (TITLE, AREA, URL, DOWNLOADED), then run `split_into_chunks.py` and `build_vector_store.py`.

## Layout

| File | Role |
|---|---|
| `scripts/ask.py` | The assistant: follow-ups, Spanish queries, search, answer with citations |
| `scripts/keyword_search.py` | Exact-word (BM25) search, merged with meaning search |
| `scripts/vector_store.py` | Shared embeddings and Chroma settings |
| `scripts/download_sources.py` | Downloads and cleans pages and PDFs |
| `scripts/split_into_chunks.py` | Splits texts into chunks with source details |
| `scripts/build_vector_store.py` | Embeds all chunks into the database |
| `scripts/eval_retrieval.py` | Measures how often search finds the right page |
| `scripts/search_samples.py` | Shows which chunks come back for a question (debugging) |
| `data/sources.json` | The list of official pages |
| `data/manual/` | Hand-saved official pages |
| `docs/coverage.md` | Visa × topic coverage grid |
| `tests/` | Unit tests (pytest) |
