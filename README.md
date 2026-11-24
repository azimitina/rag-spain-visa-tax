# Spain Visa & Tax Assistant (RAG)

A question-answering app about Spanish visas, residence permits and personal taxes. It answers only from official government sources and cites the exact source for every answer.

> Not legal or tax advice. Always check the official source linked in each answer.

## Data sources

All sources are official and listed in [`data/sources.json`](data/sources.json):

- Ministerio de Inclusión: immigration information sheets (hojas informativas)
- Unidad de Grandes Empresas (UGE): Ley 14/2013 permits — overview page, plus the pages for
  international teleworkers (digital nomad visa) and highly qualified professionals / EU Blue Card
- UGE official PDFs: digital nomad documentation (applicant and family members) and FAQs,
  highly qualified professionals criteria (unemployment / part-time), and the 2026 Blue Card salary thresholds

The download script handles both web pages and PDF files.
- Ministerio de Inclusión: sheets for the self-employed permit and its renewal (14, 15), switches (55, 55 bis)
  and highly qualified professionals (66)
- Agencia Tributaria: Manual práctico de Renta 2025, the non-residents manual, tax residence rules,
  and the Manual de actividades económicas (self-employed IRPF, modelo 130, VAT, withholding)
- Ministerio de Inclusión: family sheets (family reunification, renewal, family of EU citizens, students' family)
- Seguridad Social: 2026 contribution rates for the self-employed (RETA) and employees (régimen general),
  and who must join RETA. seg-social.es blocks scripts, so these pages are saved by hand in
  [`data/manual/`](data/manual/) and picked up by `split_into_chunks.py` together with the downloads.

## Run it

Requires Python 3.10+ (developed with 3.12; on macOS: `brew install python@3.12`).

Dependencies (`requirements.txt`): `requests` (download), `beautifulsoup4` (clean HTML),
`pypdf` (read PDFs), `truststore` (HTTPS certificate checks using your system, needed for inclusion.gob.es),
`langchain-text-splitters` (split text into chunks), `langchain-openai` (OpenAI embeddings),
`langchain-chroma` (local vector database), `python-dotenv` (read the API key from `.env`),
`pytest` (unit tests).

```bash
# 1. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the sources into data/raw/
python scripts/download_sources.py

# 4. Split the texts into chunks (saved to data/chunks/chunks.jsonl)
python scripts/split_into_chunks.py

# 5. Add your OpenAI API key to a .env file in the project folder (never committed)
echo "OPENAI_API_KEY=sk-..." > .env

# 6. Embed the chunks and store them in a local Chroma database (data/chroma/)
python scripts/build_vector_store.py

# 7. Try a few sample questions and see which chunks come back
python scripts/search_samples.py
python scripts/search_samples.py "your own question"

# 8. Ask questions: answers in English and Spanish, citing the official pages
python scripts/ask.py "What are the requirements for the digital nomad visa?"
python scripts/ask.py            # interactive chat: follow-up questions work, type "quit" to stop

# 9. Test
pytest                           # unit tests for every script and the coverage grid, no API key or network needed
python scripts/eval_retrieval.py # checks search finds the right page for the known questions, scored per part of docs/coverage.md
```

The chat model defaults to `gpt-5.4-mini`; set `OPENAI_CHAT_MODEL=...` in `.env` to use another.

How `ask.py` answers a question:
1. In interactive mode it remembers the last few turns and rewrites a follow-up ("what about taxes?") into a full question.
2. It turns the English question into Spanish search queries with official terms (one per side for comparisons and switches).
3. It searches with every query in two ways: by meaning (vector database) and by exact words
   (keyword search, good for terms like "modelo 149" or "RETA"). The two ranked lists are merged
   with Reciprocal Rank Fusion: a chunk near the top of either list ends up near the top.
4. It keeps the best chunks (at most 3 per page) and asks the chat model to answer only from them, in English and Spanish, citing each page.

## Project structure

```
data/
  sources.json        list of official pages to download
  manual/             hand-saved official pages that block scripts (committed to git)
  raw/                downloaded text (not committed to git)
  chunks/             chunks.jsonl, one chunk + metadata per line (not committed to git)
  chroma/             local vector database, rebuilt from chunks.jsonl (not committed to git)
docs/
  coverage.md         which official page answers each visa × requirements / switching / family / taxes / duration
scripts/
  download_sources.py  download + clean pages
  split_into_chunks.py split texts into chunks with source metadata
  vector_store.py      shared embeddings + Chroma settings
  build_vector_store.py embed all chunks into the vector database
  search_samples.py    search the vector database with sample questions
  keyword_search.py    exact-word (BM25) search over the chunks, merged with vector search in ask.py
  ask.py               answer a question in English + Spanish with cited sources
  eval_retrieval.py    measure how often search finds the right official page
tests/
  test_ask.py                unit tests for ask.py with a fake model and vector store
  test_keyword_search.py     keyword search: exact terms, rare words, accents
  test_download_sources.py   HTML/PDF detection, text cleaning, encoding
  test_split_into_chunks.py  file header parsing, chunk ids and sizes, hand-saved files
  test_build_vector_store.py chunk loading (page title on every chunk)
  test_sources_and_eval.py   sources.json is valid; every eval question points at a real source
  test_coverage.py           docs/coverage.md has every core visa and part, and matches sources.json
```
