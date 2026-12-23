# Spain Visa & Tax Assistant (RAG)

[![Tests](https://github.com/azimitina/rag-spain-visa-tax/actions/workflows/tests.yml/badge.svg)](https://github.com/azimitina/rag-spain-visa-tax/actions/workflows/tests.yml)

Ask a question in English about moving to or living in Spain, and get an answer in **English and Spanish**, built only from official government pages, with a link to the exact page behind each claim.

![Demo of the web app: a question about the digital nomad visa is answered in English and Spanish, and clicking a citation jumps to the official page behind it. Two follow-ups, "Can my spouse and children come with me?" and "How long does it last?", are understood as being about the same visa. A paella recipe gets "No answer".](docs/demo.webp)

*Real answers from the app, recorded on 23 December 2026. Only the waiting time is cut: an answer usually takes 10 to 30 seconds. Like any answer from the app, they can contain mistakes or leave out conditions, so check the linked page.*

It is built around the questions you actually face when you move to Spain on a visa:

| What you want to know | Example question |
|---|---|
| **Which visa fits me, and what it requires** | "What are the requirements for the digital nomad visa?" |
| **Switching from one visa to another**: can I, what changes, what I need, how long it takes | "I'm a self-employed digital nomad. Can I switch to a regular autónomo permit, and what changes?" |
| **Taxes and Social Security under that visa** | "As an autónomo, what taxes and Social Security do I pay?" / "How much is RETA in 2026?" |
| **Bringing my family** | "Can my spouse and children come with me on a digital nomad visa?" |
| **How long it lasts and how to renew** | "How long is the digital nomad permit, and how long after a switch?" |

It is a chat, so follow-up questions work: ask about a switch, then just type "what about taxes?".

**It runs on your own computer.** There is no hosted version: you run the search index, the API and the web app locally, and you use your own OpenAI API key, so the questions you ask are billed to your own OpenAI account (about $0.005 to $0.02 each).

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
| Section on every chunk | e.g. "… — Estimación objetiva / módulos (modelo 131)" | Two parts of one page can start with the same words; the section says which case a rule belongs to |
| Source details on every chunk | page id, title, section, URL, area | Used for the [1], [2] citations and links in each answer |

The result is about 1,300 chunks (average about 810 characters). Each chunk gets a stable id (`source-id#number`), so rebuilding the database replaces chunks instead of duplicating them.

## How a question is answered

1. **Understand the follow-up.** In chat mode, a short follow-up ("what about taxes?") is rewritten into a full question using the last few turns. The rewrite keeps the permit and the facts you gave about yourself (employee or self-employed, your employer's country, your city, your income), so "What taxes would I pay?" after "I work remotely for a US company as an employee…" is still answered for an employee of a US company.
2. **Translate into official Spanish.** The English question becomes a few Spanish search queries using the terms the government pages use (for example *digital nomad* → *teletrabajador de carácter internacional*, *switch* → *modificación*). A switch gets one query for the switch and one for the new visa's requirements. A tax question is turned into the tax situations that fit the visa (digital nomad → Beckham regime, tax residence, RETA), and those searches only look at the tax pages, because the tax pages are organised by situation and don't name visas.
3. **Search two ways.** Every query searches by meaning (OpenAI embeddings in a local Chroma database) and by exact words (keyword search, good for terms like "modelo 130" or "RETA").
4. **Merge and balance.** The two result lists are merged into one ranking (Reciprocal Rank Fusion, with keyword lists counting half as much as meaning lists), with at most 3 pieces from the same page so one long page can't crowd out the rest. The model gets the 10 best pieces, plus 2 more for each tax situation searched, up to 36. Then, for each of the 10 best pieces, the piece that follows it on the same page is added too (official pages often split a list of requirements over two pieces, and search tends to find only the first), and the piece before it when it starts mid-sentence, so the model sees where that rule begins. A question about the digital nomad visa's requirements also always gets the passages on the degree or experience, criminal record, health insurance and Social Security.
5. **Know when to say "I don't know".** The app answers "I don't know" instead of guessing when the question isn't about Spanish visas, permits, taxes or Social Security, or when even the closest official page is a weak match (similarity below 0.55). Both checks run before the answer is written, so they cost nothing extra. The web app marks these answers with a "No answer · Sin respuesta" stamp.
6. **Answer.** The chat model answers only from those pieces, in English and Spanish, citing each one as [1], [2]… and listing the official pages at the end. If the model leaves out the Spanish half, one more short call translates the English one. Spanish terms get a short English explanation in parentheses the first time (*por cuenta ajena (as an employee)*). Social Security totals are added up in code (`scripts/rate_totals.py`, exact decimals from the official rates) and given to the model next to the sources, so it copies a total such as RETA's 31.50% instead of doing the sum itself, and the prompt tells it never to calculate. When the user hasn't said where they live, a tax answer shows the state income tax scale and asks for the city to add that region's scale. If the sources cover only part of the question, it says what is missing; if they don't cover it at all, it starts with "I don't know." An answer that opens with "The sources don't cover…" or "I can't calculate…" instead also counts as "I don't know", so the web app shows the same stamp.

## Official sources

74 pages and PDFs, listed in [`data/sources.json`](data/sources.json), plus 7 hand-saved pages in [`data/manual/`](data/manual/):

| Source | What it covers |
|---|---|
| Ministerio de Inclusión, immigration sheets (*hojas informativas*) | Requirements, switches (*modificación*), renewals and family permits (reagrupación, family of EU citizens, long-term residents) |
| Unidad de Grandes Empresas (UGE) | Digital nomad and highly qualified professional permits (Ley 14/2013), document lists for applicants and family, FAQs |
| Agencia Tributaria | Income tax return (Renta 2025), income tax brackets (state, savings, every region, and the Beckham 24% / 47% scale), the Beckham regime, tax residence, non-residents, self-employed taxes (modelo 130, IVA, and when services to clients abroad carry no Spanish VAT), the list of countries with a double taxation treaty, the guide for Spanish residents with US income, and the deduction for tax already paid abroad |
| Seguridad Social | 2026 contribution rates for the self-employed (RETA) and employees, who must join RETA, and the reduced fee for new autónomos (tarifa plana, €80/month for 2023–2025) |
| BOE | Ley 14/2013 (full consolidated text) and the Spain–US Social Security agreement (1986): which country you pay into when hired locally, posted (*desplazado*) or self-employed; the Spain–US tax treaty (1990, consolidated): which country taxes a salary, pension or other income; the income tax articles of the Basque Concierto Económico (Ley 12/2002) and Navarra's Convenio Económico (Ley 28/1990), which give those regions their own income tax |

[`docs/coverage.md`](docs/coverage.md) shows which official page answers each visa × requirements, switching, family, taxes and duration, and what is still missing.

## Results

Search is measured on 47 questions with a known right answer (`scripts/eval_retrieval.py`):

| | English, meaning only | Keyword only | Meaning only | Hybrid (current) |
|---|---|---|---|---|
| Right page ranked first | 70% | 68% | 77% | 79% |
| Right page among the pieces sent to the model | 94% | 96% | 98% | **98%** |
| MRR (1.0 = always first) | 0.77 | 0.75 | 0.82 | 0.85 |

All modes except the first also search with the Spanish queries. The second row counts the right page at any rank in the results (the first mode returns 10 pieces, the others up to 36 plus neighbours); `eval_retrieval.py` now also prints a strict "top 10" column next to it. Meaning-only and hybrid score about the same on these questions. Hybrid is kept as a safety net for exact terms such as form numbers ("modelo 149" vs "modelo 151") and "RETA", which meaning search can blur.

A second check asks nine tax questions about one visa or comparing several (including digital nomad employee vs self-employed digital nomad vs regular autónomo), and needs every relevant tax page (for example the Beckham regime, tax residence and RETA for a digital nomad, or the Beckham, state and Madrid scales for a highly qualified worker in Madrid) in the results: all nine pass.

A third check asks 12 questions the app should not answer (a paella recipe, a US green card, Portuguese tax, registering a car in Spain…): all 12 get "I don't know", and none of the 47 real questions does.

The Spanish queries are written by the model and vary slightly between runs, so scores move by a few points. By topic, requirements and switching score best; family questions are the weakest.

### Answer quality

Finding the right page is not enough: the answer also has to say the right thing. `scripts/eval_answers.py` runs the full app on 56 questions in [`data/eval/answer_questions.json`](data/eval/answer_questions.json) and has a second model (the "judge", `gpt-5.4-mini`) grade each answer:

- **45 questions with an answer key**: for each, 1 to 4 facts written from the official page (for example "24% up to €600,000, 47% above"). The judge marks each fact covered, partly, missing or contradicted, and lists any claim the sources don't back up. 31 are about one topic; 14 are the harder questions the app is built for: comparisons of permits ("digital nomad or non-lucrative visa: how much income, and can I work?"), taxes for a given visa ("what income tax would I pay in Madrid on the highly qualified permit?") and follow-ups in a conversation ("what about taxes?" after a question on the digital nomad visa, or "what taxes would I pay?" after saying you are an employee of a US company).
- **11 questions the app must not answer**: 7 about Spain that the official pages here don't cover (citizenship, inheritance tax, plusvalía, IBI, asylum, pensions, wealth tax) and 4 off-topic ones. These pass only with "I don't know".

| Score | Baseline | What it means |
|---|---|---|
| Facts found | 86% | Share of the expected facts in the answers (partly counts half) |
| Correct answers | 82% (37 of 45) | At least 75% of the facts and nothing contradicted |
| Grounded | 91% | No claim the sources don't support |
| Cited | 100% | Every answer cites [n] sources that exist |
| Spanish matches English | 100% | |
| Right page found by search | 100% | |
| Said "I don't know" when it should | 100% (11 of 11) | |
| Said "I don't know" when it shouldn't | 0% | |

The scores are saved in [`data/eval/answer_baseline.json`](data/eval/answer_baseline.json), and every run is compared with it, listing any question that passed before and fails now. A full run also checks a pass bar and prints PASS or FAIL: at least 70% correct answers, at least 85% grounded, every unanswerable question refused and no real question refused. On FAIL it exits with an error code, like a failing test suite. The bar is set to catch a real drop, not run-to-run noise.

On the earlier 35-question set, over 5 runs, the one-topic questions scored the same every time (20 of 23 correct), and the harder ones about 70% (6 to 10 of 12). The harder ones mostly lose points for leaving things out: a comparison that describes the digital nomad side well but skips the autónomo permit's investment and qualification requirements, or a tax answer for a self-employed nomad that skips the VAT rule for clients abroad.

The same code scores a few points differently from run to run (one question out of 23 is 4 points), so the changes below were each measured over several runs.

**Changes tried** (on the 23 one-topic questions, before the harder ones were added; 3 runs each, because answers vary run to run):

| Change | Correct answers (avg) | Facts found (avg) | Kept? |
|---|---|---|---|
| 10 chunks, keyword weight 0.5, earlier answer prompt | 75% | 83% | |
| Answer prompt asks for every listed requirement or route, keeps each figure with its case (modelo 130 vs 131, before vs after a date), and explains how flattened tables read | 75% | 86% | Yes: more facts, and "I don't know" right in all 3 runs (2 of 3 before) |
| **Current:** plus the next piece of the same page after each of the 10 best pieces | 85% (4 runs) | 91% | Yes: about 60% more text sent to the model per question |
| Same, next piece after the 5 best only | 80% | 87% | No |
| 20 chunks to the model | 74% | 84% | No: same score, about twice the tokens per simple question |
| 20 chunks, 20 results per search | 65% (1 run) | 78% | No |
| Keyword weight 1.0 (as much as meaning search) | 70% (2 runs) | 78% | No: also missed "I don't know" more often |

20 chunks did fix the non-lucrative family amount (the missing chunk came back), but other answers got slightly worse, so overall nothing changed. `--top-k`, `--search-k`, `--keyword-weight` and `--neighbours` try a setting without editing `ask.py`.

Most of the answers that failed before (the renewal routes for an employee permit, family reunification, switching from studies to work, the non-lucrative family amount) failed for one reason: search returned the right page but not the piece with the missing fact, usually the one right after a piece it did return. Adding that next piece fixed most of them. Still failing now and then: the non-resident rate for Liechtenstein (its table is hard to read once flattened) and the 20% rate in modelo 130 payments.

## Run it on your computer

You need Python 3.11+ (developed with 3.12), Node.js 20.19+ or 22.12+, git, and your own OpenAI API key. Setup takes about 10 minutes, most of it downloading the official pages.

### 1. Get the code and install the Python packages

```bash
git clone https://github.com/azimitina/rag-spain-visa-tax.git
cd rag-spain-visa-tax
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.lock       # the exact versions the tests run with
```

`requirements.lock` pins every package to a tested version, like `package-lock.json`. `requirements.txt` lists only the direct dependencies, with minimum versions; after changing it, regenerate the lock with `uv pip compile requirements.txt --universal --python-version 3.11 -o requirements.lock`.

Run `source .venv/bin/activate` again in every new terminal before the Python commands below.

### 2. Add your OpenAI API key

1. Create a key at <https://platform.openai.com/api-keys> (you need an OpenAI account with a payment method or credits).
2. Copy the example file:

   ```bash
   cp .env.example .env                 # Windows: copy .env.example .env
   ```

3. Open `.env` and paste your key after `OPENAI_API_KEY=`, so the line reads `OPENAI_API_KEY=sk-...` (no quotes or spaces).

### 3. Build the search index (once)

The search index is not in the repository: you build it on your computer from the official pages.

```bash
python scripts/download_sources.py     # downloads the official pages and PDFs into data/raw/
python scripts/split_into_chunks.py    # cuts them into small pieces (plus the hand-saved pages)
python scripts/build_vector_store.py   # embeds the pieces into a local Chroma database in data/chroma/
```

Each command stops with an error if something went wrong, so check its last lines before running the next: `download_sources.py` lists any page that failed and the command to try just those again. Embedding about 1,200 pieces costs less than one cent. A build that fails halfway keeps the previous index. Run the three commands again only after changing the sources.

### 4. Start the API (terminal 1)

```bash
uvicorn api:app --app-dir scripts --reload
```

It runs at <http://127.0.0.1:8000>. Open <http://127.0.0.1:8000/docs> to try it in the browser. <http://127.0.0.1:8000/health> says `ok` when the index is complete, `empty_index` before the first build and `incomplete_index` when it has fewer chunks than `data/chunks/chunks.jsonl`.

### 5. Start the web app (terminal 2)

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173> and ask a question. Answers show English and Spanish side by side (or one language, from the switch at the top), and each citation jumps to the official page it came from.

### Or ask in the terminal

```bash
python scripts/ask.py                                              # chat: follow-ups work, type "quit" to stop
python scripts/ask.py "How much is the monthly RETA payment in 2026?"  # one question
```

### Your key stays on your computer

- `.env` is listed in `.gitignore`, so your key is never committed. Never paste it into code, an issue or a chat.
- Only the Python scripts and the local API read it. The web app never receives it: the browser sends questions to your local API, and the API is the only part that talks to OpenAI. In frontend terms, it is a backend proxy that keeps the secret server-side.
- The API listens on `127.0.0.1` and only answers requests addressed to `127.0.0.1` or `localhost`, so only your own computer can use it (set `ALLOWED_HOSTS` when deploying). Don't start it with `--host 0.0.0.0` or put it online: anyone who can reach it could ask questions on your bill.
- To keep costs predictable, set a monthly budget in the OpenAI dashboard under Settings > Limits.

The chat model is `gpt-5.4-mini` by default (about $0.005 to $0.02 per question). Set `OPENAI_CHAT_MODEL=gpt-5.4` in `.env` for more careful comparisons, at about 7x the cost and a much slower answer.

### If something goes wrong

| You see | What to do |
|---|---|
| "No OpenAI API key found" | `.env` is missing or the key line is empty. Do step 2. |
| "OPENAI_API_KEY in .env doesn't look like an OpenAI key" | Paste the whole key, starting with `sk-`, with no quotes. |
| "OpenAI rejected the API key in .env" | The key was mistyped, revoked or deleted. Create a new one, paste it into `.env`, and restart the API. |
| "Your OpenAI account has no credits left" | Add credits in the OpenAI billing page. |
| "The search index is empty" / "No chunks yet" | Run the three commands in step 3, then restart the API. |
| "Failed sources: ..." after `download_sources.py` | Those pages didn't download (a server hiccup, or a page that moved). Run the `--only` command it prints. If it keeps failing, open the URL from `data/sources.json` in a browser to see if the page moved. |
| `CERTIFICATE_VERIFY_FAILED` for inclusion.gob.es (on Linux) | The site sends an incomplete certificate chain. macOS and Windows complete it themselves; on Linux, add the missing intermediate certificate as in `.github/workflows/freshness.yml`. |
| "No downloaded pages in data/raw/" | Run `download_sources.py` first. |
| `/health` says `incomplete_index` | A build stopped halfway. Run `build_vector_store.py` again. |
| "Couldn't reach the API" in the web app | Start the API (step 4) in another terminal. |

## API reference

| Endpoint | What it does |
|---|---|
| `GET /health` | Is the server up, and is the search index complete (`ok`, `empty_index` or `incomplete_index`, with `chunks` and `expected_chunks`); no paid calls |
| `POST /ask` | Takes `{"question": "...", "history": [{"question": "...", "answer": "..."}]}` (`history` is optional, at most 10 turns) and returns the answer in English and Spanish plus its sources |

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "How long is the digital nomad permit?"}'
```

The API keeps no state: for follow-ups, send earlier turns back as `history`, using `standalone_question` and `answer` from each response. Local dev servers on ports 5173 and 3000 are allowed by CORS; set a `CORS_ORIGINS` shell variable (comma-separated) to change that. The web app reads the API address from `VITE_API_URL` (default `http://127.0.0.1:8000`); copy `frontend/.env.example` to `frontend/.env.local` to change it.

## Run the tests

| Command | What it checks | Needs API key? |
|---|---|---|
| `pytest` | Runs on every push and pull request (GitHub Actions, badge at the top, on Python 3.11 and 3.12, together with the frontend's lint, tests and build). Unit tests for every script: search merging, keyword search, chunking, the sources list, the coverage grid and the API. Uses a fake model and database. | No |
| `cd frontend && npm test` | Frontend unit tests (vitest) for citation links | No |
| `python scripts/eval_retrieval.py` | Search quality on the 47 known questions (table above), per topic, and the "I don't know" check | Yes (a few cents) |
| `python scripts/eval_answers.py` | Answer quality on 56 questions, graded by a judge model, compared with the saved baseline, and checked against a pass bar (exits with an error on FAIL) (`--save-baseline` to replace it, `--only id1,id2` for a quick check, `--top-k 20` and similar to try a search setting) | Yes (under $1 a run) |
| `python scripts/eval_answers.py --checks` | The known problems testers found (`data/eval/check_questions.json`): each question 3 times, and a question fails if it passes in fewer than half the runs (`--runs 5` for more). Kept apart from the 56, which stay sealed | Yes (about $1 a run) |

```bash
pytest          # 313 tests, about 2 seconds
pytest -v       # one line per test
```

## Adding sources

- **A page that can be downloaded:** add it to `data/sources.json` (id, area, title, URL), then run the three build commands. `python scripts/download_sources.py --only new-id-1,new-id-2` downloads just the new pages and leaves the others as they are.
- **A page that blocks scripts** (seg-social.es does): save its text in `data/manual/` with the same header as the downloaded files (TITLE, AREA, URL, DOWNLOADED), then run `split_into_chunks.py` and `build_vector_store.py`.

## Keeping the sources current

Rates, thresholds and manuals change every year, and the app only knows what was downloaded. Each source under an answer shows the date its text was saved ("checked 23 Nov 2026"), and `scripts/check_freshness.py` finds three kinds of staleness, with no OpenAI calls:

| Check | How |
|---|---|
| A newer edition exists | A URL with a year in its path (`.../irpf-2025/...`) is tried with the next year (`irpf-2026`). The Agencia Tributaria publishes each year's manuals under a new URL. |
| A page changed | Each page is downloaded again and its text compared with a fingerprint (a hash) saved in `data/source_fingerprints.json` when the index was built. |
| A hand-saved file is old | Files in `data/manual/` saved in an earlier year, or named after one (`...-cotizacion-2026` in 2027), are flagged. The new Seguridad Social rates usually come out in January or February. |

A GitHub Action (`.github/workflows/freshness.yml`) runs it on the 1st of every month (or on demand from the Actions tab) and opens an issue, "Official sources to update", listing what changed. The script exits with 2 when something is stale and 1 only when it crashes, so a crash shows as a failed run, not as an issue. It's free: public repos get GitHub Actions at no cost. A page that can't be downloaded (the UGE entrepreneurs page blocks GitHub's servers) is listed in the issue but doesn't open one on its own.

To act on the issue:

```bash
# 1. change the URL in data/sources.json, or re-save the file in data/manual/
python scripts/download_sources.py --only id1,id2
python scripts/split_into_chunks.py
python scripts/build_vector_store.py          # under $0.01
python scripts/check_freshness.py --save-fingerprints
python scripts/eval_answers.py                # about $0.50-1; update the facts of eval questions whose figures changed
# 2. open a PR
```

## Layout

| File | Role |
|---|---|
| `scripts/ask.py` | The assistant: follow-ups, Spanish queries, search, answer with citations |
| `scripts/api.py` | Web API (FastAPI) around the assistant |
| `frontend/` | Web app (React + Vite) that asks the API and shows both languages with sources |
| `scripts/rate_totals.py` | Adds up Social Security rates in code, so the model copies totals instead of calculating |
| `scripts/keyword_search.py` | Exact-word (BM25) search, merged with meaning search |
| `scripts/vector_store.py` | Shared embeddings and Chroma settings |
| `scripts/answer_format.py` | Splits an answer into its English and Spanish parts |
| `scripts/check_freshness.py` | Finds newer editions, changed pages and old hand-saved files (monthly GitHub Action) |
| `scripts/download_sources.py` | Downloads and cleans pages and PDFs |
| `scripts/split_into_chunks.py` | Splits texts into chunks with source details |
| `scripts/build_vector_store.py` | Embeds all chunks into the database |
| `scripts/eval_retrieval.py` | Measures how often search finds the right page |
| `scripts/eval_answers.py` | Grades full answers with a judge model, and checks "I don't know" |
| `data/eval/` | Answer-eval questions with their answer keys, and the saved baseline scores |
| `scripts/search_samples.py` | Shows which chunks come back for a question (debugging) |
| `data/sources.json` | The list of official pages |
| `data/source_fingerprints.json` | Fingerprints of the page texts in the current index, for the freshness check |
| `data/manual/` | Hand-saved official pages |
| `docs/coverage.md` | Visa × topic coverage grid |
| `tests/` | Unit tests (pytest) |
