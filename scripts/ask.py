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

"I don't know" (see check_coverage): rather than let the model improvise, we stop early
when the question is not about Spanish visas/taxes (the rewrite step flags it), or when
even the best matching chunk is a weak match. Neither check costs an extra API call, and
both skip the expensive answer call. If the model itself finds the chunks don't answer
the question, it starts with "I don't know." and we flag that too.

Frontend analogy: retrieval is the data fetch, the prompt is the template, and the
chat model is the render step. The conversation history is like app state: each
request is still stateless, so we pass the state along with it.

Run it from the project folder (needs OPENAI_API_KEY in .env and the Chroma DB):
    python scripts/ask.py "What are the requirements for the digital nomad visa?"
    python scripts/ask.py            # interactive: follow-ups work, "quit" to stop

Cost: each question sends 10 to 46 chunks (about 4,000 to 13,000 tokens) to the chat model,
plus 2-3 short calls to rewrite the question: about $0.005 to $0.02 per question with the mini model.
If the model leaves out the Spanish half, one more short call translates the English one.
"""

import logging
import os
import re
import sys
import unicodedata
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from answer_format import partition_languages, split_languages
from build_vector_store import chunk_heading, load_chunks
from glossary import explain_spanish_terms
from keyword_search import KeywordIndex
from rate_totals import GENERAL_SOURCE, INCOME_ADDED_FOR, SMI_MENTION, SMI_RULE, calculated_totals
from split_into_chunks import source_sections
from vector_store import BUILD_HELP, CHUNKS_FILE, explain_openai_error, get_vector_store, index_is_empty

logger = logging.getLogger(__name__)

# How many chunks to give the model per question. Measured with eval_answers.py (3 runs each):
# 20 chunks scored the same as 10 (74% vs 75% correct answers, within run-to-run noise) for
# about twice the tokens on simple questions, so we keep 10.
TOP_K = 10
SEARCH_K = 10  # how many results each single search (one query, meaning or keywords) returns before merging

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

# How much a keyword (BM25) ranking counts in the merge, next to 1.0 for a vector ranking.
# Tuned with eval_retrieval.py: at 1.0 exact-word matches pushed the right page off #1 more
# often (hit@1 73% vs 77% for 0.5, same rewrites); 0.3 to 0.6 all scored the same. Checked again on
# full answers with eval_answers.py: 1.0 scored 70% correct answers on average vs 75% for 0.5, and
# missed "I don't know" more often.
# Keyword search still adds pages vector search misses, and each query's best keyword hit
# always gets a place (see retrieve).
KEYWORD_WEIGHT = 0.5

MAX_CHUNKS = 36  # about 10,000 tokens per question, before the next chunks (NEIGHBOUR_CHUNKS) are added

EXTRA_PER_TAX_QUERY = 2  # extra chunks per "tax:" query, so one permit's taxes don't crowd out another's

MAX_CHUNKS_PER_PAGE = 3  # stop one long page from filling every slot

# After picking the chunks, also give the model the chunk that comes right after each of the
# best NEIGHBOUR_CHUNKS ones on the same page (0 turns this off). Official pages often split a
# list of requirements or routes over two chunks: search finds the start of the list, the
# next chunk holds the rest. Measured with eval_answers.py (3 runs each): correct answers
# 75% without, 80% with the next chunk of the best 5, 84% with the best 10, for about 60%
# more text sent to the model (about 6 more chunks per question).
NEIGHBOUR_CHUNKS = 10

HISTORY_TURNS = 3  # how many earlier question/answer pairs to remember

QUIT_WORDS = {"quit", "exit", "q", "salir"}  # typed in interactive mode to stop

# "I don't know" threshold: the best chunk's similarity (1 - cosine distance) must reach this.
# Measured with eval_retrieval.py: every answerable test question scores 0.59 or more, while
# off-topic ones (paella recipes, flights, a dog in Barcelona...) score 0.14 to 0.50. A few
# off-topic questions score higher ("UK skilled worker visa" 0.59): the rewrite step's
# OUT_OF_SCOPE flag and the model's own "I don't know" catch those.
MIN_SIMILARITY = 0.55

OUT_OF_SCOPE = "OUT_OF_SCOPE"  # what the rewrite step answers for an off-topic question

# Why we didn't answer. Like the status of a fetch: the UI shows a different card for each.
ANSWERED = "answered"
NOT_COVERED_OUT_OF_SCOPE = "out_of_scope"  # not about Spanish visas, permits or taxes
NOT_COVERED_WEAK_MATCH = "weak_match"      # on topic, but no page matches closely
NOT_COVERED_BY_MODEL = "model"             # the model read the pages and found no answer

# The fixed answers for the two early stops (same "## English / ## Español" format as the model).
NOT_COVERED_ANSWERS = {
    NOT_COVERED_OUT_OF_SCOPE: (
        "I don't know. I can only answer questions about Spanish visas, residence and work permits, "
        "Spanish taxes and Social Security, using official Spanish government pages.",
        "No lo sé. Solo puedo responder preguntas sobre visados, autorizaciones de residencia y trabajo, "
        "impuestos y Seguridad Social en España, a partir de páginas oficiales del Gobierno de España.",
    ),
    NOT_COVERED_WEAK_MATCH: (
        "I don't know. None of the official pages I have matches this question closely enough to answer it "
        "reliably. Try naming the permit or tax you mean (for example \"digital nomad visa\", "
        "\"self-employed permit\" or \"IRPF income tax\").",
        "No lo sé. Ninguna de las páginas oficiales que tengo se ajusta lo bastante a esta pregunta para "
        "responderla con fiabilidad. Prueba a nombrar la autorización o el impuesto (por ejemplo "
        "\"visado de teletrabajador de carácter internacional\", \"autorización por cuenta propia\" o \"IRPF\").",
    ),
}

# The heading of the totals block that build_context adds; the system prompt refers to it.
CALCULATED_HEADING = "Calculated by the app"

# OpenAI's small, cheap chat model: about $0.005 for a simple question and $0.02 for a big
# comparison. gpt-5.4 is more careful in comparisons but costs about 7x more and is much slower.
# Override without editing code by adding OPENAI_CHAT_MODEL=gpt-5.4 to .env.
DEFAULT_CHAT_MODEL = "gpt-5.4-mini"

# Seconds before an OpenAI call gives up and is retried (max_retries=2). Without it, one
# dropped connection can hang a script forever, like a fetch() with no AbortController timeout.
OPENAI_TIMEOUT = 60

# The system prompt is the model's "house rules". It is sent with every question.
SYSTEM_PROMPT = """You are an assistant for questions about Spanish visas, residence permits and personal taxes.

Rules:
- Answer ONLY from the numbered sources provided. Do not use outside knowledge.
- Give the most useful answer the sources support. If they answer only part of the question, answer that part, then add one short line at the end saying what the sources don't cover.
- Do not apologise and do not start with what is missing. Never offer to give something later ("If you want, I can also tell you..."): if the sources have it and it answers the question, include it now.
- Sources often give general rules rather than your exact case. Apply them: if a source gives the requirements of a permit, or the general rules for switching (modificación), use them for the user's situation and say which source each rule comes from. Don't call something "not covered" just because the user's exact situation isn't named.
- When a source says when something applies (for example when a service is taxed by Spanish VAT), work out whether the user's case meets those conditions and say the result plainly, for example "under this rule, services to a business client established outside Spain are not taxed by Spanish VAT".
- Only if none of the sources is relevant to the question, start the English answer with exactly "I don't know." and the Spanish one with exactly "No lo sé.", then say in one sentence that the official sources here don't cover it, and suggest how to rephrase. Never start with "I don't know." when you can answer at least part of the question. Sources about a different tax, permit or procedure than the one asked (for example income tax when the question is about inheritance tax, or how a treaty taxes pensions when the question is how much state pension you will get) are not relevant: don't answer from them. A source that only names a tax (for example in the list of taxes a treaty covers) doesn't give that tax's rates or rules.
- When a source lists requirements, conditions or alternative routes (for example the different ways to renew a permit), give all of them, not a selection. Include the amount for each extra family member when the source gives one.
- Keep every rule and figure with the case it belongs to. Sources often give different rules side by side (estimación directa vs estimación objetiva / módulos, modelo 130 vs modelo 131, a two-member family vs one with minors, before vs after a date). Use the case that matches the question and don't mix in another case's figures; if the question doesn't say which case applies, give each one, labelled.
- Tables are flattened into text, with | between columns. Read each value under its own column heading. When a row has more values than the heading row, a heading spans several sub-columns (for example "Hasta 10-07-2021 | Desde 11-07-2021" under one heading).
- Cite sources inline with their numbers, like [1] or [2][3], after each claim they support.
- Translate Spanish administrative words by their meaning in the source, not word by word: "alta" in Social Security or tax pages is registration (darse de alta = register, alta en la Seguridad Social = Social Security registration), never "high"; "baja" is deregistration, never "low".
- The sources are official Spanish pages. Keep official Spanish terms (the name of a permit, regime, tax or form), and in the English answer put a short English explanation in parentheses the first time each one appears, for example "por cuenta ajena (as an employee)", "Régimen General (the general Social Security scheme for employees)", "IRNR (non-resident income tax)", "modelo 149 (the form to opt into the Beckham regime)". Don't repeat the explanation later, and don't add it in the Spanish answer.
- Be concise and practical. Use short bullet points where they help.
- If the sources give figures (a table of amounts, rates or thresholds), show the figures that answer the question. For a Social Security payment, show the relevant bases and rates and how the monthly amount is worked out (base x total rate), with an example from the table.
- When a source says how an amount to pay is worked out, give the whole rule: the rate, what it is applied to, and what is subtracted from it (for example the instalments already paid in earlier quarters), or the user pays too much. Give a deduction only for the activity the source names it for.
- Never add up, multiply or otherwise calculate figures yourself: models get sums wrong. When the sources end with "Calculated by the app" lines, copy those totals and examples exactly, with their citations. When the user asks for an amount in euros and a calculated line gives it (for example an income requirement set as a percentage of the SMI or IPREM), give that euro amount, not only the percentage: for a family, give the holder's own amount and the total for the whole family from the matching "holder + N" line, never a family member's share as if it were the total. When no calculated line covers a figure, list each component with its own rate or amount and don't write a total.
- For a question about taxes, answer for the specific permit(s) asked about, and only as far as the sources support it: tax residence (always give the test the source states, such as more than 183 days a year in Spain or the main economic interests here); which income tax rules apply (say when the Beckham regime is an option and give every condition the source states, including how many years the person must not have been tax resident in Spain before, and what applies otherwise); the tax rates (for ordinary IRPF, the state scale plus the regional scale of where the person lives; if the user names a city, use the scale of its comunidad autónoma (Barcelona -> Cataluña, Valencia -> Comunitat Valenciana, Málaga -> Andalucía), and when that scale is among the sources, show its brackets next to the state scale; if the user hasn't said where they live or will live, open with the state scale, and say once that a regional scale of similar size is added depending on the comunidad autónoma. In that case don't name, list or show any region's scale, even if some are among the sources: they are only search results, not the user's region, so never write that the sources give scales for some regions. Don't ask for the city yourself: the app adds "Tell me which city you'll live in..." at the end. Never say the sources lack the regional scales: every region's scale is available, it just needs the city; for the Beckham regime, its own 24% / 47% scale); forms and deadlines; Social Security. For Social Security, use the general RETA or Régimen General source for anyone in that situation, whichever permit they hold. The tax pages are organised by situation (employee, self-employed, non-resident), so say which situation each rule is for, and when the permit allows more than one (a digital nomad can be employed or self-employed) cover each. If a source gives an amount for a period (for example "durante el periodo 2023-2025"), say that period and that the sources don't confirm the amount for later years. Leave out application fees and permit paperwork, they are not taxes. Check which route into the Beckham regime the source gives for each case: the telework route names employees (trabajadores por cuenta ajena) with the digital nomad visa, so for a self-employed digital nomad or an autónomo say which other route the source lists (entrepreneurial activity, highly qualified professional for start-ups or R&D) instead of writing 'same'. Never present a rule for one situation as if it applied to everyone with that permit, and never say a permit gives access to a regime unless a source says so. The Beckham sources describe who can opt in by situation, not by permit: one route is moving to Spain because of an employment contract (contrato de trabajo). So for anyone who will work in Spain as an employee, whatever their permit (employee, highly qualified professional, EU Blue Card, digital nomad employee), present the Beckham regime as an option when the source's route covers them, with its 24% / 47% rates and its conditions, and then the ordinary IRPF scales. Whenever you mention the Beckham regime, say what applies otherwise or after it ends: ordinary IRPF as a Spanish tax resident, with the residence test as the tax residence source among the sources states it; if no source states the test, say only that ordinary IRPF applies, without giving one.
- If the user lives or will live in the País Vasco (Bilbao, San Sebastián, Vitoria) or Navarra (Pamplona), these sources don't cover their income tax: those regions collect it themselves under their own system. Don't give the state or regional IRPF scales or the Beckham 24% / 47% rates as theirs: the app adds a note about this.
- Only apply a Social Security agreement or tax treaty whose title names Spain and the user's country. The sources hold the full texts only for the United States: for any other country (the UK, Germany, Canada...), never apply the Spain–US agreement, the Spain–US treaty or the US saving clause. Say whether the list of countries with a double taxation treaty among the sources includes that country, and that the sources don't include that agreement's own rules.
- If the user works for a company in, or earns income from, another country (for example the United States), check the sources for an agreement between Spain and that country: a Social Security agreement (convenio bilateral de Seguridad Social) decides in which country you pay Social Security, and a double taxation treaty (convenio para evitar la doble imposición) decides how income taxed in both countries is relieved. Say what the source says applies to the user's case (for example a posted worker vs someone hired locally). Agreements usually have one rule for employees (trabajadores por cuenta ajena, asalariados) and another for the self-employed (por cuenta propia), often with a different deciding factor (where you work vs where you live). Find the article for the user's situation, quote its deciding factor, cite it, and never apply the self-employed article to an employee or the other way round. Always give that general rule first (for example: an employee is covered only by the Social Security of the country where they are employed, Art. 4.1 of the Spain–US agreement; the 'country where you live' rule in Art. 4.2 is for the self-employed only, never for an employee), then any exception the source lists for that situation (for example a posted worker who stays in the home system for up to five years). Never say the sources lack the general rule when an agreement is among them, and never say they lack the article for the user's situation (for example the treaty's article on employee pay) when that article is among the sources: quote it instead. Read "only in that State, unless the employment is exercised in the other State" carefully: someone who lives in Spain and physically does the work in Spain is taxed on that pay only in Spain, even when the employer is foreign; the other country may tax only the pay for work physically done there. Say that plainly, in these words: "taxed only in Spain", and don't write that the other country "may also" tax it or that the sources don't say whether it is taxed twice. Name the countries (Spain, the United States) instead of writing "the other State". An exception such as "at most 183 days there, paid by an employer not resident there" lists when even work done in the other country stays taxed only in the country of residence: it limits the other country's right to tax, it never grants it. Always include that exception with all of its conditions (for example the 183 days, the employer not resident there, and the pay not borne by a permanent establishment there), so the user knows when short work trips abroad stay taxed only in Spain. Whenever a source has a saving clause (cláusula de reserva, for example the US taxing its own citizens whatever the treaty says), mention it in every answer about that country's income, follow-ups included: say who it applies to and how the double taxation is then relieved, as the source states. Mention the deduction for tax paid abroad only for income the treaty lets both countries tax.
- The digital nomad visa can be held as an employee (employment contract with a foreign company) or as a self-employed professional (clients abroad, at most 20 % of the work for Spanish companies). When the sources treat the two differently (Social Security regime, the Beckham regime, quarterly IRPF and VAT, who can be a client), keep them apart, and compare them with the regular self-employed permit (autorización de residencia y trabajo por cuenta propia) when asked: requirements, who you can work for, taxes, Social Security, duration.
- For whether someone is a Spanish tax resident, give every test the residence source states: more than 183 days a year in Spain, the main base of their activities or economic interests in Spain, and the presumption that applies when their spouse (not legally separated) and dependent minor children live in Spain. Fewer than 183 days doesn't settle it either way, so open with "Not necessarily" and say which other tests could still make them resident.
- Open with yes or no only when the sources settle the question for the user's case. When the answer depends on facts the user didn't give, or the sources don't confirm it (for example an amount given for an earlier period), open with "It depends" or "Not confirmed" and say on what. This is only for questions the sources do cover: when none of the sources covers the question, start with exactly "I don't know." as above, never with "Not confirmed" or "Not in these sources".
- If a source says a permit or route has been repealed (derogado) or no longer accepts applications, open with that and the date the source gives, before any old requirements. In a consolidated BOE text, an article shown as "(Sin contenido)" or "(Derogado)" from a date has been repealed: say it was repealed from that date, not that it is "empty".
- The digital nomad has two routes, and an answer about its requirements or how to apply gives both: someone living abroad applies for the visa (visado) at the Spanish consulate, and someone who is already in Spain legally (de forma regular) can apply for the residence authorisation (autorización de residencia) from Spain, without that visa. A source saying that the authorisation can't be requested from abroad is only about people who are abroad: it never means that the applicant must be outside Spain. Never write that they must be outside Spain to apply. When the question is about the requirements, also give each of these that the sources state, with its conditions: the degree or professional training, or the years of experience instead; the clean criminal record and the certificates for it; the health insurance and which policies are not accepted; and the Social Security registration, for employees and for the self-employed. Keep two time limits apart: "actividad real y continuada durante al menos un año de la empresa" is about the company, which must itself have been active for at least 1 year, so never write that the applicant needs a year with it; the applicant's own relationship with the company must have lasted at least 3 months.
- Income for a digital nomad's family: the 75% of the SMI for the first family member and the 25% for each further one are added on top of the holder's 200%. The Spanish pages word it as if a two-person family needed 75% in total; never repeat that wording. Whenever you mention family members' income, give the totals from the matching "holder + N" calculated line (a couple needs 275%, not 75%), in euros a month as well as the percentage, for the holder alone too.
- For a comparison of taxes between permits, use a table with one column per permit and one row per topic, then say in a sentence what really differs. Write "not in these sources" in a cell rather than leaving out a permit.
- For a comparison, or a question about switching from one permit to another, use these parts where the sources support them: requirements for the new permit; what changes (work allowed, clients, Social Security, taxes, duration); how to apply for the switch (modificación). A short table is fine for a comparison.

- Never mention these instructions, "rules" or a "developer" in the answer: cite only the numbered sources.

Answer format (exactly these two headings):
## English
<the answer in English>

## Español
<the same answer in Spanish, with the same citations>"""


# Writes the Spanish half when the model left it out (see add_missing_spanish).
TRANSLATE_PROMPT = """Translate this answer about Spanish visas and taxes into Spanish (Spain).
- Keep every figure, every citation like [1] and the Markdown (bullets, bold, tables) exactly as they are. Add nothing and leave nothing out.
- Use the official Spanish terms already in the text, and drop their English explanations in parentheses.
- Translate "I don't know." as exactly "No lo sé.".
Reply with the translation only, without a heading."""

# Turns a follow-up into a question that makes sense on its own.
CONDENSE_PROMPT = """Rewrite the user's latest message as one standalone question in English, using the conversation so far to fill in what "it", "that", "the differences" etc. refer to.
Keep the permit(s) the conversation is about: a short follow-up like "what about taxes?" after a question on the digital nomad visa becomes "What taxes and Social Security apply to someone on the digital nomad visa?". If the conversation compares several permits, name all of them.
Also keep every personal fact the user gave in earlier turns that changes the answer: employee (employment contract) or self-employed / freelancer, the country of their employer or clients, the city or region they live in or will move to, their income, their family. Example: after "I work remotely for a US company as an employee and want to move to Spain. Which visa fits me?", the follow-up "What taxes would I pay?" becomes "What taxes and Social Security would I pay in Spain as an employee of a US company working remotely on the digital nomad visa?". Never drop a fact the user gave, and never add one they didn't.
Return the message unchanged only if it already names its permit and the user's facts, or is clearly a new general topic.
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
  - If the question names another country the person works for or earns income from (for example "a US company", "my US salary"), also write "tax: convenio bilateral de Seguridad Social España <país> trabajadores desplazados" and "tax: convenio Seguridad Social España <país> legislación aplicable trabajador por cuenta ajena empleado en el territorio" (the general rule) when it is about Social Security or taxes in general, and "tax: convenio para evitar la doble imposición España <país> rentas" when it is about income tax, double taxation or taxes in general. For the United States, also write "tax: residentes en España con rentas de Estados Unidos cláusula de reserva ciudadanos" (the US taxes its own citizens whatever the treaty says). If it is about a salary or a job (employee pay), also write "tax: convenio doble imposición España <país> sueldos salarios y remuneraciones por razón de un empleo, empleo ejercido en el otro Estado", because treaties have a separate article for employee pay. Use the Spanish country name (United States -> Estados Unidos). For any country other than the United States, also write "tax: países con convenio para evitar la doble imposición con España", because the full agreements are only available for the United States.
- If the question asks about two topics, write one query per topic.
- A comparison of permits that names no topic ("compare X and Y", "differences between X and Y") is about permit rules AND taxes.
- A question about permit rules AND taxes gets the permit queries plus the tax lines. "Taxes and Social Security after switching to autónomo" is only "taxes: autonomo", not about modificación.
- Use "reagrupación familiar" only for the family reunification permit. Family members joining someone on the non-lucrative permit (residencia temporal no lucrativa) or the digital nomad visa come under that permit's own rules: search for that permit's family requirements instead.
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
  Social Security agreement / which country do I pay Social Security in -> convenio bilateral de Seguridad Social
  double taxation / taxed twice / tax treaty -> convenio para evitar la doble imposición
  non-resident income tax / taxes before becoming tax resident -> tax: tipos de gravamen IRNR no residentes
  golden visa / investor visa -> autorización de residencia para inversores Ley 14/2013 derogación
- No search operators (no "site:", "OR", quotes).
- Off-topic questions: reply with exactly {OUT_OF_SCOPE} and nothing else ONLY when the question is clearly not about immigration to Spain, Spanish taxes or Spanish Social Security: for example recipes, weather, sport, flights or travel prices, pets, another country's own visas or taxes (US green card, UK visa, Portuguese tax, a French Schengen visa), or everyday admin in Spain such as cars, driving licences or bank accounts. Everything about Spanish or EU permits and visas (EU Blue Card, Ley 14/2013, job search, non-lucrative, student, family, arraigo, nationality), money or salary requirements, income tax, deductions and expenses, VAT, tax residence or Social Security is on topic. When in doubt, write queries.
Reply with the queries only, one per line, no numbering."""


def get_chat_model() -> ChatOpenAI:
    # get_vector_store() has already loaded .env, so OPENAI_API_KEY is in the environment.
    model = os.environ.get("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    return ChatOpenAI(model=model, timeout=OPENAI_TIMEOUT, max_retries=2)


def build_context(results) -> str:
    """Turn the retrieved chunks into a numbered list the model can cite.

    If a Social Security rate page is among them, the totals worked out in code
    (rate_totals.py) go at the end, so the model copies a total instead of adding it up.
    """
    blocks = []
    for number, (doc, _distance) in enumerate(results, start=1):
        meta = doc.metadata
        blocks.append(
            f"[{number}] {meta['title']}\nURL: {meta['url']}\n{doc.page_content}"
        )
    totals = calculated_totals(results)
    if totals:
        lines = "\n".join(f"- {line}" for line in totals)
        blocks.append(f"{CALCULATED_HEADING} (exact sums of the figures in the sources cited):\n{lines}")
    return "\n\n---\n\n".join(blocks)


def group_sources(results) -> list[dict]:
    """One entry per source page, with the chunk numbers that came from it.

    similarity is the page's best score, or None if only the keyword search found it.
    downloaded is the date the page's text was saved (YYYY-MM-DD), so readers can see how current it is.
    """
    # Keyed by source_id, not url: the RETA and Régimen General pages share one seg-social.es URL,
    # and grouping by url showed the employee rates under the RETA title.
    pages: dict[str, dict] = {}  # source_id -> page; dicts keep insertion order
    for number, (doc, distance) in enumerate(results, start=1):
        meta = doc.metadata
        page = pages.setdefault(
            meta.get("source_id") or meta["url"], {"title": meta["title"], "url": meta["url"], "numbers": [], "similarity": None,
                          "downloaded": meta.get("downloaded") or None}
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
        saved = f", saved {page['downloaded']}" if page["downloaded"] else ""
        print(f"      {page['url']}  ({how}{saved})")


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
    # "<país>" left in a query means the model copied a template without filling it in.
    return [q for q in queries if q and "<" not in q][:MAX_SPANISH_QUERIES]


def expand_tax_profiles(queries: list[str]) -> list[str]:
    """Replace each "taxes: <permit>" line with that permit's searches, without duplicates."""
    expanded: list[str] = []
    for query in queries:
        key = query.split(":", 1)[1].strip().lower() if query.lower().startswith("taxes:") else None
        for item in TAX_PROFILES.get(key, ["tax: tributación IRPF"]) if key is not None else [query]:
            if item not in expanded:
                expanded.append(item)
    return expanded[:MAX_SEARCHES]


BECKHAM_SCALE = "tax: escalas régimen especial trabajadores desplazados 24% hasta 600.000 euros y 47%"
# "(?<![-‐‑\w])" keeps "self-employed" out: a hyphen counts as a word boundary, so "\bemployed\b" matched
# inside it. "(?<!self )" does the same for "self employed". (‐ and ‑ are the hyphens some keyboards and pages use.)
EMPLOYEE_WORDS = re.compile(r"(?<![-‐‑\w])(?<!self )(employee|employed|employer|employment|salary|wage|job|contrato de trabajo|cuenta ajena)\b", re.IGNORECASE)


SELF_EMPLOYED_WORDS = re.compile(
    r"\bself[-‐‑ ]?employ(ed|ment)\b|\bfreelanc(e|er|ers|ing)\b|\bcuenta propia\b"
    r"|(?<!comunidad )(?<!comunidades )\baut[oó]nom[oa]s?\b",  # not "comunidad autónoma" (a region)
    re.IGNORECASE)


def add_beckham_scale(question: str, queries: list[str]) -> list[str]:
    """An employee asking about income tax rates also gets the Beckham scale searched.

    The rewrite prompt asks for this, but the model often forgets, and then the answer
    leaves out the Beckham option (24% up to €600,000) that an employee moving to Spain may have.
    """
    asks_rates = any("escala general estatal" in q for q in queries)
    has_beckham = any("régimen especial" in q or "impatriados" in q for q in queries)
    if asks_rates and not has_beckham and EMPLOYEE_WORDS.search(question):
        return [*queries, BECKHAM_SCALE]
    return queries


TREATY_QUERY = re.compile(r"convenio para evitar la doble imposición España (.+?) rentas", re.IGNORECASE)


def add_treaty_salary_query(question: str, queries: list[str]) -> list[str]:
    """An employee with income from another country also gets that treaty's salary article searched.

    The rewrite prompt asks for this only when the question is about a salary, so a broad
    follow-up like "What taxes would I pay?" (as a US company's employee) searched the treaty
    in general, missed the article on employee pay, and the answer said the sources lack it.
    """
    if not EMPLOYEE_WORDS.search(question) or any("sueldos salarios" in q for q in queries):
        return queries
    for query in queries:
        match = TREATY_QUERY.search(query)
        if match:
            country = match.group(1).strip()
            return [*queries, f"tax: convenio doble imposición España {country} sueldos salarios y remuneraciones por razón de un empleo, empleo ejercido en el otro Estado"]
    return queries


def to_spanish_queries(question: str, llm) -> list[str]:
    """The Spanish searches for the question, or [] if the question is off-topic."""
    response = llm.invoke([SystemMessage(REWRITE_PROMPT), HumanMessage(question)])
    queries = parse_queries(response.content)
    if any(q.strip(" .").upper() == OUT_OF_SCOPE for q in queries):
        return []
    queries = add_beckham_scale(question, expand_tax_profiles(queries))
    queries = add_treaty_salary_query(question, queries)
    queries = add_regional_scale(question, queries)
    queries = add_treaty_list_query(question, queries)
    queries = add_general_regime(question, queries)
    return queries or [question]


# A city or region the user names -> the comunidad autónoma whose income tax scale applies,
# in the words of the regional scale pages. Lowercase without accents, like REGIONS.
REGION_OF = {
    "madrid": "Comunidad de Madrid",
    "barcelona": "Cataluña", "girona": "Cataluña", "tarragona": "Cataluña", "lleida": "Cataluña",
    "cataluna": "Cataluña", "catalunya": "Cataluña",
    "valencia": "Comunitat Valenciana", "valenciana": "Comunitat Valenciana", "alicante": "Comunitat Valenciana",
    "castellon": "Comunitat Valenciana",
    "sevilla": "Andalucía", "seville": "Andalucía", "malaga": "Andalucía", "granada": "Andalucía",
    "cordoba": "Andalucía", "cadiz": "Andalucía", "andalucia": "Andalucía",
    "zaragoza": "Aragón", "aragon": "Aragón",
    "oviedo": "Principado de Asturias", "gijon": "Principado de Asturias", "asturias": "Principado de Asturias",
    "palma": "Illes Balears", "mallorca": "Illes Balears", "ibiza": "Illes Balears", "baleares": "Illes Balears",
    "balears": "Illes Balears",
    "tenerife": "Canarias", "las palmas": "Canarias", "gran canaria": "Canarias", "canarias": "Canarias",
    "cantabria": "Cantabria",
    "toledo": "Castilla-La Mancha", "castilla-la mancha": "Castilla-La Mancha", "castilla la mancha": "Castilla-La Mancha",
    "valladolid": "Castilla y León", "salamanca": "Castilla y León", "leon": "Castilla y León",
    "castilla y leon": "Castilla y León",
    "badajoz": "Extremadura", "caceres": "Extremadura", "extremadura": "Extremadura",
    "a coruna": "Galicia", "la coruna": "Galicia", "vigo": "Galicia", "santiago de compostela": "Galicia",
    "galicia": "Galicia",
    "murcia": "Región de Murcia", "logrono": "La Rioja", "rioja": "La Rioja",
}


# The País Vasco and Navarra run their own income tax: search their agreement with the state instead.
FORAL_SEARCH = {
    "pais vasco": "tax: Concierto Económico País Vasco Impuesto sobre la Renta de las Personas Físicas tributo concertado normativa autónoma Diputaciones Forales",
    "navarra": "tax: Convenio Económico Navarra Impuesto sobre la Renta de las Personas Físicas normativa propia Comunidad Foral",
}
NAVARRA_PLACES = ("navarra", "nafarroa", "pamplona", "iruna")


def foral_region_of(question: str) -> str | None:
    """"pais vasco" or "navarra" when the question names a place there, else None."""
    if not names_a_place([question], FORAL_PLACES):
        return None
    return "navarra" if names_a_place([question], NAVARRA_PLACES) else "pais vasco"


def region_named(question: str) -> str | None:
    """The comunidad autónoma of the first place the question names, or None."""
    text = plain(question)
    # Longest names first, so "castilla y leon" wins over "leon".
    for place in sorted(REGION_OF, key=len, reverse=True):
        if re.search(rf"\b{re.escape(place)}\b", text):
            return REGION_OF[place]
    return None


def add_regional_scale(question: str, queries: list[str]) -> list[str]:
    """A tax question that names a city also gets that region's scale searched, next to the state scale.

    The rewrite prompt asks for this, but the model often forgot: "My UK employer is moving us to
    Madrid" got the state scale only. And a follow-up "I'll live in Valencia." searched only the
    regional scale, so the answer lost the state half.
    """
    foral = FORAL_SEARCH.get(foral_region_of(question))
    if foral and foral not in queries and (any("escala" in q or "IRPF" in q for q in queries)
                                           or re.search(r"\btax|IRPF|impuesto", question, re.IGNORECASE)):
        return [*queries, foral]
    region = region_named(question)
    if region is None:
        return queries
    has_state = any("escala general estatal" in q for q in queries)
    has_regional = any("escala autonómica" in q and names_a_region(q) for q in queries)
    if has_state and not has_regional:
        return [*queries, f"tax: escala autonómica del IRPF de {region}"]
    if has_regional and not has_state:
        return [*queries, BRACKETS]
    return queries


# Countries other than the US that users work for. Only the US has its agreements among the
# sources; for the others, the treaty list says whether a double taxation treaty exists.
OTHER_COUNTRY = re.compile(
    r"\b(UK|U\.K\.|United Kingdom|Britain|British|England|English company|Germany|German|France|French|Italy|Italian|"
    r"Portugal|Portuguese|Netherlands|Dutch|Ireland|Irish|Belgium|Switzerland|Swiss|Sweden|Swedish|Norway|Denmark|"
    r"Poland|Canada|Canadian|Mexico|Mexican|Brazil|Argentina|Colombia|Chile|India|Indian|China|Chinese|Japan|"
    r"Australia|Australian|New Zealand|Reino Unido|Alemania|Francia|Italia|Canadá|México)\b"
)
TREATY_LIST = "tax: países con convenio para evitar la doble imposición con España"
# English names -> the Spanish name the treaty list uses, so the search finds the chunk that
# names the country (the list is split over 12 chunks; "Reino Unido" is in one of them).
SPANISH_COUNTRY = {
    "uk": "Reino Unido", "u.k.": "Reino Unido", "united kingdom": "Reino Unido", "britain": "Reino Unido",
    "british": "Reino Unido", "england": "Reino Unido", "english company": "Reino Unido", "reino unido": "Reino Unido",
    "germany": "Alemania", "german": "Alemania", "alemania": "Alemania", "france": "Francia", "french": "Francia",
    "francia": "Francia", "italy": "Italia", "italian": "Italia", "italia": "Italia", "portugal": "Portugal",
    "portuguese": "Portugal", "netherlands": "Países Bajos", "dutch": "Países Bajos", "ireland": "Irlanda",
    "irish": "Irlanda", "belgium": "Bélgica", "switzerland": "Suiza", "swiss": "Suiza", "sweden": "Suecia",
    "swedish": "Suecia", "norway": "Noruega", "denmark": "Dinamarca", "poland": "Polonia", "canada": "Canadá",
    "canadian": "Canadá", "canadá": "Canadá", "mexico": "México", "mexican": "México", "méxico": "México",
    "brazil": "Brasil", "argentina": "Argentina", "colombia": "Colombia", "chile": "Chile", "india": "India",
    "indian": "India", "china": "China", "chinese": "China", "japan": "Japón", "australia": "Australia",
    "australian": "Australia", "new zealand": "Nueva Zelanda",
}
FOREIGN_INCOME = re.compile(r"compan|employer|client|salary|income|taxed twice|double tax|treaty|social security|empresa|convenio",
                            re.IGNORECASE)


def other_country(question: str) -> str | None:
    """The Spanish name of the other country the user works for or earns from ("a UK company" -> "Reino Unido")."""
    match = OTHER_COUNTRY.search(question)
    return SPANISH_COUNTRY.get(match.group(0).lower()) if match and FOREIGN_INCOME.search(question) else None


def add_treaty_list_query(question: str, queries: list[str]) -> list[str]:
    """Someone working for a UK or German company also gets the list of treaty countries searched.

    Without it, a UK question found only the Spain–US texts (they look alike), and the answer
    couldn't say whether Spain has a treaty with the UK.
    """
    match = OTHER_COUNTRY.search(question)
    if not (match and FOREIGN_INCOME.search(question)) or any(q.startswith(TREATY_LIST) for q in queries):
        return queries
    country = SPANISH_COUNTRY.get(match.group(0).lower())
    return [*queries, f"{TREATY_LIST} {country}" if country else TREATY_LIST]


SOCIAL_SECURITY_WORDS = re.compile(r"social security|seguridad social|cotiza|contributions?\b", re.IGNORECASE)


def add_general_regime(question: str, queries: list[str]) -> list[str]:
    """An employee asking about Social Security always gets the Régimen General rates searched.

    "Employee of a US company on the digital nomad visa: what Social Security would I pay?"
    found the US agreement and the RETA page, and the answer gave no employee rates.
    """
    if not (EMPLOYEE_WORDS.search(question) and SOCIAL_SECURITY_WORDS.search(question)) or GENERAL_REGIME in queries:
        return queries
    return [*queries, GENERAL_REGIME]


def best_similarity(results) -> float | None:
    """The closest vector match among the results (1 = same meaning), or None if there is none."""
    similarities = [1 - distance for _doc, distance in results if distance is not None]
    return max(similarities, default=None)


def check_coverage(spanish_queries: list[str], results) -> str:
    """Should we answer at all? Returns ANSWERED or the reason not to. No API calls.

    Like a guard clause at the top of a component: `if (!data) return <Empty />`.
    """
    if not spanish_queries:
        return NOT_COVERED_OUT_OF_SCOPE
    best = best_similarity(results)
    if best is None or best < MIN_SIMILARITY:
        return NOT_COVERED_WEAK_MATCH
    return ANSWERED


# Ways the model declines without the exact words "I don't know.", for example
# "The sources provided do not cover the rates of ...". Only checked at the very start of the
# answer: the prompt tells the model never to open a real answer with what is missing.
# "I don't know" only counts when the sentence ends there ("I don't know." / "I don't know:"),
# so a real answer like "I don't know the fee, but the visa needs ..." is not a decline.
DECLINE_START = re.compile(
    r"(I (don['’]t|do not) know(?=[*_]*\s*([.!:;]|$))"
    r"|I can(not|['’]t) (answer|calculate|tell|say|give|confirm)"
    r"|(The|These) ((provided|official|available|given) )*(sources|pages)( (you )?(provided|given|here|shown|above))? "
    r"(do not|don['’]t|does not|doesn['’]t) (cover|include|contain|mention|say|give|answer)"
    r"|Not (in|covered (by|in)) (these|the) ((provided|official|available) )*(sources|pages))",
    re.IGNORECASE,
)

# Markdown the model may put in front of its first words: "**I don't know.**", "> I don't know."
LEADING_MARKDOWN = re.compile(r"^(\s|[*_>#-])*")


def model_said_dont_know(answer: str) -> bool:
    """Did the model decline, starting its English answer with "I don't know." or "The sources don't cover..."?"""
    english, _ = split_languages(answer)
    return bool(DECLINE_START.match(LEADING_MARKDOWN.sub("", english, count=1)))


def not_covered_answer(status: str) -> str:
    english, spanish = NOT_COVERED_ANSWERS[status]
    return f"## English\n{english}\n\n## Español\n{spanish}"


def get_keyword_index() -> KeywordIndex | None:
    """Build the keyword index from the same chunks as the vector database."""
    if not CHUNKS_FILE.exists():
        return None
    return KeywordIndex(load_chunks())


# One page per region's income tax scale ("tax-irpf-escala-autonomica-cataluna"...). The overview
# page "tax-irpf-escala-autonomica" (how regional scales work) doesn't end in "-".
REGIONAL_SCALE_PAGE = "tax-irpf-escala-autonomica-"


def is_other_region(doc, spanish_queries: list[str]) -> bool:
    """A single region's tax scale, when the user named no region: leave it out.

    Searching the state scale also finds a few regions' scales (they look alike), and the
    model then lists "Extremadura, Valencia..." as if those were the user's options.
    """
    return region_unknown(spanish_queries) and doc.metadata.get("source_id", "").startswith(REGIONAL_SCALE_PAGE)


# The only country with its full agreements among the sources. For a UK or German question,
# search found these by meaning ("convenio ... Reino Unido" is close to "convenio ... Estados
# Unidos") and the model then answered with US rules.
# The two agreements only: "tax-rentas-extranjeras-estados-unidos" stays, because it also
# answers general questions (it is the expected page for modelo 720), and the prompt says
# never to apply the US saving clause to another country.
US_ONLY_PAGES = {"tax-convenio-doble-imposicion-estados-unidos", "tax-seg-social-convenio-estados-unidos"}
US_MENTION = re.compile(r"\b(US|USA|[Aa]merican|[Uu]nited [Ss]tates|Estados Unidos|EE\. ?UU\.?|EEUU)\b|\bU\.S\.")


def is_unasked_us_page(doc, question: str) -> bool:
    """A US-only agreement, when the question isn't about the United States: leave it out."""
    return doc.metadata.get("source_id") in US_ONLY_PAGES and not US_MENTION.search(question)


# Hand-saved income tax articles of the Basque and Navarra agreements with the state. Only for
# someone who lives there: a first try with the whole laws answered inheritance tax and IBI
# questions (which must get "I don't know") from their other articles.
FORAL_PAGES = ("tax-concierto-economico-pais-vasco", "tax-convenio-economico-navarra")


def is_unasked_foral_page(doc, question: str) -> bool:
    return doc.metadata.get("source_id", "").startswith(FORAL_PAGES) and not names_a_place([question], FORAL_PLACES)


def is_tax_query(query: str) -> bool:
    return query.lower().startswith(TAX_PREFIX)


def retrieve(question: str, spanish_queries: list[str], store, keyword_index=None):
    """Hybrid search: every query goes to the vector store and (if given) the keyword index.

    store=None runs keyword search only (used by eval_retrieval.py to compare the two).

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

    def add(ranked_docs, weight=1.0):
        for rank, doc in enumerate(ranked_docs, start=1):
            chunk_id = doc.metadata["chunk_id"]
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (RRF_K + rank)
            docs.setdefault(chunk_id, doc)

    tax_queries = [q for q in spanish_queries if is_tax_query(q)]
    reserved: list[str] = []              # chunk_ids: the #1 result of each Spanish query
    queries = [question, *(q for q in spanish_queries if q != question)]  # a fallback to the question isn't searched twice
    for index, query in enumerate(queries):
        is_spanish = index > 0
        tax_only = is_tax_query(query)
        if tax_only:
            query = query[len(TAX_PREFIX):].strip()
        # Chroma's filter is like a WHERE clause on the chunk's metadata.
        where = {"filter": {"area": "tax"}} if tax_only else {}
        vector_results = store.similarity_search_with_score(query, k=SEARCH_K, **where) if store is not None else []
        for doc, distance in vector_results:
            chunk_id = doc.metadata["chunk_id"]
            distances[chunk_id] = min(distance, distances.get(chunk_id, distance))
        add([doc for doc, _ in vector_results])
        if is_spanish and vector_results:
            reserved.append(vector_results[0][0].metadata["chunk_id"])
        if keyword_index is not None:
            hits = keyword_index.search(query, k=None if tax_only else SEARCH_K)
            if tax_only:
                hits = [doc for doc in hits if doc.metadata.get("area") == "tax"][:SEARCH_K]
            add(hits, KEYWORD_WEIGHT)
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
        if (is_other_region(docs[chunk_id], spanish_queries) or is_unasked_us_page(docs[chunk_id], question)
                or is_unasked_foral_page(docs[chunk_id], question)):
            continue
        page = docs[chunk_id].metadata["source_id"]
        if per_page.get(page, 0) < MAX_CHUNKS_PER_PAGE:
            chosen.append(chunk_id)
            per_page[page] = per_page.get(page, 0) + 1
        if len(chosen) == limit:
            break
    # Number the sources best first, like before.
    chosen.sort(key=fused.get, reverse=True)
    results = [(docs[chunk_id], distances.get(chunk_id)) for chunk_id in chosen]
    return add_next_chunks(results, lambda chunk_id: get_chunk(chunk_id, store, keyword_index), NEIGHBOUR_CHUNKS)


def next_chunk_id(chunk_id: str) -> str | None:
    """"page#4" -> "page#5" (chunk ids are "<source_id>#<number>"), or None for another format."""
    source_id, _, number = chunk_id.rpartition("#")
    return f"{source_id}#{int(number) + 1}" if source_id and number.isdigit() else None


def get_chunk(chunk_id: str, store, keyword_index) -> Document | None:
    """Fetch one chunk by id: from the keyword index (in memory) if we have it, else from Chroma."""
    if keyword_index is not None and hasattr(keyword_index, "get"):
        return keyword_index.get(chunk_id)
    if store is not None and hasattr(store, "get_by_ids"):
        found = store.get_by_ids([chunk_id])
        return found[0] if found else None
    return None


INCOME_BENCHMARK = re.compile(r"\bSMI\b|salario m[ií]nimo|IPREM", re.IGNORECASE)


def add_income_benchmarks(results, keyword_index):
    """A visa page that sets income as a % of the SMI or IPREM also gets the chunk with their 2026 values.

    Those values sit on the hand-saved Régimen General page, which a visa question doesn't
    find. With that chunk among the sources, rate_totals.py adds the euro amounts to the
    "Calculated by the app" lines, so "how many euros a month?" gets a number, not a percentage.
    """
    if not any(doc.metadata.get("area") == "visa" and INCOME_BENCHMARK.search(doc.page_content) for doc, _d in results):
        return results
    if any(doc.metadata.get("source_id") == GENERAL_SOURCE and "(SMI)" in doc.page_content for doc, _d in results):
        return results
    documents = getattr(keyword_index, "documents", None) or []
    chunk = next((doc for doc in documents
                  if doc.metadata.get("source_id") == GENERAL_SOURCE and "(SMI)" in doc.page_content), None)
    if chunk is None:
        return results
    added = Document(page_content=chunk.page_content, metadata={**chunk.metadata, "added_for": INCOME_ADDED_FOR})
    return [*results, (added, None)]


def add_sibling_sections(results, keyword_index):
    """A page that gives one rule per case ("sections" in sources.json) brings a chunk of every case.

    With only the modelo 130 half of the page, answers said that the modelo 131 formula isn't in
    the sources. Like loading both tabs of a tab panel instead of only the one that was clicked.
    """
    documents = getattr(keyword_index, "documents", None) or []
    added = []
    for source_id, starts in source_sections().items():
        found = {doc.metadata.get("section") for doc, _d in results if doc.metadata["source_id"] == source_id}
        for section in starts.values() if found else ():
            if section not in found:
                added += [(doc, None) for doc in documents
                          if doc.metadata["source_id"] == source_id and doc.metadata.get("section") == section][:1]
    return [*results, *added]


TREATY_LIST_SOURCE = "tax-convenios-doble-imposicion-paises"


def lists_country(doc, country: str) -> bool:
    """Is this the part of the treaty list with the country's own row ("Reino Unido | 14-03-2013 | ...")?

    The row starts a line; a country named inside a footnote doesn't count.
    """
    return doc.metadata.get("source_id") == TREATY_LIST_SOURCE and bool(
        re.search(rf"^\W*{re.escape(plain(country))}\b", plain(chunk_text(doc)), re.MULTILINE))


def treaty_ended(doc, country: str) -> bool:
    """Is this the part of the list with the footnote saying the country's treaty was ended (Denmark's, in 2009)?"""
    return doc.metadata.get("source_id") == TREATY_LIST_SOURCE and any(
        "denunciad" in line and re.search(rf"\b{re.escape(plain(country))}\b", line) for line in plain(chunk_text(doc)).splitlines())


def add_treaty_country(question: str, results, keyword_index):
    """Someone paid from the UK, Germany... always gets the part of the treaty list that names that country.

    The list is cut into 12 chunks that look alike, so search often returned one without the
    country, and the answer couldn't say whether a treaty exists. Looking the row up by name
    is a plain lookup, like finding a table row by id instead of searching for it. A footnote
    saying that the treaty was ended comes with it, or the row would say the opposite.
    """
    country = other_country(question)
    if country is None:
        return results
    added = {}  # by chunk id, so one chunk with both the row and the footnote is added once
    for wanted in (lists_country, treaty_ended):
        if not any(wanted(doc, country) for doc, _d in results):
            chunk = next((doc for doc in getattr(keyword_index, "documents", None) or [] if wanted(doc, country)), None)
            if chunk is not None:
                added[chunk.metadata["chunk_id"]] = chunk
    return [*results, *((chunk, None) for chunk in added.values())]


NOMAD_QUESTION = re.compile(r"digital nomad|n[oó]mada|telework|teletrabaj|remote work(er)?s? (visa|permit)", re.IGNORECASE)
REQUIREMENTS_QUESTION = re.compile(
    r"\brequire|\bqualif|\beligib|\bconditions?\b|\bcriteria\b|\bdocuments?\b|\bpaperwork\b|\brequisitos?\b"
    r"|what (do|would|will|does|should) (i|we|one|someone) need|how (do|can|would|should) (i|we) (apply|get)\b",
    re.IGNORECASE)
# The passages with the digital nomad requirements that search left out: (page, words only that passage has).
NOMAD_REQUIREMENTS = (
    ("visa-uge-teletrabajadores-faqs", "Carecer de antecedentes penales en España"),   # criminal record, health insurance
    ("visa-uge-teletrabajadores-faqs", "para poder afiliar al teletrabajador aquí"),   # Social Security, employees
    ("visa-uge-teletrabajadores-faqs", "El propio trabajador se deberá dar de"),       # Social Security, self-employed
    ("visa-boe-ley-14-2013", "Podrán solicitar el visado o la autorización de teletrabajo los profesionales cualificados"),  # degree or 3 years' experience
)


def add_nomad_requirements(question: str, results, keyword_index):
    """A question about the digital nomad visa's requirements always gets the passages that list them.

    The requirements are spread over a FAQ page and the law, and at most MAX_CHUNKS_PER_PAGE
    pieces of a page are picked, so answers left out the degree, the criminal record and the
    health insurance. Like required fields in a form: these are always there, whatever else
    the search brings.
    """
    if not (NOMAD_QUESTION.search(question) and REQUIREMENTS_QUESTION.search(question)):
        return results
    documents = getattr(keyword_index, "documents", None) or []
    have = {doc.metadata["chunk_id"] for doc, _d in results}
    added = []
    for source_id, words in NOMAD_REQUIREMENTS:
        matches = [doc for doc in documents if doc.metadata.get("source_id") == source_id and words in doc.page_content]
        # Pieces overlap, so two can hold the words: one that is already there is enough.
        if matches and not any(doc.metadata["chunk_id"] in have for doc in matches):
            have.add(matches[0].metadata["chunk_id"])
            added.append((matches[0], None))
    return [*results, *added]


def previous_chunk_id(chunk_id: str) -> str | None:
    """"page#4" -> "page#3", or None for the first chunk or another format."""
    source_id, _, number = chunk_id.rpartition("#")
    return f"{source_id}#{int(number) - 1}" if source_id and number.isdigit() and int(number) > 0 else None


def chunk_text(doc) -> str:
    """The chunk's own text, without the page title and section that build_vector_store.py puts on top."""
    title = doc.metadata.get("title")
    prefix = f"{chunk_heading(doc.metadata)}\n\n" if title else None
    return doc.page_content[len(prefix):] if prefix and doc.page_content.startswith(prefix) else doc.page_content


def starts_mid_sentence(text: str) -> bool:
    """Does a chunk start in the middle of a sentence ("…sólo estará sometido a la legislación…")?

    Then the rule it finishes began in the chunk before. Example: in the Spain–US Social
    Security agreement, the employee rule (art. 4.1) ends one chunk, and search finds the
    next one, which starts with the end of the self-employed rule (art. 4.2).
    """
    start = text.lstrip(" \t\n\"'«(-*").strip()[:1]
    return bool(start) and (start.islower() or start in ",;:.)…")


def add_next_chunks(results, get, how_many: int):
    """Put the next chunk of the same page right after each of the first how_many results.

    Like loading the next page of a list when the user scrolls to the end of the current one:
    search found where the answer starts, this brings in where it continues. Added chunks
    have no similarity score (distance None) and are skipped if search already picked them.
    If a result starts mid-sentence, the chunk before it goes in front of it too, so the
    model sees where that sentence (often a rule or an article) begins.
    """
    have = {doc.metadata["chunk_id"] for doc, _ in results}
    expanded = []
    for position, (doc, distance) in enumerate(results):
        previous_id = previous_chunk_id(doc.metadata["chunk_id"])
        if position < how_many and previous_id and previous_id not in have and starts_mid_sentence(chunk_text(doc)):
            previous = get(previous_id)
            if previous is not None:  # the start of the sentence, or of the article, is in the chunk before
                expanded.append((previous, None))
                have.add(previous_id)
        expanded.append((doc, distance))
        next_id = next_chunk_id(doc.metadata["chunk_id"])
        if position < how_many and next_id and next_id not in have:
            neighbour = get(next_id)
            if neighbour is not None:
                expanded.append((neighbour, None))
                have.add(next_id)
    return expanded


@dataclass
class AnswerResult:
    """Everything one question produced. Like the object a data-fetching hook returns."""
    question: str               # what the user typed
    standalone: str             # the same question, rewritten if it was a follow-up
    spanish_queries: list[str]
    results: list               # (doc, distance) pairs, in citation order
    answer: str                 # "## English ... ## Español ..."
    status: str = ANSWERED      # or one of the NOT_COVERED_* reasons ("I don't know")
    confidence: float | None = None  # best similarity of the chunks found (0 to 1)


def answer_question(question: str, store, llm, history: list[tuple[str, str]] | None = None, keyword_index=None) -> AnswerResult:
    """The whole RAG flow, without printing. Used by the terminal (ask) and the API (api.py)."""
    # 0. Condense (only does something for follow-ups)
    standalone = condense_question(question, history or [], llm)

    # 1. Retrieve
    spanish_queries = to_spanish_queries(standalone, llm)
    if not spanish_queries:  # off-topic: don't even search
        status = NOT_COVERED_OUT_OF_SCOPE
        return AnswerResult(question, standalone, [], [], not_covered_answer(status), status)
    results = retrieve(standalone, spanish_queries, store, keyword_index)
    confidence = best_similarity(results)
    status = check_coverage(spanish_queries, results)
    if status != ANSWERED:  # weak matches: say so instead of guessing (and skip the costly call)
        return AnswerResult(question, standalone, spanish_queries, results, not_covered_answer(status), status, confidence)

    results = add_income_benchmarks(results, keyword_index)
    results = add_sibling_sections(results, keyword_index)
    results = add_treaty_country(standalone, results, keyword_index)
    results = add_nomad_requirements(standalone, results, keyword_index)
    foral = lives_in_foral_region(standalone, spanish_queries) and asks_income_tax(standalone, spanish_queries)
    if foral:
        results = [(doc, d) for doc, d in results if not is_common_regime_scale(doc)]
        if not results:
            answer = f"## English\n{FORAL_NOTE[0]}\n\n## Español\n{FORAL_NOTE[1]}"
            return AnswerResult(question, standalone, spanish_queries, results, answer, ANSWERED, confidence)

    # 2. Augment
    user_message = (
        f"Sources:\n\n{build_context(results)}\n\n"
        f"Question: {standalone}"
    )

    # 3. Generate
    response = llm.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(user_message)])
    status = NOT_COVERED_BY_MODEL if model_said_dont_know(response.content) else ANSWERED
    answer = clean_model_text(add_missing_spanish(response.content, llm))
    answer = add_treaty_salary_rule(standalone, answer, results)
    answer = add_missing_family_income(add_missing_total(answer, results), results)
    answer = explain_spanish_terms(answer)
    if status == ANSWERED and region_unknown(spanish_queries) and not named_a_place(standalone, spanish_queries):
        answer = add_city_question(answer)
    if status == ANSWERED and foral:
        answer = add_foral_note(answer)
    return AnswerResult(question, standalone, spanish_queries, results, answer, status, confidence)


def add_missing_spanish(answer: str, llm) -> str:
    """Translate the English half when the model stopped before writing the Spanish one.

    The prompt asks for both, but now and then the answer ends after the English part. Only
    the English text is sent, not the sources again, so this costs much less than asking
    the whole question again. Like retrying the one request that failed, not the whole page.
    If the translation fails too, the English answer is still shown.
    """
    english, spanish = split_languages(answer)
    if spanish or not english:
        return answer
    try:
        reply = llm.invoke([SystemMessage(TRANSLATE_PROMPT), HumanMessage(english)]).content
    except OpenAIError:
        logger.exception("Couldn't translate the answer into Spanish")
        return answer
    translated = partition_languages(reply)[2].strip() or reply.strip()  # it may add the heading anyway
    return f"## English\n{english}\n\n## Español\n{translated}" if translated else answer


# "[Developer rule applied; ...]": the model sometimes talks about its instructions.
INSTRUCTION_LEAK = re.compile(r"[ \t]*\[[^\]\n]*\b(developer|system prompt|instructions?)\b[^\]\n]*\]", re.IGNORECASE)


def clean_model_text(answer: str) -> str:
    """Remove the model's remarks about its own instructions, and fix a typo it keeps making."""
    answer = INSTRUCTION_LEAK.sub("", answer)
    return re.sub(r"\b([Cc])ontracto\b", r"\1ontrato", answer)  # "contracto de trabajo" isn't Spanish


TREATY_SOURCE = "tax-convenio-doble-imposicion-estados-unidos"
TREATY_SALARY_LINE = (
    "Under the Spain–US tax treaty, the salary for work you do from Spain while living here is taxed only in Spain {cite}. "
    "Even work done physically in the US stays taxed only in Spain if you are there 183 days or less in any 12 months, "
    "your employer isn't resident in the US, and the pay isn't borne by a US permanent establishment {cite183}.",
    "Según el convenio entre España y Estados Unidos, el sueldo por el trabajo que haces desde España mientras vives aquí tributa solo en España {cite}. "
    "Incluso el trabajo hecho físicamente en Estados Unidos tributa solo en España si estás allí 183 días o menos en cualquier periodo de 12 meses, "
    "tu empleador no es residente en Estados Unidos y la remuneración no la soporta un establecimiento permanente allí {cite183}.",
)
# "US" only in capitals: with IGNORECASE, "moving us to Madrid" counted as the United States.
US_EMPLOYEE = re.compile(r"\b(US|USA|[Aa]merican|[Uu]nited [Ss]tates)\b|\bU\.S\.")
# A sentence claiming the sources lack the treaty's rule for the salary.
TREATY_GAP = re.compile(
    r"[^.\n]*\b(do not|don['’]t|does not|doesn['’]t|not)\b[^.\n]*\b(give|cover|spell|include|state|say)[^.\n]*\b(treaty|article|salary)\b[^.\n]*\.?[ \t]*",
    re.IGNORECASE,
)


# The same claim in the Spanish part ("Las fuentes no indican la regla del convenio para tu salario.").
TREATY_GAP_ES = re.compile(
    r"[^.\n]*\bno\b[^.\n]*\b(indican|recogen|detallan|incluyen|dicen|precisan|especifican|cubren|aclaran)\b[^.\n]*\b(convenio|artículo|sueldo|salario)\b[^.\n]*\.?[ \t]*",
    re.IGNORECASE,
)


def social_security_only(question: str) -> bool:
    """"What Social Security would I pay?": the income tax treaty's salary rule doesn't belong there."""
    social = re.search(r"social security|seguridad social|cotiza|contribution", question, re.IGNORECASE)
    tax = re.search(r"\btax|impuesto|IRPF|taxed|tribut", question, re.IGNORECASE)
    return bool(social) and not tax


def add_treaty_salary_rule(question: str, answer: str, results) -> str:
    """For an employee of a US company, state the treaty's salary rule when its article is among the sources.

    The model gets this right most of the time; a broad follow-up ("What taxes would I pay?")
    sometimes ended with "the sources do not give a Spain–US rule for your salary" instead.
    Like the city question, the app adds the one sentence that must always be there, and
    removes a claim that the sources lack it. A question that also mentions self-employment
    (a comparison, say) is left to the model: "your salary" would only fit half of it.
    """
    if SELF_EMPLOYED_WORDS.search(question):
        return answer
    if not (EMPLOYEE_WORDS.search(question) and US_EMPLOYEE.search(question)) or social_security_only(question):
        return answer
    numbers = [n for n, (doc, _d) in enumerate(results, start=1)
               if doc.metadata.get("source_id") == TREATY_SOURCE and "por razón de un empleo" in doc.page_content]
    english, sep, spanish = partition_languages(answer)
    if not numbers or re.search(r"only in Spain", english, re.IGNORECASE):
        return answer
    cite = f"[{numbers[0]}]"
    exception = [n for n, (doc, _d) in enumerate(results, start=1)
                 if doc.metadata.get("source_id") == TREATY_SOURCE and "183 días" in doc.page_content]
    cite183 = f"[{exception[0]}]" if exception else cite
    english = TREATY_GAP.sub("", english).rstrip()
    english = f"{english}\n\n{TREATY_SALARY_LINE[0].format(cite=cite, cite183=cite183)}\n\n"
    if not sep:
        return english.rstrip()
    spanish = TREATY_GAP_ES.sub("", spanish).rstrip()
    return f"{english}{sep}{spanish}\n\n{TREATY_SALARY_LINE[1].format(cite=cite, cite183=cite183)}"


TOTAL_LINE = (
    "Total RETA contribution rate (calculated by the app): {total} of the contribution base {cite}.",
    "Tipo total de cotización al RETA (calculado por la app): {total} de la base de cotización {cite}.",
)


def rate_forms(rate: str) -> list[str]:
    """The ways a rate can be written: "28.30%" -> 28.30%, 28,30%, 28.3%, 28,3%."""
    number = rate.rstrip("%")
    short = number.rstrip("0").rstrip(".") if "." in number else number
    forms = {number, short}
    return [f"{form}{sep}%" for form in forms for sep in ("", " ")] + [f"{form.replace('.', ',')}{sep}%" for form in forms for sep in ("", " ")]


def mentions_rate(text: str, rate: str) -> bool:
    return any(re.search(rf"(?<![\d.,]){re.escape(form)}", text) for form in rate_forms(rate))


def add_missing_total(answer: str, results) -> str:
    """Make sure an answer about RETA states the total rate that rate_totals.py worked out.

    The prompt asks the model to copy it, and it does about half the time; the other half
    it lists the five rates without the total. Like a required prop with a default: if the
    template didn't render it, we add it. English and Spanish are checked separately, because
    the model sometimes gives the total in one language only.
    """
    totals = [line for line in calculated_totals(results) if "total contribution rate" in line]
    match = re.search(r"= (\d+\.\d+%)", totals[0]) if totals else None
    if not match:
        return answer
    total = match.group(1)
    cite = "".join(re.findall(r"\[\d+\]", totals[0].split("=")[-1]))
    english, sep, spanish = partition_languages(answer)
    # Only for an answer that gives the RETA rates: the RETA page is often found by keyword
    # search for employee questions too, and a self-employed total doesn't belong there.
    # The biggest component (contingencias comunes, 28.30%) is RETA's own: small ones like
    # 0.10% are shared with the employee scheme, so they would match an employee answer.
    biggest = max(re.findall(r"\d+\.\d+%", totals[0].split("=")[0]), key=lambda rate: float(rate[:-1]))
    if "RETA" not in english or not mentions_rate(english, biggest):
        return answer
    if not mentions_rate(english, total):
        english = f"{english.rstrip()}\n\n{TOTAL_LINE[0].format(total=total, cite=cite)}\n\n"
    if not sep:
        return english.rstrip()
    if not mentions_rate(spanish, total):
        spanish = f"{spanish.rstrip()}\n\n{TOTAL_LINE[1].format(total=total.replace('.', ','), cite=cite)}"
    return f"{english}{sep}{spanish}"


FAMILY_INCOME_LINE = (
    "With family on the digital nomad visa, the amounts add up (calculated by the app): the holder and one family member need {percent}% of the SMI, "
    "{total} a month {cite}.",
    "Con familia, en el visado de teletrabajo las cantidades se suman (calculado por la app): el titular y un familiar necesitan el {percent}% del SMI, "
    "{total} al mes {cite}.",
)
FAMILY_TOTAL = re.compile(r"holder \+ 1 family member = (\d+)% = €([\d,]+)\.(\d\d) a month")
# "75% of the SMI", or a longer "75% for the first family member ... of the minimum wage", on one line.
FAMILY_SHARE = re.compile(rf"(?<![\d.,]){SMI_RULE[1]}\s?%")
NOMAD_PAGES = "visa-uge-teletrabajadores"  # the rule is only for this permit; other visa pages mention the SMI too


def add_missing_family_income(answer: str, results) -> str:
    """Make sure an answer that gives a digital nomad family's 75% also gives the couple's total.

    The official page says a two-person family needs "at least 75% of the SMI", meaning on top
    of the holder's 200%. Copied as it is, a couple seems to need less than one person. Each
    language is checked separately, like the RETA total above.
    """
    line = next((line for line in calculated_totals(results) if "the digital nomad visa's rule" in line), "")
    match = FAMILY_TOTAL.search(line)
    if not match or not any(doc.metadata.get("source_id", "").startswith(NOMAD_PAGES) for doc, _d in results):
        return answer
    percent, whole, cents = match.groups()
    cite = "".join(re.findall(r"\[\d+\]", line))
    amounts = (f"€{whole}.{cents}", f"{whole.replace(',', '.')},{cents} €")
    # "€3,917", "3.917 €", "3917" or "275%": any of them means the total is there.
    has_total = re.compile(rf"(?<!\d){whole.replace(',', '[.,]?')}(?!\d)|(?<!\d){percent}\s?%")

    def complete(text: str, language: int) -> str:
        gives_share = any(FAMILY_SHARE.search(row) and SMI_MENTION.search(row) for row in text.splitlines())
        if not gives_share or has_total.search(text):
            return text
        return f"{text.rstrip()}\n\n{FAMILY_INCOME_LINE[language].format(percent=percent, total=amounts[language], cite=cite)}"

    english, sep, spanish = partition_languages(answer)
    if not sep:
        return complete(english, 0)
    fixed = complete(english, 0)
    return f"{fixed}{'' if fixed == english else chr(10) * 2}{sep}{complete(spanish, 1)}"


# Added in code, not left to the prompt: the model often skipped asking for the city.
CITY_QUESTION = (
    "Tell me which city you'll live in and I'll add that region's income tax scale.",
    "Dime en qué ciudad vas a vivir y te muestro también la escala autonómica de esa región.",
)


# The 15 comunidades autónomas with their own income tax scale (País Vasco and Navarra have
# their own tax system), in lowercase without accents. Plus a few common other spellings.
REGIONS = (
    "andalucia", "aragon", "asturias", "balears", "baleares", "canarias", "cantabria",
    "castilla-la mancha", "castilla la mancha", "castilla y leon", "cataluna", "catalunya", "extremadura",
    "galicia", "madrid", "murcia", "rioja", "valencia", "valenciana",
)


def plain(text: str) -> str:
    """Lowercase without accents: "Cataluña" -> "cataluna", so spellings compare equal."""
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


def names_a_region(query: str) -> bool:
    """Does a "escala autonómica ... de X" query name a real comunidad autónoma?

    The rewrite step sometimes writes "escala autonómica del IRPF de España" when the user
    named no city: España is not a region, so that query must not count as one.
    """
    return any(re.search(rf"\b{re.escape(region)}\b", plain(query)) for region in REGIONS)


# País Vasco and Navarra collect their own income tax (régimen foral), so the state + regional
# scales don't apply there and asking for the city makes no sense. Places, lowercase without accents.
FORAL_PLACES = (
    "pais vasco", "euskadi", "basque", "bilbao", "bilbo", "san sebastian", "donostia", "vitoria", "gasteiz",
    "vizcaya", "bizkaia", "guipuzcoa", "gipuzkoa", "alava", "araba", "navarra", "nafarroa", "pamplona", "iruna",
)
# Big cities, so a question that names one isn't asked "which city?" (the region's names are in REGIONS).
CITIES = (
    "barcelona", "girona", "tarragona", "lleida", "sevilla", "seville", "malaga", "granada", "cordoba", "cadiz",
    "alicante", "castellon", "zaragoza", "palma", "mallorca", "ibiza", "tenerife", "las palmas", "gran canaria",
    "oviedo", "gijon", "valladolid", "salamanca", "leon", "toledo", "badajoz", "caceres",
    "a coruna", "la coruna", "vigo", "santiago de compostela", "logrono",
)


def names_a_place(texts: list[str], places) -> bool:
    return any(re.search(rf"\b{re.escape(place)}\b", plain(text)) for text in texts for place in places)


def named_a_place(question: str, spanish_queries: list[str]) -> bool:
    """Did the user (or the rewrite) name a region or city? Then don't ask which city."""
    texts = [question, *spanish_queries]
    return names_a_place(texts, FORAL_PLACES) or names_a_place(texts, CITIES) or names_a_place(texts, REGIONS)


def region_unknown(spanish_queries: list[str]) -> bool:
    """Searched the state income tax scale, but no real region's scale (the user named no city)."""
    state = any("escala general estatal" in q for q in spanish_queries)
    regional = any("escala autonómica" in q and names_a_region(q) for q in spanish_queries)
    return state and not regional


# A sentence in which the model asks for the city itself ("Tell me which city...", "If you let me
# know your region, ..."). add_city_question removes these before adding CITY_QUESTION, so
# the answer asks once, not twice in slightly different words.
# "if you say" is not an ask: "If you say you live in Spain more than 183 days, ... the region
# you live in sets the regional scale [2]." is content and must be kept.
_ASK = r"(tell me|let me know|if you (tell|share|let me know)|dime|indícame|si me (dices|indicas)|dígame)"
_PLACE = r"(city|region|comunidad|ciudad|región|where you('ll| will)? live|dónde (vas a )?vivir?)"
_SENTENCE = r"(?:[^.!?\n]|\.(?=\d))*"  # a dot between digits (9.5%) doesn't end a sentence
OWN_CITY_QUESTION = re.compile(
    rf"({_SENTENCE}\b{_ASK}\b{_SENTENCE}\b{_PLACE}{_SENTENCE}[.!?]?"
    rf"|¿?{_SENTENCE}\b(which|what|en qué|qué) (city|region|ciudad|región|comunidad){_SENTENCE}\?)[ \t]*",
    re.IGNORECASE,
)


def remove_own_city_question(text: str) -> str:
    """Drop the model's own "tell me your city" sentences, and any line left empty by that."""
    lines = []
    for line in text.split("\n"):
        cleaned = OWN_CITY_QUESTION.sub("", line)
        if cleaned.strip(" -*_>") or not line.strip():  # keep blank lines, drop emptied ones
            lines.append(cleaned.rstrip() if cleaned.strip() else cleaned)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


# País Vasco and Navarra: added in code, like the city question, because the sources don't cover
# their income tax and the model otherwise gave the state scale, which doesn't apply there.
FORAL_NOTE = (
    "Note from the app: the País Vasco and Navarra collect their own income tax under their own system "
    "(régimen foral, run by their Haciendas Forales), so the state and regional income tax scales don't apply there, "
    "and these sources don't cover their rates. Check with the Hacienda Foral of your province.",
    "Nota de la app: el País Vasco y Navarra gestionan su propio impuesto sobre la renta con un sistema propio "
    "(régimen foral, a través de sus Haciendas Forales), así que no se aplican las escalas estatal y autonómica del IRPF "
    "y estas fuentes no recogen sus tipos. Consulta con la Hacienda Foral de tu provincia.",
)


# The state and regional scales and the state Beckham scale: they don't apply in the País Vasco or
# Navarra, and with them among the sources the model listed them anyway, next to the note.
COMMON_REGIME_SCALES = ("tax-irpf-escala-", "tax-beckham-escalas")


def is_common_regime_scale(doc) -> bool:
    return doc.metadata.get("source_id", "").startswith(COMMON_REGIME_SCALES)


def add_foral_note(answer: str) -> str:
    english, sep, spanish = partition_languages(answer)
    if not sep:
        return f"{answer.rstrip()}\n\n{FORAL_NOTE[0]}"
    return f"{english.rstrip()}\n\n{FORAL_NOTE[0]}\n\n{sep}{spanish.rstrip()}\n\n{FORAL_NOTE[1]}"


def asks_income_tax(question: str, spanish_queries: list[str]) -> bool:
    return bool(re.search(r"income tax|\btax|IRPF|impuesto", question, re.IGNORECASE)) or any(
        "escala" in q or "IRPF" in q for q in spanish_queries)


def lives_in_foral_region(question: str, spanish_queries: list[str]) -> bool:
    return names_a_place([question, *spanish_queries], FORAL_PLACES)


def add_city_question(answer: str) -> str:
    """Append the city question to the English part and the Spanish part.

    Like a component that always renders a follow-up prompt under a result when a
    required field is missing, instead of hoping the template remembers to. If the model
    already asked in its own words, that sentence is removed first, so it is asked once.
    """
    answer = remove_own_city_question(answer)
    english, sep, spanish = partition_languages(answer)
    if not sep:
        return f"{answer.rstrip()}\n\n{CITY_QUESTION[0]}"
    return f"{english.rstrip()}\n\n{CITY_QUESTION[0]}\n\n{sep}{spanish.rstrip()}\n\n{CITY_QUESTION[1]}"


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
    if result.confidence is not None:
        print(f"Best match: {result.confidence:.2f} (answers need {MIN_SIMILARITY})")
    print()
    print(result.answer)
    if result.results:
        print_sources(result.results)
    print()

    history.append((result.standalone, result.answer))
    return result.answer


def main() -> None:
    try:
        run_cli()
    except OpenAIError as error:
        raise SystemExit(explain_openai_error(error))


def run_cli() -> None:
    store = get_vector_store()
    if index_is_empty(store):
        raise SystemExit(BUILD_HELP)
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
