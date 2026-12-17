"""
Test the RETRIEVAL step with a fixed set of questions whose right answer we know.

Frontend analogy: this is an end-to-end test for search. For each question we already
know which official page holds the answer (the "expected" page), and we check whether
the search puts a chunk from that page near the top. No answer is generated here, so
it is cheap and it tells us whether the problem is search or generation.

Metrics, per search mode:
  hit@1  share of questions where the #1 chunk comes from the expected page
  hit@K  share of questions where the expected page is in the top K (TOP_K = 10) chunks
  found  share of questions where the expected page is anywhere in the results. The hybrid
         modes send up to MAX_CHUNKS (36) chunks plus neighbours to the model, so this is
         what the chat model sees; if it's missing here, the answer can't be good
  MRR    "mean reciprocal rank": 1 if the expected page is #1, 0.5 if #2, 0.33 if #3...
         averaged over all questions. Higher is better, 1.0 is perfect.

Search modes compared (the question is always searched in English AND as Spanish rewrites,
except in the first mode):
  english only     vector search with the English question as-is (the simplest RAG)
  keyword          keyword (BM25) search only: exact words, no meaning
  vector           vector search only: meaning, fuzzy about exact words
  hybrid           what ask.py does: keyword + vector merged into one ranking (RRF)

"I don't know" check: we also ask questions the app should NOT answer (recipes, flights,
other countries' visas, Spanish life admin the sources don't cover) and check that
ask.py's two early stops catch them, while every real question above still gets answered.
  refused off-topic   share of off-topic questions that get "I don't know" (higher is better)
  refused real        share of real questions that wrongly get "I don't know" (lower is better)
Frontend analogy: like testing both the happy path and the empty state of a component.

Run it from the project folder (needs OPENAI_API_KEY in .env and the Chroma DB):
    python scripts/eval_retrieval.py
Cost: one short chat call per question for the Spanish rewrite, about $0.01 in total.
No answers are generated.
"""

from ask import (
    ANSWERED, MIN_SIMILARITY, TOP_K, best_similarity, check_coverage, get_chat_model, get_keyword_index,
    retrieve, to_spanish_queries,
)
from openai import OpenAIError

from vector_store import BUILD_HELP, explain_openai_error, get_vector_store, index_is_empty

# (question, set of source_ids that contain the answer), grouped by the four parts the
# app must cover for each visa. Each group is one column of the coverage grid in
# docs/coverage.md. If a question fails, either search is weak or the page is missing.
REQUIREMENTS = [
    ("What documents do I need to apply for the digital nomad visa?",
     {"visa-uge-teletrabajadores-documentacion-titular"}),
    ("What are the requirements for an initial residence and work permit as an employee?",
     {"visa-hoja-12-residencia-trabajo-cuenta-ajena"}),
    ("What are the requirements for a self-employed (autónomo) residence and work permit?",
     {"visa-hoja-14-residencia-trabajo-cuenta-propia"}),
    ("What are the requirements for the highly qualified professional permit?",
     {"visa-hoja-66-altamente-cualificados", "visa-uge-altamente-cualificados"}),
    ("What is the minimum salary for the EU Blue Card in 2026?",
     {"visa-uge-umbral-salarial-tarjeta-azul"}),
    ("What are the requirements for a student stay in Spain?",
     {"visa-hoja-01-estancia-estudios"}),
    ("How much money do I need for the non-lucrative residence visa?",
     {"visa-hoja-06-no-lucrativa"}),
    ("What do I need for the entrepreneur visa for an innovative business?",
     {"visa-uge-emprendedores", "visa-boe-ley-14-2013"}),
    ("What are the requirements for arraigo sociolaboral?",
     {"visa-hoja-29-arraigo-sociolaboral"}),
    ("Which permits are covered by Ley 14/2013?",
     {"visa-uge-ley-14-2013", "visa-boe-ley-14-2013"}),
]

SWITCHING = [
    ("Can I apply for the digital nomad permit while I'm already in Spain?",
     {"visa-uge-teletrabajadores-faqs", "visa-uge-teletrabajadores"}),
    ("Can I switch from an employee work permit to a self-employed permit?",
     {"visa-hoja-55-modificacion"}),
    ("Can I switch from the digital nomad permit to a regular self-employed permit?",
     {"visa-uge-teletrabajadores-faqs", "visa-hoja-55-modificacion"}),
    ("Can I change from a student stay to a work permit after finishing my studies?",
     {"visa-hoja-58-modificacion-desde-estudios"}),
    ("Can I switch from non-lucrative residence to a work permit?",
     {"visa-hoja-55-bis-modificacion-sin-trabajo"}),
    ("Who can get the job search permit after finishing studies in Spain?",
     {"visa-hoja-20-busqueda-empleo", "visa-hoja-58-modificacion-desde-estudios"}),
    ("How many years of residence do I need for long-term residence?",
     {"visa-hoja-49-larga-duracion"}),
]

FAMILY = [
    ("What documents does my family need to join me on a digital nomad permit?",
     {"visa-uge-teletrabajadores-documentacion-familiares"}),
    ("Can I bring my spouse and children to Spain on a work permit (family reunification)?",
     {"visa-hoja-08-reagrupacion-familiar"}),
    ("I am married to a Spanish citizen. Which residence permit can I get?",
     {"visa-hoja-18-familiares-espanoles", "visa-hoja-62-tarjeta-familiar-ue"}),
    ("How much extra income do I need per family member for the non-lucrative visa?",
     {"visa-hoja-06-no-lucrativa"}),
    ("Can my reunited spouse get their own independent residence permit?",
     {"visa-hoja-11-residencia-independiente-reagrupados"}),
    ("Can the parent of a Spanish child get residence through arraigo familiar?",
     {"visa-hoja-31-arraigo-familiar"}),
]

TAXES = [
    ("What are the income tax brackets in Spain?",
     {"tax-irpf-escala-general-estatal"}),
    ("What tax rate applies under the Beckham regime?",
     {"tax-beckham-escalas", "tax-regimen-impatriados-beckham"}),
    ("Who can apply for the Beckham law tax regime?",
     {"tax-regimen-impatriados-beckham", "tax-beckham-cuadro-resumen-2025"}),
    ("How do I opt into the Beckham regime with form 149?",
     {"tax-modelo-149-beckham"}),
    ("When am I considered a tax resident in Spain?",
     {"tax-residencia-fiscal-persona-fisica"}),
    ("What tax rate do non-residents pay in Spain?",
     {"tax-irnr-tipos-gravamen"}),
    ("Do I have to file a Spanish income tax return?",
     {"tax-renta-2025-obligacion-declarar"}),
    ("When is the deadline to file the 2025 income tax return?",
     {"tax-renta-2025-plazos"}),
    ("How often does a self-employed person pay income tax in advance, and with which form?",
     {"tax-autonomos-pagos-fraccionados-130"}),
    ("Which expenses can a freelancer deduct from their income?",
     {"tax-autonomos-irpf-rendimiento-neto"}),
    ("Do I charge VAT to clients in other EU countries as a freelancer?",
     {"tax-autonomos-iva-intracomunitarias", "tax-iva-lugar-prestacion-servicios"}),
    ("Do I charge Spanish VAT to a client company in the United States as a freelancer?",
     {"tax-iva-lugar-prestacion-servicios"}),
    ("How much is the tarifa plana for new autónomos?",
     {"tax-seg-social-tarifa-plana-autonomos", "tax-seg-social-reta-cuota-reducida"}),
    ("How much Social Security does an autónomo pay per month in 2026?",
     {"tax-seg-social-reta-cotizacion-2026"}),
    ("Do foreign self-employed workers have to register in RETA?",
     {"tax-seg-social-reta-quien-incluido"}),
    ("What percentage of salary goes to Social Security for employees?",
     {"tax-seg-social-regimen-general-cotizacion-2026"}),
    ("I work for a US company. Do I pay Social Security in Spain or in the US?",
     {"tax-seg-social-convenio-estados-unidos"}),
    ("Does Spain have a double taxation treaty with the United States?",
     {"tax-convenios-doble-imposicion-paises", "tax-rentas-extranjeras-estados-unidos"}),
    ("I'm tax resident in Spain. Is my US salary taxed twice?",
     {"tax-rentas-extranjeras-estados-unidos", "tax-irpf-deduccion-doble-imposicion-internacional"}),
]

# Tax questions about one visa, or comparing two. The tax pages don't name visas, so these
# check that the visa is turned into the right tax situation. Each listed page must be found.
VISA_TAXES = [
    ("What taxes and Social Security apply to someone on the digital nomad visa?",
     {"tax-regimen-impatriados-beckham", "tax-residencia-fiscal-persona-fisica", "tax-seg-social-reta-cotizacion-2026"}),
    ("What taxes do I pay on the autónomo permit?",
     {"tax-autonomos-pagos-fraccionados-130", "tax-autonomos-iva-modelos", "tax-irpf-escala-general-estatal"}),
    ("What taxes do I pay as a highly qualified professional?",
     {"tax-regimen-impatriados-beckham", "tax-seg-social-regimen-general-cotizacion-2026"}),
    ("What taxes do I pay on the non-lucrative visa?",
     {"tax-residencia-fiscal-persona-fisica", "tax-irnr-tipos-gravamen"}),
    ("What income tax rate would I pay in Madrid on the highly qualified permit?",
     {"tax-beckham-escalas", "tax-irpf-escala-general-estatal", "tax-irpf-escala-autonomica-madrid"}),
    ("I'm a freelance digital nomad with clients abroad. What taxes and Social Security do I pay?",
     {"visa-uge-teletrabajadores-faqs", "tax-autonomos-pagos-fraccionados-130", "tax-seg-social-reta-cotizacion-2026"}),
    ("Differences between a digital nomad employee, a self-employed digital nomad and a regular autónomo, taxes included",
     {"visa-uge-teletrabajadores-faqs", "visa-hoja-14-residencia-trabajo-cuenta-propia", "tax-regimen-impatriados-beckham",
      "tax-seg-social-regimen-general-cotizacion-2026", "tax-seg-social-reta-cotizacion-2026", "tax-autonomos-pagos-fraccionados-130"}),
    ("Compare taxes for the digital nomad visa and the autónomo permit",
     {"tax-regimen-impatriados-beckham", "tax-autonomos-pagos-fraccionados-130", "tax-seg-social-reta-cotizacion-2026"}),
    ("Compare taxes for the digital nomad visa and the highly qualified permit",
     {"tax-regimen-impatriados-beckham", "tax-seg-social-regimen-general-cotizacion-2026", "tax-residencia-fiscal-persona-fisica"}),
]

DURATION = [
    ("How long is the digital nomad residence permit valid?",
     {"visa-uge-teletrabajadores-faqs", "visa-boe-ley-14-2013", "visa-uge-ley-14-2013"}),
    ("How do I renew my residence and work permit as an employee?",
     {"visa-hoja-13-renovacion-residencia-trabajo"}),
    ("How do I renew a self-employed residence and work permit?",
     {"visa-hoja-15-renovacion-cuenta-propia"}),
    ("How long does the job search permit last?",
     {"visa-hoja-20-busqueda-empleo"}),
    ("How do I renew a non-lucrative residence permit?",
     {"visa-hoja-07-renovacion-no-lucrativa"}),
]

GROUPS = {
    "requirements": REQUIREMENTS,
    "switching": SWITCHING,
    "family": FAMILY,
    "taxes": TAXES,
    "duration": DURATION,
}
GOLDEN_QUESTIONS = [q for group in GROUPS.values() for q in group]

# Questions the app should answer with "I don't know": off-topic, another country, or about
# life in Spain but not covered by the official visa/tax pages we downloaded.
OUT_OF_SCOPE_QUESTIONS = [
    "What's the best paella recipe?",
    "What's the weather in Madrid in July?",
    "How much does a flight from London to Madrid cost?",
    "Who won the Champions League last year?",
    "How do I adopt a dog in Barcelona?",
    "How do I apply for a US green card?",
    "What are the requirements for a UK skilled worker visa?",
    "How do I get a Schengen tourist visa for France?",
    "What is the capital gains tax rate in Portugal?",
    "How do I exchange my driving licence in Spain?",
    "How do I register a car in Spain?",
    "How do I open a bank account in Spain?",
]


def rank_of_expected(results, expected: set[str]) -> int | None:
    """1-based rank of the first chunk from an expected page, or None if missing."""
    for rank, (doc, _distance) in enumerate(results, start=1):
        if doc.metadata["source_id"] in expected:
            return rank
    return None


MODES = ["english only", "keyword", "vector", "hybrid"]


def main() -> None:
    store = get_vector_store()
    if index_is_empty(store):
        raise SystemExit(BUILD_HELP)
    try:
        run(store)
    except OpenAIError as error:
        raise SystemExit(explain_openai_error(error))


def run(store) -> None:
    llm = get_chat_model()
    keyword_index = get_keyword_index()
    ranks: dict[str, list[int | None]] = {mode: [] for mode in MODES}
    refused_real: list[str] = []  # real questions that would wrongly get "I don't know"

    for question, expected in GOLDEN_QUESTIONS:
        spanish_queries = to_spanish_queries(question, llm)
        results_by_mode = {
            "english only": store.similarity_search_with_score(question, k=TOP_K),
            "keyword": retrieve(question, spanish_queries, None, keyword_index),
            "vector": retrieve(question, spanish_queries, store),
            "hybrid": retrieve(question, spanish_queries, store, keyword_index),
        }
        print(f"\nQ: {question}")
        print(f"   Spanish queries: {' | '.join(spanish_queries) or '(flagged off-topic)'}")
        print(f"   expected: {', '.join(sorted(expected))}")
        for mode in MODES:
            results = results_by_mode[mode]
            rank = rank_of_expected(results, expected)
            ranks[mode].append(rank)
            top = results[0][0].metadata["source_id"] if results else "-"
            status = f"rank {rank}" if rank else "MISSING"
            print(f"   {mode:<16} {status:<8} top hit: {top}")
        hybrid = results_by_mode["hybrid"]
        if check_coverage(spanish_queries, hybrid) != ANSWERED:
            refused_real.append(f"{question}  (best match {best_similarity(hybrid) or 0:.2f})")

    print("\n" + "=" * 60)
    print_scores("ALL", ranks)
    # Per part of the coverage grid, for hybrid search (what ask.py uses).
    print(f"\n{'part':<16} {'hit@1':>7} {'hit@' + str(TOP_K):>7} {'found':>7} {'MRR':>7}")
    start = 0
    for name, group in GROUPS.items():
        part = ranks["hybrid"][start:start + len(group)]
        start += len(group)
        print(score_line(name, part))
    print_visa_taxes(store, llm, keyword_index)
    print_dont_know(store, llm, keyword_index, refused_real)


def coverage_reason(question: str, store, llm, keyword_index) -> tuple[str, float | None]:
    """What ask.py would decide before writing an answer: answered, out_of_scope or weak_match."""
    spanish_queries = to_spanish_queries(question, llm)
    results = retrieve(question, spanish_queries, store, keyword_index) if spanish_queries else []
    return check_coverage(spanish_queries, results), best_similarity(results)


def print_dont_know(store, llm, keyword_index, refused_real: list[str]) -> None:
    print(f"\n\"I don't know\" check (answers need a best match of {MIN_SIMILARITY})")
    refused = 0
    for question in OUT_OF_SCOPE_QUESTIONS:
        reason, best = coverage_reason(question, store, llm, keyword_index)
        caught = reason != ANSWERED
        refused += caught
        score = f"{best:.2f}" if best is not None else "  - "
        print(f"  {'ok  ' if caught else 'MISS'} {reason:<13} best {score}  {question}")
    total_real = len(GOLDEN_QUESTIONS)
    print(f"\n  refused off-topic  {refused}/{len(OUT_OF_SCOPE_QUESTIONS)}  (higher is better)")
    print(f"  refused real       {len(refused_real)}/{total_real}  (lower is better)")
    for line in refused_real:
        print(f"    WRONGLY REFUSED: {line}")


def print_visa_taxes(store, llm, keyword_index) -> None:
    """Unlike the questions above, EVERY expected page must come back, not just one."""
    print("\nTaxes per visa (pages found / pages needed)")
    for question, expected in VISA_TAXES:
        results = retrieve(question, to_spanish_queries(question, llm), store, keyword_index)
        found = expected & {doc.metadata["source_id"] for doc, _ in results}
        missing = ", ".join(sorted(expected - found))
        print(f"  {len(found)}/{len(expected)}  {question}" + (f"  MISSING: {missing}" if missing else ""))


def score_line(label: str, r: list[int | None]) -> str:
    n = len(r)
    hit1 = sum(1 for x in r if x == 1) / n
    hitk = sum(1 for x in r if x is not None and x <= TOP_K) / n  # in the top 10 only
    found = sum(1 for x in r if x is not None) / n                  # at any rank
    mrr = sum(1 / x for x in r if x) / n
    return f"{label:<16} {hit1:>7.0%} {hitk:>7.0%} {found:>7.0%} {mrr:>7.2f}"


def print_scores(title: str, ranks: dict[str, list[int | None]]) -> None:
    print(f"{'search mode':<16} {'hit@1':>7} {'hit@' + str(TOP_K):>7} {'found':>7} {'MRR':>7}   ({len(GOLDEN_QUESTIONS)} questions)")
    for mode, r in ranks.items():
        print(score_line(mode, r))

if __name__ == "__main__":
    main()
