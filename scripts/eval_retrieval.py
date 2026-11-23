"""
Test the RETRIEVAL step with a fixed set of questions whose right answer we know.

Frontend analogy: this is an end-to-end test for search. For each question we already
know which official page holds the answer (the "expected" page), and we check whether
the search puts a chunk from that page near the top. No answer is generated here, so
it is cheap and it tells us whether the problem is search or generation.

Metrics, per search mode:
  hit@1  share of questions where the #1 chunk comes from the expected page
  hit@K  share of questions where the expected page is anywhere in the top K chunks
         (this is what the chat model sees; if it's missing here, the answer can't be good)
  MRR    "mean reciprocal rank": 1 if the expected page is #1, 0.5 if #2, 0.33 if #3...
         averaged over all questions. Higher is better, 1.0 is perfect.

Search modes compared:
  english          embed the English question as-is
  english+spanish  what ask.py does: also search with a Spanish rewrite and merge

Run it from the project folder (needs OPENAI_API_KEY in .env and the Chroma DB):
    python scripts/eval_retrieval.py
Cost: one short chat call per question for the Spanish rewrite, well under $0.01 total.
"""

from ask import TOP_K, get_chat_model, retrieve, to_spanish_query
from vector_store import get_vector_store

# (question, set of source_ids that contain the answer)
GOLDEN_QUESTIONS = [
    ("What documents do I need to apply for the digital nomad visa?",
     {"visa-uge-teletrabajadores-documentacion-titular"}),
    ("What documents does my family need to join me on a digital nomad permit?",
     {"visa-uge-teletrabajadores-documentacion-familiares"}),
    ("Can I apply for the digital nomad permit while I'm already in Spain?",
     {"visa-uge-teletrabajadores-faqs", "visa-uge-teletrabajadores"}),
    ("Who can apply for the Beckham law tax regime?",
     {"tax-regimen-impatriados-beckham"}),
    ("Do I have to file a Spanish income tax return?",
     {"tax-renta-2025-obligacion-declarar"}),
    ("When is the deadline to file the 2025 income tax return?",
     {"tax-renta-2025-plazos"}),
    ("What are the requirements for an initial residence and work permit as an employee?",
     {"visa-hoja-12-residencia-trabajo-cuenta-ajena"}),
    ("How do I renew my residence and work permit as an employee?",
     {"visa-hoja-13-renovacion-residencia-trabajo"}),
    ("Can I switch from an employee work permit to a self-employed permit?",
     {"visa-hoja-55-modificacion"}),
    ("What is the minimum salary for the EU Blue Card in 2026?",
     {"visa-uge-umbral-salarial-tarjeta-azul"}),
    ("What happens to my highly qualified professional permit if I lose my job?",
     {"visa-uge-altamente-cualificados-criterios"}),
    ("Which permits are covered by Ley 14/2013?",
     {"visa-uge-ley-14-2013"}),
]


def rank_of_expected(results, expected: set[str]) -> int | None:
    """1-based rank of the first chunk from an expected page, or None if missing."""
    for rank, (doc, _distance) in enumerate(results, start=1):
        if doc.metadata["source_id"] in expected:
            return rank
    return None


def main() -> None:
    store = get_vector_store()
    llm = get_chat_model()
    modes = ["english", "english+spanish"]
    ranks: dict[str, list[int | None]] = {mode: [] for mode in modes}

    for question, expected in GOLDEN_QUESTIONS:
        spanish_query = to_spanish_query(question, llm)
        results_by_mode = {
            "english": store.similarity_search_with_score(question, k=TOP_K),
            "english+spanish": retrieve(question, spanish_query, store),
        }
        print(f"\nQ: {question}")
        print(f"   Spanish query: {spanish_query}")
        print(f"   expected: {', '.join(sorted(expected))}")
        for mode in modes:
            results = results_by_mode[mode]
            rank = rank_of_expected(results, expected)
            ranks[mode].append(rank)
            top = results[0][0].metadata["source_id"]
            top_similarity = 1 - results[0][1]
            status = f"rank {rank}" if rank else "MISSING"
            print(f"   {mode:<16} {status:<8} top hit: {top} ({top_similarity:.2f})")

    n = len(GOLDEN_QUESTIONS)
    print("\n" + "=" * 60)
    print(f"{'mode':<16} {'hit@1':>7} {'hit@' + str(TOP_K):>7} {'MRR':>7}")
    for mode in modes:
        r = ranks[mode]
        hit1 = sum(1 for x in r if x == 1) / n
        hitk = sum(1 for x in r if x) / n
        mrr = sum(1 / x for x in r if x) / n
        print(f"{mode:<16} {hit1:>7.0%} {hitk:>7.0%} {mrr:>7.2f}")


if __name__ == "__main__":
    main()
