"""
Unit tests for ask.py. They use a fake vector store instead of Chroma and OpenAI,
like mocking fetch() in a Jest test, so they are free, fast and need no API key.

Run from the project folder:
    pytest
"""

import pytest
from langchain_core.documents import Document

from ask import MAX_CHUNKS_PER_PAGE, MAX_SPANISH_QUERIES, QUIT_WORDS, TOP_K, build_context, condense_question, parse_queries, retrieve


def make_doc(chunk_id: str, source_id: str = "page") -> Document:
    return Document(
        page_content=f"text of {chunk_id}",
        metadata={"chunk_id": chunk_id, "source_id": source_id,
                  "title": f"Title {source_id}", "url": f"https://example.gob.es/{source_id}"},
    )


class FakeStore:
    """Returns canned (doc, distance) results per query, like a mocked API."""

    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.queries = []

    def similarity_search_with_score(self, query, k):
        self.queries.append(query)
        return self.results_by_query[query][:k]


def test_retrieve_searches_english_and_every_spanish_query():
    store = FakeStore({"english": [], "es1": [], "es2": []})
    retrieve("english", ["es1", "es2"], store)
    assert store.queries == ["english", "es1", "es2"]


def test_retrieve_merges_dedupes_and_keeps_best_distance():
    a, b, c = make_doc("a", "pa"), make_doc("b", "pb"), make_doc("c", "pc")
    store = FakeStore({
        "english": [(a, 0.5), (b, 0.6)],
        "spanish": [(a, 0.2), (c, 0.4)],  # "a" again, but closer this time
    })
    results = retrieve("english", ["spanish"], store)
    assert results[0] == (a, 0.2)  # #1 in both lists, best distance kept
    assert {doc.metadata["chunk_id"] for doc, _ in results[1:]} == {"b", "c"}
    assert len(results) == 3  # no duplicates


class FakeKeywordIndex:
    def __init__(self, results_by_query):
        self.results_by_query = results_by_query

    def search(self, query, k):
        return self.results_by_query.get(query, [])[:k]


def test_retrieve_adds_keyword_only_hits_without_distance():
    a, kw = make_doc("a", "pa"), make_doc("kw", "modelo-149")
    store = FakeStore({"english": [(a, 0.3)], "spanish": []})
    keywords = FakeKeywordIndex({"spanish": [kw]})
    results = retrieve("english", ["spanish"], store, keywords)
    assert (kw, None) in results


def test_retrieve_ranks_chunks_found_by_both_searches_first():
    a, b = make_doc("a", "pa"), make_doc("b", "pb")
    store = FakeStore({"english": [(a, 0.2), (b, 0.25)]})
    keywords = FakeKeywordIndex({"english": [b]})  # keyword search also likes b
    results = retrieve("english", [], store, keywords)
    assert [doc.metadata["chunk_id"] for doc, _ in results] == ["b", "a"]


def test_retrieve_returns_at_most_top_k():
    english = [(make_doc(f"e{i}", f"page-e{i}"), 0.1 * i) for i in range(TOP_K)]
    spanish = [(make_doc(f"s{i}", f"page-s{i}"), 0.1 * i + 0.05) for i in range(TOP_K)]
    results = retrieve("english", ["spanish"], FakeStore({"english": english, "spanish": spanish}))
    assert len(results) == TOP_K


def test_build_context_numbers_sources_from_one():
    context = build_context([(make_doc("a", "p1"), 0.1), (make_doc("b", "p2"), 0.2)])
    assert context.startswith("[1] Title p1")
    assert "[2] Title p2" in context
    assert "URL: https://example.gob.es/p2" in context


def test_quit_words():
    assert {"quit", "exit"} <= QUIT_WORDS


def test_parse_queries_one_per_line_and_strips_list_markers():
    text = "1. visado de teletrabajador\n\n- trabajo por cuenta propia\n"
    assert parse_queries(text) == ["visado de teletrabajador", "trabajo por cuenta propia"]


def test_parse_queries_caps_the_number_of_queries():
    text = "\n".join(f"consulta {i}" for i in range(MAX_SPANISH_QUERIES + 3))
    assert len(parse_queries(text)) == MAX_SPANISH_QUERIES


class FailingLLM:
    def invoke(self, messages):
        raise AssertionError("should not call the model")


def test_condense_skips_the_model_when_there_is_no_history():
    assert condense_question("What is the Beckham law?", [], FailingLLM()) == "What is the Beckham law?"


class FakeLLM:
    """Records what it was asked and returns a canned reply, like a mocked API."""

    def __init__(self, reply):
        self.reply = reply
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return type("Response", (), {"content": self.reply})()


def test_condense_uses_history_for_follow_ups():
    llm = FakeLLM("What are the differences between the digital nomad and autónomo permits?")
    history = [("Requirements for the digital nomad permit?", "You need ...")]
    result = condense_question("what are the differences with autónomo?", history, llm)
    assert result.startswith("What are the differences")
    assert "digital nomad permit" in llm.messages[1].content  # the history was sent


def test_retrieve_caps_chunks_from_the_same_page():
    same_page = [(make_doc(f"a{i}", "long-page"), 0.1 + i * 0.01) for i in range(6)]
    other = [(make_doc("b0", "other-page"), 0.5)]
    results = retrieve("english", ["spanish"], FakeStore({"english": same_page, "spanish": other}))
    pages = [doc.metadata["source_id"] for doc, _ in results]
    assert pages.count("long-page") == MAX_CHUNKS_PER_PAGE
    assert "other-page" in pages


# --- the whole ask() flow, with a fake model and store ---------------------------------

from ask import ask, format_history, print_sources, HISTORY_TURNS


class ScriptedLLM:
    """Returns canned replies in order and records every call, like a mocked API."""
    model_name = "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return type("Response", (), {"content": self.replies.pop(0)})()


class AnyQueryStore:
    def __init__(self, results):
        self.results = results

    def similarity_search_with_score(self, query, k):
        return self.results[:k]


def test_ask_without_history_rewrites_retrieves_and_answers(capsys):
    llm = ScriptedLLM(["requisitos cuenta propia", "## English\nAnswer [1]\n\n## Español\nRespuesta [1]"])
    store = AnyQueryStore([(make_doc("h14#0", "visa-hoja-14"), 0.2)])

    answer = ask("Requirements for autónomo?", store, llm)

    assert answer.startswith("## English")
    assert len(llm.calls) == 2  # no condense call without history
    assert "[1] Title visa-hoja-14" in llm.calls[1][1].content  # the chunk was sent to the model
    out = capsys.readouterr().out
    assert "Searched in Spanish as: requisitos cuenta propia" in out
    assert "Understood as" not in out


def test_ask_with_history_condenses_and_remembers(capsys):
    llm = ScriptedLLM([
        "What are the taxes for an autónomo?",  # condense
        "tributación autónomo",                 # Spanish query
        "## English\nTaxes [1]\n\n## Español\nImpuestos [1]",
    ])
    store = AnyQueryStore([(make_doc("t#0", "tax-autonomos"), 0.2)])
    history = [("Requirements for autónomo?", "You need ...")]

    ask("what about taxes?", store, llm, history)

    assert len(llm.calls) == 3
    assert "Understood as: What are the taxes for an autónomo?" in capsys.readouterr().out
    assert history[-1][0] == "What are the taxes for an autónomo?"  # the standalone question is saved


def test_format_history_keeps_only_the_last_turns():
    history = [(f"q{i}", f"a{i}") for i in range(HISTORY_TURNS + 2)]
    text = format_history(history)
    assert "q0" not in text
    assert f"User: q{HISTORY_TURNS + 1}" in text


def test_print_sources_lists_each_page_once_with_its_numbers(capsys):
    print_sources([(make_doc("a#0", "p1"), 0.2), (make_doc("b#0", "p2"), 0.3), (make_doc("a#1", "p1"), 0.4)])
    out = capsys.readouterr().out
    assert "[1][3] Title p1" in out
    assert "[2] Title p2" in out
    assert out.count("https://example.gob.es/p1") == 1


def test_print_sources_marks_keyword_only_pages(capsys):
    print_sources([(make_doc("a#0", "p1"), None)])
    assert "keyword match" in capsys.readouterr().out


def test_rewrite_prompt_keeps_switch_and_topic_rules():
    # These rules decide which pages a switch or a two-topic question can find.
    from ask import REWRITE_PROMPT as prompt
    assert "requirements of permit B on its own" in prompt
    assert "one query per topic" in prompt
    assert "tramos de rendimientos netos" in prompt
    assert "taxes: <key>" in prompt


def test_expand_tax_profiles_replaces_keys_and_dedupes():
    from ask import BRACKETS, TAX_PROFILES, expand_tax_profiles
    queries = expand_tax_profiles(["taxes: digital_nomad", "taxes: autonomo", "requisitos"])
    assert queries[:len(TAX_PROFILES["digital_nomad"])] == TAX_PROFILES["digital_nomad"]
    assert queries.count(BRACKETS) == 1  # both permits need the brackets, searched once
    assert "tax: IVA autónomos modelo 303" in queries
    assert queries[-1] == "requisitos"  # ordinary queries are kept


def test_digital_nomad_profiles_separate_employee_and_freelancer():
    from ask import GENERAL_REGIME, MODELO_130, NOMAD_FREELANCER, RETA, TAX_PROFILES
    employee, freelancer = TAX_PROFILES["digital_nomad_employee"], TAX_PROFILES["digital_nomad_self_employed"]
    assert GENERAL_REGIME in employee and RETA not in employee
    assert {RETA, MODELO_130, NOMAD_FREELANCER} <= set(freelancer) and GENERAL_REGIME not in freelancer
    assert NOMAD_FREELANCER not in TAX_PROFILES["autonomo"]  # the regular permit is a different case


def test_retrieve_keeps_the_best_chunk_of_every_spanish_query():
    many_tax = {f"t{q}": [(make_area_doc(f"t{q}-{i}", f"tax{q}-{i}", "tax"), 0.1) for i in range(TOP_K)] for q in range(5)}
    lonely = make_area_doc("hoja14", "visa-hoja-14", "visa")

    class Store:
        def similarity_search_with_score(self, query, k, filter=None):
            return {"english": [], "requisitos": [(lonely, 0.4)]}.get(query, many_tax.get(query, []))[:k]

    results = retrieve("english", [f"tax: t{q}" for q in range(5)] + ["requisitos"], Store())
    assert lonely in [doc for doc, _ in results]


def test_retrieve_never_returns_more_than_max_chunks():
    from ask import MAX_CHUNKS
    docs = [(make_area_doc(f"t{i}", f"page{i}", "tax"), 0.1) for i in range(400)]

    class Store:
        def similarity_search_with_score(self, query, k, filter=None):
            start = int(query.split()[-1]) * k if query != "english" else 390
            return docs[start:start + k]

    results = retrieve("english", [f"tax: q {i}" for i in range(30)], Store())
    assert len(results) == MAX_CHUNKS


def test_expand_tax_profiles_handles_unknown_keys_and_caps():
    from ask import MAX_SEARCHES, TAX_PROFILES, expand_tax_profiles
    assert expand_tax_profiles(["taxes: martian"]) == ["tax: tributación IRPF"]
    assert len(expand_tax_profiles([f"taxes: {k}" for k in TAX_PROFILES])) == MAX_SEARCHES


def test_condense_prompt_keeps_the_permit():
    from ask import CONDENSE_PROMPT
    assert "Keep the permit(s)" in CONDENSE_PROMPT


def test_condense_prompt_keeps_the_users_situation():
    # Repro: "employee of a US company" was dropped from the follow-up "What taxes would I pay?"
    from ask import CONDENSE_PROMPT
    for fact in ("employee", "self-employed", "country of their employer", "city or region", "income"):
        assert fact in CONDENSE_PROMPT, fact


class AreaStore:
    """Like FakeStore, but applies Chroma's metadata filter and records it."""

    def __init__(self, results):
        self.results = results
        self.calls = []

    def similarity_search_with_score(self, query, k, filter=None):
        self.calls.append((query, filter))
        hits = [(d, s) for d, s in self.results if not filter or d.metadata["area"] == filter["area"]]
        return hits[:k]


def make_area_doc(chunk_id, source_id, area):
    doc = make_doc(chunk_id, source_id)
    doc.metadata["area"] = area
    return doc


def test_tax_query_only_searches_tax_pages():
    visa, tax = make_area_doc("v", "visa-page", "visa"), make_area_doc("t", "tax-page", "tax")
    store = AreaStore([(visa, 0.1), (tax, 0.5)])
    keywords = FakeKeywordIndex({"modelo 130": [visa, tax]})
    results = retrieve("english", ["tax: modelo 130"], store, keywords)
    assert store.calls == [("english", None), ("modelo 130", {"area": "tax"})]  # prefix removed
    assert results[0][0] is tax  # the tax page wins although the visa page is closer


def test_tax_queries_make_room_for_more_chunks():
    from ask import EXTRA_PER_TAX_QUERY
    docs = [(make_area_doc(f"t{i}", f"page{i}", "tax"), 0.1 + i / 100) for i in range(40)]

    class Store:
        def similarity_search_with_score(self, query, k, filter=None):
            start = {"english": 0, "a": 10, "b": 20}[query]
            return docs[start:start + k]

    results = retrieve("english", ["tax: a", "tax: b"], Store())
    assert len(results) == TOP_K + 2 * EXTRA_PER_TAX_QUERY


def test_system_prompt_asks_for_figures():
    from ask import SYSTEM_PROMPT
    assert "base x total rate" in SYSTEM_PROMPT


def test_system_prompt_leaves_arithmetic_to_the_code():
    from ask import CALCULATED_HEADING, SYSTEM_PROMPT
    assert "Never add up" in SYSTEM_PROMPT
    assert f'"{CALCULATED_HEADING}"' in SYSTEM_PROMPT  # the prompt names the block build_context adds


def test_system_prompt_asks_for_the_city_instead_of_implying_a_gap():
    from ask import SYSTEM_PROMPT
    assert "Don't ask for the city yourself" in SYSTEM_PROMPT  # the app adds CITY_QUESTION
    assert "never write that the sources give scales for some regions" in SYSTEM_PROMPT
    assert "Never say the sources lack the regional scales" in SYSTEM_PROMPT


def test_system_prompt_explains_spanish_terms_in_parentheses():
    from ask import SYSTEM_PROMPT
    assert "in parentheses the first time" in SYSTEM_PROMPT
    assert "por cuenta ajena (as an employee)" in SYSTEM_PROMPT


def test_rewrite_prompt_searches_agreements_with_the_users_country():
    from ask import REWRITE_PROMPT
    assert "convenio bilateral de Seguridad Social" in REWRITE_PROMPT
    assert "convenio para evitar la doble imposición" in REWRITE_PROMPT


# --- "I don't know" -------------------------------------------------------------------------

from ask import (  # noqa: E402
    ANSWERED, MIN_SIMILARITY, NOT_COVERED_OUT_OF_SCOPE, NOT_COVERED_WEAK_MATCH, answer_question,
    best_similarity, check_coverage, model_said_dont_know, to_spanish_queries,
)


def test_rewrite_flags_off_topic_questions():
    assert to_spanish_queries("paella recipe?", FakeLLM("OUT_OF_SCOPE")) == []
    assert to_spanish_queries("paella recipe?", FakeLLM("OUT_OF_SCOPE.")) == []
    assert to_spanish_queries("digital nomad?", FakeLLM("visado teletrabajador")) == ["visado teletrabajador"]


def test_best_similarity_ignores_keyword_only_hits():
    assert best_similarity([(make_doc("a"), 0.4), (make_doc("b"), None), (make_doc("c"), 0.2)]) == 0.8
    assert best_similarity([(make_doc("b"), None)]) is None
    assert best_similarity([]) is None


def test_check_coverage():
    strong = [(make_doc("a"), 1 - MIN_SIMILARITY - 0.01)]   # just above the threshold
    weak = [(make_doc("a"), 1 - MIN_SIMILARITY + 0.01)]     # just below it
    assert check_coverage(["q"], strong) == ANSWERED
    assert check_coverage(["q"], weak) == NOT_COVERED_WEAK_MATCH
    assert check_coverage(["q"], [(make_doc("a"), None)]) == NOT_COVERED_WEAK_MATCH  # keyword hits only
    assert check_coverage([], strong) == NOT_COVERED_OUT_OF_SCOPE


def test_model_said_dont_know():
    assert model_said_dont_know("## English\nI don't know. Not covered.\n\n## Español\nNo lo sé.")
    assert model_said_dont_know("## English\nI don’t know.\n## Español\nNo lo sé.")
    assert not model_said_dont_know("## English\nYou need X [1]. I don't know the fee.\n## Español\nX")
    # Declining in other words counts too, but only at the start.
    assert model_said_dont_know("## English\nThe sources provided do not cover the rates of wealth tax.\n## Español\nNo.")
    assert model_said_dont_know("## English\nThese sources don’t include inheritance tax.\n## Español\nNo.")
    assert model_said_dont_know("## English\nI can’t calculate your future pension from these sources.\n## Español\nNo.")
    assert not model_said_dont_know("## English\nYou pay 24% [1]. The sources don't cover 2027.\n## Español\nX")


def test_answer_question_skips_the_answer_call_for_weak_matches():
    llm = ScriptedLLM(["consulta"])  # a second call would fail: there is no second reply
    result = answer_question("car registration?", AnyQueryStore([(make_doc("a"), 0.9)]), llm)
    assert result.status == NOT_COVERED_WEAK_MATCH
    assert result.answer.startswith("## English\nI don't know.")
    assert round(result.confidence, 2) == 0.1


def test_retrieve_without_a_store_is_keyword_only():
    kw = make_doc("kw", "modelo-149")
    results = retrieve("english", ["spanish"], None, FakeKeywordIndex({"spanish": [kw]}))
    assert results == [(kw, None)]


def test_next_chunk_id():
    from ask import next_chunk_id
    assert next_chunk_id("visa-hoja-13#4") == "visa-hoja-13#5"
    assert next_chunk_id("a") is None  # not a "<source>#<n>" id


def test_add_next_chunks_puts_the_neighbour_after_its_chunk():
    from ask import add_next_chunks
    chunks = {c: make_doc(c) for c in ["p#1", "p#2", "q#7", "q#8", "r#3"]}
    results = [(chunks["p#1"], 0.2), (chunks["q#7"], 0.3), (chunks["r#3"], 0.4)]
    expanded = add_next_chunks(results, chunks.get, how_many=2)
    assert [d.metadata["chunk_id"] for d, _ in expanded] == ["p#1", "p#2", "q#7", "q#8", "r#3"]
    assert expanded[1][1] is None  # an added chunk has no similarity score


def test_add_next_chunks_skips_chunks_already_picked_or_missing():
    from ask import add_next_chunks
    chunks = {c: make_doc(c) for c in ["p#1", "p#2"]}
    results = [(chunks["p#1"], 0.2), (chunks["p#2"], 0.3)]
    expanded = add_next_chunks(results, chunks.get, how_many=5)  # p#3 doesn't exist
    assert [d.metadata["chunk_id"] for d, _ in expanded] == ["p#1", "p#2"]
    assert add_next_chunks(results, chunks.get, how_many=0) == results


def test_system_prompt_always_gives_the_ordinary_irpf_fallback_next_to_beckham():
    from ask import SYSTEM_PROMPT
    assert "say what applies otherwise or after it ends: ordinary IRPF" in SYSTEM_PROMPT
    # ...but the residence test only as a source states it (a tester found "more than 183 days"
    # copied from the prompt into answers whose sources didn't say it).
    assert "if no source states the test, say only that ordinary IRPF applies" in SYSTEM_PROMPT
    assert "highly qualified professional, EU Blue Card" in SYSTEM_PROMPT


def test_system_prompt_keeps_agreement_rules_for_employees_and_self_employed_apart():
    from ask import SYSTEM_PROMPT
    assert "never apply the self-employed article to an employee" in SYSTEM_PROMPT


def test_city_question_is_added_only_when_no_region_was_searched():
    from ask import CITY_QUESTION, add_city_question, region_unknown
    state = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"
    assert region_unknown([state])
    assert not region_unknown([state, "tax: escala autonómica del IRPF de Cataluña"])
    assert not region_unknown(["tax: modelo 130"])
    answer = add_city_question("## English\nState scale [1].\n\n## Español\nEscala estatal [1].")
    english, spanish = answer.split("## Español")
    assert english.rstrip().endswith(CITY_QUESTION[0])
    assert spanish.rstrip().endswith(CITY_QUESTION[1])


def test_city_question_is_asked_once_even_if_the_model_asked_too():
    from ask import CITY_QUESTION, add_city_question
    answer = add_city_question(
        "## English\nState scale [1]. A regional scale is added depending on which region you live in. "
        "If you tell me your city, I can show that region's scale.\n\n"
        "## Español\nEscala estatal [1].\n¿En qué ciudad vas a vivir?"
    )
    english, spanish = answer.split("## Español")
    assert "If you tell me your city" not in english
    assert "depending on which region you live in." in english  # the plain statement stays
    assert english.count("city") == 1 and english.rstrip().endswith(CITY_QUESTION[0])
    assert "¿En qué ciudad" not in spanish and spanish.rstrip().endswith(CITY_QUESTION[1])


def test_removing_the_city_question_keeps_ordinary_sentences():
    from ask import remove_own_city_question
    text = "The sources say the regional scale depends on the comunidad autónoma [2]."
    assert remove_own_city_question(text) == text


def test_retrieve_leaves_out_single_region_scales_when_no_region_was_named():
    state = make_doc("state#0", "tax-irpf-escala-general-estatal")
    overview = make_doc("overview#0", "tax-irpf-escala-autonomica")
    valencia = make_doc("valencia#0", "tax-irpf-escala-autonomica-valenciana")
    hits = [(state, 0.2), (valencia, 0.3), (overview, 0.35)]

    results = retrieve("english", ["escala general estatal"], FakeStore({"english": [], "escala general estatal": hits}))
    assert [doc.metadata["chunk_id"] for doc, _ in results] == ["state#0", "overview#0"]

    with_region = ["escala general estatal", "escala autonómica del IRPF de Comunitat Valenciana"]
    store = FakeStore({"english": [], with_region[0]: hits, with_region[1]: [(valencia, 0.1)]})
    assert "valencia#0" in [doc.metadata["chunk_id"] for doc, _ in retrieve("english", with_region, store)]


def test_rewrite_prompt_searches_the_treaty_article_for_employee_pay():
    from ask import REWRITE_PROMPT
    assert "sueldos salarios y remuneraciones por razón de un empleo" in REWRITE_PROMPT


def test_us_tax_treaty_is_a_source():
    import json
    from pathlib import Path
    sources = json.loads((Path(__file__).resolve().parent.parent / "data" / "sources.json").read_text(encoding="utf-8"))
    treaty = next(s for s in sources if s["id"] == "tax-convenio-doble-imposicion-estados-unidos")
    assert treaty["area"] == "tax" and "BOE-A-1990-30940" in treaty["url"]


def test_espana_is_not_a_region_but_real_regions_are():
    from ask import region_unknown
    state = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"
    assert region_unknown([state, "tax: escala autonómica del IRPF de España"])
    assert not region_unknown([state, "tax: escala autonómica del IRPF de Cataluña"])
    assert not region_unknown([state, "tax: escala autonómica del IRPF de Comunitat Valenciana"])
    assert not region_unknown([state, "tax: escala autonómica del IRPF de Castilla y León"])


def test_system_prompt_reads_the_employment_article_the_right_way_round():
    from ask import SYSTEM_PROMPT
    assert "taxed on that pay only in Spain, even when the employer is foreign" in SYSTEM_PROMPT
    assert "cláusula de reserva" in SYSTEM_PROMPT
    assert "Always include that exception with all of its conditions" in SYSTEM_PROMPT


def test_rewrite_prompt_routes_non_residents_and_the_us_saving_clause():
    from ask import REWRITE_PROMPT
    assert "tax: tipos de gravamen IRNR no residentes" in REWRITE_PROMPT
    assert "cláusula de reserva" in REWRITE_PROMPT


def test_an_employee_asking_about_rates_also_gets_the_beckham_scale():
    from ask import BECKHAM_SCALE, add_beckham_scale
    state = ["tax: escala general estatal del IRPF tipos por tramos de base liquidable"]
    assert add_beckham_scale("I'll earn a €60,000 salary as an employee in Spain. How much tax?", state) == [*state, BECKHAM_SCALE]
    assert add_beckham_scale("What are the income tax brackets?", state) == state
    assert add_beckham_scale("I'm an employee, what are the rates?", [*state, BECKHAM_SCALE]) == [*state, BECKHAM_SCALE]


def test_the_sources_you_provided_counts_as_a_decline():
    from ask import model_said_dont_know
    assert model_said_dont_know("## English\nThe sources you provided do not include the wealth tax rates.\n\n## Español\nNo.")


def test_a_reta_answer_without_the_total_gets_the_calculated_one():
    from ask import add_missing_total
    from rate_totals import RETA_SOURCE
    results = [(make_doc(f"{RETA_SOURCE}#0", RETA_SOURCE), 0.2)]
    answer = "## English\nRETA rates: 28.30% + 1.30% ... [1]\n\n## Español\nTipos del RETA: 28,30 % ... [1]"
    english, spanish = add_missing_total(answer, results).split("## Español")
    assert "Total RETA contribution rate (calculated by the app): 31.50%" in english
    assert "31,50" in spanish
    with_total = "## English\nThe total is 31.50% [1].\n\n## Español\nEl total es 31,50 % [1]."
    assert add_missing_total(with_total, results) == with_total
    assert add_missing_total(answer, [(make_doc("x#0", "other"), 0.2)]) == answer


def test_social_security_agreements_get_the_general_rule_first():
    from ask import REWRITE_PROMPT, SYSTEM_PROMPT
    assert "legislación aplicable trabajador por cuenta ajena empleado en el territorio" in REWRITE_PROMPT
    assert "Always give that general rule first" in SYSTEM_PROMPT


def test_the_reta_total_is_not_added_to_an_answer_that_doesnt_give_reta_rates():
    from ask import add_missing_total
    from rate_totals import RETA_SOURCE
    results = [(make_doc(f"{RETA_SOURCE}#0", RETA_SOURCE), None)]  # found by keyword search
    employee = "## English\nAs an employee you are in the Régimen General [1].\n\n## Español\nRégimen General [1]."
    assert add_missing_total(employee, results) == employee


def test_a_chunk_that_starts_mid_sentence_gets_the_chunk_before_it():
    from ask import add_next_chunks, starts_mid_sentence
    before = Document(page_content="Artículo 4. 1. El trabajador por cuenta ajena ...", metadata={"chunk_id": "ss#14", "source_id": "ss"})
    # Like the real index: the page title sits on top of every chunk (build_vector_store.py).
    found = Document(page_content="Convenio SS\n\nsólo estará sometido a la legislación del Estado en cuyo territorio reside.",
                     metadata={"chunk_id": "ss#15", "source_id": "ss", "title": "Convenio SS"})
    chunks = {"ss#14": before, "ss#15": found}
    expanded = add_next_chunks([(found, 0.2)], chunks.get, how_many=1)
    assert [doc.metadata["chunk_id"] for doc, _ in expanded] == ["ss#14", "ss#15"]
    assert starts_mid_sentence("sólo estará sometido")
    assert not starts_mid_sentence("Artículo 5. Trabajadores desplazados")


def test_the_reta_total_is_not_added_because_of_a_rate_shared_with_employees():
    from ask import add_missing_total
    from rate_totals import RETA_SOURCE
    results = [(make_doc(f"{RETA_SOURCE}#0", RETA_SOURCE), None)]
    employee = ("## English\nYou pay 6.35% plus 0.10% vocational training; self-employed workers go to RETA instead [1]."
                "\n\n## Español\nPagas el 6,35 % [1].")
    assert add_missing_total(employee, results) == employee


@pytest.mark.parametrize("english", [
    "I don't know.",
    "**I don't know.** The official sources here don't cover it.",
    "> I don't know.",
    "I do not know.",
    "I don’t know: the sources don't cover it.",
    "The provided sources do not cover inheritance tax.",
    "The official sources don't mention this.",
])
def test_model_said_dont_know_catches_declines(english):
    from ask import model_said_dont_know
    assert model_said_dont_know(f"## English\n{english}\n\n## Español\nNo lo sé.")


@pytest.mark.parametrize("english", [
    "I don't know the fee, but the visa needs a contract [1].",
    "You need a contract [1]. I don't know.",
    "The sources cover the requirements [1].",
])
def test_model_said_dont_know_ignores_real_answers(english):
    from ask import model_said_dont_know
    assert not model_said_dont_know(f"## English\n{english}\n\n## Español\nRespuesta [1].")


def test_remove_own_city_question_keeps_content_sentences():
    from ask import remove_own_city_question
    text = ("If you say you live in Spain for more than 183 days, you are tax resident; "
            "the region you live in sets the regional scale [2].")
    assert remove_own_city_question(text) == text


@pytest.mark.parametrize("ask", [
    "If you let me know your region, I can add it.",
    "If you share your city, I can show the regional scale.",
    "Tell me which city you'll live in and I'll add that region's scale.",
])
def test_remove_own_city_question_still_removes_the_models_own_ask(ask):
    from ask import remove_own_city_question
    assert remove_own_city_question(f"State scale [1]. {ask}") == "State scale [1]."


def test_an_employee_with_us_income_gets_the_treaty_salary_article_searched():
    from ask import add_treaty_salary_query
    treaty = "tax: convenio para evitar la doble imposición España Estados Unidos rentas"
    question = "What taxes and Social Security would I pay in Spain as an employee of a US company?"
    queries = add_treaty_salary_query(question, ["taxes: x", treaty])
    assert queries[-1].startswith("tax: convenio doble imposición España Estados Unidos sueldos salarios")
    assert add_treaty_salary_query("Do I pay tax on US dividends?", [treaty]) == [treaty]
    assert add_treaty_salary_query(question, ["tax: modelo 130"]) == ["tax: modelo 130"]


def test_system_prompt_translates_alta_as_registration():
    from ask import SYSTEM_PROMPT
    assert '"alta" in Social Security or tax pages is registration' in SYSTEM_PROMPT
    assert "never say they lack the article for the user's situation" in SYSTEM_PROMPT


def test_instruction_leaks_and_the_contracto_typo_are_removed():
    from ask import clean_model_text
    text = "A regional scale is added [developer rule; no table needed]. Your contracto de trabajo."
    assert clean_model_text(text) == "A regional scale is added. Your contrato de trabajo."
    assert clean_model_text("See [3] and [Developer rule applied; x].") == "See [3] and."


def test_the_treaty_salary_rule_is_stated_for_a_us_employee():
    from ask import TREATY_SOURCE, add_treaty_salary_rule
    article = Document(page_content="Artículo 16 ... por razón de un empleo, sólo pueden someterse a imposición en ese Estado",
                       metadata={"chunk_id": f"{TREATY_SOURCE}#40", "source_id": TREATY_SOURCE})
    results = [(make_doc("x#0", "x"), 0.2), (article, 0.3)]
    question = "What taxes would I pay in Spain as an employee of a US company?"
    answer = ("## English\nIRPF applies [1]. The sources do not give a full Spain–US article-by-article rule for your salary.\n\n"
              "## Español\nSe aplica el IRPF [1].")
    english, spanish = add_treaty_salary_rule(question, answer, results).split("## Español")
    assert "do not give" not in english
    assert "taxed only in Spain [2]" in english and "tributa solo en España [2]" in spanish
    ok = "## English\nYour salary is taxed only in Spain [2].\n\n## Español\nSolo en España [2]."
    assert add_treaty_salary_rule(question, ok, results) == ok
    assert add_treaty_salary_rule("What taxes does a freelancer pay?", answer, results) == answer


# --- Second round of tester feedback ----------------------------------------------------

def test_self_employed_is_not_an_employee():
    from ask import EMPLOYEE_WORDS
    assert not EMPLOYEE_WORDS.search("I'm a self-employed freelancer moving to Barcelona")
    assert EMPLOYEE_WORDS.search("I'm employed by a US company")
    assert EMPLOYEE_WORDS.search("an employee with a contrato de trabajo")


def test_the_word_us_is_not_the_united_states():
    from ask import US_EMPLOYEE
    assert not US_EMPLOYEE.search("My UK employer is moving us to Madrid")
    for text in ["a US company", "a U.S. employer", "an American client", "the United States"]:
        assert US_EMPLOYEE.search(text), text


def test_a_freelancer_doesnt_get_the_employee_treaty_salary_rule():
    from ask import TREATY_SOURCE, add_treaty_salary_rule
    article = Document(page_content="Artículo 16 ... por razón de un empleo ...",
                       metadata={"chunk_id": f"{TREATY_SOURCE}#40", "source_id": TREATY_SOURCE})
    answer = "## English\nIRPF applies [1].\n\n## Español\nSe aplica el IRPF [1]."
    question = "I'm a self-employed freelancer with US clients. Can I use the Beckham law?"
    assert add_treaty_salary_rule(question, answer, [(article, 0.3)]) == answer


def test_the_spanish_treaty_gap_sentence_is_removed_too():
    from ask import TREATY_SOURCE, add_treaty_salary_rule
    article = Document(page_content="Artículo 16 ... por razón de un empleo ...",
                       metadata={"chunk_id": f"{TREATY_SOURCE}#40", "source_id": TREATY_SOURCE})
    answer = ("## English\nIRPF applies [1].\n\n"
              "## Español\nSe aplica el IRPF [1]. Las fuentes no indican la regla del convenio para tu salario.")
    _english, spanish = add_treaty_salary_rule("As an employee of a US company, what taxes?", answer, [(article, 0.3)]).split("## Español")
    assert "no indican" not in spanish
    assert "tributa solo en España [1]" in spanish


def test_a_decimal_point_doesnt_end_the_city_sentence():
    from ask import remove_own_city_question
    text = "The state scale starts at 9.5% and if you tell me which city you'll live in, I can add the regional scale."
    assert remove_own_city_question(text) == ""
    kept = "The state scale starts at 9.5% [1]. If you tell me your city, I'll add its scale."
    assert remove_own_city_question(kept) == "The state scale starts at 9.5% [1]."


@pytest.mark.parametrize("question", [
    "What income tax rates would I pay as an employee living in Bilbao, País Vasco?",
    "I'm moving to Pamplona as an employee. What income tax rates will I pay?",
    "I'm a freelancer moving to Barcelona. What taxes do I pay?",
    "My UK employer is moving us to Madrid on the digital nomad visa. What taxes do I pay on my salary?",
])
def test_no_city_question_when_the_user_named_a_place(question):
    from ask import named_a_place
    state = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"
    assert named_a_place(question, [state])


def test_city_question_still_asked_when_no_place_was_named():
    from ask import named_a_place
    state = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"
    assert not named_a_place("What income tax do I pay on the digital nomad visa?", [state])
    assert not named_a_place("I bank with Santander. What taxes do I pay?", [state])


def test_pages_that_share_a_url_are_listed_separately():
    from ask import group_sources
    url = "https://www.seg-social.es/wps/portal/wss/internet/Trabajadores/CotizacionRecaudacionTrabajadores/36537"
    reta = Document(page_content="RETA", metadata={"chunk_id": "reta#0", "source_id": "reta", "title": "RETA", "url": url})
    general = Document(page_content="RG", metadata={"chunk_id": "rg#0", "source_id": "rg", "title": "Régimen General", "url": url})
    pages = group_sources([(reta, 0.2), (general, 0.3)])
    assert [(p["title"], p["numbers"]) for p in pages] == [("RETA", [1]), ("Régimen General", [2])]


def test_the_reta_total_is_found_without_its_trailing_zero_and_cited():
    from ask import add_missing_total
    from rate_totals import RETA_SOURCE
    results = [(make_doc(f"{RETA_SOURCE}#0", RETA_SOURCE), 0.2)]
    answer = "## English\nRETA rates: 28.3% + 1.3% ... [1]\n\n## Español\nTipos del RETA: 28,3 % ... [1]"
    english, spanish = add_missing_total(answer, results).split("## Español")
    assert "Total RETA contribution rate (calculated by the app): 31.50% of the contribution base [1]." in english
    assert "31,50 % de la base de cotización [1]." in spanish or "31,50% de la base de cotización [1]." in spanish


def test_the_spanish_total_is_added_even_when_english_has_it():
    from ask import add_missing_total
    from rate_totals import RETA_SOURCE
    results = [(make_doc(f"{RETA_SOURCE}#0", RETA_SOURCE), 0.2)]
    answer = "## English\nRETA: 28.30% ... total 31.50% [1].\n\n## Español\nRETA: 28,30 % [1]."
    english, spanish = add_missing_total(answer, results).split("## Español")
    assert "calculated by the app" not in english
    assert "calculado por la app" in spanish


def test_retrieve_searches_a_fallback_query_once():
    calls = []

    class CountingStore:
        def similarity_search_with_score(self, query, k, **kwargs):
            calls.append(query)
            return [(make_doc("a#0", "a"), 0.2)]

    question = "What is the tarifa plana?"
    retrieve(question, [question], CountingStore())
    assert calls == [question]


# --- Answer rules from the second round of tester feedback --------------------------------

def test_us_agreements_are_left_out_of_a_uk_question():
    from ask import US_ONLY_PAGES, is_unasked_us_page
    us_page = Document(page_content="Convenio", metadata={"source_id": next(iter(US_ONLY_PAGES))})
    other = Document(page_content="Lista", metadata={"source_id": "tax-convenios-doble-imposicion-paises"})
    assert is_unasked_us_page(us_page, "I work for a UK company. Is my salary taxed twice?")
    assert is_unasked_us_page(us_page, "My employer is moving us to Madrid")  # "us" isn't the US
    assert not is_unasked_us_page(us_page, "I work for a US company. Is my salary taxed twice?")
    assert not is_unasked_us_page(us_page, "Trabajo para una empresa de Estados Unidos")
    assert not is_unasked_us_page(other, "I work for a UK company.")


def test_retrieve_drops_us_pages_for_another_country():
    from ask import US_ONLY_PAGES
    us = make_doc("tax-convenio-doble-imposicion-estados-unidos#3", "tax-convenio-doble-imposicion-estados-unidos")
    assert us.metadata["source_id"] in US_ONLY_PAGES
    keep = make_doc("tax-convenios-doble-imposicion-paises#0", "tax-convenios-doble-imposicion-paises")
    store = AnyQueryStore([(us, 0.2), (keep, 0.3)])
    found = [doc.metadata["source_id"] for doc, _ in retrieve("UK company, taxed twice?", ["convenio Reino Unido"], store)]
    assert "tax-convenio-doble-imposicion-estados-unidos" not in found and "tax-convenios-doble-imposicion-paises" in found


def test_unfilled_placeholder_queries_are_dropped():
    assert parse_queries("tax: convenio España <país> rentas\ntax: modelo 130") == ["tax: modelo 130"]


def test_the_treaty_salary_rule_is_not_added_to_a_social_security_question():
    from ask import TREATY_SOURCE, add_treaty_salary_rule
    article = Document(page_content="Artículo 16 ... por razón de un empleo ...",
                       metadata={"chunk_id": f"{TREATY_SOURCE}#40", "source_id": TREATY_SOURCE})
    answer = "## English\nRégimen General [1].\n\n## Español\nRégimen General [1]."
    question = "I'm an employee of a US company on the digital nomad visa in Valencia. What Social Security would I pay?"
    assert add_treaty_salary_rule(question, answer, [(article, 0.3)]) == answer
    taxes = "As an employee of a US company, what taxes and Social Security would I pay?"
    assert "taxed only in Spain" in add_treaty_salary_rule(taxes, answer, [(article, 0.3)])


def test_a_basque_or_navarra_income_tax_answer_gets_the_foral_note():
    from ask import FORAL_NOTE, add_foral_note, asks_income_tax, lives_in_foral_region
    state = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"
    for question in ["What income tax rates will I pay in Bilbao?", "I'm moving to Pamplona. What taxes do I pay?"]:
        assert lives_in_foral_region(question, [state]) and asks_income_tax(question, [state])
    assert not lives_in_foral_region("What income tax rates will I pay in Madrid?", [state])
    english, spanish = add_foral_note("## English\nX [1].\n\n## Español\nX [1].").split("## Español")
    assert FORAL_NOTE[0] in english and FORAL_NOTE[1] in spanish


def test_answer_question_adds_the_foral_note_and_no_city_question():
    from ask import CITY_QUESTION, FORAL_NOTE
    state = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"
    llm = ScriptedLLM([state, "## English\nState scale [1].\n\n## Español\nEscala estatal [1]."])
    class TaxStore(AnyQueryStore):
        def similarity_search_with_score(self, query, k, **kwargs):  # accepts the "tax:" filter
            return super().similarity_search_with_score(query, k)

    result = answer_question("What income tax rates will I pay in Bilbao?", TaxStore([(make_doc("a#0"), 0.2)]), llm)
    assert FORAL_NOTE[0] in result.answer and CITY_QUESTION[0] not in result.answer


def test_system_prompt_rules_from_the_second_round():
    from ask import REWRITE_PROMPT, SYSTEM_PROMPT
    assert "never apply the Spain–US agreement, the Spain–US treaty or the US saving clause" in SYSTEM_PROMPT
    assert 'open with "It depends" or "Not confirmed"' in SYSTEM_PROMPT
    assert "has been repealed (derogado)" in SYSTEM_PROMPT
    assert "give that euro amount, not only the percentage" in SYSTEM_PROMPT
    assert "tax: países con convenio para evitar la doble imposición con España" in REWRITE_PROMPT
    assert 'Use "reagrupación familiar" only for the family reunification permit' in REWRITE_PROMPT


def test_a_visa_income_question_gets_the_smi_chunk_and_euro_amounts():
    from ask import add_income_benchmarks, build_context
    from rate_totals import GENERAL_SOURCE
    visa = Document(page_content="Ingresos del 200% del salario mínimo interprofesional; 75% del SMI para el primer familiar.",
                    metadata={"chunk_id": "visa-uge-teletrabajadores-faqs#2", "source_id": "visa-uge-teletrabajadores-faqs",
                              "area": "visa", "title": "FAQ", "url": "https://example.gob.es/faq"})
    smi = Document(page_content="SALARIO MÍNIMO INTERPROFESIONAL (SMI) 2026: mensual 1.221,00 euros; anual 17.094,00 euros.",
                   metadata={"chunk_id": f"{GENERAL_SOURCE}#3", "source_id": GENERAL_SOURCE, "area": "tax",
                             "title": "Régimen General", "url": "https://example.gob.es/rg"})
    results = add_income_benchmarks([(visa, 0.2)], type("K", (), {"documents": [smi]})())
    assert [doc.metadata["source_id"] for doc, _ in results] == ["visa-uge-teletrabajadores-faqs", GENERAL_SOURCE]
    context = build_context(results)
    assert "holder alone = 200% = €2,849.00 a month" in context
    assert "holder + 1 family member = 275% = €3,917.38 a month" in context
    assert "a month. [1][2]" in context  # cites the visa page (percentages) and the SMI page (euros)
    assert "IPREM" not in context.split("Calculated by the app")[1]  # the visa page only uses the SMI
    assert "worker's share" not in context  # no employee Social Security lines for a visa question
    # Without a visa page that mentions the SMI, nothing is added.
    assert add_income_benchmarks([(smi, 0.2)], type("K", (), {"documents": [smi]})()) == [(smi, 0.2)]


def test_the_family_totals_are_there_even_when_the_holders_percentage_wasnt_found():
    # A run that only found "75%" and "25%" told a couple that €1,068 a month was enough.
    from ask import add_income_benchmarks, build_context
    from rate_totals import GENERAL_SOURCE
    visa = Document(page_content="Unidad familiar de dos miembros: 75% del SMI; 25% del SMI por cada miembro adicional.",
                    metadata={"chunk_id": "visa-faq#3", "source_id": "visa-faq", "area": "visa", "title": "FAQ", "url": "https://x.gob.es"})
    smi = Document(page_content="SALARIO MÍNIMO INTERPROFESIONAL (SMI) 2026: mensual 1.221,00 euros; anual 17.094,00 euros.",
                   metadata={"chunk_id": f"{GENERAL_SOURCE}#3", "source_id": GENERAL_SOURCE, "area": "tax", "title": "RG", "url": "https://x.gob.es/rg"})
    context = build_context(add_income_benchmarks([(visa, 0.2)], type("K", (), {"documents": [smi]})()))
    assert "holder alone = 200% = €2,849.00 a month; holder + 1 family member = 275% = €3,917.38 a month" in context


def test_a_non_lucrative_family_of_four_is_4200_a_month():
    from rate_totals import GENERAL_SOURCE, MANUAL_DIR, income_lines
    text = (MANUAL_DIR / f"{GENERAL_SOURCE}.txt").read_text(encoding="utf-8")
    lines = income_lines(text, {"IPREM": [400, 100]})
    assert any("holder + 3 family members = 700% = €4,200.00 a month" in line for line in lines)
    assert not any("SMI" in line for line in lines)


@pytest.mark.parametrize("english", [
    "Not in these sources: they don't cover Spanish citizenship.",
    "**Not covered by the official sources** here.",
])
def test_not_in_these_sources_counts_as_a_decline(english):
    assert model_said_dont_know(f"## English\n{english}\n\n## Español\nNo.")


def test_not_confirmed_is_still_an_answer():
    assert not model_said_dont_know("## English\nNot confirmed for 2026: the €80 fee is for 2023-2025 [1].\n\n## Español\nNo.")


def test_the_yes_no_rule_keeps_i_dont_know_for_uncovered_questions():
    from ask import SYSTEM_PROMPT
    assert 'never with "Not confirmed" or "Not in these sources"' in SYSTEM_PROMPT


def test_a_bilbao_answer_gets_no_state_or_beckham_scales():
    from ask import FORAL_NOTE
    state_doc = make_doc("tax-irpf-escala-general-estatal#0", "tax-irpf-escala-general-estatal")
    beckham = make_doc("tax-beckham-escalas#0", "tax-beckham-escalas")
    residence = make_doc("tax-residencia-fiscal-persona-fisica#0", "tax-residencia-fiscal-persona-fisica")
    state = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"
    seen = []

    class Recorder(ScriptedLLM):
        def invoke(self, messages):
            seen.append(messages[-1].content)
            return super().invoke(messages)

    class TaxStore(AnyQueryStore):
        def similarity_search_with_score(self, query, k, **kwargs):
            return super().similarity_search_with_score(query, k)

    llm = Recorder([state, "## English\nResidence [1].\n\n## Español\nResidencia [1]."])
    result = answer_question("What income tax rates will I pay in Bilbao?", TaxStore([(state_doc, 0.2), (beckham, 0.25), (residence, 0.3)]), llm)
    assert [doc.metadata["source_id"] for doc, _ in result.results] == ["tax-residencia-fiscal-persona-fisica"]
    assert "escala-general" not in seen[-1] and FORAL_NOTE[0] in result.answer


def test_a_bilbao_answer_with_only_scales_is_just_the_note():
    from ask import FORAL_NOTE
    state_doc = make_doc("tax-irpf-escala-general-estatal#0", "tax-irpf-escala-general-estatal")
    state = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"

    class TaxStore(AnyQueryStore):
        def similarity_search_with_score(self, query, k, **kwargs):
            return super().similarity_search_with_score(query, k)

    llm = ScriptedLLM([state])  # no answer call: nothing left to answer from
    result = answer_question("What income tax rates will I pay in Pamplona?", TaxStore([(state_doc, 0.2)]), llm)
    assert result.answer == f"## English\n{FORAL_NOTE[0]}\n\n## Español\n{FORAL_NOTE[1]}"
    assert result.status == ANSWERED and len(llm.calls) == 1


# --- Search additions from the second round of tester feedback ----------------------------

STATE_SCALE = "tax: escala general estatal del IRPF tipos por tramos de base liquidable"


@pytest.mark.parametrize("question, region", [
    ("My UK employer is moving us to Madrid on the digital nomad visa. What taxes do I pay?", "Comunidad de Madrid"),
    ("I'll live in Valencia. What income tax?", "Comunitat Valenciana"),
    ("Taxes as a freelancer in Barcelona?", "Cataluña"),
    ("Moving to Castilla y León, what tax rates?", "Castilla y León"),
])
def test_a_named_city_gets_its_regional_scale_searched(question, region):
    from ask import add_regional_scale
    assert add_regional_scale(question, [STATE_SCALE]) == [STATE_SCALE, f"tax: escala autonómica del IRPF de {region}"]


def test_a_regional_scale_also_gets_the_state_scale():
    from ask import add_regional_scale, region_unknown
    regional = "tax: escala autonómica del IRPF de Comunitat Valenciana"
    queries = add_regional_scale("What taxes on the digital nomad visa if I live in Valencia?", [regional])
    assert queries == [regional, STATE_SCALE]
    assert not region_unknown(queries)


def test_no_regional_scale_without_a_named_place():
    from ask import add_regional_scale
    assert add_regional_scale("What income tax do I pay?", [STATE_SCALE]) == [STATE_SCALE]
    assert add_regional_scale("What is the tarifa plana in Madrid?", ["tax: tarifa plana"]) == ["tax: tarifa plana"]


def test_another_country_gets_the_treaty_list_searched():
    from ask import TREATY_LIST, add_treaty_list_query
    question = "I work remotely from Spain as an employee of a UK company. Is my salary taxed twice?"
    # With the Spanish country name, so search finds the part of the list that names it.
    assert add_treaty_list_query(question, ["tax: convenio Reino Unido"]) == ["tax: convenio Reino Unido", f"{TREATY_LIST} Reino Unido"]
    assert add_treaty_list_query("My German employer, taxed twice?", ["q"]) == ["q", f"{TREATY_LIST} Alemania"]
    assert add_treaty_list_query("I work for a US company. Taxed twice?", ["q"]) == ["q"]
    assert add_treaty_list_query("Can I answer in English?", ["q"]) == ["q"]


def test_an_employee_asking_about_social_security_gets_the_general_regime():
    from ask import GENERAL_REGIME, add_general_regime
    question = "I'm an employee of a US company on the digital nomad visa in Valencia. What Social Security would I pay?"
    assert add_general_regime(question, ["q"]) == ["q", GENERAL_REGIME]
    assert add_general_regime("I'm self-employed. What Social Security do I pay?", ["q"]) == ["q"]
    assert add_general_regime("I'm an employee. What income tax?", ["q"]) == ["q"]


def test_a_basque_or_navarra_tax_question_searches_its_own_agreement():
    from ask import FORAL_SEARCH, add_regional_scale
    assert add_regional_scale("What income tax will I pay in Bilbao?", [STATE_SCALE]) == [STATE_SCALE, FORAL_SEARCH["pais vasco"]]
    assert add_regional_scale("Taxes in Pamplona?", ["q"]) == ["q", FORAL_SEARCH["navarra"]]
    assert add_regional_scale("Visa requirements in Bilbao?", ["requisitos"]) == ["requisitos"]


def test_prompts_from_finishing_the_fix_list():
    from ask import REWRITE_PROMPT, SYSTEM_PROMPT
    assert 'so open with "Not necessarily"' in SYSTEM_PROMPT
    assert "spouse (not legally separated) and dependent minor children" in SYSTEM_PROMPT
    assert "golden visa / investor visa -> autorización de residencia para inversores Ley 14/2013 derogación" in REWRITE_PROMPT
    assert 'an article shown as "(Sin contenido)" or "(Derogado)" from a date has been repealed' in SYSTEM_PROMPT


def test_the_basque_and_navarra_pages_are_only_for_people_who_live_there():
    from ask import is_unasked_foral_page
    page = Document(page_content="Artículo 6", metadata={"source_id": "tax-concierto-economico-pais-vasco-irpf"})
    assert is_unasked_foral_page(page, "What inheritance tax do I pay in Spain?")
    assert not is_unasked_foral_page(page, "What income tax do I pay in Bilbao?")
    assert not is_unasked_foral_page(make_doc("x#0", "tax-irpf-escala-general-estatal"), "Inheritance tax?")


@pytest.mark.parametrize("question", [
    "I'm self employed with US clients", "I am a self‑employed worker", "Self employment taxes for a US citizen",
])
def test_self_employed_without_a_plain_hyphen_is_not_an_employee(question):
    from ask import EMPLOYEE_WORDS, SELF_EMPLOYED_WORDS
    assert not EMPLOYEE_WORDS.search(question)
    assert SELF_EMPLOYED_WORDS.search(question)


def test_a_region_is_not_a_self_employed_person():
    from ask import SELF_EMPLOYED_WORDS
    assert not SELF_EMPLOYED_WORDS.search("Which comunidad autónoma taxes my salary least?")
    assert SELF_EMPLOYED_WORDS.search("Taxes for an autónomo")


def test_a_comparison_with_self_employment_gets_no_employee_salary_paragraph():
    from ask import TREATY_SOURCE, add_treaty_salary_rule
    article = Document(page_content="por razón de un empleo, sólo pueden someterse a imposición en ese Estado",
                       metadata={"chunk_id": f"{TREATY_SOURCE}#40", "source_id": TREATY_SOURCE})
    answer = "## English\nIt depends [1].\n\n## Español\nDepende [1]."
    question = "Taxes as an employee of a US company or as a self-employed freelancer?"
    assert add_treaty_salary_rule(question, answer, [(article, 0.3)]) == answer


def treaty_chunk(number, text):
    from ask import TREATY_LIST_SOURCE
    return Document(page_content=f"Países con convenio\n\n{text}",
                    metadata={"chunk_id": f"{TREATY_LIST_SOURCE}#{number}", "source_id": TREATY_LIST_SOURCE,
                              "title": "Países con convenio"})


def test_a_uk_employee_always_gets_the_uk_row_of_the_treaty_list():
    from ask import add_treaty_country
    a_to_d = treaty_chunk(0, "Alemania | 03-02-2011 | 30-07-2012\nDinamarca | 03-07-1972 | 28-01-1974")
    footnote = treaty_chunk(9, "(24) El convenio con Reino Unido se aplica desde el 12-06-2014.")
    uk = treaty_chunk(6, "Portugal | 26-10-1993 | 07-11-1995\nReino Unido (nuevo) | 14-03-2013 | 15-05-2014")
    index = type("K", (), {"documents": [a_to_d, footnote, uk]})()
    question = "I work remotely from Spain as an employee of a UK company. Is my salary taxed twice?"
    assert add_treaty_country(question, [(a_to_d, 0.3)], index) == [(a_to_d, 0.3), (uk, None)]
    assert add_treaty_country(question, [(uk, 0.3)], index) == [(uk, 0.3)]  # already there
    assert add_treaty_country("I work for a US company. Taxed twice?", [(a_to_d, 0.3)], index) == [(a_to_d, 0.3)]
    assert add_treaty_country(question, [(a_to_d, 0.3)], None) == [(a_to_d, 0.3)]


def test_a_treaty_that_ended_comes_with_its_footnote():
    from ask import add_treaty_country
    row = treaty_chunk(0, "Dinamarca (15) | 03-07-1972 | 28-01-1974")
    note = treaty_chunk(9, "(15) Este Convenio ha sido denunciado por Nota Verbal de la Embajada de Dinamarca.")
    index = type("K", (), {"documents": [row, note]})()
    assert add_treaty_country("I work for a company in Denmark. Taxed twice?", [], index) == [(row, None), (note, None)]


def test_the_section_on_top_of_a_chunk_is_not_part_of_its_text():
    from ask import chunk_text
    doc = Document(page_content="Page — Plazos\n\nsólo hasta el día 20", metadata={"title": "Page", "section": "Plazos"})
    assert chunk_text(doc) == "sólo hasta el día 20"


def test_a_modelo_130_answer_also_gets_the_modelo_131_rule():
    from ask import add_sibling_sections
    from split_into_chunks import source_sections
    page = "tax-autonomos-pagos-fraccionados-130"
    direct, objective, both = source_sections()[page].values()

    def part(number, section):
        return Document(page_content="x", metadata={"chunk_id": f"{page}#{number}", "source_id": page, "section": section})
    chunks = [part(0, direct), part(2, direct), part(4, objective), part(5, both), part(6, both)]
    index = type("K", (), {"documents": chunks})()
    added = add_sibling_sections([(chunks[1], 0.2)], index)
    assert [doc.metadata["chunk_id"][-1] for doc, _d in added] == ["2", "4", "5"]
    other = [(make_doc("other#0", "x"), 0.2)]
    assert add_sibling_sections(other, index) == other  # the page wasn't found: nothing to complete
    assert add_sibling_sections([(chunks[1], 0.2)], None) == [(chunks[1], 0.2)]


def test_the_prompt_asks_for_what_is_subtracted_from_a_payment():
    from ask import SYSTEM_PROMPT
    assert "instalments already paid in earlier quarters" in SYSTEM_PROMPT


# --- the digital nomad requirements answer ----------------------------------------------

def test_a_missing_spanish_half_is_translated_from_the_english_one():
    llm = ScriptedLLM(["requisitos teletrabajo", "## English\nYou need 200% of the SMI [1].", "Necesitas el 200% del SMI [1]."])
    result = answer_question("Digital nomad visa?", AnyQueryStore([(make_doc("a#0"), 0.2)]), llm)
    assert result.answer == "## English\nYou need 200% of the SMI (the Spanish minimum wage) [1].\n\n## Español\nNecesitas el 200% del SMI [1]."
    assert llm.calls[2][1].content == "You need 200% of the SMI [1]."  # only the English text is sent, not the sources


def test_a_complete_answer_is_not_translated_again():
    from ask import add_missing_spanish
    answer = "## English\nYes [1].\n\n## Español\nSí [1]."
    assert add_missing_spanish(answer, FailingLLM()) == answer


@pytest.mark.parametrize("raw", ["Yes [1].", "## English\nYes [1].\n\n## Español\n"])
def test_a_missing_or_empty_spanish_part_gets_one_heading(raw):
    from ask import add_missing_spanish
    answer = add_missing_spanish(raw, ScriptedLLM(["## Español\nSí [1]."]))
    assert answer == "## English\nYes [1].\n\n## Español\nSí [1]."


def test_the_english_answer_survives_a_failed_translation():
    from openai import OpenAIError
    from ask import add_missing_spanish

    class DownLLM:
        def invoke(self, messages):
            raise OpenAIError("down")

    assert add_missing_spanish("## English\nYes [1].", DownLLM()) == "## English\nYes [1]."


def nomad_income_results():
    from rate_totals import GENERAL_SOURCE
    visa = Document(page_content="el 200% del SMI. Unidades familiares de dos personas: al menos el 75% del SMI.",
                    metadata={"source_id": "visa-uge-teletrabajadores-faqs", "area": "visa"})
    smi = Document(page_content="(SMI) 2026", metadata={"source_id": GENERAL_SOURCE, "area": "tax", "added_for": "income"})
    return [(visa, 0.2), (smi, None)]


def test_a_couple_never_seems_to_need_only_75_percent():
    from ask import add_missing_family_income
    answer = ("## English\n- Holder: 200% of the SMI [1]\n- Holder + 1 family member = 75% of the SMI [1]\n\n"
              "## Español\n- Titular: 200 % del SMI [1]\n- Dos personas: 75 % del SMI [1]")
    english, spanish = add_missing_family_income(answer, nomad_income_results()).split("\n\n## Español\n")
    assert english.endswith("need 275% of the SMI, €3,917.38 a month [1][2].")
    assert spanish.endswith("necesitan el 275% del SMI, 3.917,38 € al mes [1][2].")


@pytest.mark.parametrize("text", [
    "A couple needs €3,917 a month: 75% of the SMI is added [1].",
    "Una pareja necesita 3.917,38 € al mes: se suma el 75 % del SMI [1].",
    "A couple needs 275% of the SMI (200% + 75%) [1].",
    "You need 200% of the SMI [1].",  # no family mentioned
])
def test_the_couple_total_is_not_repeated(text):
    from ask import add_missing_family_income
    assert add_missing_family_income(text, nomad_income_results()) == text


def test_another_permits_answer_gets_no_digital_nomad_total():
    from ask import add_missing_family_income
    results = nomad_income_results()
    results[0][0].metadata["source_id"] = "visa-hoja-31-arraigo-familiar"
    text = "At least 75% of the SMI [1]."
    assert add_missing_family_income(text, results) == text


def test_system_prompt_gives_both_digital_nomad_routes_and_adds_up_family_income():
    from ask import SYSTEM_PROMPT
    assert "Never write that they must be outside Spain to apply" in SYSTEM_PROMPT
    assert "added on top of the holder's 200%" in SYSTEM_PROMPT
    assert "never write that the applicant needs a year with it" in SYSTEM_PROMPT


def nomad_requirement_docs():
    from ask import NOMAD_REQUIREMENTS
    return [Document(page_content=f"... {words} ...", metadata={"chunk_id": f"{source_id}#{i}", "source_id": source_id})
            for i, (source_id, words) in enumerate(NOMAD_REQUIREMENTS)]


@pytest.mark.parametrize("question", [
    "What are the requirements for the digital nomad visa?",
    "How do I apply for the digital nomad visa?",
    "Do I qualify for the digital nomad visa?",
])
def test_a_nomad_requirements_question_gets_every_requirement_passage(question):
    from ask import add_nomad_requirements
    docs = nomad_requirement_docs()
    found = [(docs[0], 0.2)]  # search already picked this one
    results = add_nomad_requirements(question, found, type("K", (), {"documents": docs})())
    assert results == [(docs[0], 0.2), *((doc, None) for doc in docs[1:])]


def test_overlapping_requirement_passages_are_added_once():
    from ask import NOMAD_REQUIREMENTS, add_nomad_requirements
    faqs, words = NOMAD_REQUIREMENTS[0]
    first, second = (Document(page_content=words, metadata={"chunk_id": f"{faqs}#{n}", "source_id": faqs}) for n in (6, 7))
    index = type("K", (), {"documents": [first, second]})()
    question = "Digital nomad visa requirements?"
    assert add_nomad_requirements(question, [], index) == [(first, None)]
    assert add_nomad_requirements(question, [(second, 0.3)], index) == [(second, 0.3)]


@pytest.mark.parametrize("question", [
    "What are the requirements for the non-lucrative visa?",
    "What taxes do I pay on the digital nomad visa?",
])
def test_other_questions_get_no_nomad_requirement_passages(question):
    from ask import add_nomad_requirements
    assert add_nomad_requirements(question, [], type("K", (), {"documents": nomad_requirement_docs()})()) == []


def test_the_requirement_passages_are_in_the_saved_pages():
    """If the FAQ or the law is reworded, this says which passage to update. Needs the downloaded pages."""
    from ask import CHUNKS_FILE, NOMAD_REQUIREMENTS, get_keyword_index
    if not CHUNKS_FILE.exists():
        pytest.skip("no data/chunks/chunks.jsonl here (it isn't in git)")
    documents = get_keyword_index().documents
    missing = [words for source_id, words in NOMAD_REQUIREMENTS
               if not any(doc.metadata["source_id"] == source_id and words in doc.page_content for doc in documents)]
    assert missing == []
