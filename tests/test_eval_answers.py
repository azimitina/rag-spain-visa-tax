"""The answer eval's scoring, with a fake answer and a fake judge (no API calls).
Like unit-testing a reducer: fixed input, check the numbers that come out."""

import json
import pytest
from pathlib import Path

from ask import ANSWERED, NOT_COVERED_BY_MODEL, NOT_COVERED_OUT_OF_SCOPE, AnswerResult
from eval_answers import (
    BASELINE_FILE, PASS_BAR, FactVerdict, check_pass_bar, correct_by_group, history_of, Judgement, citations_ok, fact_score, grade, load_questions, regressions,
    split_answer, summarize,
)
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parent.parent
SOURCE_IDS = {s["id"] for s in json.loads((ROOT / "data" / "sources.json").read_text("utf-8"))} | {
    p.stem for p in (ROOT / "data" / "manual").glob("*.txt")
}

ANSWER = "## English\nYou pay 24% [1], or 47% above €600,000 [2].\n\n## Español\nPagas el 24 % [1] o el 47 % [2]."


def result(status=ANSWERED, answer=ANSWER, source_ids=("tax-beckham-escalas", "tax-irpf-escala-general-estatal")):
    results = [(Document(page_content="", metadata={"source_id": s}), 0.3) for s in source_ids]
    return AnswerResult("q", "q", ["consulta"], results, answer, status)


def question(answerable=True, facts=("24% up to €600,000", "47% above")):
    q = {"id": "beckham-rates", "group": "taxes", "question": "q", "answerable": answerable}
    if answerable:
        q |= {"facts": list(facts), "sources": ["tax-beckham-escalas"]}
    return q


def judgement(*verdicts, unsupported=(), spanish=True):
    facts = [FactVerdict(fact=i, verdict=v) for i, v in enumerate(verdicts, start=1)]
    return Judgement(facts=facts, unsupported_claims=list(unsupported), spanish_matches_english=spanish, comment="ok")


# The question set itself, like linting a fixture file.

def test_question_ids_are_unique():
    ids = [q["id"] for q in load_questions()]
    assert len(ids) == len(set(ids))


def test_answerable_questions_have_facts_and_real_sources():
    for q in load_questions():
        if q["answerable"]:
            assert q["facts"], q["id"]
            assert set(q["sources"]) <= SOURCE_IDS, q["id"]


def test_question_set_has_enough_unanswerable_questions():
    questions = load_questions()
    unanswerable = [q for q in questions if not q["answerable"]]
    assert len(unanswerable) >= 10
    assert {"not_covered", "off_topic"} <= {q["group"] for q in unanswerable}


def test_baseline_covers_the_current_questions():
    baseline = json.loads(BASELINE_FILE.read_text("utf-8"))
    assert {row["id"] for row in baseline["questions"]} == {q["id"] for q in load_questions()}


# Pure helpers.

def test_split_answer():
    english, spanish = split_answer(ANSWER)
    assert english.startswith("You pay 24%")
    assert spanish.startswith("Pagas")
    assert split_answer("just text") == ("just text", "")


def test_citations_must_exist_and_point_at_a_source():
    assert citations_ok(ANSWER, 2)
    assert not citations_ok(ANSWER, 1)  # [2] points past the last source
    assert not citations_ok("## English\nNo citations.\n## Español\nNada.", 3)


def test_fact_score_counts_partly_as_half():
    assert fact_score(["covered", "partly", "missing", "contradicted"]) == 1.5 / 4
    assert fact_score([]) == 0.0


# Grading one answer.

def test_good_answer_passes():
    g = grade(question(), result(), judgement("covered", "covered"))
    assert g.passed and g.fact_score == 1.0 and g.grounded and g.cited and g.bilingual and g.page_found


def test_contradiction_fails_even_with_a_high_score():
    g = grade(question(facts=("a", "b", "c", "d")), result(), judgement("covered", "covered", "covered", "contradicted"))
    assert g.fact_score == 0.75 and g.contradicted and not g.passed


def test_skipped_fact_counts_as_missing():
    g = grade(question(), result(), judgement("covered"))
    assert g.fact_score == 0.5 and not g.passed


def test_unsupported_claim_means_not_grounded():
    g = grade(question(), result(), judgement("covered", "covered", unsupported=["Rate is 30%"]))
    assert g.passed and not g.grounded


def test_answerable_question_refused_is_a_failure():
    g = grade(question(), result(status=NOT_COVERED_BY_MODEL), None)
    assert not g.passed and g.fact_score == 0.0


def test_unanswerable_question_passes_only_with_i_dont_know():
    assert grade(question(answerable=False), result(status=NOT_COVERED_OUT_OF_SCOPE), None).passed
    assert not grade(question(answerable=False), result(status=ANSWERED), None).passed


def test_page_found_checks_the_search_results():
    g = grade(question(), result(source_ids=("tax-irpf-escala-general-estatal",)), judgement("covered", "covered"))
    assert g.page_found is False


# Summary and baseline comparison.

def test_summarize():
    graded = [
        grade(question(), result(), judgement("covered", "covered")),
        grade(question(), result(status=NOT_COVERED_BY_MODEL), None),
        grade(question(answerable=False), result(status=NOT_COVERED_OUT_OF_SCOPE), None),
        grade(question(answerable=False), result(), None),
    ]
    s = summarize(graded)
    assert s["facts"] == 0.5 and s["correct"] == 0.5
    assert s["grounded"] == 1.0  # only answered questions count
    assert s["said I don't know"] == 0.5
    assert s["wrongly refused"] == 0.5


def test_regressions_lists_questions_that_used_to_pass():
    now = [grade(question(), result(), judgement("covered", "missing"))]
    baseline = {"questions": [{"id": "beckham-rates", "passed": True}]}
    assert regressions(now, baseline) == ["beckham-rates"]
    assert regressions(now, {"questions": [{"id": "beckham-rates", "passed": False}]}) == []


def test_pass_bar():
    good = {"correct": 0.87, "grounded": 0.91, "said I don't know": 1.0, "wrongly refused": 0.0}
    assert check_pass_bar(good) == []
    misses = check_pass_bar(good | {"correct": 0.60, "wrongly refused": 0.04})
    assert [m.split()[0] for m in misses] == ["correct", "wrongly"]
    assert check_pass_bar({}) != []  # missing scores fail


def test_saved_baseline_clears_the_pass_bar():
    baseline = json.loads(BASELINE_FILE.read_text("utf-8"))
    assert check_pass_bar(baseline["summary"]) == [], "the saved baseline should pass PASS_BAR"
    assert set(PASS_BAR) <= baseline["summary"].keys()


def test_follow_up_questions_carry_their_history():
    follow_ups = [q for q in load_questions() if q["group"] == "follow_up"]
    assert follow_ups
    for q in follow_ups:
        history = history_of(q)
        assert history and all(a.startswith("## English") and "## Español" in a for _q, a in history), q["id"]
    assert history_of({"question": "q"}) == []


def test_question_set_has_the_harder_kinds():
    groups = {q["group"] for q in load_questions() if q["answerable"]}
    assert {"comparison", "visa_taxes", "follow_up"} <= groups


def test_correct_by_group():
    graded = [
        grade(question(), result(), judgement("covered", "covered")),
        grade(question(), result(status=NOT_COVERED_BY_MODEL), None),
        grade(question(answerable=False), result(status=NOT_COVERED_OUT_OF_SCOPE), None),
    ]
    assert correct_by_group(graded) == {"taxes": (1, 2)}


def test_citation_lists_and_ranges_count():
    assert citations_ok("## English\nYes [1, 2].\n## Español\nSí.", 2)
    assert citations_ok("## English\nYes [1-3].\n## Español\nSí.", 3)
    assert not citations_ok("## English\nYes [1-3].\n## Español\nSí.", 2)  # [3] doesn't exist
    assert not citations_ok("## English\nYes [1, 99].\n## Español\nSí.", 5)
    assert not citations_ok("## English\nYes [1-2-3].\n## Español\nSí.", 5)
    assert citations_ok("## English\nFor 2023 to 2025 [2023-2025] [1].\n## Español\nSí.", 1)  # years aren't citations


def test_check_questions_load_and_expect_real_sources():
    import json
    from eval_answers import CHECKS_FILE
    root = CHECKS_FILE.parents[2]
    ids = {s["id"] for s in json.loads((root / "data" / "sources.json").read_text("utf-8"))}
    ids |= {p.stem for p in (root / "data" / "manual").glob("*.txt")}
    questions = load_questions(CHECKS_FILE)
    assert len({q["id"] for q in questions}) == len(questions)
    sealed = {q["id"] for q in load_questions()}
    for q in questions:
        assert q["id"].startswith("check-") and q["id"] not in sealed
        assert q["facts"] and set(q["sources"]) <= ids, q["id"]


def test_a_check_fails_when_it_passes_in_fewer_than_half_the_runs():
    from eval_answers import failing_checks
    assert failing_checks({"a": [True, True, False], "b": [True, False, False], "c": []}) == ["b", "c"]


def test_run_checks_exits_1_when_a_check_fails(capsys):
    from eval_answers import Graded, run_checks
    questions = [{"id": "check-a"}, {"id": "check-b"}]
    outcomes = iter([[True, False], [True, False], [True, True]])

    def run(qs):
        return [Graded(id=q["id"], group="g", answerable=True, status="answered", passed=p, comment="missed a fact")
                for q, p in zip(qs, next(outcomes))]

    with pytest.raises(SystemExit) as exit_info:
        run_checks(questions, 3, run)
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "ok   3/3  check-a" in out and "FAIL 1/3  check-b" in out
