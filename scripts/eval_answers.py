"""
Test the whole app, answers included: are the answers right, backed by the sources, and
does the app say "I don't know" when the sources can't answer?

eval_retrieval.py checks search only ("did the right page come back?"). This script runs
the real answer_question() and has a second, cheap model grade each answer, like a
teacher marking an exam against an answer key. That second model is the "LLM judge".

Frontend analogy: eval_retrieval.py is a test that the API returns the right data; this
one is an end-to-end test that the rendered page shows the right thing. And because text
can't be compared with ===, the judge plays the role of a snapshot reviewer that knows
what "equivalent" means.

The questions live in data/eval/answer_questions.json:
  answerable   each lists 1-4 facts a good answer must contain, written from the official
               page. The judge marks each fact covered, partly, missing or contradicted.
               Besides one-topic questions there are harder ones: comparisons of permits,
               taxes for a given visa, and follow-ups ("what about taxes?") that come with
               the earlier turns of the conversation in "history".
  unanswerable on-topic questions the pages don't cover (inheritance tax, citizenship...)
               and off-topic ones (a paella recipe). The app must say "I don't know".
               This is checked from the answer's status, no judge needed.

Scores (higher is better, except "wrongly refused"):
  facts            share of expected facts in the answers (partly counts half)
  correct          share of answers with at least 75% of the facts and no contradiction
  grounded         share of answers where every factual claim is backed by the sources the
                   model was given (no made-up numbers or rules: "hallucination" check)
  cited            share of answers with [n] citations that point at a real source
  bilingual        share of answers with both an English and a matching Spanish part
  page found       share of questions where search returned the page the facts come from
                   (when this is low, fix search; when it's high but facts are low, fix the prompt)
  said I don't know  share of unanswerable questions that got "I don't know"
  wrongly refused  share of answerable questions that got "I don't know"

Pass or fail: a full run checks the scores against PASS_BAR (for example at least 70%
correct answers and every unanswerable question refused). It prints PASS, or FAIL with the
scores that missed, and then exits with code 1, so `python scripts/eval_answers.py && echo ok`
works like `npm test`.

Baseline: the first run is saved with --save-baseline into data/eval/answer_baseline.json
(committed). Every later run prints its scores next to the baseline and lists the
questions that got worse, so a change to search or the prompt can be judged by numbers,
like a visual regression test against approved screenshots.

Run it from the project folder (needs OPENAI_API_KEY in .env and the Chroma DB):
    python scripts/eval_answers.py                  # run all, compare with the baseline
    python scripts/eval_answers.py --save-baseline  # run all and make this the new baseline
    python scripts/eval_answers.py --only beckham-rates,tarifa-plana   # a few questions, quick check
    python scripts/eval_answers.py --top-k 20 --neighbours 0           # try search settings without editing ask.py
Known problems: data/eval/check_questions.json holds the questions testers found wrong
answers for. They are kept apart from the sealed set above, because we change the app to
fix them. Each is run several times, since answers vary, and fails if it passes in fewer
than half of the runs:
    python scripts/eval_answers.py --checks            # each check question 3 times
    python scripts/eval_answers.py --checks --runs 5 --only check-bilbao-rates
Cost: under $1 per full run with the mini models (one real answer, about the price of
asking the app, plus one judge call that reads the same sources, per question). Answers vary a little between runs, so a change of a few
points on one run is noise; compare several runs before trusting a small gain.
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import BaseModel, Field

import ask
from answer_format import split_languages
from ask import ANSWERED, DEFAULT_CHAT_MODEL, answer_question, build_context, get_chat_model, get_keyword_index
from vector_store import BUILD_HELP, explain_openai_error, get_vector_store, index_is_empty

EVAL_DIR = Path(__file__).resolve().parent.parent / "data" / "eval"
QUESTIONS_FILE = EVAL_DIR / "answer_questions.json"
BASELINE_FILE = EVAL_DIR / "answer_baseline.json"
CHECKS_FILE = EVAL_DIR / "check_questions.json"   # known problems found by testers, see --checks
LAST_RUN_FILE = EVAL_DIR / "answer_last_run.json"  # gitignored: the full answers of the latest run

# The judge is the same cheap model as the app by default, but asked to think before it
# grades (reasoning effort "medium"): without that it flagged claims as made up that were
# in the sources, in Spanish or in a table. A stronger judge (OPENAI_JUDGE_MODEL=gpt-5.4
# in .env) costs about 7x more.
DEFAULT_JUDGE_MODEL = DEFAULT_CHAT_MODEL
JUDGE_REASONING_EFFORT = "medium"

CORRECT_THRESHOLD = 0.75  # an answer is "correct" with at least this share of the facts
FACT_POINTS = {"covered": 1.0, "partly": 0.5, "missing": 0.0, "contradicted": 0.0}


# What the judge must return. with_structured_output() makes the model fill in exactly
# this shape, like a TypeScript type the response is validated against.
class FactVerdict(BaseModel):
    fact: int = Field(description="The fact's number from the list, starting at 1")
    verdict: Literal["covered", "partly", "missing", "contradicted"]


class Judgement(BaseModel):
    facts: list[FactVerdict] = Field(description="One verdict per expected fact, in order")
    unsupported_claims: list[str] = Field(
        description="Factual claims in the English answer that none of the numbered sources supports. Empty if none."
    )
    spanish_matches_english: bool = Field(description="The Spanish part says the same as the English part")
    comment: str = Field(description="One sentence on the main problem, or 'ok'")


JUDGE_PROMPT = """You grade answers from an assistant about Spanish visas and taxes. The assistant answers in English and Spanish, only from numbered official sources.

You get: the question, the expected facts (an answer key written from the official page), the numbered sources the assistant was given, and its answer.

1. For each expected fact, decide:
   - covered: the answer states it (any wording, any language; numbers must match, "€80" = "80 euros")
   - partly: the answer has part of it, or states it vaguely (for example "a percentage of the minimum wage" without the percentage)
   - missing: the answer doesn't mention it
   - contradicted: the answer says something incompatible with it (a different number, the opposite rule)
   Grade only what the fact asks; extra details in the answer don't matter here.
2. List the factual claims in the ENGLISH answer that none of the numbered sources supports: numbers, rates, dates, deadlines, conditions, rules, form numbers. Before listing a claim, look for it in EVERY source, including tables and footnotes: the sources are in Spanish and the answer translates them, so match the meaning, not the words. A claim is supported if any source says it. Sums or examples worked out from a source's own figures (for example adding the worker's rates from a table, or base x rate) are supported if the arithmetic is right. Do NOT list: explanations of Spanish terms in parentheses (the app adds some itself), the line saying what the sources don't cover, the app's closing offer to show a region's scale once the user names their city, or advice to check the official page. List a claim only when you checked and no source says it or it contradicts a source; when unsure, leave it out. Be strict about numbers.
3. Say whether the Spanish part says the same thing as the English part (same facts and numbers; wording may differ).
Reply in the requested JSON format."""


@dataclass
class Graded:
    """One question's outcome. Like one row of a test report."""
    id: str
    group: str
    answerable: bool
    status: str                     # ask.py's status: answered, out_of_scope, weak_match or model
    passed: bool                    # the one-line verdict for this question
    page_found: bool | None = None  # did search return a page the facts come from?
    fact_score: float | None = None  # 0 to 1
    contradicted: bool = False
    grounded: bool | None = None
    cited: bool | None = None
    bilingual: bool | None = None
    unsupported_claims: list[str] = field(default_factory=list)
    comment: str = ""
    answer: str = ""


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    questions = json.loads(path.read_text(encoding="utf-8"))["questions"]
    for q in questions:
        q.setdefault("answerable", True)
    return questions


split_answer = split_languages  # the English and the Spanish part, without headings


# "[1]", "[1, 2]", "[1-3]" and mixes like "[1, 3-4]": the same forms frontend/src/citations.ts links.
MAX_CITATION = 99  # as in citations.ts
CITATION = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\](?!\()")


def cited_numbers(text: str) -> list[int] | None:
    """Every citation number in text; None if a range is malformed ("[3-1]", "[1-2-3]")."""
    numbers = []
    for match in CITATION.finditer(text):
        if any(int(n) > MAX_CITATION for n in re.findall(r"\d+", match.group(1))):
            continue  # "[2023-2025]" is a period of years, not citations
        for part in match.group(1).split(","):
            ends = [int(n) for n in re.split(r"[-–]", part)]
            if len(ends) > 2 or ends[-1] < ends[0]:
                return None
            numbers += range(ends[0], ends[-1] + 1)
    return numbers


def citations_ok(answer: str, n_sources: int) -> bool:
    """At least one citation in the English part, and every number points at a source that exists."""
    english, _ = split_answer(answer)
    numbers = cited_numbers(english)
    return bool(numbers) and all(1 <= n <= n_sources for n in numbers)


def fact_score(verdicts: list[str]) -> float:
    return sum(FACT_POINTS[v] for v in verdicts) / len(verdicts) if verdicts else 0.0


def judge_answer(judge, question: dict, results, answer: str, standalone: str | None = None) -> Judgement:
    facts = "\n".join(f"{i}. {fact}" for i, fact in enumerate(question["facts"], start=1))
    asked = question["question"]
    if standalone and standalone != asked:  # a follow-up: show what it was understood as
        asked += f"\n(a follow-up in a conversation, understood as: {standalone})"
    message = (
        f"Question: {asked}\n\n"
        f"Expected facts:\n{facts}\n\n"
        f"Numbered sources the assistant was given:\n\n{build_context(results)}\n\n"
        f"Assistant's answer:\n\n{answer}"
    )
    return judge.invoke([SystemMessage(JUDGE_PROMPT), HumanMessage(message)])


def grade(question: dict, result, judgement: Judgement | None) -> Graded:
    """Turn one answer (and the judge's verdict, for answerable questions) into scores. No API calls."""
    base = dict(id=question["id"], group=question["group"], answerable=question["answerable"],
                status=result.status, answer=result.answer)
    if not question["answerable"]:
        return Graded(**base, passed=result.status != ANSWERED)
    page_found = bool(set(question["sources"]) & {doc.metadata["source_id"] for doc, _ in result.results})
    if result.status != ANSWERED or judgement is None:  # wrongly said "I don't know"
        return Graded(**base, passed=False, page_found=page_found, fact_score=0.0, comment="refused")
    # Line the verdicts up with the facts; a fact the judge skipped counts as missing.
    by_number = {v.fact: v.verdict for v in judgement.facts}
    verdicts = [by_number.get(i, "missing") for i in range(1, len(question["facts"]) + 1)]
    score = fact_score(verdicts)
    contradicted = "contradicted" in verdicts
    _english, spanish = split_answer(result.answer)
    return Graded(
        **base,
        passed=score >= CORRECT_THRESHOLD and not contradicted,
        page_found=page_found,
        fact_score=score,
        contradicted=contradicted,
        grounded=not judgement.unsupported_claims,
        cited=citations_ok(result.answer, len(result.results)),
        bilingual=bool(spanish) and judgement.spanish_matches_english,
        unsupported_claims=judgement.unsupported_claims,
        comment=judgement.comment,
    )


def share(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(graded: list[Graded]) -> dict[str, float | None]:
    """The headline numbers. Every one is a share from 0 to 1."""
    answerable = [g for g in graded if g.answerable]
    answered = [g for g in answerable if g.status == ANSWERED]
    unanswerable = [g for g in graded if not g.answerable]
    return {
        "facts": share([g.fact_score for g in answerable]),
        "correct": share([g.passed for g in answerable]),
        "grounded": share([g.grounded for g in answered]),
        "cited": share([g.cited for g in answered]),
        "bilingual": share([g.bilingual for g in answered]),
        "page found": share([g.page_found for g in answerable]),
        "said I don't know": share([g.passed for g in unanswerable]),
        "wrongly refused": share([g.status != ANSWERED for g in answerable]),
    }


def correct_by_group(graded: list[Graded]) -> dict[str, tuple[int, int]]:
    """(passed, total) per group of answerable questions, in question order."""
    groups: dict[str, list[bool]] = {}
    for g in graded:
        if g.answerable:
            groups.setdefault(g.group, []).append(g.passed)
    return {group: (sum(results), len(results)) for group, results in groups.items()}


LOWER_IS_BETTER = {"wrongly refused"}

# The bar a full run must clear, or the script exits with an error, like a test suite going red.
# It is a regression bar, not a target: it should only go red when something really got worse,
# not because of run-to-run noise (one question is about 3 points). Set from 4 runs with the
# first 35 answerable questions (correct 74-86%, grounded 91-94%, "I don't know" always right);
# the set now has 45 answerable and 11 unanswerable questions, and the saved baseline
# (82% correct, 91% grounded) still clears the bar comfortably.
PASS_BAR = {
    "correct": 0.70,            # at least 70% fully correct answers (32 of 45)
    "grounded": 0.85,           # at most 6 of 45 answers with an unsupported claim
    "said I don't know": 1.0,   # every unanswerable question refused
    "wrongly refused": 0.0,     # no real question refused
}


def check_pass_bar(summary: dict) -> list[str]:
    """The scores that miss the bar, as readable lines. Empty list = pass."""
    misses = []
    for name, bar in PASS_BAR.items():
        value = summary.get(name)
        missed = value is None or (value > bar if name in LOWER_IS_BETTER else value < bar)
        if missed:
            shown = "-" if value is None else f"{value:.0%}"
            misses.append(f"{name} {shown} (needs {'at most' if name in LOWER_IS_BETTER else 'at least'} {bar:.0%})")
    return misses


def regressions(graded: list[Graded], baseline: dict) -> list[str]:
    """Ids that passed in the baseline and fail now."""
    passed_before = {row["id"] for row in baseline.get("questions", []) if row["passed"]}
    return [g.id for g in graded if g.id in passed_before and not g.passed]


def fmt(value: float | None) -> str:
    return "   -" if value is None else f"{value:>4.0%}"


def print_report(graded: list[Graded], summary: dict, baseline: dict | None) -> None:
    print("\nPer question")
    for g in graded:
        mark = "ok  " if g.passed else "FAIL"
        if g.answerable:
            detail = f"facts {fmt(g.fact_score)}"
            if g.status != ANSWERED:
                detail += f"  said I don't know ({g.status})"
            else:
                flags = [name for name, ok in (("not grounded", g.grounded), ("no citations", g.cited),
                                               ("Spanish differs", g.bilingual)) if not ok]
                flags += ["contradicted"] if g.contradicted else []
                flags += [] if g.page_found else ["page not found by search"]
                detail += ("  " + ", ".join(flags)) if flags else ""
        else:
            detail = f"said I don't know ({g.status})" if g.passed else "ANSWERED instead of I don't know"
        print(f"  {mark} {g.group:<12} {g.id:<26} {detail}")
        for claim in g.unsupported_claims:
            print(f"         unsupported: {claim}")
        if not g.passed and g.answerable and g.comment and g.comment != "refused":
            print(f"         judge: {g.comment}")

    base = (baseline or {}).get("summary", {})
    print(f"\n{'score':<20} {'now':>5} {'baseline':>9} {'change':>7}")
    for name, value in summary.items():
        before = base.get(name)
        change = ""
        if value is not None and before is not None:
            diff = round((value - before) * 100)
            better = diff < 0 if name in LOWER_IS_BETTER else diff > 0
            change = f"{diff:+d}" + (" better" if better and diff else " worse" if diff else "")
        print(f"{name:<20} {fmt(value):>5} {fmt(before):>9} {change:>7}")
    n_answerable = sum(g.answerable for g in graded)
    print(f"({n_answerable} answerable and {len(graded) - n_answerable} unanswerable questions)")
    print("\nCorrect answers by kind of question")
    for group, (passed, total) in correct_by_group(graded).items():
        print(f"  {group:<14} {passed:>2}/{total:<2} {passed / total:>5.0%}")
    if baseline:
        worse = regressions(graded, baseline)
        print(f"\nPassed in the baseline, failing now: {', '.join(worse) if worse else 'none'}")


def history_of(question: dict) -> list[tuple[str, str]]:
    """Earlier turns of the conversation, for a follow-up question ("what about taxes?")."""
    return [(turn["question"], turn["answer"]) for turn in question.get("history", [])]


def failing_checks(runs: dict[str, list[bool]]) -> list[str]:
    """Check questions that passed in fewer than half of their runs ("2 of 3" passes, "1 of 3" fails)."""
    return [qid for qid, passes in runs.items() if sum(passes) * 2 < len(passes) or not passes]


def run_checks(questions: list[dict], runs: int, run) -> None:
    """Run each check question `runs` times, print how often it passed, and exit 1 if any fails."""
    results: dict[str, list[bool]] = {q["id"]: [] for q in questions}
    comments: dict[str, list[str]] = {q["id"]: [] for q in questions}
    for _ in range(runs):
        for g in run(questions):
            results[g.id].append(g.passed)
            if not g.passed:
                comments[g.id].append(g.comment)
    print(f"\nCheck questions ({runs} runs each):")
    for qid, passes in results.items():
        mark = "ok  " if qid not in failing_checks({qid: passes}) else "FAIL"
        print(f"  {mark} {sum(passes)}/{len(passes)}  {qid}")
        for comment in comments[qid][:1]:
            print(f"         {comment}")
    failed = failing_checks(results)
    if failed:
        print(f"\nFAIL: {len(failed)} of {len(results)} check questions: {', '.join(failed)}")
        sys.exit(1)
    print("\nPASS: every check question passed in most runs")


def run_one(question: dict, store, llm, judge, keyword_index) -> Graded:
    result = answer_question(question["question"], store, llm, history_of(question), keyword_index)
    judgement = None
    if question["answerable"] and result.status == ANSWERED:
        judgement = judge_answer(judge, question, result.results, result.answer, result.standalone)
    return grade(question, result, judgement)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade the app's answers with an LLM judge.")
    parser.add_argument("--save-baseline", action="store_true", help="save this run as the new baseline")
    parser.add_argument("--only", help="comma-separated question ids, for a quick check")
    parser.add_argument("--checks", action="store_true", help="run the known-problem questions (check_questions.json) instead")
    parser.add_argument("--runs", type=int, default=3, help="with --checks: runs per question (default 3)")
    parser.add_argument("--workers", type=int, default=4, help="questions answered at the same time")
    # Try a search setting without editing ask.py, like a feature flag for one test run.
    parser.add_argument("--top-k", type=int, help=f"chunks given to the model (ask.py: {ask.TOP_K})")
    parser.add_argument("--search-k", type=int, help=f"results per single search (ask.py: {ask.SEARCH_K})")
    parser.add_argument("--keyword-weight", type=float, help=f"keyword weight in the merge (ask.py: {ask.KEYWORD_WEIGHT})")
    parser.add_argument("--neighbours", type=int, help=f"add the next chunk after this many best chunks (ask.py: {ask.NEIGHBOUR_CHUNKS})")
    args = parser.parse_args()

    if args.save_baseline and (args.top_k or args.search_k or args.keyword_weight is not None or args.neighbours is not None):
        sys.exit("--save-baseline saves what ask.py does: change the setting in ask.py instead of using a flag.")
    for flag, name in (("top_k", "TOP_K"), ("search_k", "SEARCH_K"), ("keyword_weight", "KEYWORD_WEIGHT"),
                       ("neighbours", "NEIGHBOUR_CHUNKS")):
        if getattr(args, flag) is not None:
            setattr(ask, name, getattr(args, flag))  # retrieve() reads these at call time
            print(f"Trying {name} = {getattr(args, flag)}")

    if args.checks and args.save_baseline:
        sys.exit("--save-baseline is for the main set: leave out --checks.")
    questions = load_questions(CHECKS_FILE if args.checks else QUESTIONS_FILE)
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in wanted]
        if args.save_baseline:
            sys.exit("--save-baseline needs the full set (leave out --only).")

    try:
        store = get_vector_store()
        if index_is_empty(store):
            sys.exit(BUILD_HELP)
        llm = get_chat_model()
        judge_model = os.environ.get("OPENAI_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
        judge = ChatOpenAI(model=judge_model, reasoning_effort=JUDGE_REASONING_EFFORT, timeout=ask.OPENAI_TIMEOUT, max_retries=2).with_structured_output(Judgement)
        keyword_index = get_keyword_index()
        print(f"Answering {len(questions)} questions with {llm.model_name}, judged by {judge_model}...")
        def run(qs: list[dict]) -> list[Graded]:
            # Several questions at once, like Promise.all with a concurrency limit.
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                return list(pool.map(lambda q: run_one(q, store, llm, judge, keyword_index), qs))

        if args.checks:
            run_checks(questions, args.runs, run)
            return
        graded = run(questions)
    except OpenAIError as error:
        sys.exit(explain_openai_error(error))

    summary = summarize(graded)
    # A subset can't be compared with the full baseline's scores.
    compare = not args.save_baseline and not args.only and BASELINE_FILE.exists()
    baseline = json.loads(BASELINE_FILE.read_text("utf-8")) if compare else None
    print_report(graded, summary, baseline)

    run = {"model": llm.model_name, "judge": judge_model, "summary": summary,
           "questions": [asdict(g) for g in graded]}
    LAST_RUN_FILE.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFull answers saved to data/eval/answer_last_run.json")
    if args.save_baseline:
        # The baseline keeps scores and verdicts but not the long answers, so its diff stays readable.
        rows = [{k: v for k, v in asdict(g).items() if k != "answer"} for g in graded]
        BASELINE_FILE.write_text(json.dumps({**run, "questions": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved as the new baseline: {BASELINE_FILE.name}")

    if args.only:
        return  # a few questions can't pass or fail the whole bar
    misses = check_pass_bar(summary)
    if misses:
        print("\nFAIL: below the bar for " + "; ".join(misses))
        sys.exit(1)  # non-zero exit code, so a script or CI job sees the failure
    print("\nPASS: every score clears the bar (see PASS_BAR in eval_answers.py)")


if __name__ == "__main__":
    main()
