"""Checks on the data files, like linting a config: sources.json is valid, and every
eval question points at a source that actually exists."""

import json
from pathlib import Path
from urllib.parse import urlparse

from eval_retrieval import GOLDEN_QUESTIONS, rank_of_expected
from langchain_core.documents import Document

SOURCES = json.loads((Path(__file__).resolve().parent.parent / "data" / "sources.json").read_text(encoding="utf-8"))


def test_sources_have_unique_ids():
    ids = [s["id"] for s in SOURCES]
    assert len(ids) == len(set(ids))


def test_sources_have_required_fields_and_area():
    for s in SOURCES:
        assert {"id", "area", "title", "url"} <= s.keys(), s
        assert s["area"] in {"visa", "tax"}, s["id"]
        assert s["id"].startswith(s["area"] + "-"), s["id"]


OFFICIAL_HOSTS = {"www.boe.es"}  # the official state gazette (laws); everything else is *.gob.es


def test_sources_are_official_https_pages():
    for s in SOURCES:
        url = urlparse(s["url"])
        assert url.scheme == "https", s["id"]
        assert url.hostname.endswith(".gob.es") or url.hostname in OFFICIAL_HOSTS, s["id"]


MANUAL_IDS = {p.stem for p in (Path(__file__).resolve().parent.parent / "data" / "manual").glob("*.txt")}


def test_every_eval_question_expects_a_real_source():
    ids = {s["id"] for s in SOURCES} | MANUAL_IDS  # downloaded or hand-saved
    for question, expected in GOLDEN_QUESTIONS:
        assert expected <= ids, f"{question!r} expects unknown source(s): {expected - ids}"


def doc(source_id):
    return Document(page_content="", metadata={"source_id": source_id})


def test_rank_of_expected():
    results = [(doc("x"), 0.1), (doc("y"), 0.2), (doc("z"), 0.3)]
    assert rank_of_expected(results, {"y"}) == 2
    assert rank_of_expected(results, {"z", "x"}) == 1
    assert rank_of_expected(results, {"missing"}) is None


def test_eval_groups_cover_the_four_parts():
    from eval_retrieval import GROUPS
    assert {"requirements", "switching", "family", "taxes", "duration"} <= GROUPS.keys()
    assert all(len(group) >= 3 for group in GROUPS.values())


def test_manual_sources_dont_clash_with_downloaded_ids():
    assert not MANUAL_IDS & {s["id"] for s in SOURCES}
