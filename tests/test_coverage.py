"""Tests for the coverage grid (docs/coverage.md) and the per-part eval scores.

Like a snapshot test for a config: if someone edits the grid, sources.json or the eval
questions so they drift apart, these fail."""

import re
from pathlib import Path

import pytest

from eval_retrieval import GROUPS, score_line

ROOT = Path(__file__).resolve().parent.parent
GRID = (ROOT / "docs" / "coverage.md").read_text(encoding="utf-8")

PARTS = ["Requirements", "Switching to or from it", "Family", "Taxes and Social Security", "Duration and renewal"]
CORE_VISAS = [
    "Digital nomad", "Employee", "Self-employed", "Highly qualified", "Entrepreneur", "Student stay",
    "Job search", "Non-lucrative", "Family reunification", "Family of a Spanish / EU citizen",
    "Arraigo sociolaboral", "Long-term residence",
]


def grid_rows() -> list[list[str]]:
    """The table rows as lists of cells, skipping the header and the |---| line."""
    lines = [l for l in GRID.splitlines() if l.startswith("|")]
    rows = [[cell.strip() for cell in l.strip("|").split("|")] for l in lines]
    return [r for r in rows[2:]]


def test_grid_has_the_five_columns_tina_asked_for():
    header = [cell.strip() for cell in GRID.split("\n| Visa")[1].split("\n")[0].strip("|").split("|")][1:]
    assert header == PARTS


@pytest.mark.parametrize("visa", CORE_VISAS)
def test_grid_has_a_row_for_each_core_visa(visa):
    assert any(row[0].startswith(visa) for row in grid_rows()), visa


def test_every_grid_row_has_a_cell_per_part():
    for row in grid_rows():
        assert len(row) == 1 + len(PARTS), row[0]


def test_every_cell_says_covered_or_gap():
    for row in grid_rows():
        for cell in row[1:]:
            assert re.search(r"[✓✗~]", cell), f"{row[0]}: cell without status: {cell!r}"


def test_hojas_marked_covered_exist_in_sources():
    """A '✓ Hoja 14' in the grid must have a matching source in data/sources.json."""
    import json
    sources = json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))
    hojas_in_sources = {int(m.group(1)) for s in sources if (m := re.match(r"visa-hoja-0*(\d+)", s["id"]))}
    for row in grid_rows():
        for cell in row[1:]:
            covered = cell.split("✗")[0]  # only the part before any gap marker
            if "✓" not in covered:
                continue
            for numbers in re.findall(r"Hojas? ([\d, ]+)", covered):
                for n in re.findall(r"\d+", numbers):
                    assert int(n) in hojas_in_sources, f"{row[0]}: Hoja {n} marked ✓ but not in sources.json"


def test_every_grid_part_has_eval_questions():
    assert list(GROUPS) == ["requirements", "switching", "family", "taxes", "duration"]
    assert all(GROUPS.values())


def test_score_line_maths():
    # ranks: #1, #2, missing, #1  -> hit@1 50%, hit@K 75%, found 75%, MRR (1 + 0.5 + 0 + 1) / 4 = 0.625
    line = score_line("family", [1, 2, None, 1])
    assert line.split() == ["family", "50%", "75%", "75%", "0.62"]


def test_hit_at_k_only_counts_the_top_k():
    # Found at ranks 15 and 30 is not "in the top 10", but it is found.
    line = score_line("x", [15, 30, None])
    assert line.split() == ["x", "0%", "0%", "67%", "0.03"]
