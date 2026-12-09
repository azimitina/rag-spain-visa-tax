"""Tests for rate_totals.py: the Social Security totals are added up in code, from the
hand-saved pages, so the model only has to copy them. No API calls."""

from langchain_core.documents import Document

from ask import CALCULATED_HEADING, build_context
from rate_totals import GENERAL_SOURCE, RETA_SOURCE, calculated_totals, lines_for, reta_lines, to_decimal


def doc(source_id: str, chunk: int = 0) -> Document:
    return Document(
        page_content="text",
        metadata={"chunk_id": f"{source_id}#{chunk}", "source_id": source_id,
                  "title": source_id, "url": f"https://example.gob.es/{source_id}"},
    )


def test_to_decimal_reads_spanish_numbers():
    assert str(to_decimal("28,30")) == "28.30"
    assert str(to_decimal("1.166,70")) == "1166.70"


def test_reta_total_is_the_exact_sum_of_the_five_rates():
    # 28.30 + 1.30 + 0.90 + 0.10 + 0.90: the sum the model got wrong ("31.30% before the MEI")
    total_line, *examples = lines_for(RETA_SOURCE)
    assert "28.30%" in total_line and "0.90% mecanismo equidad intergeneracional" in total_line
    assert total_line.count("+") == 4
    assert "= 31.50% of the contribution base" in total_line


def test_reta_examples_multiply_the_lowest_minimum_bases():
    _, reduced, general = lines_for(RETA_SOURCE)
    assert "€653.59 x 31.50% = €205.88 a month" in reduced   # 653.59 * 0.315 = 205.88
    assert "€950.98 x 31.50% = €299.56 a month" in general   # 950.98 * 0.315 = 299.56


def test_reta_gives_no_total_when_a_rate_is_missing():
    page = "Tipo Contingencias Comunes: 28,30 por ciento\nTipo Cese de Actividad: 0,90 por ciento\n"
    assert reta_lines(page) == []  # better no total than a wrong one


def test_general_regime_worker_and_employer_shares():
    worker_permanent, worker_fixed, employer, mei_note = lines_for(GENERAL_SOURCE)
    assert "= 6.35% of the contribution base" in worker_permanent   # 4.70 + 1.55 + 0.10
    assert "= 6.40% of the contribution base" in worker_fixed       # 4.70 + 1.60 + 0.10
    assert "= 29.90%" in employer                                    # 23.60 + 5.50 + 0.20 + 0.60
    assert "MEI" in mei_note


def test_calculated_totals_cite_the_chunks_of_that_page():
    results = [(doc("other"), 0.1), (doc(RETA_SOURCE, 0), 0.2), (doc(RETA_SOURCE, 1), None)]
    lines = calculated_totals(results)
    assert lines and all(line.endswith("[2][3]") for line in lines)


def test_no_totals_without_a_rate_page():
    assert calculated_totals([(doc("other"), 0.1)]) == []


def test_build_context_adds_the_totals_block_only_when_needed():
    assert CALCULATED_HEADING not in build_context([(doc("other"), 0.1)])
    context = build_context([(doc(GENERAL_SOURCE), 0.1)])
    assert context.count(CALCULATED_HEADING) == 1
    assert "6.35%" in context
