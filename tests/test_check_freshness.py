"""Tests for check_freshness.py. No network: the download and "does this URL exist?"
functions are passed in as fakes, like injecting a mocked fetch()."""

from datetime import date

from check_freshness import (
    Finding, check_changed_pages, stale, check_manual_files, check_new_editions, fingerprint, next_edition_url, report,
)

AEAT = "https://sede.agenciatributaria.gob.es/Sede/ayuda/manuales-practicos/irpf-2025/c15/gravamen.html"


def test_next_edition_bumps_the_newest_year_in_the_path():
    assert next_edition_url(AEAT) == AEAT.replace("irpf-2025", "irpf-2026")
    assert next_edition_url("https://x.gob.es/irpf-2024/renta-2025/a.html") == "https://x.gob.es/irpf-2024/renta-2026/a.html"


def test_next_edition_ignores_urls_without_a_year_and_law_ids_in_the_query():
    assert next_edition_url("https://inclusion.gob.es/web/migraciones/w/hoja-14") is None
    assert next_edition_url("https://www.boe.es/buscar/act.php?id=BOE-A-2013-10074") is None
    assert next_edition_url("https://www.boe.es/boe/dias/1988/03/29/pdfs/A09693-09698.pdf") is None  # 19xx is not a year we bump


def test_check_new_editions_reports_only_urls_that_exist():
    sources = [{"id": "a", "url": AEAT}, {"id": "b", "url": "https://x.gob.es/page"}]
    assert check_new_editions(sources, exists=lambda url: False) == []
    found = check_new_editions(sources, exists=lambda url: True)
    assert [f.source_id for f in found] == ["a"] and "irpf-2026" in found[0].detail


def test_fingerprint_ignores_spacing_but_not_words():
    assert fingerprint("Tipo  28,30\n por ciento") == fingerprint("Tipo 28,30 por ciento")
    assert fingerprint("1988 ____9697") == fingerprint("1988 ____ 9697")  # pypdf 7.1 vs 7.3 spacing
    assert fingerprint("Tipo 28,30 por ciento") != fingerprint("Tipo 28,50 por ciento")


def test_check_changed_pages(monkeypatch):
    monkeypatch.setattr("check_freshness.time.sleep", lambda s: None)
    sources = [{"id": "same", "url": "u1"}, {"id": "new", "url": "u2"}, {"id": "unknown", "url": "u3"}, {"id": "down", "url": "u4"}]
    saved = {"same": fingerprint("old text"), "new": fingerprint("old text"), "down": "x"}
    texts = {"u1": "old text", "u2": "new text"}

    def fetch(url):
        if url == "u4":
            raise OSError("timeout")
        return texts[url]

    kinds = {f.source_id: f.kind for f in check_changed_pages(sources, saved, fetch=fetch)}
    assert kinds == {"new": "page changed", "unknown": "no fingerprint", "down": "download failed"}


def test_manual_files_from_an_earlier_year_are_flagged(tmp_path):
    header = "TITLE: t\nAREA: tax\nURL: https://www.seg-social.es/x\nDOWNLOADED: {}\n" + "-" * 60 + "\ntext"
    (tmp_path / "tax-rates-2026.txt").write_text(header.format("2026-11-23"), encoding="utf-8")
    (tmp_path / "tax-who-joins.txt").write_text(header.format("2026-11-23"), encoding="utf-8")
    assert check_manual_files(tmp_path, today=date(2026, 12, 9)) == []
    in_2027 = {f.source_id: f.detail for f in check_manual_files(tmp_path, today=date(2027, 1, 15))}
    assert set(in_2027) == {"tax-rates-2026", "tax-who-joins"}  # both saved in 2026


def test_report_groups_findings():
    assert "current" in report([], today=date(2027, 1, 1))
    text = report([Finding("a", "newer edition", "x"), Finding("b", "hand-saved file", "y")], today=date(2027, 1, 1))
    assert "### Newer edition (1)" in text and "### Hand-saved file (1)" in text


def test_download_failures_alone_are_not_stale():
    assert not stale([Finding("blocked", "download failed", "403")])
    assert stale([Finding("blocked", "download failed", "403"), Finding("a", "page changed", "x")])


def test_stale_uses_its_own_exit_code():
    # 1 is what Python uses for a crash, so the workflow can tell the two apart.
    from check_freshness import STALE_EXIT_CODE
    assert STALE_EXIT_CODE not in (0, 1)


def test_heading_markers_do_not_change_the_fingerprint():
    assert fingerprint("## Plazos\nEl 20 de abril") == fingerprint("Plazos\nEl 20 de abril")
