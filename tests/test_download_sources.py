"""Unit tests for download_sources.py: HTML/PDF detection, text cleaning, encoding.
No network: we feed in small HTML strings and fake responses."""

import pytest

from download_sources import worth_retrying, choose_encoding, clean_lines, html_to_text, is_pdf, remove_page_number, select_sources


class FakeResponse:
    def __init__(self, content=b"", content_type="text/html", url="https://example.gob.es/page",
                 apparent_encoding="ISO-8859-1"):
        self.content = content
        self.headers = {"Content-Type": content_type}
        self.url = url
        self.apparent_encoding = apparent_encoding


def test_is_pdf_by_content_type():
    assert is_pdf(FakeResponse(content_type="application/pdf", url="https://x.gob.es/documents/d/abc"))


def test_is_pdf_by_extension():
    assert is_pdf(FakeResponse(content_type="application/octet-stream", url="https://x.gob.es/file.PDF"))


def test_html_is_not_pdf():
    assert not is_pdf(FakeResponse())


def test_choose_encoding_trusts_utf8_declared_in_the_page():
    page = '<html><head><meta charset="UTF-8"></head><body>Económicas</body></html>'.encode()
    assert choose_encoding(FakeResponse(content=page)) == "utf-8"


def test_choose_encoding_ignores_utf8_outside_a_meta_tag():
    page = b'<html><head><script src="x.js?charset=utf-8"></script></head><body>Econ\xf3micas</body></html>'
    assert choose_encoding(FakeResponse(content=page, apparent_encoding="windows-1252")) == "windows-1252"


def test_choose_encoding_trusts_the_page_over_a_wrong_header():
    page = '<html><head><meta charset="utf-8"></head>Económicas</html>'.encode()
    response = FakeResponse(content=page, content_type="text/html; charset=ISO-8859-1")
    assert choose_encoding(response) == "utf-8"


def test_choose_encoding_uses_the_header_when_the_page_says_nothing():
    response = FakeResponse(content=b"<html>x</html>", content_type="text/html; charset=UTF-8")
    assert choose_encoding(response) == "utf-8"


def test_choose_encoding_reads_the_http_equiv_meta_tag():
    page = b'<meta http-equiv="Content-Type" content="text/html; charset=UTF-8">'
    assert choose_encoding(FakeResponse(content=page)) == "utf-8"


def test_choose_encoding_falls_back_to_guess():
    assert choose_encoding(FakeResponse(content=b"<html>plain</html>", apparent_encoding="windows-1252")) == "windows-1252"


def test_clean_lines_squashes_spaces_and_drops_empty_and_junk_lines():
    text = "  Requisitos   del   permiso \n\n\nSubir al principio de la página.\nPlazo:\xad 20 días"
    assert clean_lines(text) == "Requisitos del permiso\nPlazo: 20 días"


def test_html_to_text_keeps_article_and_drops_menus_scripts_and_cookies():
    html = """
    <html><body>
      <nav>Inicio | Menú</nav>
      <div class="cookie-banner">Aceptar cookies</div>
      <main>
        <h1>Hoja 14</h1>
        <p>Requisitos: <strong>no tener</strong> antecedentes penales.</p>
        <script>trackUser()</script>
      </main>
      <footer>Contacto</footer>
    </body></html>"""
    text = html_to_text(html)
    assert text.splitlines() == ["Hoja 14", "Requisitos: no tener antecedentes penales."]


def test_html_to_text_writes_table_rows_on_one_line():
    html = "<main><table><tr><th>Tramo</th><th>Base mínima</th></tr><tr><td>1</td><td>653,59</td></tr></table></main>"
    assert html_to_text(html).splitlines() == ["Tramo | Base mínima", "1 | 653,59"]


def test_html_to_text_picks_the_biggest_liferay_article_box():
    html = """<body>
      <div class="journal-content-article">Síguenos en redes</div>
      <div class="journal-content-article"><p>NORMATIVA BÁSICA: Ley Orgánica 4/2000 y Real Decreto 1155/2024.</p></div>
    </body>"""
    assert html_to_text(html) == "NORMATIVA BÁSICA: Ley Orgánica 4/2000 y Real Decreto 1155/2024."


def test_select_sources_only_keeps_the_given_ids_in_file_order():
    sources = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert select_sources(sources, None) == sources
    assert select_sources(sources, "c, a") == [{"id": "a"}, {"id": "c"}]
    with pytest.raises(SystemExit):
        select_sources(sources, "a,typo")


def test_download_retries_twice_then_gives_up(monkeypatch):
    import pytest
    import requests

    import download_sources
    calls, waits = [], []

    def flaky_get(url, **kwargs):
        calls.append(url)
        raise requests.ConnectionError("hiccup")

    monkeypatch.setattr(download_sources.requests, "get", flaky_get)
    with pytest.raises(requests.ConnectionError):
        download_sources.download("https://example.gob.es", wait=waits.append)
    assert len(calls) == 3 and waits == list(download_sources.RETRY_WAITS)


def test_remove_page_number_keeps_table_figures():
    # pypdf often gives table cells one per line: 24, 47 and 183 are data, 3 is the page number.
    text = "Tipos de gravamen\n24\n47\nMás de 183 días\n183\n3"
    assert remove_page_number(text, 3) == "Tipos de gravamen\n24\n47\nMás de 183 días\n183\n"


def test_remove_page_number_at_the_top_of_the_page():
    assert remove_page_number("2\nRequisitos", 2) == "\nRequisitos"


def test_remove_page_number_keeps_a_last_line_that_is_another_number():
    assert remove_page_number("Base mínima\n653", 1) == "Base mínima\n653"


@pytest.mark.parametrize("status, retried", [(404, False), (403, False), (429, True), (503, True)])
def test_download_only_retries_errors_that_may_pass(monkeypatch, status, retried):
    import requests

    import download_sources
    calls = []

    class Response:
        status_code = status

        def raise_for_status(self):
            raise requests.HTTPError(f"{status}", response=self)

    def get(url, **kwargs):
        calls.append(url)
        return Response()

    monkeypatch.setattr(download_sources.requests, "get", get)
    with pytest.raises(requests.HTTPError):
        download_sources.download("https://example.gob.es", wait=lambda seconds: None)
    assert len(calls) == (3 if retried else 1)


def test_main_exits_with_an_error_when_a_page_fails(monkeypatch, capsys):
    import download_sources

    def fetch(url):
        if "bad" in url:
            raise ValueError("boom")
        return "text"

    monkeypatch.setattr(download_sources, "load_sources", lambda: [
        {"id": "good", "url": "https://x.gob.es/good"}, {"id": "bad", "url": "https://x.gob.es/bad"}])
    monkeypatch.setattr(download_sources, "fetch_text", fetch)
    monkeypatch.setattr(download_sources, "save_text", lambda source, text: download_sources.PROJECT_ROOT / "x.txt")
    monkeypatch.setattr(download_sources.time, "sleep", lambda seconds: None)
    monkeypatch.setattr("sys.argv", ["download_sources.py"])
    with pytest.raises(SystemExit) as exit_info:
        download_sources.main()
    assert "Failed sources: bad" in str(exit_info.value)
    assert "--only bad" in str(exit_info.value)


IRNR_TABLE_TH = """<main><p>Tipo de gravamen a aplicar</p><table>
<tr><th rowspan="2">Residentes UE, Islandia y Noruega</th><th colspan="2">Liechtenstein</th><th rowspan="2">Resto contribuyentes</th></tr>
<tr><th>Hasta 10-07-2021</th><th>Desde 11-07-2021</th></tr>
<tr><td>19%</td><td>24%</td><td>19%</td><td>24%</td></tr>
</table></main>"""


def test_a_table_with_a_merged_heading_labels_every_value():
    # Flattened as before, 4 rates sat under 3 headings and the model paired them wrongly.
    assert html_to_text(IRNR_TABLE_TH).splitlines() == [
        "Tipo de gravamen a aplicar",
        "Residentes UE, Islandia y Noruega: 19% | Liechtenstein (Hasta 10-07-2021): 24% | "
        "Liechtenstein (Desde 11-07-2021): 19% | Resto contribuyentes: 24%",
    ]


def test_merged_headings_in_td_cells_work_the_same():
    html = IRNR_TABLE_TH.replace("<th", "<td").replace("</th>", "</td>")
    assert "Liechtenstein (Desde 11-07-2021): 19%" in html_to_text(html)


def test_a_colspan_heading_without_rowspans():
    html = """<table><tr><td></td><td colspan="2">Base</td></tr>
    <tr><td>Tramo</td><td>mínima</td><td>máxima</td></tr>
    <tr><td>1</td><td>653,59</td><td>718,94</td></tr></table>"""
    assert html_to_text(html).splitlines() == ["Tramo: 1 | Base (mínima): 653,59 | Base (máxima): 718,94"]


def test_tables_without_merged_headings_are_unchanged():
    html = """<table><tr><th>Tramo</th><th>Base mínima</th></tr><tr><td>1</td><td colspan="2">653,59</td></tr></table>"""
    assert html_to_text(html).splitlines() == ["Tramo | Base mínima", "1 | 653,59"]


def test_certificate_errors_are_not_retried():
    import requests
    assert not worth_retrying(requests.exceptions.SSLError("CERTIFICATE_VERIFY_FAILED"))
    assert worth_retrying(requests.exceptions.ConnectTimeout("timed out"))
    assert worth_retrying(requests.exceptions.ConnectionError("reset"))


def test_section_headings_are_marked():
    html = "<main><h1>Pagos</h1><h2><span>Modelo</span> 130<br></h2><p>El 20 %.</p><h3></h3><h3>Plazos</h3><p>Abril.</p></main>"
    assert html_to_text(html) == "Pagos\n## Modelo 130\nEl 20 %.\n### Plazos\nAbril."


@pytest.mark.parametrize("html", [
    "<table><thead><tr><th>Base</th><th>Tipo</th></tr></thead><caption>Escala&nbsp;2025</caption><tr><td>0</td><td>8,50%</td></tr></table>",
    '<table><caption>Escala 2025</caption><tr><th colspan="2">Base</th></tr><tr><td>mínima</td><td>máxima</td></tr><tr><td>0</td><td>1</td></tr></table>',
])
def test_a_table_keeps_its_caption(html):
    # The regional tax scales say which year they are for only in the caption.
    assert html_to_text(html).splitlines()[0] == "Escala 2025"
