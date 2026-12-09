"""Unit tests for download_sources.py: HTML/PDF detection, text cleaning, encoding.
No network: we feed in small HTML strings and fake responses."""

import pytest

from download_sources import choose_encoding, clean_lines, html_to_text, is_pdf, select_sources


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
