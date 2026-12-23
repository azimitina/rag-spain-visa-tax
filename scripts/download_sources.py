"""
Download official pages and save them as clean text.

What this script does:
  1. Reads the list of sources from data/sources.json
  2. Downloads each web page (or PDF file)
  3. Web pages: removes menus, scripts and other noise, keeping only the main text
     PDFs: extracts the text page by page
  4. Saves one .txt file per source in data/raw/, with the URL and date at the top

Run it from the project folder:
    python scripts/download_sources.py                    # every source
    python scripts/download_sources.py --only id1,id2     # just these (for example new ones), keep the rest as they are
"""

import argparse                      # read command-line options like --only
import json                          # read the sources.json file
import re                            # "regular expressions": find/replace text patterns
import time                          # wait a bit between requests (be polite to the servers)
from datetime import date            # today's date, saved with each file
from io import BytesIO               # lets pypdf read a PDF from memory instead of a file
from pathlib import Path             # nicer way to work with file paths

import requests                      # downloads web pages
import truststore                    # checks HTTPS certificates the same way your browser does
from bs4 import BeautifulSoup        # parses HTML so we can pull out the text
from pypdf import PdfReader          # reads the text inside PDF files

# inclusion.gob.es sometimes sends an incomplete HTTPS certificate chain.
# Browsers fix that automatically, but Python's default check fails with
# "CERTIFICATE_VERIFY_FAILED". truststore makes Python use your computer's
# own certificate system (like the browser), so the check still happens and passes.
truststore.inject_into_ssl()

# Paths are built relative to this file, so the script works from any folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCES_FILE = PROJECT_ROOT / "data" / "sources.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

# Some government sites reject requests with no browser-like User-Agent.
HEADERS = {"User-Agent": "Mozilla/5.0 (spain-visa-tax-rag learning project)"}


def load_sources() -> list[dict]:
    """Read the list of sources we want to download."""
    with open(SOURCES_FILE, encoding="utf-8") as f:
        return json.load(f)


RETRY_WAITS = (5, 20)  # seconds to wait before the 2nd and 3rd try


def worth_retrying(error: requests.RequestException) -> bool:
    """A hiccup that may pass (timeout, dropped connection, 429, 5xx), not a 404, 403 or certificate error that won't."""
    if isinstance(error, requests.exceptions.SSLError):
        return False  # a certificate problem fails the same way every time: don't wait 25 s for it
    response = getattr(error, "response", None)
    if response is None:
        return True  # no answer at all: timeout or dropped connection
    return response.status_code == 429 or response.status_code >= 500


def download(url: str, wait=time.sleep) -> requests.Response:
    """Download one URL, trying up to 3 times with growing pauses.

    Government servers have short hiccups (timeouts, SSL errors, a 503 for a few seconds),
    like a flaky API you'd wrap in a retry-with-backoff helper. A 404 or 403 fails at once:
    asking again won't change it. The last error is raised.
    """
    for attempt_wait in (*RETRY_WAITS, None):
        try:
            response = requests.get(url, headers=HEADERS, timeout=30)
            response.raise_for_status()  # error if the page returned 404, 500, etc.
            return response
        except requests.RequestException as error:
            if attempt_wait is None or not worth_retrying(error):
                raise
            wait(attempt_wait)


def is_pdf(response: requests.Response) -> bool:
    """True if the download is a PDF file instead of a web page.

    We check the Content-Type header too, because some links
    (like .../documents/d/...) are PDFs without ".pdf" at the end.
    """
    content_type = response.headers.get("Content-Type", "")
    return "application/pdf" in content_type or response.url.lower().endswith(".pdf")


CHARSET_IN_HEADER = re.compile(r"charset=[\"']?([\w-]+)", re.IGNORECASE)
# <meta charset="utf-8"> or <meta http-equiv="Content-Type" content="text/html; charset=utf-8">
CHARSET_IN_META = re.compile(rb"<meta[^>]*charset\s*=\s*[\"']?\s*([\w-]+)", re.IGNORECASE)


def choose_encoding(response: requests.Response) -> str:
    """Pick the text encoding so accents (á, é, ñ) come out right.

    In order: the charset the page declares in a <meta> tag, then the one the server sends in
    its Content-Type header, then requests' guess. Some AEAT pages send no charset header, and
    the guess garbles "Económicas" into "EconÃ³micas", so the <meta> tag matters. The page's
    own tag comes first because servers often send a default charset that is wrong for the
    page; that is also what the earlier version effectively did. Only a real <meta> tag
    counts: "utf-8" anywhere else (say, in a script URL) says nothing.
    """
    meta = CHARSET_IN_META.search(response.content[:3000])
    if meta:
        return meta.group(1).decode("ascii").lower()
    header = CHARSET_IN_HEADER.search(response.headers.get("Content-Type", ""))
    if header:
        return header.group(1).lower()
    return response.apparent_encoding


def clean_lines(text: str) -> str:
    """Tidy up each line: remove invisible soft hyphens, squash repeated spaces,
    and drop empty or junk lines."""
    lines = []
    for line in text.splitlines():
        line = " ".join(line.replace("\xad", "").split())
        if line and line not in JUNK_LINES:
            lines.append(line)
    return "\n".join(lines)


def remove_page_number(text: str, page_number: int) -> str:
    """Drop the page number, but only where page numbers sit: the first or last line of the
    page, and only if it is this page's number.

    pypdf often gives table cells one per line, so a rate table can have lines like "24" or
    "47". Removing every number-only line (as an earlier version did) deleted those figures.
    """
    lines = text.split("\n")
    filled = [i for i, line in enumerate(lines) if line.strip()]
    for i in {filled[0], filled[-1]} if filled else ():
        if lines[i].strip() == str(page_number):
            lines[i] = ""
    return "\n".join(lines)


def pdf_to_text(pdf_bytes: bytes) -> str:
    """Pull the text out of a PDF, page by page."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # Join words split across lines with a hyphen: "documen-\ntación" -> "documentación"
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        # Some PDFs use special "ligature" characters: "ﬁ" -> "fi", "ﬂ" -> "fl"
        text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
        text = remove_page_number(text, number)
        pages.append(clean_lines(text))
    # A blank line between pages.
    return "\n\n".join(page for page in pages if page)


# HTML tags that are never useful content.
JUNK_TAGS = ["script", "style", "nav", "header", "footer", "noscript", "form",
             "button", "svg", "iframe", "aside"]

# If a tag's class or id contains one of these words, it is page furniture
# (cookie banners, breadcrumbs, share buttons, pop-up windows,
# "download PDF" boxes...), not content.
JUNK_WORDS = ["cookie", "breadcrumb", "compartir", "share", "social", "modal",
              "sidebar", "related", "m-attachment"]

# Tags that start a new line of text (paragraphs, headings, list items, table cells...).
# Everything else (<a>, <strong>, <abbr>...) is "inline" and stays on the same line.
BLOCK_TAGS = ["p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
              "table", "tr", "td", "th", "section", "article", "blockquote", "dt", "dd"]

HEADING_TAGS = {"h2": "##", "h3": "###", "h4": "####"}

# Short leftover lines we never want, e.g. "back to top" links and PDF size labels.
JUNK_LINES = {"Subir al principio de la página.", "File extension and size",
              "Archivo de extensión y tamaño", "*"}


def is_junk(tag) -> bool:
    """True if the tag's class or id mentions a junk word like 'cookie' or 'share'."""
    if tag.attrs is None:  # already removed together with its parent
        return False
    names = " ".join(tag.get("class") or []) + " " + (tag.get("id") or "")
    names = names.lower()
    return any(word in names for word in JUNK_WORDS)


def find_main_content(soup):
    """Find the part of the page that holds the actual article."""
    # inclusion.gob.es (Liferay): the page has several "journal-content-article"
    # boxes (menu, social links, address...). The article is the one with the most text.
    articles = soup.select(".journal-content-article")
    if articles:
        return max(articles, key=lambda box: len(box.get_text()))

    # sede.agenciatributaria.gob.es and most other sites use <main>.
    return soup.find("main") or soup.body or soup


def _span(cell, name: str) -> int:
    try:
        return max(1, int(cell.get(name, 1)))
    except (TypeError, ValueError):
        return 1


def table_grid(table) -> list[list[str]]:
    """The table as a grid, with each spanning cell copied into every slot it covers.

    Like the layout a browser computes: a header with colspan="2" sits above two columns,
    a cell with rowspan="2" fills the same column in the next row too.
    """
    grid: dict[tuple[int, int], str] = {}
    rows = table.find_all("tr")
    for r, row in enumerate(rows):
        c = 0
        for cell in row.find_all(["td", "th"]):
            while (r, c) in grid:  # skip slots filled by a rowspan from above
                c += 1
            text = cell.get_text(" ", strip=True)
            for dr in range(_span(cell, "rowspan")):
                for dc in range(_span(cell, "colspan")):
                    grid[(r + dr, c + dc)] = text
            c += _span(cell, "colspan")
    width = max((c for _r, c in grid), default=-1) + 1
    return [[grid.get((r, c), "") for c in range(width)] for r in range(len(rows))]


def table_to_text(table) -> str:
    """The table's caption, if it has one, on its own line above its rows (see rows_to_text).

    The caption often says what the figures are for ("Escala aplicable en el ejercicio 2025").
    """
    caption = table.find("caption")
    title = " ".join(caption.get_text().split()) if caption else ""
    rows = rows_to_text(table)
    return f"{title}\n{rows}" if title else rows


def rows_to_text(table) -> str:
    """One line per row, cells separated by " | ".

    A table whose top row has merged cells (a heading over two sub-columns, such as
    "Liechtenstein" over "Hasta 10-07-2021 | Desde 11-07-2021") loses its layout when
    flattened: 4 rates end up under 3 headings, and the model can pair them wrongly. For
    those tables only, each value is written with its full column heading instead:
    "Liechtenstein (Hasta 10-07-2021): 24%". Tables without merged headings stay as they were.
    """
    rows = table.find_all("tr")
    if not rows:
        return table.get_text(" ", strip=True)
    first = rows[0].find_all(["td", "th"])
    spanning = any(_span(cell, "colspan") > 1 or _span(cell, "rowspan") > 1 for cell in first)
    if not spanning:
        return "\n".join(" | ".join(cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"])) for row in rows)

    grid = table_grid(table)
    # The heading rows: as deep as the tallest heading cell, and at least two when a heading
    # spans sub-columns (the sub-column labels are in the next row).
    depth = max(_span(cell, "rowspan") for cell in first)
    if any(_span(cell, "colspan") > 1 for cell in first):
        depth = max(depth, 2)
    depth = min(depth, len(grid))
    labels = []
    for c in range(len(grid[0]) if grid else 0):
        parts = list(dict.fromkeys(grid[r][c] for r in range(depth) if grid[r][c]))
        labels.append(parts[0] + (f" ({', '.join(parts[1:])})" if parts[1:] else "") if parts else "")
    lines = []
    for row in grid[depth:]:
        cells = [f"{label}: {value}" if label and value else value for label, value in zip(labels, row)]
        lines.append(" | ".join(cell for cell in cells if cell))
    return "\n".join(lines)


def html_to_text(html: str) -> str:
    """Keep only the readable text of the page."""
    soup = BeautifulSoup(html, "html.parser")

    # 1. Remove parts of the page that are never useful content.
    for tag in soup(JUNK_TAGS):
        tag.decompose()
    for tag in soup.find_all(is_junk):
        tag.decompose()

    # 2. Keep only the main article.
    main = find_main_content(soup)

    # 3. Put a line break around block tags, so paragraphs stay on separate lines
    #    but words inside <strong> or <a> stay on the same line as the sentence.
    for br in main.find_all("br"):
        br.replace_with("\n")
    # Tables: write each row on one line, with cells separated by " | ".
    for table in main.find_all("table"):
        table.replace_with("\n" + table_to_text(table) + "\n")
    # Section headings get a Markdown marker ("## Plazos"), so split_into_chunks.py can tell
    # which section each chunk belongs to. The page's own h1 is the title we already have.
    for tag in main.find_all(HEADING_TAGS):
        heading = " ".join(tag.get_text().split())
        if heading:
            tag.string = f"{HEADING_TAGS[tag.name]} {heading}"
    for tag in main.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    text = main.get_text()

    # 4. Clean up each line (see clean_lines above).
    return clean_lines(text)


def save_text(source: dict, text: str) -> Path:
    """Save the text with a small header so we always know where it came from."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{source['id']}.txt"
    header = (
        f"TITLE: {source['title']}\n"
        f"AREA: {source['area']}\n"
        f"URL: {source['url']}\n"
        f"DOWNLOADED: {date.today().isoformat()}\n"
        f"{'-' * 60}\n"
    )
    path.write_text(header + text, encoding="utf-8")
    return path


def fetch_text(url: str) -> str:
    """Download one page or PDF and return its clean text (also used by check_freshness.py)."""
    response = download(url)
    if is_pdf(response):
        return pdf_to_text(response.content)  # .content = the raw file bytes
    response.encoding = choose_encoding(response)
    return html_to_text(response.text)


def select_sources(sources: list[dict], only: str | None) -> list[dict]:
    """All sources, or just the comma-separated ids in `only`. Unknown ids are an error, not a silent skip."""
    if not only:
        return sources
    wanted = [i.strip() for i in only.split(",") if i.strip()]
    unknown = set(wanted) - {s["id"] for s in sources}
    if unknown:
        raise SystemExit(f"Unknown source id(s): {', '.join(sorted(unknown))}")
    return [s for s in sources if s["id"] in wanted]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the official pages in data/sources.json as text.")
    parser.add_argument("--only", help="comma-separated source ids to download; the other files in data/raw/ are left as they are")
    args = parser.parse_args()
    sources = select_sources(load_sources(), args.only)
    print(f"Found {len(sources)} sources.\n")

    ok, failed = 0, []
    for source in sources:
        print(f"Downloading: {source['id']} ...")
        try:
            text = fetch_text(source["url"])
            path = save_text(source, text)
            print(f"  saved {len(text):,} characters to {path.relative_to(PROJECT_ROOT)}")
            ok += 1
        except Exception as error:  # keep going even if one page fails
            print(f"  FAILED: {error}")
            if isinstance(error, requests.exceptions.SSLError):
                print("  (a certificate error: see 'If something goes wrong' in the README)")
            failed.append(source["id"])
        time.sleep(1)  # one second between requests

    print(f"\nDone: {ok} saved, {len(failed)} failed.")
    if failed:
        # Exit with an error (code 1), like a failing build, so nobody builds an index with
        # pages missing without noticing. Download just those again with --only.
        raise SystemExit(
            f"Failed sources: {', '.join(failed)}\n"
            f"Try them again: python scripts/download_sources.py --only {','.join(failed)}"
        )


if __name__ == "__main__":
    main()
