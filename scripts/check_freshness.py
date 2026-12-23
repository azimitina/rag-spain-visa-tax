"""
Check whether the official pages behind the answers are still current.

Laws, rates and manuals change every year, and the app only knows what was downloaded.
This script finds three kinds of staleness, without any OpenAI calls (so it is free):

  1. Newer edition   A URL with a year in it (".../irpf-2025/...") may have a newer edition
                     (".../irpf-2026/..."). We ask the server whether that URL exists.
  2. Page changed    A page with a fixed URL can change silently. We download it again and
                     compare a fingerprint (a hash) of its text with the one saved in
                     data/source_fingerprints.json when the index was last built.
  3. Hand-saved file The files in data/manual/ (seg-social.es blocks scripts) can't be
                     re-downloaded. We flag any saved in an earlier year, or named after an
                     earlier year ("...-cotizacion-2026" in 2027).

Frontend analogy: it's Dependabot for the official pages. The fingerprint works like a
content hash in a bundle file name (main.3f9a1c.js): same text, same hash; any change, new hash.

Run it from the project folder:
    python scripts/check_freshness.py                       # print a report (exit code 2 if anything is stale)
    python scripts/check_freshness.py --report report.md    # also write the report as Markdown
    python scripts/check_freshness.py --save-fingerprints   # after a rebuild: record data/raw/ as current

When something is stale: update the URL in data/sources.json (or re-save the manual file),
run download_sources.py --only <ids>, split_into_chunks.py and build_vector_store.py,
then --save-fingerprints, then the answer eval (eval_answers.py) before opening a PR.
A monthly GitHub Action (.github/workflows/freshness.yml) runs this and opens an issue.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests

from download_sources import HEADERS, fetch_text, load_sources

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
FINGERPRINTS_FILE = PROJECT_ROOT / "data" / "source_fingerprints.json"

YEAR = re.compile(r"(?<!\d)(20\d\d)(?!\d)")  # a year like 2025, not part of a longer number
HEADER_SEPARATOR = "-" * 60


@dataclass
class Finding:
    source_id: str
    kind: str      # "newer edition", "page changed", "no fingerprint", "hand-saved file", "download failed"
    detail: str


def fingerprint(text: str) -> str:
    """A short hash of the text, ignoring all whitespace.

    Spaces are left out completely, not just collapsed: a newer pypdf version read the same
    BOE PDF with one extra space ("________ 9697"), which is a false "page changed". Words,
    numbers and punctuation still count, so a real change to a rate or a rule is caught.
    """
    # The "## " that download_sources.py puts before a heading is ours, not the page's.
    text = re.sub(r"^#{2,4} ", "", text, flags=re.MULTILINE)
    normalised = re.sub(r"\s+", "", text)
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:16]


def read_saved_file(path: Path) -> tuple[dict, str]:
    """('TITLE: ...' header fields, text) of a file in data/raw/ or data/manual/."""
    header, _, text = path.read_text(encoding="utf-8").partition(HEADER_SEPARATOR + "\n")
    fields = {}
    for line in header.splitlines():
        key, _, value = line.partition(": ")
        fields[key.strip().lower()] = value.strip()
    return fields, text


def next_edition_url(url: str) -> str | None:
    """'.../irpf-2025/...' -> '.../irpf-2026/...' (the newest year in the path + 1), or None.

    Only the path counts, not the query string: in "act.php?id=BOE-A-2013-10074" the year is
    part of a law's id, and BOE-A-2014-10074 would be a different law, not a newer edition.
    """
    path_start = url.find("/", url.find("//") + 2)
    query_start = url.find("?") if "?" in url else len(url)
    path, query = url[path_start:query_start], url[query_start:]
    years = [int(y) for y in YEAR.findall(path)]
    if not years:
        return None
    newest = max(years)
    return url[:path_start] + YEAR.sub(lambda m: str(newest + 1) if int(m.group(1)) == newest else m.group(1), path) + query


def url_exists(url: str) -> bool:
    """Does the server have a real page at this URL (not an error page or a redirect home)?"""
    try:
        response = requests.get(url, headers=HEADERS, timeout=30, allow_redirects=True)
    except requests.RequestException:
        return False
    # Some sites answer a missing page with a redirect to their home or search page:
    # only count it if we landed on the URL we asked for.
    if not response.ok or response.url.rstrip("/") != url.rstrip("/"):
        return False
    # ...and some answer it with a normal page that says "not found".
    title = re.search(r"<title>(.*?)</title>", response.text[:5000], re.IGNORECASE | re.DOTALL)
    return not (title and re.search(r"no encontrad|not found|error", title.group(1), re.IGNORECASE))


def check_new_editions(sources: list[dict], exists=url_exists) -> list[Finding]:
    findings = []
    for source in sources:
        candidate = next_edition_url(source["url"])
        if candidate and exists(candidate):
            findings.append(Finding(source["id"], "newer edition", f"{candidate} exists (we use {source['url']})"))
    return findings


def check_changed_pages(sources: list[dict], saved: dict[str, str], fetch=fetch_text) -> list[Finding]:
    findings = []
    for source in sources:
        if source["id"] not in saved:
            findings.append(Finding(source["id"], "no fingerprint", "nothing to compare with yet: download it, then run --save-fingerprints"))
            continue
        try:
            text = fetch(source["url"])
        except Exception as error:  # a page that is down is worth knowing about, but not fatal
            findings.append(Finding(source["id"], "download failed", str(error)[:200]))
            continue
        if fingerprint(text) != saved[source["id"]]:
            findings.append(Finding(source["id"], "page changed", f"the text at {source['url']} differs from the indexed copy"))
        time.sleep(1)  # be polite to the servers
    return findings


def check_manual_files(manual_dir: Path = MANUAL_DIR, today: date | None = None) -> list[Finding]:
    today = today or date.today()
    findings = []
    for path in sorted(manual_dir.glob("*.txt")):
        fields, _ = read_saved_file(path)
        saved_on = fields.get("downloaded", "")
        named_years = [int(y) for y in YEAR.findall(path.stem)]
        if saved_on[:4].isdigit() and int(saved_on[:4]) < today.year:
            findings.append(Finding(path.stem, "hand-saved file", f"saved on {saved_on}: re-save it from {fields.get('url', 'the page')}"))
        elif named_years and max(named_years) < today.year:
            findings.append(Finding(path.stem, "hand-saved file", f"named after {max(named_years)}: check {fields.get('url', 'the page')} for {today.year} figures"))
    return findings


def fingerprints_from_raw(raw_dir: Path = RAW_DIR) -> dict[str, str]:
    """Fingerprints of the downloaded files the index was built from."""
    return {path.stem: fingerprint(read_saved_file(path)[1]) for path in sorted(raw_dir.glob("*.txt"))}


STALE_EXIT_CODE = 2


def stale(findings: list[Finding]) -> bool:
    """Is anything actually out of date (not just a page that couldn't be downloaded)?"""
    return any(f.kind != "download failed" for f in findings)


def report(findings: list[Finding], today: date | None = None) -> str:
    today = today or date.today()
    if not findings:
        return f"All official sources are current as of {today.isoformat()}."
    lines = [f"Official sources to check ({today.isoformat()}):", ""]
    for kind in ("newer edition", "page changed", "no fingerprint", "hand-saved file", "download failed"):
        group = [f for f in findings if f.kind == kind]
        if group:
            lines.append(f"### {kind.capitalize()} ({len(group)})")
            lines += [f"- `{f.source_id}`: {f.detail}" for f in group]
            lines.append("")
    lines += [
        "To update: change the URL in data/sources.json (or re-save the file in data/manual/), run",
        "download_sources.py --only <ids>, split_into_chunks.py, build_vector_store.py, then",
        "check_freshness.py --save-fingerprints and eval_answers.py, and open a PR.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether the official sources are still current.")
    parser.add_argument("--save-fingerprints", action="store_true", help="record the texts in data/raw/ as the current ones")
    parser.add_argument("--report", help="also write the report to this Markdown file")
    args = parser.parse_args()

    if args.save_fingerprints:
        saved = fingerprints_from_raw()
        if not saved:
            sys.exit("data/raw/ is empty: run download_sources.py first.")
        FINGERPRINTS_FILE.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Saved {len(saved)} fingerprints to {FINGERPRINTS_FILE.relative_to(PROJECT_ROOT)}")
        return

    sources = load_sources()
    saved = json.loads(FINGERPRINTS_FILE.read_text(encoding="utf-8")) if FINGERPRINTS_FILE.exists() else {}
    print(f"Checking {len(sources)} sources and the hand-saved files...", file=sys.stderr)
    findings = check_new_editions(sources) + check_changed_pages(sources, saved) + check_manual_files()
    text = report(findings)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    # Exit code 2 = something needs a look. Not 1: Python exits with 1 when the script itself
    # crashes, and the monthly workflow must not mistake a crash for "pages changed".
    # A page that couldn't be downloaded alone doesn't count (one UGE page blocks GitHub's
    # servers every time), so it can't keep an issue open on its own; it's still listed
    # whenever there is a real finding.
    sys.exit(STALE_EXIT_CODE if stale(findings) else 0)


if __name__ == "__main__":
    main()
