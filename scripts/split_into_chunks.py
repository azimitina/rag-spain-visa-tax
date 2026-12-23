"""
Split the downloaded texts into small chunks, keeping where each one came from.

Why chunks?
  An LLM can't read all our documents for every question, and a whole document is
  too "blurry" to search well. So we cut each document into small pieces (chunks).
  Later each chunk becomes a vector, and for a question we fetch only the
  few chunks that match best. Each chunk carries metadata (source, URL, title...)
  so the final answer can say exactly where the information came from.

  Frontend analogy: it's like virtualizing a huge list. You don't render 10,000 rows,
  you render the few visible ones. Here we don't send 14 documents to the LLM,
  only the few chunks relevant to the question.

What this script does:
  1. Reads every .txt file in data/raw/ (made by download_sources.py) and data/manual/
     (pages saved by hand from a browser)
  2. Separates the header (TITLE, AREA, URL, DOWNLOADED) from the text
  3. Splits the text into chunks with LangChain's RecursiveCharacterTextSplitter
  4. Saves all chunks, with their metadata, to data/chunks/chunks.jsonl

Run it from the project folder:
    python scripts/split_into_chunks.py
"""

import re                             # find the heading lines
import json                          # write each chunk as one JSON line
from pathlib import Path             # nicer way to work with file paths

from langchain_core.documents import Document                         # text + metadata, LangChain's basic unit
from langchain_text_splitters import RecursiveCharacterTextSplitter  # the splitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
# Pages saved by hand from a browser (sites that block scripts), same file format.
MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
OUTPUT_FILE = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"

# --- The two most important settings -------------------------------------------
#
# CHUNK_SIZE: the maximum length of one chunk, in characters.
#   Too big   -> one chunk mixes several topics, so its vector is "blurry" and search
#                gets worse. It also costs more tokens when we send it to the LLM.
#   Too small -> a chunk loses its context ("El plazo es de 20 días" ... plazo of what?).
#   ~1000 characters is roughly 1-2 paragraphs (about 250 tokens), a good start for
#   legal/administrative text where one rule usually fits in a paragraph or two.
#
# CHUNK_OVERLAP: how many characters the end of one chunk repeats at the start of the next.
#   If a sentence falls right on the cut, the overlap makes sure it appears whole in
#   at least one chunk. Like a carousel showing a bit of the previous slide, so you
#   don't lose your place. 10-20% of CHUNK_SIZE is the usual choice.
#
# Later we'll measure with real questions (evaluation) and tune these numbers.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# The splitter tries these separators in order: first it cuts at blank lines
# (between sections/pages), then at line breaks (paragraphs), then at the end of
# sentences, then at spaces. It only falls back to the next one when a piece is
# still bigger than CHUNK_SIZE. So chunks follow the natural structure of the text
# whenever possible. That's the "recursive" part of the name.
# (Cutting at every section heading too was tried: it left chunks with nothing but a page
# title in them. Chunks get their section as a label instead, see add_sections.)
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

HEADER_SEPARATOR = "-" * 60  # the line download_sources.py writes under the header


SOURCES_FILE = PROJECT_ROOT / "data" / "sources.json"


def source_titles() -> dict[str, str]:
    """{source id: title} from data/sources.json (hand-saved pages keep the title in their header)."""
    if not SOURCES_FILE.exists():
        return {}
    return {s["id"]: s["title"] for s in json.loads(SOURCES_FILE.read_text(encoding="utf-8"))}


def source_sections() -> dict[str, dict[str, str]]:
    """{source id: {how a paragraph starts: section name}} from data/sources.json.

    For pages that start a section with a sentence instead of a real heading. The modelo 130
    page does: "Los contribuyentes en estimación directa..." and "...en estimación objetiva..."
    are plain paragraphs, and the rules under them start with the same words.
    """
    if not SOURCES_FILE.exists():
        return {}
    return {s["id"]: s["sections"] for s in json.loads(SOURCES_FILE.read_text(encoding="utf-8")) if "sections" in s}


def load_document(path: Path) -> Document:
    """Read one file from data/raw/ and turn it into a LangChain Document.

    A Document is just two things: page_content (the text) and metadata (a dict).
    Think of it like a React element: content plus props.
    """
    raw = path.read_text(encoding="utf-8")
    header, _, text = raw.partition(HEADER_SEPARATOR + "\n")

    # Header lines look like "TITLE: ..." -> {"title": "..."}
    fields = {}
    for line in header.splitlines():
        key, _, value = line.partition(": ")
        fields[key.strip().lower()] = value.strip()

    metadata = {
        "source_id": path.stem,          # file name without .txt, same as the id in sources.json
        # sources.json wins, so a clearer title takes effect without downloading the page again.
        "title": source_titles().get(path.stem) or fields.get("title", ""),
        "area": fields.get("area", ""),  # "visa" or "tax", useful to filter searches later
        "url": fields.get("url", ""),
        "downloaded": fields.get("downloaded", ""),
    }
    return Document(page_content=text.strip(), metadata=metadata)


def find_source_files(raw_dir: Path = RAW_DIR, manual_dir: Path = MANUAL_DIR) -> list[Path]:
    """All downloaded files plus the hand-saved ones, sorted by name."""
    return sorted([*raw_dir.glob("*.txt"), *manual_dir.glob("*.txt")], key=lambda p: p.name)


MAX_HEADING = 100  # some "headings" on the official pages are a whole paragraph
HEADING = re.compile(r"^(#{2,4}) (.+)$", re.MULTILINE)


def find_sections(text: str, starts: dict[str, str] | None = None) -> list[tuple[int, str]]:
    """[(where it starts, "Plazos > Primer trimestre")] for each heading, with the headings above it.

    Like building breadcrumbs from a page's h2 / h3 / h4. starts adds sections that begin
    with a plain paragraph (see source_sections).
    """
    sections, path = [], {}
    for match in HEADING.finditer(text):
        level = len(match.group(1))
        path = {depth: name for depth, name in path.items() if depth < level}
        name = match.group(2).strip()
        path[level] = name if len(name) <= MAX_HEADING else f"{name[:MAX_HEADING].rsplit(' ', 1)[0]}…"
        sections.append((match.start(), " > ".join(path[depth] for depth in sorted(path))))
    for start, name in (starts or {}).items():
        sections += [(match.start(), name) for match in re.finditer(rf"^{re.escape(start)}", text, re.MULTILINE)]
    return sorted(sections)


def main_section(sections: list[tuple[int, str]], start: int, end: int) -> str | None:
    """The section that covers most of text[start:end], or None (text before the first heading)."""
    marks = [(0, None), *sections, (end, None)]
    covered: dict[str | None, int] = {}
    for (at, name), (following, _next) in zip(marks, marks[1:]):
        covered[name] = covered.get(name, 0) + max(0, min(end, following) - max(start, at))
    return max(covered, key=covered.get)


def add_sections(chunks: list[Document], documents: list[Document]) -> None:
    """Give each chunk metadata["section"], and take the "## " markers out of its text.

    A chunk can hold parts of two sections, so it gets the one that fills most of it. The
    characters repeated from the chunk before (the overlap) don't count.
    """
    texts = {doc.metadata["source_id"]: doc.page_content for doc in documents}
    sections = {source_id: find_sections(text, source_sections().get(source_id)) for source_id, text in texts.items()}
    ends: dict[str, int] = {}  # source_id -> where the previous chunk ended
    for chunk in chunks:
        source_id, start = chunk.metadata["source_id"], chunk.metadata["start_index"]
        end = start + len(chunk.page_content)
        section = main_section(sections[source_id], max(start, ends.get(source_id, 0)), end)
        ends[source_id] = end
        if section:
            chunk.metadata["section"] = section
        chunk.page_content = HEADING.sub(r"\2", chunk.page_content)


def make_chunks(documents: list[Document]) -> list[Document]:
    """Split documents into chunks and give each one a stable id."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
        add_start_index=True,  # store where each chunk starts in the original text
    )
    # split_documents copies each document's metadata onto all of its chunks.
    chunks = splitter.split_documents(documents)
    add_sections(chunks, documents)

    # Give every chunk a stable, readable id like "visa-uge-teletrabajadores-faqs#3".
    # The vector database needs a unique id per chunk, and it's handy for citing.
    counters: dict[str, int] = {}
    for chunk in chunks:
        source_id = chunk.metadata["source_id"]
        index = counters.get(source_id, 0)
        counters[source_id] = index + 1
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{source_id}#{index}"
    return chunks


SOURCES_FILE = PROJECT_ROOT / "data" / "sources.json"


def missing_downloads(raw_dir: Path = RAW_DIR, sources_file: Path = SOURCES_FILE) -> list[str]:
    """Ids in sources.json with no file in data/raw/ (their download failed or never ran)."""
    with open(sources_file, encoding="utf-8") as f:
        ids = [source["id"] for source in json.load(f)]
    downloaded = {path.stem for path in raw_dir.glob("*.txt")}
    return [source_id for source_id in ids if source_id not in downloaded]


def main() -> None:
    if not any(RAW_DIR.glob("*.txt")):
        # Without this, only the few hand-saved pages in data/manual/ would be chunked.
        raise SystemExit("No downloaded pages in data/raw/. Run this first: python scripts/download_sources.py")
    missing = missing_downloads()
    if missing:
        print(f"WARNING: {len(missing)} source(s) in data/sources.json are not downloaded, so they won't be searched:")
        print(f"  {', '.join(missing)}")
        print(f"  Download them: python scripts/download_sources.py --only {','.join(missing)}\n")
    files = find_source_files()

    documents = [load_document(path) for path in files]
    print(f"Loaded {len(documents)} documents.\n")

    chunks = make_chunks(documents)
    counters: dict[str, int] = {}
    for chunk in chunks:
        source_id = chunk.metadata["source_id"]
        counters[source_id] = counters.get(source_id, 0) + 1

    # Save as JSON Lines: one JSON object per line. Easy to read back, easy to inspect.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            record = {"text": chunk.page_content, "metadata": chunk.metadata}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")  # ensure_ascii=False keeps á, ñ readable

    # A small report, so we can see if the numbers make sense.
    for doc in documents:
        source_id = doc.metadata["source_id"]
        print(f"  {source_id}: {len(doc.page_content):,} chars -> {counters.get(source_id, 0)} chunks")
    sizes = [len(chunk.page_content) for chunk in chunks]
    print(f"\nDone: {len(chunks)} chunks saved to {OUTPUT_FILE.relative_to(PROJECT_ROOT)}")
    print(f"Chunk size: min {min(sizes)}, average {sum(sizes) // len(sizes)}, max {max(sizes)} characters")


if __name__ == "__main__":
    main()
