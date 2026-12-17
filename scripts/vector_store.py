"""
Shared setup for the vector database, used by build_vector_store.py and search_samples.py.

Big ideas, in frontend terms:

  Embedding
    A function that turns text into a list of numbers (a "vector"), e.g. 1536 numbers
    for text-embedding-3-small. Texts with similar MEANING get similar numbers, even if
    they use different words or languages ("digital nomad visa" ~ "teletrabajo de
    carácter internacional"). Think of it as a hash function, except that similar
    inputs land close together instead of far apart.

  Vector
    A point in a space with 1536 dimensions. Hard to picture, so picture 2D: every chunk
    is a dot on a map, and chunks about the same topic sit in the same neighbourhood.

  Similarity search
    Embed the question too, then find the chunk-dots closest to the question-dot.
    "Closest" here means cosine similarity: the angle between two vectors. Same
    direction = same meaning. Like sorting a list by a score, except the score is
    "how close in meaning", not a string match.

  Vector database (Chroma)
    Stores each chunk's text + metadata + vector, and can find nearest neighbours fast.
    Ours is a local folder (data/chroma/), a bit like IndexedDB for vectors: it lives on
    disk, survives restarts, and we can delete and rebuild it from chunks.jsonl anytime.
"""

import os
from pathlib import Path

from dotenv import load_dotenv                 # reads .env into environment variables
from langchain_chroma import Chroma            # LangChain wrapper around the Chroma DB
from langchain_openai import OpenAIEmbeddings  # calls OpenAI's embedding API
from openai import AuthenticationError, RateLimitError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"   # gitignored, rebuildable

COLLECTION_NAME = "spain_visa_tax"   # a "collection" is like a table
# build_vector_store.py fills this one first and renames it to COLLECTION_NAME when it is
# complete, so a build that fails halfway never leaves the app with a half-empty index.
BUILDING_COLLECTION_NAME = "spain_visa_tax_building"
EMBEDDING_MODEL = "text-embedding-3-small"  # cheap, fast, multilingual (our docs are Spanish)


def get_embeddings() -> OpenAIEmbeddings:
    # Like process.env in Node: load_dotenv() copies OPENAI_API_KEY from .env into the
    # environment, and OpenAIEmbeddings reads it from there. The key never appears in code.
    load_dotenv(PROJECT_ROOT / ".env")
    check_api_key(os.environ.get("OPENAI_API_KEY", ""))
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, timeout=60, max_retries=2)  # 60 s: never hang on a dropped connection


KEY_HELP = (
    "Copy .env.example to .env in the project folder, then paste your own key after "
    "OPENAI_API_KEY= (create one at https://platform.openai.com/api-keys)."
)


def check_api_key(key: str) -> None:
    """Stop with a clear message if the key is missing or still the placeholder.

    Like a guard at the top of a Node server: `if (!process.env.OPENAI_API_KEY) exit(1)`.
    The messages never print the key itself.
    """
    key = key.strip()
    if not key:
        raise SystemExit(f"No OpenAI API key found. {KEY_HELP}")
    if key == "sk-..." or not key.startswith("sk-"):
        raise SystemExit(f"OPENAI_API_KEY in .env doesn't look like an OpenAI key (they start with sk-). {KEY_HELP}")


def explain_openai_error(error: Exception) -> str:
    """A plain-language message for a failed OpenAI call. Safe to show in the browser: no key."""
    if isinstance(error, AuthenticationError):
        return ("OpenAI rejected the API key in .env. Check that it was copied in full and is still "
                "active at https://platform.openai.com/api-keys, then restart.")
    if isinstance(error, RateLimitError):
        if getattr(error, "code", None) == "insufficient_quota":
            return ("Your OpenAI account has no credits left. Add some at "
                    "https://platform.openai.com/settings/organization/billing, then try again.")
        return "OpenAI is limiting requests right now. Wait a minute and try again."
    return "The AI service is unavailable. Please try again."


BUILD_HELP = (
    "The search index is empty. Build it once from the project folder: "
    "python scripts/download_sources.py, then python scripts/split_into_chunks.py, "
    "then python scripts/build_vector_store.py."
)


def index_is_empty(store) -> bool:
    return store._collection.count() == 0


def get_vector_store(collection_name: str = COLLECTION_NAME, embeddings=None) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        # Measure closeness by cosine (angle), the usual choice for OpenAI embeddings.
        # Chroma then returns a "distance" where 0 = identical and bigger = less similar.
        collection_metadata={"hnsw:space": "cosine"},
    )
