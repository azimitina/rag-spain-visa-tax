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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"   # gitignored, rebuildable

COLLECTION_NAME = "spain_visa_tax"   # a "collection" is like a table
EMBEDDING_MODEL = "text-embedding-3-small"  # cheap, fast, multilingual (our docs are Spanish)


def get_embeddings() -> OpenAIEmbeddings:
    # Like process.env in Node: load_dotenv() copies OPENAI_API_KEY from .env into the
    # environment, and OpenAIEmbeddings reads it from there. The key never appears in code.
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing. Add a line OPENAI_API_KEY=sk-... to the .env file in the project folder.")
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        # Measure closeness by cosine (angle), the usual choice for OpenAI embeddings.
        # Chroma then returns a "distance" where 0 = identical and bigger = less similar.
        collection_metadata={"hnsw:space": "cosine"},
    )
