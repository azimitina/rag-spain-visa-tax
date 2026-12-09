"""
A small web API around ask.py, so a React app can ask questions with fetch().

Frontend analogies:
  FastAPI route      An Express handler: @app.post("/ask") is app.post("/ask", ...).
  Pydantic model     A TypeScript type that is ALSO checked at runtime (like zod). A request
                     that doesn't match is rejected with a 422 before our code runs.
  Depends(...)       Like useContext: the handler asks for what it needs, and tests can
                     swap in a fake provider.
  lifespan           Runs once at server start, like a module-level setup in a Node server.
  CORS middleware    Same as the `cors` npm package.

The API is stateless: the React app keeps the conversation in its state and sends the
earlier turns back as `history` with each question.

Run it from the project folder:
    uvicorn api:app --app-dir scripts --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

import logging
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAIError
from pydantic import BaseModel, StringConstraints

from ask import HISTORY_TURNS, answer_question, get_chat_model, get_keyword_index, group_sources
from vector_store import BUILD_HELP, explain_openai_error, get_vector_store, index_is_empty

logger = logging.getLogger("uvicorn.error")  # shows up in the uvicorn terminal

# Where the React dev server may run (Vite uses 5173, Create React App / Next use 3000).
# Override with a shell variable (not .env): CORS_ORIGINS=https://my-site.com uvicorn ...
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"


def get_origins() -> list[str]:
    return [o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]


# --- request and response shapes ("types") ------------------------------------------------

# Trimmed, not empty, and capped so nobody can send a whole book to the paid model.
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
PastAnswer = Annotated[str, StringConstraints(max_length=20_000)]


class Turn(BaseModel):
    question: Question
    answer: PastAnswer


class AskRequest(BaseModel):
    question: Question
    history: list[Turn] = []  # earlier turns, oldest first; only the last few are used


class Source(BaseModel):
    numbers: list[int]         # the [1], [2] citation numbers that point to this page
    title: str
    url: str
    similarity: float | None   # None = found by keyword search only
    downloaded: str | None = None  # when the page's text was saved (YYYY-MM-DD)


class AskResponse(BaseModel):
    question: str
    standalone_question: str   # the follow-up rewritten as a full question
    answer: str                # the full text; send this back in `history`
    answer_en: str
    answer_es: str
    sources: list[Source]
    # "I don't know": answered, or why not. out_of_scope = not about Spanish visas/taxes;
    # weak_match = no official page matches closely; model = the pages found don't answer it.
    status: Literal["answered", "out_of_scope", "weak_match", "model"]
    confidence: float | None   # best similarity of the pages found (0 to 1), None if no search ran


class HealthResponse(BaseModel):
    status: str
    chunks: int                # how many chunks the vector database holds


# --- shared objects, created once at startup -----------------------------------------------

@dataclass
class Services:
    store: Any
    llm: Any
    keyword_index: Any


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Opening Chroma and building the keyword index is slow, so do it once, not per request.
    app.state.services = Services(get_vector_store(), get_chat_model(), get_keyword_index())
    if index_is_empty(app.state.services.store):
        logger.warning(BUILD_HELP)
    yield  # the server runs while we are paused here


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]

app = FastAPI(title="Spain Visa & Tax Assistant", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# --- helpers --------------------------------------------------------------------------------

def split_languages(answer: str) -> tuple[str, str]:
    """Split "## English ... ## Español ..." into its two parts.

    If the model ignored the format, the whole text goes in the English part, so the UI
    always has something to show.
    """
    match = re.fullmatch(r"\s*## English[ \t]*\n(.*?)^## Español[ \t]*\n(.*)", answer, re.DOTALL | re.MULTILINE)
    if not match:
        return answer.strip(), ""
    return match[1].strip(), match[2].strip()


# --- routes -----------------------------------------------------------------------------------
# Plain `def`, not `async def`: the OpenAI and Chroma calls block, and FastAPI runs plain
# functions in a thread pool so one slow question doesn't freeze the others.

@app.get("/health")
def health(services: ServicesDep) -> HealthResponse:
    """Is the server up and is the search index there? Makes no paid API calls."""
    chunks = services.store._collection.count()
    return HealthResponse(status="ok" if chunks else "empty_index", chunks=chunks)


@app.post("/ask")
def ask_route(body: AskRequest, services: ServicesDep) -> AskResponse:
    if index_is_empty(services.store):
        # Without this, every question would get "I don't know", which hides the real problem.
        raise HTTPException(status_code=503, detail=BUILD_HELP)
    history = [(turn.question, turn.answer) for turn in body.history[-HISTORY_TURNS:]]
    try:
        result = answer_question(body.question, services.store, services.llm, history, services.keyword_index)
    except OpenAIError as error:
        # Log the details here; the browser only gets a plain message (never the key).
        logger.exception("OpenAI call failed")
        raise HTTPException(status_code=502, detail=explain_openai_error(error))
    answer_en, answer_es = split_languages(result.answer)
    return AskResponse(
        question=result.question,
        standalone_question=result.standalone,
        answer=result.answer,
        answer_en=answer_en,
        answer_es=answer_es,
        sources=[Source(**page) for page in group_sources(result.results)],
        status=result.status,
        confidence=None if result.confidence is None else round(result.confidence, 3),
    )
