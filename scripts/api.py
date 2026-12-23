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
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAIError
from pydantic import BaseModel, Field, StringConstraints

from answer_format import split_languages
from ask import HISTORY_TURNS, answer_question, get_chat_model, get_keyword_index, group_sources
from vector_store import BUILD_HELP, CHUNKS_FILE, explain_openai_error, get_vector_store, index_is_empty

logger = logging.getLogger("uvicorn.error")  # shows up in the uvicorn terminal

# Where the React dev server may run (Vite uses 5173, Create React App / Next use 3000).
# Override with a shell variable (not .env): CORS_ORIGINS=https://my-site.com uvicorn ...
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"


def get_origins() -> list[str]:
    return [o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]


# Which Host headers the server answers to. The API only listens on this computer, and
# refusing other host names blocks "DNS rebinding" (a web page pointing its own domain at
# 127.0.0.1 to reach your local server). Override when deploying: ALLOWED_HOSTS=api.my-site.com
DEFAULT_HOSTS = "127.0.0.1,localhost"


def get_allowed_hosts() -> list[str]:
    return [h.strip() for h in os.environ.get("ALLOWED_HOSTS", DEFAULT_HOSTS).split(",") if h.strip()]


# Bigger requests are refused before they are read: the limits below already cap a real
# request at about 250,000 characters, so 1 MB leaves room for accents and JSON quoting.
MAX_BODY_BYTES = 1_000_000


# --- request and response shapes ("types") ------------------------------------------------

# Trimmed, not empty, and capped so nobody can send a whole book to the paid model.
MAX_QUESTION_LENGTH = 1000
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH)]
# The history sends back the *rewritten* question (standalone_question), which the server wrote
# itself and can be longer than what the user typed, so it gets its own, larger cap. Like not
# re-running a form's input validation on a value your own backend filled in.
PastQuestion = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
PastAnswer = Annotated[str, StringConstraints(max_length=20_000)]
MAX_HISTORY = 10  # the app only uses the last HISTORY_TURNS; this just stops huge requests


class Turn(BaseModel):
    question: PastQuestion
    answer: PastAnswer


class AskRequest(BaseModel):
    question: Question
    # earlier turns, oldest first; only the last few are used
    history: list[Turn] = Field(default=[], max_length=MAX_HISTORY)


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
    # ok, empty_index, or incomplete_index (fewer chunks than chunks.jsonl: a build stopped halfway)
    status: str
    chunks: int                # how many chunks the vector database holds
    expected_chunks: int | None = None  # how many chunks.jsonl has (None if the file is missing)


# --- shared objects, created once at startup -----------------------------------------------

@dataclass
class Services:
    store: Any
    llm: Any
    keyword_index: Any
    expected_chunks: int | None = None


def count_chunks_file(path=CHUNKS_FILE) -> int | None:
    """How many chunks split_into_chunks.py wrote, so /health can spot a half-built index."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


INCOMPLETE_HELP = (
    "The search index is incomplete ({chunks} of {expected} chunks), probably because a build "
    "stopped halfway. Run python scripts/build_vector_store.py again."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Opening Chroma and building the keyword index is slow, so do it once, not per request.
    app.state.setup_error = None
    try:
        app.state.services = Services(get_vector_store(), get_chat_model(), get_keyword_index(), count_chunks_file())
    except SystemExit as error:
        # A missing or malformed key: one clear line in the terminal instead of a traceback,
        # and the server keeps running so the web app can show the same message.
        app.state.services = None
        app.state.setup_error = str(error)
        logger.error(app.state.setup_error)
        yield
        return
    services = app.state.services
    if index_is_empty(services.store):
        logger.warning(BUILD_HELP)
    elif services.expected_chunks and services.store._collection.count() < services.expected_chunks:
        logger.warning(INCOMPLETE_HELP.format(chunks=services.store._collection.count(), expected=services.expected_chunks))
    yield  # the server runs while we are paused here


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(status_code=503, detail=getattr(request.app.state, "setup_error", None) or "The server isn't set up yet.")
    return services


ServicesDep = Annotated[Services, Depends(get_services)]

app = FastAPI(title="Spain Visa & Tax Assistant", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=get_allowed_hosts())


class LimitBodySize:
    """Refuse a request body over MAX_BODY_BYTES with a 413.

    Content-Length is checked first, so most big bodies are refused before reading. A body sent
    in chunks (Transfer-Encoding: chunked) has no Content-Length, so its bytes are counted as
    they arrive, and reading stops as soon as the limit is passed. Like a fetch wrapper that
    aborts a download over a size limit instead of trusting the size it was told.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        length = dict(scope.get("headers") or []).get(b"content-length", b"").decode()
        if length.isdigit() and int(length) > MAX_BODY_BYTES:
            return await self.too_large(scope, send)
        if length.isdigit():
            return await self.app(scope, receive, send)  # the server stops at Content-Length
        # No Content-Length: read the body here (at most MAX_BODY_BYTES), then hand it on.
        chunks, size, more = [], 0, True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return  # the client went away
            chunks.append(message.get("body", b""))
            size += len(chunks[-1])
            if size > MAX_BODY_BYTES:
                return await self.too_large(scope, send)
            more = message.get("more_body", False)
        body = b"".join(chunks)
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)

    @staticmethod
    async def too_large(scope, send):
        response = JSONResponse(status_code=413, content={"detail": "The request is too large."})
        await response(scope, None, send)


app.add_middleware(LimitBodySize)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    """A 422 that says which field was wrong, without echoing the input back.

    FastAPI's default 422 repeats the whole input: a 50,000-character question came back as a
    50 KB error, and text that can't be turned into valid UTF-8 crashed it with a 500.
    """
    detail = [{"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": e.get("type", "")} for e in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


# --- helpers --------------------------------------------------------------------------------

# --- routes -----------------------------------------------------------------------------------
# Plain `def`, not `async def`: the OpenAI and Chroma calls block, and FastAPI runs plain
# functions in a thread pool so one slow question doesn't freeze the others.

@app.get("/health")
def health(services: ServicesDep) -> HealthResponse:
    """Is the server up and is the search index there? Makes no paid API calls."""
    chunks = services.store._collection.count()
    expected = services.expected_chunks
    if not chunks:
        status = "empty_index"
    elif expected and chunks < expected:
        status = "incomplete_index"
    else:
        status = "ok"
    return HealthResponse(status=status, chunks=chunks, expected_chunks=expected)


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
