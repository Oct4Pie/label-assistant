import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from labelqa.answer import Answer, FakeProvider, HTTPProvider
from labelqa.config import Settings
from labelqa.corpus import read_labels, valid_identifier
from labelqa.opensearch import OpenSearch
from labelqa.search import Search, lexical_rerank
from labelqa.service import Assistant
from labelqa.store import Store

DIRECTORY = Path(__file__).parent
TEMPLATES = Jinja2Templates(directory=DIRECTORY / "templates")


QuestionText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=3, max_length=480)
]


class QuestionBodyLimit:
    """Bound both question endpoints before FastAPI parses JSON or form data."""

    max_bytes = 8 * 1024

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/") not in {"/api/ask", "/answer"}
        ):
            await self.app(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await JSONResponse({"detail": "Question request is too large"}, 413)(
                    scope, receive, send
                )
                return
            body.extend(chunk)
            if not message.get("more_body"):
                break

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: QuestionText
    drug: str | None = Field(default=None, min_length=1, max_length=120)


def make_assistant(settings: Settings, store: Store) -> Assistant:
    keyword = (
        OpenSearch(settings.opensearch_url, store).keyword
        if settings.keyword == "opensearch"
        else store.keyword
    )
    reranker = lexical_rerank
    if settings.onnx_dir:
        from labelqa.onnx_ranker import OnnxRanker

        reranker = OnnxRanker(settings.onnx_dir).rerank
    provider = FakeProvider() if settings.provider == "fake" else HTTPProvider(settings)
    return Assistant(settings, store, Search(store.vector, keyword, reranker), provider)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = Store(settings.database_conninfo())
        store.open()
        try:
            if settings.bootstrap:
                store.ingest(read_labels(settings.bootstrap))
            app.state.store = store
            app.state.assistant = make_assistant(settings, store)
            yield
        finally:
            store.close()

    app = FastAPI(
        title="FDA Label Assistant",
        version="0.1.0",
        lifespan=lifespan,
        description="Research and education only. This tool does not provide medical advice.",
    )
    app.add_middleware(QuestionBodyLimit)
    app.mount("/static", StaticFiles(directory=DIRECTORY / "static"), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index(request: Request) -> Response:
        return TEMPLATES.TemplateResponse(request, "index.html", {"provider": settings.provider})

    @app.post("/api/ask", response_model=Answer)
    def ask(item: Question, request: Request) -> Answer:
        assistant: Assistant = request.app.state.assistant
        return assistant.ask(item.question, item.drug).answer

    @app.post("/answer", response_class=HTMLResponse, include_in_schema=False)
    def answer_fragment(request: Request, question: Annotated[QuestionText, Form()]) -> Response:
        assistant: Assistant = request.app.state.assistant
        fragment = request.headers.get("HX-Request") == "true"
        return TEMPLATES.TemplateResponse(
            request,
            "answer.html" if fragment else "index.html",
            {
                "answer": assistant.ask(question).answer,
                "question": question,
                "provider": settings.provider,
            },
            headers={"Vary": "HX-Request"},
        )

    @app.get("/labels/{label_id}/{section}", response_class=HTMLResponse, include_in_schema=False)
    def source(label_id: str, section: str, request: Request, quote: str = "") -> Response:
        if not valid_identifier(label_id) or not valid_identifier(section):
            raise HTTPException(status_code=404)
        store: Store = request.app.state.store
        item = store.section(label_id, section)
        if item is None:
            return TEMPLATES.TemplateResponse(request, "missing.html", status_code=404)
        before, match, after = item["body"].partition(quote) if quote else (item["body"], "", "")
        return TEMPLATES.TemplateResponse(
            request,
            "source.html",
            {"label": item, "before": before, "match": match, "after": after},
        )

    @app.get("/health", include_in_schema=False)
    def health(request: Request) -> dict[str, str]:
        store: Store = request.app.state.store
        with store.pool.connection(timeout=1) as connection:
            connection.execute("SELECT 1")
        return {"status": "ok"}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(RequestValidationError)
    async def invalid_question(request: Request, error: RequestValidationError) -> Response:
        if request.url.path != "/answer":
            return await request_validation_exception_handler(request, error)
        fragment = request.headers.get("HX-Request") == "true"
        return TEMPLATES.TemplateResponse(
            request,
            "answer.html" if fragment else "index.html",
            {
                "question_error": "Enter a question between 3 and 480 characters.",
                "provider": settings.provider,
            },
            status_code=200 if fragment else 422,
            headers={"Vary": "HX-Request"},
        )

    @app.exception_handler(404)
    async def missing(request: Request, error: HTTPException) -> Response:
        return TEMPLATES.TemplateResponse(request, "missing.html", status_code=404)

    @app.exception_handler(OperationalError)
    @app.exception_handler(PoolTimeout)
    async def database_unavailable(request: Request, error: Exception) -> Response:
        logging.getLogger("uvicorn.error.labelqa").warning(
            "Database operation failed (%s)", type(error).__name__
        )
        return JSONResponse({"detail": "Database temporarily unavailable"}, status_code=503)

    return app


app = create_app()
