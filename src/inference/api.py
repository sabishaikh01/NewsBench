"""Serve the NewsBench interface and a checksum-verified ONNX classifier."""

from __future__ import annotations

import logging
import mimetypes
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .predictor import MAX_BATCH, MAX_CHARS, InvalidArticle, Prediction, Predictor

logger = logging.getLogger("uvicorn.error.newsbench")
WEB = Path(__file__).resolve().with_name("web")
REPORT = WEB.parents[2] / "reports" / "full" / "report.html"
PAGE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}
Article = Annotated[
    str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=MAX_CHARS)
]


class SingleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Article


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[Article] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class BodyLimit:
    """Bound JSON parsing even for chunked requests without a Content-Length."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        size = 0

        async def bounded_receive() -> Message:
            nonlocal size
            message = await receive()
            if message["type"] == "http.request":
                size += len(message.get("body", b""))
                if size > 2 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Request exceeds 2 MiB")
            return message

        await self.app(scope, bounded_receive, send)


def create_app(bundle_dir: Path | None = None) -> FastAPI:
    """Warm up the verified model before admitting requests. Fail closed on startup errors."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        bundle = bundle_dir or Path(os.environ.get("BUNDLE_DIR", "runs/full/bundle"))
        predictor = Predictor(bundle)
        predictor.predict(["Global news"])
        app.state.predictor = predictor
        logger.info("model_ready version=%s", predictor.manifest.version)
        try:
            yield
        finally:
            del app.state.predictor

    app = FastAPI(title="NewsBench", version="1.0.0", lifespan=lifespan)
    app.add_middleware(BodyLimit)
    # Some Windows installations lack a MIME mapping for self-hosted web fonts.
    mimetypes.add_type("font/woff2", ".woff2")
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    async def home() -> FileResponse:
        return FileResponse(WEB / "index.html", media_type="text/html", headers=PAGE_HEADERS)

    @app.get("/report", include_in_schema=False)
    async def report() -> FileResponse:
        return FileResponse(REPORT, media_type="text/html", headers=PAGE_HEADERS)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Never reflect submitted articles or arbitrary extra field names in errors.
        errors = [error["type"] for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    def run(texts: list[str]) -> list[Prediction]:
        predictor: Predictor = app.state.predictor
        start = time.perf_counter()
        try:
            predictions = predictor.predict(texts)
        except InvalidArticle as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        except Exception as error:
            logger.error("inference_failed error=%s", type(error).__name__)
            raise HTTPException(status_code=500, detail="Inference failed") from None
        logger.info(
            "prediction version=%s count=%d elapsed_ms=%.2f",
            predictor.manifest.version,
            len(texts),
            1000 * (time.perf_counter() - start),
        )
        return predictions

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": app.state.predictor.manifest.version}

    @app.post("/predict")
    def predict(payload: SingleRequest) -> Prediction:
        return run([payload.text])[0]

    @app.post("/batch")
    def batch(payload: BatchRequest) -> BatchResponse:
        return BatchResponse(predictions=run(payload.texts))

    return app


app = create_app()
