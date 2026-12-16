"""Application FastAPI. Phase 1 : /health, /version, puis POST /ask (section 1.4)."""

import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import FastAPI, Request, Response

from philodebat import __version__
from philodebat.config import get_settings
from philodebat.log import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.logging)

    app = FastAPI(
        title="Philodebat",
        version=__version__,
        description="Débats pédagogiques entre philosophes, ancrés dans leurs textes.",
    )

    @app.middleware("http")
    async def bind_request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex)
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/version")
    def version() -> dict[str, str]:
        return {"version": __version__, "mode": settings.mode}

    return app


app = create_app()
