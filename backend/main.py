"""Application health and dense, keyword, and hybrid search."""

import logging
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, Response

from backend.answers.models import (
    AnswerResponse,
    AskRequest,
    GenerationFailed,
    GenerationUnavailable,
)
from backend.answers.service import AnswerService
from backend.config import Settings
from backend.health import HealthReport, check_services
from backend.retrieval.models import SearchRequest, SearchResponse, SearchUnavailable
from backend.retrieval.service import SearchEngine

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    engine_lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        yield
        if app.state.answer_service is not None:
            app.state.answer_service.close()
        if app.state.search_engine is not None:
            app.state.search_engine.close()

    app = FastAPI(
        title="EvidenceGraph",
        version="0.1.0",
        description="Evidence-grounded research assistant. Day 5: cited baseline answers.",
        lifespan=lifespan,
    )
    app.state.search_engine = None
    app.state.answer_service = None

    def get_search_engine():
        with engine_lock:
            if app.state.search_engine is None:
                app.state.search_engine = SearchEngine(settings)
        return app.state.search_engine

    @app.get("/health/live", tags=["health"])
    async def liveness() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health", response_model=HealthReport, tags=["health"])
    async def readiness(response: Response) -> HealthReport:
        report = await check_services(settings)
        if report.status != "ready":
            response.status_code = 503
        return report

    @app.post("/search", response_model=SearchResponse, tags=["search"])
    def semantic_search(request: SearchRequest) -> SearchResponse:
        try:
            return get_search_engine().search(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except SearchUnavailable as exc:
            logger.warning("Search unavailable (%s)", type(exc.__cause__).__name__)
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/ask", response_model=AnswerResponse, tags=["answers"])
    def ask(request: AskRequest) -> AnswerResponse:
        try:
            search_engine = get_search_engine()
            with engine_lock:
                if app.state.answer_service is None:
                    app.state.answer_service = AnswerService(search_engine, settings)
            return app.state.answer_service.answer(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (SearchUnavailable, GenerationUnavailable) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except GenerationFailed as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return app


app = create_app()
