"""Application health and dense, keyword, and hybrid search."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import BoundedSemaphore, Lock
from time import monotonic
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Response

from backend.agents.models import ResearchRequest, ResearchState
from backend.agents.service import PlanningService, ResearchRunError
from backend.agents.workflow import ResearchResult, run_research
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
from backend.tools.models import ToolCall, ToolRecord
from backend.tools.service import RetrievalTools

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    engine_lock = Lock()
    research_slots = BoundedSemaphore(2)

    @asynccontextmanager
    async def lifespan(app):
        app.state.research_executor = ThreadPoolExecutor(max_workers=2)
        try:
            yield
        finally:
            await asyncio.to_thread(app.state.research_executor.shutdown, wait=True)
            if app.state.answer_service is not None:
                app.state.answer_service.close()
            if app.state.search_engine is not None:
                app.state.search_engine.close()

    app = FastAPI(
        title="EvidenceGraph",
        version="0.1.0",
        description="Evidence-grounded search, cited answers, plans and typed retrieval tools.",
        lifespan=lifespan,
    )
    app.state.search_engine = None
    app.state.answer_service = None
    app.state.planning_service = PlanningService(settings)

    @app.post("/research/plan", response_model=ResearchState, tags=["research"])
    def plan_research(request: ResearchRequest, response: Response) -> ResearchState:
        result = app.state.planning_service.plan(request)
        if result.status == "blocked":
            response.status_code = result.error_status_code or 502
        return result

    @app.get("/research/runs/{run_id}", response_model=list[ResearchState], tags=["research"])
    def research_snapshots(run_id: UUID):
        snapshots = app.state.planning_service.snapshots(run_id)
        if snapshots is None:
            raise HTTPException(404, "Run not found; run history is retained in memory only")
        return snapshots

    def get_search_engine():
        with engine_lock:
            if app.state.search_engine is None:
                app.state.search_engine = SearchEngine(settings)
        return app.state.search_engine

    app.state.retrieval_tools = RetrievalTools(get_search_engine, settings)

    @app.post("/research/answer", response_model=ResearchResult, tags=["research"])
    async def research_answer(request: ResearchRequest, response: Response) -> ResearchResult:
        if not research_slots.acquire(blocking=False):
            raise HTTPException(429, "Research workers are busy")
        run_id = uuid4()
        deadline = monotonic() + request.limits.max_wall_seconds
        try:
            worker = app.state.research_executor.submit(
                run_research,
                request,
                run_id,
                deadline,
                app.state.planning_service,
                app.state.retrieval_tools,
            )
        except RuntimeError:
            research_slots.release()
            raise HTTPException(503, "Research worker is unavailable") from None
        worker.add_done_callback(lambda _: research_slots.release())
        try:
            result = await asyncio.wait_for(
                asyncio.wrap_future(worker), timeout=max(0, deadline - monotonic())
            )
        except TimeoutError:
            raise HTTPException(
                504, {"message": "Research time limit reached", "run_id": str(run_id)}
            ) from None
        if result.state.status == "blocked":
            response.status_code = result.state.error_status_code or 502
        return result

    @app.post("/research/runs/{run_id}/retrieve", response_model=ResearchState, tags=["research"])
    def retrieve_research_evidence(run_id: UUID) -> ResearchState:
        try:
            return app.state.planning_service.retrieve(run_id, app.state.retrieval_tools)
        except ResearchRunError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc

    @app.post("/research/runs/{run_id}/tools", response_model=ToolRecord, tags=["research"])
    def execute_research_tool(run_id: UUID, call: ToolCall, response: Response) -> ToolRecord:
        try:
            record = app.state.planning_service.execute_tool(
                run_id, call, app.state.retrieval_tools
            )
        except ResearchRunError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        if record.error:
            response.status_code = record.error.http_status
        return record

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
        return answer_request(request, verify_claims=False)

    @app.post(
        "/ask/verified",
        response_model=AnswerResponse,
        tags=["answers"],
        summary="Answer with citation-attribution checks",
        description="Withhold claims with ambiguous named-method attribution. "
        "This is not a semantic entailment or factual-accuracy guarantee.",
    )
    def ask_verified(request: AskRequest) -> AnswerResponse:
        return answer_request(request, verify_claims=True)

    @app.post(
        "/ask/evidence-checked",
        response_model=AnswerResponse,
        tags=["answers"],
        summary="Answer with an experimental claim-to-evidence assessment",
    )
    def ask_evidence_checked(request: AskRequest) -> AnswerResponse:
        return answer_request(request, verify_claims=True, verify_support=True)

    def answer_request(
        request: AskRequest, *, verify_claims: bool, verify_support: bool = False
    ) -> AnswerResponse:
        try:
            search_engine = get_search_engine()
            with engine_lock:
                if app.state.answer_service is None:
                    app.state.answer_service = AnswerService(search_engine, settings)
            if verify_support:
                return app.state.answer_service.answer(request, verify_support=True)
            if verify_claims:
                return app.state.answer_service.answer(request, verify_claims=True)
            return app.state.answer_service.answer(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (SearchUnavailable, GenerationUnavailable) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except GenerationFailed as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return app


app = create_app()
