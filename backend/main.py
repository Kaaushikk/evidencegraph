"""Application health and dense, keyword, and hybrid search."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from threading import BoundedSemaphore, Lock
from time import monotonic
from uuid import UUID, uuid4

import psycopg
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from backend.agents.models import ResearchRequest, ResearchState
from backend.agents.service import PlanningService, ResearchRunError
from backend.agents.sessions import SessionConflict, SessionDetail, SessionStore, SessionSummary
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
from backend.http_limits import RequestLimits
from backend.retrieval.models import SearchRequest, SearchResponse, SearchUnavailable
from backend.retrieval.service import SearchEngine
from backend.tools.models import ToolCall, ToolRecord
from backend.tools.service import RetrievalTools

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    engine_lock = Lock()
    research_slots = BoundedSemaphore(2)

    @contextmanager
    def work_slot():
        if not research_slots.acquire(blocking=False):
            raise HTTPException(429, "Research workers are busy", headers={"Retry-After": "2"})
        try:
            yield
        finally:
            research_slots.release()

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
    app.state.session_store = SessionStore(settings)
    app.add_middleware(
        RequestLimits,
        requests_per_minute=settings.requests_per_minute,
        burst=settings.request_burst,
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _exc):
        return JSONResponse(
            {"detail": "Invalid request fields or limits; check the API schema"}, status_code=422
        )

    @app.post("/research/plan", response_model=ResearchState, tags=["research"])
    def plan_research(request: ResearchRequest, response: Response) -> ResearchState:
        with work_slot():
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

    def get_session(session_id: UUID):
        try:
            record = app.state.session_store.get(session_id)
        except psycopg.Error as exc:
            logger.warning("Research session storage unavailable (%s)", type(exc).__name__)
            raise HTTPException(503, "Research session storage is unavailable") from None
        if record is None:
            raise HTTPException(404, "Research session not found")
        return record

    def run_session(claim):
        store = app.state.session_store
        record = claim.record
        try:
            checkpoint = record.checkpoint
            remaining = (
                checkpoint.remaining_budget.wall_seconds
                if checkpoint
                else record.request.limits.max_wall_seconds
            )
            planner = PlanningService(
                settings,
                generator_factory=app.state.planning_service.generator_factory,
                checkpoint=lambda state: store.checkpoint(claim, state),
            )
            result = run_research(
                record.request,
                record.session_id,
                monotonic() + remaining,
                planner,
                app.state.retrieval_tools,
                resume_state=checkpoint,
            )
            if result.state.status == "blocked":
                budget = result.state.remaining_budget
                retryable = (
                    result.state.error_status_code in {429, 502, 503, 504}
                    and budget.model_calls > 0
                    and budget.output_tokens >= 128
                    and budget.wall_seconds > 0
                )
                store.fail(
                    claim,
                    result.state.tool_errors[-1]
                    if result.state.tool_errors
                    else "A research plan could not be completed.",
                    interrupted=retryable,
                )
            else:
                store.complete(claim, result)
        except Exception as exc:
            logger.warning("Research session interrupted (%s)", type(exc).__name__)
            try:
                store.fail(
                    claim,
                    "Research was interrupted. Resume from the saved checkpoint.",
                    interrupted=True,
                )
            except psycopg.Error:
                # The lost connection also releases its worker lock; a reader can recover it.
                pass
        finally:
            claim.connection.close()

    def start_session(record):
        if record.status in {"running", "completed", "failed"}:
            return record.detail()
        if not research_slots.acquire(blocking=False):
            raise HTTPException(
                429,
                "Research workers are busy; resume this saved session later",
                headers={"Retry-After": "2"},
            )
        try:
            claim = app.state.session_store.claim(record.session_id)
        except psycopg.Error:
            research_slots.release()
            raise HTTPException(503, "Research session storage is unavailable") from None
        if claim is None:
            research_slots.release()
            return get_session(record.session_id).detail()
        try:
            worker = app.state.research_executor.submit(run_session, claim)
        except RuntimeError:
            try:
                app.state.session_store.fail(
                    claim, "Research worker is unavailable", interrupted=True
                )
            finally:
                claim.connection.close()
                research_slots.release()
            raise HTTPException(503, "Research worker is unavailable") from None
        worker.add_done_callback(lambda _: research_slots.release())
        return claim.record.detail()

    @app.put(
        "/research/sessions/{session_id}",
        response_model=SessionDetail,
        status_code=202,
        tags=["research"],
    )
    def create_session(session_id: UUID, request: ResearchRequest):
        try:
            record = app.state.session_store.create(session_id, request)
        except SessionConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except psycopg.Error:
            raise HTTPException(503, "Research session storage is unavailable") from None
        return start_session(record)

    @app.get("/research/sessions", response_model=list[SessionSummary], tags=["research"])
    def list_sessions():
        try:
            return app.state.session_store.list_recent()
        except psycopg.Error:
            raise HTTPException(503, "Research session storage is unavailable") from None

    @app.get("/research/sessions/{session_id}", response_model=SessionDetail, tags=["research"])
    def read_session(session_id: UUID):
        return get_session(session_id).detail()

    @app.post(
        "/research/sessions/{session_id}/resume",
        response_model=SessionDetail,
        status_code=202,
        tags=["research"],
    )
    def resume_session(session_id: UUID):
        return start_session(get_session(session_id))

    @app.get("/research/sessions/{session_id}/events", tags=["research"])
    async def session_events(session_id: UUID, request: Request):
        initial = await asyncio.to_thread(get_session, session_id)

        async def stream():
            record = initial
            last_revision = -1
            heartbeat = monotonic()
            while not await request.is_disconnected():
                if record.revision != last_revision:
                    data = record.summary().model_dump_json()
                    yield f"id: {record.revision}\nevent: progress\ndata: {data}\n\n"
                    last_revision = record.revision
                    heartbeat = monotonic()
                if record.status != "running":
                    return
                if monotonic() - heartbeat >= 10:
                    yield ": keep-alive\n\n"
                    heartbeat = monotonic()
                await asyncio.sleep(0.5)
                try:
                    record = await asyncio.to_thread(get_session, session_id)
                except HTTPException:
                    return

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/research/answer", response_model=ResearchResult, tags=["research"])
    async def research_answer(request: ResearchRequest, response: Response) -> ResearchResult:
        if not research_slots.acquire(blocking=False):
            raise HTTPException(429, "Research workers are busy", headers={"Retry-After": "2"})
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
            with work_slot():
                return app.state.planning_service.retrieve(run_id, app.state.retrieval_tools)
        except ResearchRunError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc

    @app.post("/research/runs/{run_id}/tools", response_model=ToolRecord, tags=["research"])
    def execute_research_tool(run_id: UUID, call: ToolCall, response: Response) -> ToolRecord:
        try:
            with work_slot():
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
            with work_slot():
                return get_search_engine().search(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except SearchUnavailable as exc:
            logger.warning("Search unavailable (%s)", type(exc.__cause__).__name__)
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/ask", response_model=AnswerResponse, tags=["answers"])
    def ask(request: AskRequest) -> AnswerResponse:
        with work_slot():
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
        with work_slot():
            return answer_request(request, verify_claims=True)

    @app.post(
        "/ask/evidence-checked",
        response_model=AnswerResponse,
        tags=["answers"],
        summary="Answer with an experimental claim-to-evidence assessment",
    )
    def ask_evidence_checked(request: AskRequest) -> AnswerResponse:
        with work_slot():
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
