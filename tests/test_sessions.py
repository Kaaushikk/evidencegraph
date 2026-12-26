import json
import os
from time import monotonic
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_answers import evidence_response
from test_planning import example_plan

from backend.agents.models import ResearchRequest, RunLimits
from backend.agents.service import PlanningService
from backend.agents.sessions import SessionConflict, SessionStore
from backend.agents.workflow import run_research
from backend.answers.models import GenerationFailed, TokenUsage
from backend.answers.service import validate_draft
from backend.config import Settings
from backend.main import create_app
from backend.tools.service import RetrievalTools


class SimulatedInterrupt(RuntimeError):
    pass


def workflow_fixture(monkeypatch, settings):
    fact = "Agents keep verbal feedback in memory."
    response = evidence_response(fact)
    engine = MagicMock()
    engine.report = {"corpus_id": response.corpus_id, "index_id": response.index_id}
    engine.search.return_value = response
    monkeypatch.setattr(
        "backend.agents.workflow.load_snapshot", lambda _: (response.corpus_id, response.hits)
    )
    generator = MagicMock()

    def reply(_, payload, schema):
        if schema.__name__ == "ResearchPlan":
            data = example_plan().model_dump()
        elif schema.__name__ == "ConstrainedExcerptDraft":
            data = {
                "status": "answered",
                "claims": [{"text": fact, "evidence": ["S1E1"]}],
                "limitations": [],
            }
        else:
            data = {
                "decisions": [
                    {
                        "claim_index": 1,
                        "verdict": "supported",
                        "explanation": "The passage supports the claim.",
                    }
                ]
            }
        return schema.model_validate(data), TokenUsage(input_tokens=10, output_tokens=10), "fixture"

    generator.generate_structured.side_effect = reply
    request = ResearchRequest(
        question="Compare feedback mechanisms",
        limits=RunLimits(
            max_retrieval_rounds=1,
            max_search_calls=2,
        ),
    )
    return request, engine, generator, RetrievalTools(lambda: engine, settings)


def test_planning_checkpoint_charges_interrupted_model_attempt(monkeypatch):
    settings = Settings(_env_file=None)
    request, _, generator, _ = workflow_fixture(monkeypatch, settings)
    session_id = uuid4()
    saved = []

    def checkpoint(state):
        saved.append(state)
        if state.status == "ready" and state.model_calls == 1:
            raise SimulatedInterrupt()

    service = PlanningService(
        settings, generator_factory=lambda _: generator, checkpoint=checkpoint
    )
    with pytest.raises(SimulatedInterrupt):
        service.plan(request, run_id=session_id)
    previous = saved[-1]
    assert previous.remaining_budget.model_calls == request.limits.max_model_calls - 1
    assert (
        previous.remaining_budget.output_tokens
        == request.limits.max_output_tokens - settings.answer_max_output_tokens
    )
    generator.generate_structured.assert_not_called()
    resumed = PlanningService(settings, generator_factory=lambda _: generator).plan(
        request, run_id=session_id, resume_state=previous
    )
    assert resumed.status == "planned" and resumed.model_calls == 2
    assert resumed.remaining_budget.output_tokens == previous.remaining_budget.output_tokens - 10


def test_resume_synthesis_reuses_retrieval_and_conservatively_charges_attempt(monkeypatch):
    settings = Settings(_env_file=None)
    request, engine, generator, tools = workflow_fixture(monkeypatch, settings)
    session_id = uuid4()
    saved = []

    def checkpoint(state):
        saved.append(state)
        if state.trace and state.trace[-1].node == "synthesize" and state.model_calls == 2:
            raise SimulatedInterrupt()

    service = PlanningService(
        settings, generator_factory=lambda _: generator, checkpoint=checkpoint
    )
    with pytest.raises(SimulatedInterrupt):
        run_research(request, session_id, monotonic() + 60, service, tools)
    previous = saved[-1]
    assert previous.retrieval_stop_reason == "round_limit" and previous.search_calls == 2
    assert engine.search.call_count == 2 and previous.model_calls == 2
    resumed = run_research(
        request,
        session_id,
        monotonic() + 60,
        PlanningService(settings, generator_factory=lambda _: generator),
        tools,
        resume_state=previous,
    )
    assert engine.search.call_count == 2
    assert resumed.state.tool_history == previous.tool_history
    assert resumed.state.model_calls == 4 and resumed.answer.status == "answered"
    assert resumed.state.remaining_budget.output_tokens <= previous.remaining_budget.output_tokens
    validate_draft(resumed.answer, resumed.sources)


@pytest.mark.skipif(os.getenv("EG_TEST_POSTGRES") != "1", reason="Requires local PostgreSQL")
def test_postgres_checkpoint_after_interruption_resumes_pending_round_and_survives_restart(
    monkeypatch,
):
    settings = Settings()
    request, engine, generator, tools = workflow_fixture(monkeypatch, settings)
    session_id = uuid4()
    store = SessionStore(settings)
    claim = None
    try:
        assert store.create(session_id, request).status == "pending"
        assert store.create(session_id, request).revision == 0
        with pytest.raises(SessionConflict):
            store.create(session_id, ResearchRequest(question="Different question"))
        claim = store.claim(session_id)
        assert claim is not None
        other_store = SessionStore(settings)
        assert other_store.get(session_id).status == "running"
        assert other_store.claim(session_id) is None

        def save_then_interrupt(state):
            store.checkpoint(claim, state)
            if state.search_calls == 1 and state.pending_searches:
                raise SimulatedInterrupt()

        planner = PlanningService(
            settings, generator_factory=lambda _: generator, checkpoint=save_then_interrupt
        )
        with pytest.raises(SimulatedInterrupt):
            run_research(request, session_id, monotonic() + 60, planner, tools)
        claim.connection.close()
        interrupted = other_store.get(session_id)
        assert interrupted.status == "interrupted"
        previous = interrupted.checkpoint
        assert previous.retrieval_rounds == 1 and previous.search_calls == 1
        assert len(previous.pending_searches) == 1

        app = create_app(settings)
        app.state.search_engine = engine
        app.state.planning_service = PlanningService(
            settings, generator_factory=lambda _: generator
        )
        url = f"/research/sessions/{session_id}"
        with TestClient(app) as client:
            assert client.get(url).json()["status"] == "interrupted"
            response = client.post(f"{url}/resume")
            assert response.status_code == 202
            stream = client.get(f"{url}/events")
            assert stream.status_code == 200
            messages = [
                json.loads(line.removeprefix("data: "))
                for line in stream.text.splitlines()
                if line.startswith("data: ")
            ]
            assert messages[-1]["status"] == "completed"
            completed = client.get(url).json()
            assert completed["status"] == "completed"
            state = completed["result"]["state"]
            assert state["retrieval_rounds"] == 1 and state["search_calls"] == 2
            assert state["tool_history"][0]["call_id"] == str(previous.tool_history[0].call_id)
            assert state["pending_searches"] == []
            assert completed["result"]["answer"]["status"] == "answered"
            assert engine.search.call_count == 2

        # A new application instance reads the committed answer without executing a model.
        calls_before = generator.generate_structured.call_count
        with TestClient(create_app(settings)) as restarted:
            assert restarted.get(url).json() == completed
            assert restarted.put(url, json=request.model_dump(mode="json")).json() == completed
            assert any(
                row["session_id"] == str(session_id)
                for row in restarted.get("/research/sessions").json()
            )
        assert generator.generate_structured.call_count == calls_before
    finally:
        if claim and not claim.connection.closed:
            claim.connection.close()
        with store._connect() as connection:
            connection.execute(
                "DELETE FROM evidencegraph_research_sessions WHERE session_id=%s", (session_id,)
            )


@pytest.mark.skipif(os.getenv("EG_TEST_POSTGRES") != "1", reason="Requires local PostgreSQL")
def test_transient_planning_failure_can_resume_without_resetting_budget(monkeypatch):
    settings = Settings()
    request, engine, generator, tools = workflow_fixture(monkeypatch, settings)
    session_id = uuid4()
    original = generator.generate_structured.side_effect
    failed = False

    def temporarily_unavailable(prompt, payload, schema):
        nonlocal failed
        if not failed:
            failed = True
            raise GenerationFailed("Model temporarily unavailable", 503)
        return original(prompt, payload, schema)

    generator.generate_structured.side_effect = temporarily_unavailable
    app = create_app(settings)
    app.state.search_engine = engine
    app.state.retrieval_tools = tools
    app.state.planning_service = PlanningService(settings, generator_factory=lambda _: generator)
    store = app.state.session_store
    url = f"/research/sessions/{session_id}"
    try:
        with TestClient(app) as client:
            assert client.put(url, json=request.model_dump(mode="json")).status_code == 202
            assert client.get(f"{url}/events").status_code == 200
            previous = store.get(session_id)
            assert previous.status == "interrupted"
            assert previous.checkpoint.model_calls == 1
            assert (
                previous.checkpoint.remaining_budget.model_calls
                == request.limits.max_model_calls - 1
            )
            assert client.post(f"{url}/resume").status_code == 202
            assert client.get(f"{url}/events").status_code == 200
            result = store.get(session_id)
            assert result.status == "completed"
            assert result.result.answer.status == "answered"
            assert result.checkpoint.model_calls == 4
            assert any(event.outcome == "blocked" for event in result.checkpoint.trace)
            assert (
                result.checkpoint.remaining_budget.output_tokens
                < previous.checkpoint.remaining_budget.output_tokens
            )
            validate_draft(result.result.answer, result.result.sources)
    finally:
        with store._connect() as connection:
            connection.execute(
                "DELETE FROM evidencegraph_research_sessions WHERE session_id=%s", (session_id,)
            )
