from time import monotonic, sleep
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from test_answers import evidence_response

from backend.agents.service import PlanningService
from backend.answers.models import TokenUsage
from backend.config import Settings
from backend.main import create_app


def test_research_api_returns_cited_answer_and_trace(monkeypatch):
    settings = Settings(_env_file=None)
    app = create_app(settings)
    hit_result = evidence_response()
    engine = MagicMock()
    engine.report = {"corpus_id": hit_result.corpus_id, "index_id": hit_result.index_id}
    engine.search.return_value = hit_result
    app.state.search_engine = engine
    monkeypatch.setattr(
        "backend.agents.workflow.load_snapshot", lambda _: (hit_result.corpus_id, hit_result.hits)
    )
    generator = MagicMock()

    def model_reply(_, __, schema):
        if schema.__name__ == "ConstrainedExcerptDraft":
            data = {
                "status": "answered",
                "claims": [
                    {"text": "Agents keep verbal feedback in memory.", "evidence": ["S1E1"]}
                ],
                "limitations": [],
            }
        else:
            data = {
                "decisions": [
                    {
                        "claim_index": 1,
                        "verdict": "supported",
                        "explanation": "The source states it.",
                    }
                ]
            }
        return schema.model_validate(data), TokenUsage(input_tokens=10, output_tokens=10), "test"

    generator.generate_structured.side_effect = model_reply
    app.state.planning_service = PlanningService(settings, generator_factory=lambda _: generator)
    with TestClient(app) as api:
        response = api.post(
            "/research/answer",
            json={"question": "Verbal feedback", "planner_mode": "single_question"},
        )
        response.raise_for_status()
        result = response.json()
        state = result["state"]
        assert result["answer"]["status"] == "answered"
        assert result["answer"]["claims"][0]["evidence"][0]["quote"] == hit_result.hits[0].text
        assert result["evidence_support"]["retained_claim_indices"] == [1]
        assert state["model_calls"] == 2
        assert state["remaining_budget"]["output_tokens"] == 11980
        assert state["status"] == "completed"
        assert state["trace"][-1]["node"] == "synthesize"
        history = api.get(f"/research/runs/{state['run_id']}").json()
        assert history[-1]["answer"]["status"] == "answered"


def test_research_api_deadline_returns_before_inflight_search_finishes():
    app = create_app(Settings(_env_file=None))
    engine = MagicMock()
    result = evidence_response()
    engine.report = {"corpus_id": result.corpus_id, "index_id": result.index_id}
    app.state.search_engine = engine

    def slow_search(_):
        sleep(2.5)
        return result

    engine.search.side_effect = slow_search
    model = MagicMock()
    app.state.planning_service.generator_factory = model
    with TestClient(app) as api:
        start = monotonic()
        response = api.post(
            "/research/answer",
            json={
                "question": "Feedback from zzyz?",
                "planner_mode": "single_question",
                "limits": {"max_wall_seconds": 1},
            },
        )
        assert response.status_code == 504
        assert monotonic() - start < 2
        assert response.json()["detail"]["run_id"]
    engine.search.assert_called_once()
    model.assert_not_called()


def test_research_api_abstains_with_a_gap_when_searches_return_no_hits():
    app = create_app(Settings(_env_file=None))
    engine = MagicMock()
    result = evidence_response()
    result.hits = []
    engine.report = {"corpus_id": result.corpus_id, "index_id": result.index_id}
    engine.search.return_value = result
    app.state.search_engine = engine
    model = MagicMock()
    app.state.planning_service.generator_factory = model
    with TestClient(app) as api:
        response = api.post(
            "/research/answer",
            json={"question": "What is zzyz?", "planner_mode": "single_question"},
        )
        response.raise_for_status()
        data = response.json()
    assert data["answer"]["status"] == "insufficient_evidence"
    assert data["state"]["evidence_assessment"]["gaps"] == ["What is zzyz?"]
    assert data["state"]["search_calls"] == 2
    assert data["state"]["trace"][-1]["detail"] == "insufficient_evidence"
    model.assert_not_called()
