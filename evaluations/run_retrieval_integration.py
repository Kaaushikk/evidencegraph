"""Routing integration checks on the real index with fixed research plans."""

import argparse
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.agents.models import ResearchPlan
from backend.agents.service import PlanningService
from backend.answers.models import TokenUsage
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.main import create_app
from backend.retrieval.models import SearchUnavailable
from backend.retrieval.service import SearchEngine

TRANSIENT_QUERY = "Reflexion memory feedback"


class FixedPlanner:
    """Provide a known decomposition so retrieval checks need no model."""

    def __init__(self, plan: ResearchPlan):
        self.plan = plan

    def generate_structured(self, *_):
        return self.plan, TokenUsage(), "fixed-integration-plan"

    def close(self):
        pass


def subquestion(identifier, question, *queries):
    return {"id": identifier, "question": question, "queries": queries, "mode": "keyword"}


def run_case(client, app, settings, case_id, question, subquestions, expected_queries):
    plan = ResearchPlan(
        subquestions=subquestions,
        coverage_targets=[sub["question"] for sub in subquestions],
        limitations=[],
    )
    app.state.planning_service = PlanningService(
        settings, generator_factory=lambda _: FixedPlanner(plan)
    )
    planned = client.post("/research/plan", json={"question": question})
    planned.raise_for_status()
    endpoint = f"/research/runs/{planned.json()['run_id']}"
    result = client.post(f"{endpoint}/retrieve")
    result.raise_for_status()
    final = result.json()
    snapshots = client.get(endpoint)
    snapshots.raise_for_status()
    snapshots = snapshots.json()

    assert snapshots[-1] == final
    assert [item["query"] for item in final["search_history"]] == expected_queries
    assert final["search_calls"] == final["tool_calls"] == len(expected_queries)
    assert final["model_calls"] == planned.json()["model_calls"] == 1
    assert all(tool["generation_calls"] == 0 for tool in final["tool_history"])
    assert final["trace"][-1]["outcome"] == "stopped"
    assert final["trace"][-1]["detail"] == final["retrieval_stop_reason"]
    assert any(event["outcome"] == "retry" for event in final["trace"])

    calls = []
    for tool in final["tool_history"]:
        after_call = next(
            row
            for row in snapshots
            if row["trace"] and row["trace"][-1]["call_id"] == tool["call_id"]
        )
        coverage = next(
            row
            for row in after_call["evidence_assessment"]["coverage"]
            if row["subquestion_id"] == tool["subquestion_id"]
        )
        calls.append(
            {
                "call_id": tool["call_id"],
                "subquestion_id": tool["subquestion_id"],
                "query": tool["call"]["arguments"]["query"],
                "tool_status": tool["status"],
                "error_code": tool["error"]["code"] if tool["error"] else None,
                "coverage_after_call": coverage["status"],
            }
        )
    return {
        "id": case_id,
        "corpus_id": final["corpus_id"],
        "index_id": final["index_id"],
        "calls": calls,
        "rounds": final["retrieval_rounds"],
        "stop_reason": final["retrieval_stop_reason"],
        "coverage": final["evidence_assessment"],
        "trace": final["trace"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("docs/retrieval-integration-results.json")
    )
    args = parser.parse_args()
    settings = Settings()
    app = create_app(settings)
    search = SearchEngine.search

    def fail_one_query(engine, request):
        if request.query == TRANSIENT_QUERY:
            raise SearchUnavailable("Injected test failure")
        return search(engine, request)

    memory = "Reflexion episodic memory"
    interleave = "IRCoT interleaves retrieval"
    weak = "Reflexion verbal feedback"
    missing = "Reflexion episodic memory zzyzunpublished"
    with TestClient(app) as client:
        multi = run_case(
            client,
            app,
            settings,
            "multi_paper_weak_initial",
            "Compare Reflexion memory with IRCoT retrieval.",
            [subquestion("q1", memory, memory), subquestion("q2", interleave, weak, interleave)],
            [memory, weak, interleave],
        )
        assert multi["stop_reason"] == "coverage_reached"
        assert multi["rounds"] == 2
        assert multi["calls"][1]["coverage_after_call"] == "weak_match"
        for coverage, paper in zip(
            multi["coverage"]["coverage"], ("reflexion", "ircot"), strict=True
        ):
            assert any(candidate["document_id"] == paper for candidate in coverage["candidates"])

        with patch.object(SearchEngine, "search", fail_one_query):
            recovered = run_case(
                client,
                app,
                settings,
                "transient_search_failure",
                memory,
                [subquestion("q1", memory, TRANSIENT_QUERY, memory)],
                [TRANSIENT_QUERY, memory],
            )
        assert recovered["calls"][0]["error_code"] == "search_unavailable"
        assert recovered["calls"][0]["coverage_after_call"] == "search_failed"
        assert recovered["stop_reason"] == "coverage_reached"

        uncovered = run_case(
            client,
            app,
            settings,
            "missing_evidence",
            missing,
            [subquestion("q1", missing, "zzyzunpublished", missing)],
            ["zzyzunpublished", missing],
        )
        assert uncovered["calls"][0]["coverage_after_call"] == "no_hits"
        assert uncovered["stop_reason"] == "no_new_queries"
        assert uncovered["coverage"]["gaps"] == [missing]

    report = {
        "date": "2026-12-13",
        "passed": True,
        "planner": "Fixed plans; no LLM generation",
        "cases": [multi, recovered, uncovered],
    }
    args.output.write_text(json_text(report), encoding="utf-8", newline="\n")
    print("Passed three routed API checks against the real local index.")


if __name__ == "__main__":
    main()
