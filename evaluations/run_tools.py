"""Real retrieval tools and run-history smoke check; no generation or model API key."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.main import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/retrieval-tools-results.json"))
    args = parser.parse_args()
    checks, tools = [], []
    with TestClient(create_app(Settings())) as client:
        health = client.get("/health")
        checks.append({"id": "local_services", "passed": health.status_code == 200})
        planned = client.post(
            "/research/plan",
            json={
                "question": "How do agents use feedback?",
                "planner_mode": "single_question",
                "limits": {"max_tool_calls": 8, "max_wall_seconds": 300},
            },
        )
        planned.raise_for_status()
        run_id = planned.json()["run_id"]
        endpoint = f"/research/runs/{run_id}/tools"
        first_hit = None
        for tool in ["semantic_search", "keyword_search", "hybrid_search"]:
            response = client.post(
                endpoint,
                json={
                    "tool": tool,
                    "arguments": {"query": "Reflexion feedback memory", "top_k": 5},
                },
            )
            response.raise_for_status()
            result = response.json()
            search = result["search_result"]
            checks.append({"id": tool, "passed": result["status"] == "ok" and bool(search["hits"])})
            tools.append(
                {
                    "tool": tool,
                    "http_status": response.status_code,
                    "call_id": result["call_id"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "corpus_id": search["corpus_id"],
                    "index_id": search["index_id"],
                    "mode": search["mode"],
                    "passage_ids": [hit["passage_id"] for hit in search["hits"]],
                }
            )
            if first_hit is None:
                first_hit = search["hits"][0]
            print(tool, result["status"], len(search["hits"]), flush=True)
        fetched = client.post(
            endpoint,
            json={
                "tool": "fetch_passage",
                "arguments": {
                    "passage_id": first_hit["passage_id"],
                },
            },
        )
        fetched.raise_for_status()
        fetch = fetched.json()
        parent = fetch["passage_result"]["passage"]
        checks.append(
            {
                "id": "fetch_round_trip",
                "passed": parent["passage_id"] == first_hit["passage_id"]
                and parent["document_id"] == first_hit["document_id"]
                and parent["page_number"] == first_hit["page_number"]
                and parent["pdf_sha256"] == first_hit["pdf_sha256"]
                and first_hit["text"]
                == parent["text"][
                    first_hit["char_start"] - parent["char_start"] : first_hit["char_end"]
                    - parent["char_start"]
                ],
            }
        )
        missing = client.post(
            endpoint,
            json={
                "tool": "fetch_passage",
                "arguments": {
                    "passage_id": "passage-" + "0" * 64,
                },
            },
        )
        checks.append(
            {
                "id": "missing_passage_logged",
                "passed": missing.status_code == 404
                and missing.json()["error"]["code"] == "not_found",
            }
        )
        invalid = client.post(endpoint, json={"tool": "shell", "arguments": {}})
        checks.append({"id": "unknown_tool_rejected", "passed": invalid.status_code == 422})
        history = client.get(f"/research/runs/{run_id}")
        history.raise_for_status()
        state = history.json()[-1]
        checks.append(
            {
                "id": "run_history_and_counters",
                "passed": state["tool_calls"] == 5
                and state["search_calls"] == 3
                and len(state["tool_history"]) == 5
                and state["model_calls"] == 0
                and state["tool_history"][-1]["error"]["code"] == "not_found"
                and state["remaining_budget"]["tool_calls"] == 3,
            }
        )
    report = {
        "checked_at": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "purpose": "Real local tool/API/provenance smoke check, not answer accuracy",
        "generation_calls": 0,
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
        "search_tools": tools,
        "fetch": {
            "passage_id": parent["passage_id"],
            "document_id": parent["document_id"],
            "page_number": parent["page_number"],
            "source_url": parent["source_url"],
            "call_id": fetch["call_id"],
        },
        "final_run": {
            key: state[key]
            for key in [
                "run_id",
                "status",
                "tool_calls",
                "search_calls",
                "model_calls",
                "corpus_id",
                "index_id",
                "remaining_budget",
                "tool_errors",
            ]
        },
        "limitations": [
            "Process-local RAM history",
            "Manual tools, no autonomous routing",
            "No evidence sufficiency or semantic verification measured",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text(report), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": len(checks), "generation_calls": 0}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
