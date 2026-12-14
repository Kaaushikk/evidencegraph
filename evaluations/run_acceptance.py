"""Real local-service smoke checks. --live opts into at most four model calls."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.main import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Use the configured real model; stop on first failure"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("docs/baseline-and-planner-checks.json")
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Collect all four independent cases even when one fails; no retries",
    )
    args = parser.parse_args()
    settings = Settings()
    report = {
        "checked_at": datetime.now().astimezone().isoformat(),
        "live_requested": args.live,
        "model_quality_human_reviewed": False,
        "checks": [],
        "live_checks": [],
        "generation_provider": settings.generation_provider,
        "generation_model": settings.ollama_model
        if settings.generation_provider == "ollama"
        else settings.answer_model,
        "output_token_cap": settings.answer_max_output_tokens,
        "ollama_thinking": settings.ollama_thinking
        if settings.generation_provider == "ollama"
        else None,
        "keep_going": args.keep_going,
    }

    def record(name, passed, **details):
        report["checks"].append({"id": name, "passed": bool(passed), **details})

    with TestClient(create_app(settings)) as client:
        health = client.get("/health")
        record("real_services", health.status_code == 200, health=health.json())
        questions = json.loads(Path("evaluations/dense_dev.json").read_text())
        for mode in ("dense", "keyword", "hybrid"):
            rows = []
            for item in questions:
                response = client.post(
                    "/search",
                    json={"query": item["query"], "mode": mode, "top_k": 5, "expand_parent": True},
                )
                response.raise_for_status()
                data = response.json()
                rows.append(
                    {
                        "query": item["query"],
                        "expected_document": item["expected_document"],
                        "paper_in_top5": any(
                            hit["document_id"] == item["expected_document"] for hit in data["hits"]
                        ),
                        "parents_attached": all(
                            hit["context_passage"] is not None for hit in data["hits"]
                        ),
                    }
                )
            count = sum(row["paper_in_top5"] for row in rows)
            record(
                f"{mode}_paper_smoke",
                count >= 8 and all(row["parents_attached"] for row in rows),
                paper_hits_at_5=count,
                total=len(rows),
                cases=rows,
                note="Development paper sanity check; not evidence recall or answer accuracy",
            )
        abstention = client.post(
            "/ask", json={"question": "zzqxvnotawordinanypaper", "mode": "keyword"}
        )
        record(
            "no_evidence_no_model",
            abstention.status_code == 200
            and abstention.json().get("generation_calls") == 0
            and abstention.json().get("status") == "insufficient_evidence",
        )
        offline = client.post(
            "/research/plan",
            json={
                "question": "How does ReAct use observations?",
                "planner_mode": "single_question",
            },
        )
        data = offline.json()
        record(
            "offline_plan_api",
            offline.status_code == 200
            and data.get("model_calls") == 0
            and data.get("status") == "planned",
            run_id=data.get("run_id"),
        )
        if offline.status_code == 200:
            history = client.get(f"/research/runs/{data['run_id']}")
            statuses = [state["status"] for state in history.json()]
            record("node_snapshots", statuses == ["created", "ready", "planned"], statuses=statuses)

        if args.live:
            cases = [
                (
                    "baseline_comparison",
                    "/ask",
                    {
                        "question": "How do ReAct and Reflexion differ in their use of feedback?",
                        "top_k": 8,
                        "expand_parent": True,
                    },
                    "answered",
                    None,
                ),
                (
                    "baseline_unanswerable",
                    "/ask",
                    {
                        "question": "What exact latency will EvidenceGraph achieve on "
                        "December 28, 2026?"
                    },
                    "insufficient_evidence",
                    None,
                ),
                (
                    "focused_plan",
                    "/research/plan",
                    {"question": "How does ReAct use observations?"},
                    "planned",
                    [1],
                ),
                (
                    "comparison_plan",
                    "/research/plan",
                    {
                        "question": "Compare ReAct and Reflexion feedback mechanisms "
                        "and their evaluation evidence."
                    },
                    "planned",
                    [2, 3],
                ),
            ]
            for name, endpoint, payload, expected, counts in cases:
                response = client.post(endpoint, json=payload)
                result = response.json()
                item = {
                    "id": name,
                    "http_status": response.status_code,
                    "expected_status": expected,
                    "actual_status": result.get("status"),
                    "model": result.get("model"),
                    "usage": result.get("usage"),
                    "prompt_version": result.get("prompt_version"),
                    "request": payload,
                    "passed": False,
                }
                item["passed"] = response.status_code == 200 and result.get("status") == expected
                if counts is not None and result.get("research_plan"):
                    item["subquestion_count"] = len(result["research_plan"]["subquestions"])
                    item["passed"] &= item["subquestion_count"] in counts
                report["live_checks"].append(item)
                print(json.dumps(item), flush=True)
                Path("data/acceptance").mkdir(parents=True, exist_ok=True)
                Path(f"data/acceptance/{name}.json").write_text(json_text(result), encoding="utf-8")
                if not item["passed"] and not args.keep_going:
                    report["live_stopped_after"] = name
                    break

    report["local_checks_passed"] = all(item["passed"] for item in report["checks"])
    report["live_acceptance_passed"] = (
        args.live
        and len(report["live_checks"]) == 4
        and all(item["passed"] for item in report["live_checks"])
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "local_checks_passed": report["local_checks_passed"],
                "live_acceptance_passed": report["live_acceptance_passed"],
                "live_requested": args.live,
            }
        )
    )
    if not report["local_checks_passed"] or (args.live and not report["live_acceptance_passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
