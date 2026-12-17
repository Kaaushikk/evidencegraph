"""Exercise the public research endpoint against the real local index and model."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.agents.workflow import ResearchResult
from backend.answers.service import validate_draft
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.main import create_app


def main():
    with TestClient(create_app(Settings())) as client:
        response = client.post(
            "/research/answer",
            json={
                "question": (
                    "Compare Reflexion's episodic memory and IRCoT's interleaved retrieval."
                ),
                "limits": {"max_wall_seconds": 300},
            },
        )
        response.raise_for_status()
        result = ResearchResult.model_validate(response.json())
        state = result.state
        history = client.get(f"/research/runs/{state.run_id}")
        history.raise_for_status()
        assert history.json()[-1] == response.json()["state"]
    validate_draft(result.answer, result.sources)
    cited = {ref.source_id for claim in result.answer.claims for ref in claim.evidence}
    cited_papers = sorted(
        {source.document_id for source in result.sources if source.source_id in cited}
    )
    checks = {
        "trace_has_plan": any(event.node == "plan" for event in state.trace),
        "trace_has_tool": any(event.node == "tool" for event in state.trace),
        "trace_has_retry": any(event.outcome == "retry" for event in state.trace),
        "records_retrieval_stop": state.retrieval_stop_reason is not None,
        "records_answer_outcome": state.trace[-1].node == "synthesize",
        "has_checked_answer_or_explicit_gap": (
            bool(result.answer.limitations)
            if result.answer.status == "insufficient_evidence"
            else bool(
                result.evidence_support
                and result.evidence_support.retained_claim_indices
                and {"reflexion", "ircot"} <= set(cited_papers)
            )
        ),
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "answer_status": result.answer.status,
        "claims_retained": len(result.answer.claims),
        "cited_papers": cited_papers,
        "model": state.model,
        "model_calls": state.model_calls,
        "search_calls": state.search_calls,
        "retrieval_rounds": state.retrieval_rounds,
        "retrieval_stop_reason": state.retrieval_stop_reason,
        "corpus_id": state.corpus_id,
        "index_id": state.index_id,
        "trace": [item.model_dump(mode="json") for item in state.trace],
    }
    Path("work/research-acceptance.json").write_text(
        json_text(report), encoding="utf-8", newline="\n"
    )
    print(f"Research acceptance: {result.answer.status}; {checks}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
