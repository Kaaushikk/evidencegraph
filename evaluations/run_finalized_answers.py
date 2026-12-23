"""Measure one-search and adaptive answer workflows on the finalized benchmark."""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from fastapi.testclient import TestClient

from backend.agents.workflow import ResearchResult
from backend.answers.service import validate_draft
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.main import create_app
from backend.retrieval.context import evidence_context
from evaluations.development_support import DevelopmentSet, score_case

ARMS = {
    "one_search": {
        "planner_mode": "single_question",
        "limits": {"max_search_calls": 1, "max_retrieval_rounds": 1, "max_wall_seconds": 180},
    },
    "adaptive": {"planner_mode": "model", "limits": {"max_wall_seconds": 180}},
}
THREE_ARMS = {
    "fixed_dense": {**ARMS["one_search"], "planner_mode": "single_question_dense"},
    "fixed_hybrid": ARMS["one_search"],
    "adaptive": ARMS["adaptive"],
}
CONTEXT_ARMS = {
    "matched_window": ARMS["adaptive"],
    "parent_passage": {**ARMS["adaptive"], "expand_parent": True},
}
FOCUS_ARMS = {
    "parent_passage": CONTEXT_ARMS["parent_passage"],
    "paper_focused": {**CONTEXT_ARMS["parent_passage"], "focus_papers": True},
}
REVIEW_ARMS = {
    "parent_passage": CONTEXT_ARMS["parent_passage"],
    "reviewed_focus": {**FOCUS_ARMS["paper_focused"], "review_answer": True},
}
ATTRIBUTION_ARMS = {
    "prior_focus": FOCUS_ARMS["paper_focused"],
    "paper_focused": FOCUS_ARMS["paper_focused"],
}


def run_case(client, case, arm, arms=ARMS):
    start = perf_counter()
    response = client.post("/research/answer", json={"question": case.question, **arms[arm]})
    row = {"http_status": response.status_code, "seconds": round(perf_counter() - start, 3)}
    if not response.is_success:
        return {**row, "error": response.json()}
    result = ResearchResult.model_validate(response.json())
    validate_draft(result.answer, result.sources)
    state = result.state
    if state.corpus_id is None or state.index_id is None:
        raise ValueError("Successful research request has no corpus or index identity")
    if arm.startswith("fixed_"):
        expected_mode = arm.removeprefix("fixed_")
        if state.search_calls != 1 or [s.mode for s in state.search_history] != [expected_mode]:
            raise ValueError(f"Fixed workflow did not execute exactly one {expected_mode} search")
    if arm in CONTEXT_ARMS:
        if state.answer is None or state.answer.context_policy != arm:
            raise ValueError(f"Answer did not report the requested {arm} policy")
        if any(
            (source.context_passage is not None) != (arm == "parent_passage")
            for source in result.sources
        ):
            raise ValueError(f"Supplied sources do not match the {arm} policy")
    if arm in {"paper_focused", "reviewed_focus"} and (
        not state.focus_papers
        or not state.expand_parent
        or any(source.context_passage is None for source in result.sources)
    ):
        raise ValueError("Paper-focused request did not retain its context configuration")
    if arm == "reviewed_focus" and not state.review_answer:
        raise ValueError("Reviewed request did not retain its answer-review configuration")
    return {
        **row,
        "answer": result.answer.model_dump(),
        "sources": [source.model_dump() for source in result.sources],
        "model_calls": state.model_calls,
        "search_calls": state.search_calls,
        "search_modes": [item.mode for item in state.search_history],
        "stop_reason": state.retrieval_stop_reason,
        "corpus_id": state.corpus_id,
        "index_id": state.index_id,
        "tool_calls": state.tool_calls,
        "output_budget_charged": state.limits.max_output_tokens
        - state.remaining_budget.output_tokens,
        "usage": {
            "planning": state.usage.model_dump(),
            "generation": state.answer.usage.model_dump() if state.answer else None,
            "verification": state.answer.verification_usage.model_dump() if state.answer else None,
        },
        "citation_check": "passed",
        "evidence_coverage": score_case(
            case, [evidence_context(source) for source in result.sources]
        ),
        "context_policy": state.answer.context_policy if state.answer else None,
        "support_report": result.evidence_support.model_dump() if result.evidence_support else None,
    }


def summarize(rows, expected_pair_count, arms=ARMS):
    paired = [row for row in rows.values() if arms.keys() <= row.keys()]
    results = {}
    for arm in arms:
        attempts = [row[arm] for row in paired]
        statuses = [attempt.get("answer", {}).get("status") for attempt in attempts]
        answerable = [
            attempt
            for row, attempt in zip(paired, attempts, strict=True)
            if row["expected"] == "answered"
        ]
        results[arm] = {
            "answers_returned": statuses.count("answered"),
            "errors": statuses.count(None),
            "expected_abstentions": sum(row["expected"] != "answered" for row in paired),
            "correct_abstentions": sum(
                row["expected"] == status == "insufficient_evidence"
                for row, status in zip(paired, statuses, strict=True)
            ),
            "abstentions_on_answerable": sum(
                attempt.get("answer", {}).get("status") == "insufficient_evidence"
                for attempt in answerable
            ),
            "answerable_questions": len(answerable),
            "full_source_coverage": sum(
                attempt.get("evidence_coverage", {}).get("all_groups_covered", False)
                for attempt in answerable
            ),
            "answered_with_checked_citations": sum(
                status == "answered" and attempt.get("citation_check") == "passed"
                for status, attempt in zip(statuses, attempts, strict=True)
            ),
            "median_seconds": median(attempt["seconds"] for attempt in attempts)
            if attempts
            else None,
        }
        observed = [attempt for attempt in attempts if "tool_calls" in attempt]
        if observed:
            durations = sorted(attempt["seconds"] for attempt in attempts)
            usage_records = [
                usage
                for attempt in observed
                for usage in attempt["usage"].values()
                if usage is not None
                and usage.get("input_tokens") is not None
                and usage.get("output_tokens") is not None
            ]
            results[arm].update(
                p95_seconds=durations[ceil(0.95 * len(durations)) - 1],
                requests_with_usage=len(observed),
                average_tool_calls=sum(a["tool_calls"] for a in observed) / len(observed),
                average_search_calls=sum(a["search_calls"] for a in observed) / len(observed),
                average_model_calls=sum(a["model_calls"] for a in observed) / len(observed),
                total_output_budget_charged=sum(a["output_budget_charged"] for a in observed),
                stages_with_reported_usage=len(usage_records),
                reported_input_tokens=sum(u["input_tokens"] for u in usage_records),
                reported_output_tokens=sum(u["output_tokens"] for u in usage_records),
            )
    return {"paired_questions": len(paired), "expected_pairs": expected_pair_count, "arms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("evaluations/benchmark-held-out-v9.json")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--reference-audit",
        type=Path,
        help="Reuse the parent-passage control from an existing matching answer audit",
    )
    parser.add_argument(
        "--case-ids", nargs="+", help="Run a specified diagnostic subset of the dataset"
    )
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument(
        "--three-way", action="store_true", help="Compare fixed dense, fixed hybrid and adaptive"
    )
    comparisons.add_argument(
        "--context-comparison",
        action="store_true",
        help="Compare adaptive windows and expanded parents",
    )
    comparisons.add_argument(
        "--focus-comparison",
        action="store_true",
        help="Compare parent context with focused paper searches",
    )
    comparisons.add_argument(
        "--review-comparison",
        action="store_true",
        help="Compare parent context against paper-focused retrieval and answer review",
    )
    comparisons.add_argument(
        "--attribution-comparison",
        action="store_true",
        help="Compare a saved focused audit against corrected scope and attribution",
    )
    parser.add_argument(
        "--summary-only", action="store_true", help="Read the saved audit without running the model"
    )
    args = parser.parse_args()
    arms = ARMS
    default_output = "work/finalized-v9-answer-audit.json"
    if args.three_way:
        arms, default_output = THREE_ARMS, "work/three-way-v9-answer-audit.json"
    elif args.context_comparison:
        arms, default_output = CONTEXT_ARMS, "work/context-v9-answer-audit.json"
    elif args.focus_comparison:
        arms, default_output = FOCUS_ARMS, "work/focus-v9-answer-audit.json"
    elif args.review_comparison:
        arms, default_output = REVIEW_ARMS, "work/review-v9-answer-audit.json"
    elif args.attribution_comparison:
        arms, default_output = ATTRIBUTION_ARMS, "work/attribution-v9-answer-audit.json"
        if not args.reference_audit:
            parser.error("Attribution comparison requires the prior focused audit")
    args.output = args.output or Path(default_output)
    data = args.dataset.read_text(encoding="utf-8")
    dataset = DevelopmentSet.model_validate_json(data)
    if args.case_ids:
        ids = set(args.case_ids)
        cases = [case for case in dataset.cases if case.id in ids]
        if len(cases) != len(args.case_ids):
            parser.error("Case IDs must be unique and exist in the dataset")
        dataset = dataset.model_copy(update={"cases": cases})
    settings = Settings(generation_provider="ollama", generation_timeout_seconds=120)
    metadata = {
        "dataset": dataset.version,
        "dataset_sha256": hashlib.sha256(data.encode()).hexdigest(),
        "corpus_id": dataset.corpus_id,
        "model": settings.ollama_model,
        "context_tokens": settings.ollama_context_tokens,
        "answer_tokens": settings.answer_max_output_tokens,
        "context_chars": settings.answer_context_max_chars,
        "thinking": settings.ollama_thinking,
        "arms": arms,
    }
    if args.case_ids:
        metadata["case_ids"] = [case.id for case in dataset.cases]
    reference = None
    control_arm, reference_arm = (
        ("prior_focus", "paper_focused")
        if arms == ATTRIBUTION_ARMS
        else ("parent_passage", "parent_passage")
    )
    if args.reference_audit:
        if arms not in (FOCUS_ARMS, REVIEW_ARMS, ATTRIBUTION_ARMS):
            parser.error("Reference audit reuse requires a focus or review comparison")
        reference = json.loads(args.reference_audit.read_text(encoding="utf-8"))
        prior_metadata = reference["metadata"]
        if any(
            prior_metadata.get(key) != value
            for key, value in metadata.items()
            if key not in {"arms", "case_ids"}
        ):
            parser.error("Reference audit does not match this dataset or model configuration")
        if prior_metadata.get("arms", {}).get(reference_arm) != arms[control_arm]:
            parser.error("Reference audit does not contain the matching control arm")
        if any(reference_arm not in reference["cases"].get(case.id, {}) for case in dataset.cases):
            parser.error("Reference audit is missing control attempts")
        metadata["reference_audit_sha256"] = hashlib.sha256(
            args.reference_audit.read_bytes()
        ).hexdigest()
    if arms in (FOCUS_ARMS, REVIEW_ARMS, ATTRIBUTION_ARMS):
        metadata["focus_policy"] = "contextual-attribution-v6"
    rows = {}
    if args.output.exists():
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if saved["metadata"] != metadata:
            parser.error("Output already contains results for a different configuration")
        rows = saved["cases"]
    if args.summary_only:
        if not rows:
            parser.error("No answer audit found")
        print(json_text(summarize(rows, len(dataset.cases), arms)), end="")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    with TestClient(create_app(settings)) as client:
        for i, case in enumerate(dataset.cases):
            row = rows.setdefault(
                case.id, {"category": case.category, "expected": case.expected_status}
            )
            if reference is not None:
                row.setdefault(control_arm, reference["cases"][case.id][reference_arm])
            order = list(arms)
            offset = i % len(order)
            order = order[offset:] + order[:offset]
            for arm in order:
                if arm in row:
                    continue
                row[arm] = run_case(client, case, arm, arms)
                temp.write_text(json_text({"metadata": metadata, "cases": rows}), encoding="utf-8")
                temp.replace(args.output)
                answer = row[arm].get("answer", {})
                status = answer.get("status", row[arm]["http_status"])
                print(f"{case.id} {arm} {status} {row[arm]['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
