"""Analyze the saved matched benchmark and replay parent context without generation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from backend.answers.excerpt_citations import excerpt_context
from backend.answers.service import build_context
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.context import evidence_context, with_parent_context
from backend.retrieval.index import load_snapshot
from backend.retrieval.models import SearchHit
from evaluations.development_support import DevelopmentSet, score_case
from evaluations.run_finalized_answers import THREE_ARMS


def outcome(row, attempt, grade):
    if attempt["http_status"] != 200:
        return "http_error"
    status = attempt["answer"]["status"]
    if row["expected"] == "insufficient_evidence":
        return "correct_abstention" if status == "insufficient_evidence" else "unwanted_answer"
    if status == "insufficient_evidence":
        return "missed_answer"
    if grade["unsupported_claim"]:
        return "unsupported_claim_flagged"
    covered = len(grade["supported_points"])
    if covered == grade["reference_point_count"]:
        return "complete_supported"
    return "partial_supported" if covered else "no_reference_point"


def analyze(dataset, audit, grades, parents):
    cases = audit["cases"]
    arms = THREE_ARMS.keys()
    outcomes = {arm: Counter() for arm in arms}
    stops, searches, paired, extra, coverage = (Counter() for _ in range(5))
    replay = Counter()
    rows = {}
    cap = audit["metadata"]["context_chars"]
    for case in dataset.cases:
        row = cases[case.id]
        points = grades.get(case.id, {})
        result = {"category": case.category, "expected": case.expected_status, "arms": {}}
        for arm in arms:
            attempt = row[arm]
            grade = {
                **points.get(arm, {}),
                "reference_point_count": points.get("reference_point_count"),
            }
            label = outcome(row, attempt, grade)
            outcomes[arm][label] += 1
            result["arms"][arm] = {
                "outcome": label,
                "supported_points": grade.get("supported_points"),
                "search_calls": attempt.get("search_calls"),
                "stop_reason": attempt.get("stop_reason"),
            }
            if label in ("http_error", "missed_answer"):
                result["arms"][arm]["limitations"] = attempt.get("answer", {}).get(
                    "limitations", []
                )
        rows[case.id] = result

        adaptive, fixed = row["adaptive"], row["fixed_hybrid"]
        stops[adaptive.get("stop_reason", "planning_error")] += 1
        searches[str(adaptive.get("search_calls", "error"))] += 1
        if not points:
            continue
        a_grade, h_grade = points["adaptive"], points["fixed_hybrid"]
        a_points, h_points = map(len, (a_grade["supported_points"], h_grade["supported_points"]))
        a_complete = result["arms"]["adaptive"]["outcome"] == "complete_supported"
        h_complete = result["arms"]["fixed_hybrid"]["outcome"] == "complete_supported"
        paired[
            "points_win"
            if a_points > h_points
            else "points_loss"
            if a_points < h_points
            else "points_tie"
        ] += 1
        paired[f"complete_{int(h_complete)}_to_{int(a_complete)}"] += 1
        if adaptive["http_status"] != 200:
            continue
        old = adaptive["evidence_coverage"]
        more = adaptive["search_calls"] - fixed["search_calls"]
        if more > 0:
            extra["questions_with_extra_searches"] += 1
            extra["additional_searches"] += more
            if a_points <= h_points:
                extra["questions_without_point_gain"] += 1
                extra["additional_searches_on_no_point_gain"] += more
            if not set(old["covered_groups"]) - set(fixed["evidence_coverage"]["covered_groups"]):
                extra["questions_without_new_pinned_group"] += 1
                extra["additional_searches_on_no_new_group"] += more
        coverage_state = "full" if old["all_groups_covered"] else "incomplete"
        coverage[f"{coverage_state}_source_coverage"] += 1
        coverage[f"{coverage_state}_source_coverage_and_complete"] += a_complete

        # Replay only the actually supplied windows, in the same order. No new retrieval.
        sources = [SearchHit.model_validate(source) for source in adaptive["sources"]]
        baseline = score_case(case, [evidence_context(hit) for hit in sources])
        if baseline != old:
            raise ValueError(f"Saved window coverage differs for {case.id}")
        _, hits = build_context(case.question, with_parent_context(sources, parents), cap)
        payload, expanded, _ = excerpt_context(case.question, hits, cap)
        new = score_case(case, [evidence_context(hit) for hit in expanded])
        added = set(new["covered_groups"]) - set(old["covered_groups"])
        removed = set(old["covered_groups"]) - set(new["covered_groups"])
        replay["answerable_successful_requests"] += 1
        replay["pinned_groups_total"] += old["group_count"]
        replay["window_groups_covered"] += len(old["covered_groups"])
        replay["parent_groups_covered"] += len(new["covered_groups"])
        replay["window_full_coverage"] += old["all_groups_covered"]
        replay["parent_full_coverage"] += new["all_groups_covered"]
        replay["cases_with_gained_groups"] += bool(added)
        replay["cases_with_lost_groups"] += bool(removed)
        replay["groups_gained"] += len(added)
        replay["groups_lost"] += len(removed)
        result["parent_context_replay"] = {
            "window_groups": old["covered_groups"],
            "parent_groups": new["covered_groups"],
            "gained_groups": sorted(added),
            "lost_groups": sorted(removed),
            "parent_excerpt_payload_chars": len(payload),
            "window_sources": len(sources),
            "parent_sources": len(expanded),
        }
    return {
        "outcomes": outcomes,
        "adaptive_stop_reasons": stops,
        "adaptive_search_count_distribution": searches,
        "adaptive_vs_fixed_hybrid": paired,
        "extra_search_observations": extra,
        "adaptive_coverage_vs_completion": coverage,
        "parent_context_replay": replay,
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("evaluations/benchmark-held-out-v9.json")
    )
    parser.add_argument("--audit", type=Path, default=Path("work/three-way-v9-answer-audit.json"))
    parser.add_argument("--grades", type=Path, default=Path("work/three-way-v9-answer-grades.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/three-way-failure-analysis.json"))
    args = parser.parse_args()
    data = args.dataset.read_text(encoding="utf-8")
    source = args.audit.read_text(encoding="utf-8")
    audit, grade_record = json.loads(source), json.loads(args.grades.read_text(encoding="utf-8"))
    dataset = DevelopmentSet.model_validate_json(data)
    grades = grade_record["cases"]
    if (
        audit["metadata"]["dataset_sha256"] != hashlib.sha256(data.encode()).hexdigest()
        or grade_record["metadata"]["audit_sha256"] != hashlib.sha256(source.encode()).hexdigest()
    ):
        parser.error("Dataset, audit and grades do not match")
    if (
        audit["metadata"]["arms"] != THREE_ARMS
        or audit["cases"].keys() != {case.id for case in dataset.cases}
        or grades.keys()
        != {case.id for case in dataset.cases if case.expected_status == "answered"}
    ):
        parser.error("Complete three-arm run and grade records are required")
    corpus_id, passages = load_snapshot(Settings().corpus_dir)
    if corpus_id != dataset.corpus_id:
        parser.error("Active corpus differs from the benchmark")
    report = analyze(dataset, audit, grades, {p.passage_id: p for p in passages})
    report["dataset_sha256"] = audit["metadata"]["dataset_sha256"]
    report["audit_sha256"] = grade_record["metadata"]["audit_sha256"]
    report["corpus_id"] = corpus_id
    report["scope"] = (
        "Retrospective diagnostic; parent replay uses saved supplied windows and budget, "
        "no model calls or new search."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text(report), encoding="utf-8", newline="\n")
    print(json_text({key: value for key, value in report.items() if key != "cases"}), end="")


if __name__ == "__main__":
    main()
