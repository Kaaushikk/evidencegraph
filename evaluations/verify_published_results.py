"""Recalculate published answer-grade and outcome totals without model inference."""

import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import median

from evaluations.development_support import DevelopmentSet
from evaluations.grade_finalized_answers import summarize

REPORTS = (
    ("three-way-answer-results.json", "benchmark-held-out-v9.json"),
    ("attribution-final-development-results.json", "development-expanded-v2.json"),
    ("attribution-final-comparison-results.json", "benchmark-held-out-v9.json"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(report_path, dataset_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    data = dataset_path.read_text(encoding="utf-8")
    dataset = DevelopmentSet.model_validate_json(data)
    require(
        report["benchmark"]["dataset_sha256"] == hashlib.sha256(data.encode()).hexdigest(),
        "Dataset hash mismatch",
    )
    require(report["corpus_id"] == dataset.corpus_id, "Corpus ID mismatch")
    arms = report["benchmark"]["arms"]
    rows = report["cases"]
    require(rows.keys() == {case.id for case in dataset.cases}, "Case set mismatch")
    grades = {}
    for case in dataset.cases:
        row = rows[case.id]
        require(row["expected"] == case.expected_status, f"Status mismatch for {case.id}")
        require(row["category"] == case.category, f"Category mismatch for {case.id}")
        if case.expected_status == "answered":
            grade = {arm: row[arm]["grade"] for arm in arms}
            for arm, result in grade.items():
                points = result["supported_points"]
                require(
                    len(points) == len(set(points))
                    and set(points) <= set(range(1, len(case.reference_points) + 1)),
                    f"Invalid reference points for {case.id}, {arm}",
                )
            grades[case.id] = {"reference_point_count": len(case.reference_points), **grade}
    calculated = summarize(grades, arms)
    require(calculated == report["grades"], "Published grade totals differ from per-case grades")
    for arm in arms:
        attempts = [row[arm] for row in rows.values()]
        expected = report["answers"]["arms"][arm]
        abstained = sum(
            row["expected"] != "answered" and row[arm]["status"] == "insufficient_evidence"
            for row in rows.values()
        )
        require(abstained == expected["correct_abstentions"], f"Abstention mismatch for {arm}")
        require(
            sum(attempt["status"] == "answered" for attempt in attempts)
            == expected["answers_returned"],
            f"Answered count mismatch for {arm}",
        )
        require(
            sum(attempt["status"] is None for attempt in attempts) == expected["errors"],
            f"Error count mismatch for {arm}",
        )
        require(
            isclose(median(attempt["seconds"] for attempt in attempts), expected["median_seconds"]),
            f"Median latency mismatch for {arm}",
        )
        complete = calculated["arms"][arm]["complete_answers_without_unsupported_claims"]
        tasks = report["claim_and_task_metrics"][arm]["benchmark_tasks_completed"]
        require(complete + abstained == tasks, f"Task completion mismatch for {arm}")
        print(f"  {arm}: {complete}/{len(grades)} complete, {abstained} correct abstentions")
    return report


def main():
    for report, dataset in REPORTS:
        print(report)
        verify(Path("docs") / report, Path("evaluations") / dataset)
    print("Published per-case grade and outcome totals verified.")


if __name__ == "__main__":
    main()
