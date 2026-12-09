"""Export blank human-review rows without claiming independent annotation review."""

import argparse
import csv
from pathlib import Path

from evaluations.development_support import DevelopmentSet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evaluations/development-review.csv"))
    args = parser.parse_args()
    dataset = DevelopmentSet.model_validate_json(
        Path("evaluations/development-expanded.json").read_text(encoding="utf-8")
    )
    output = args.output
    if output.exists():
        parser.error("Review file already exists; choose --output to preserve completed reviews")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "case_id",
                "question",
                "expected_status",
                "reference_points",
                "evidence_anchors",
                "reviewer",
                "reviewed_on",
                "verdict",
                "missing_alternatives_or_corrections",
            ],
        )
        writer.writeheader()
        for case in dataset.cases:
            anchors = [
                f"{ref.document_id} p{ref.page_number} chars {ref.char_start}:{ref.char_end} "
                f"{ref.passage_id}"
                for group in case.evidence_groups
                for ref in group.alternatives
            ]
            writer.writerow(
                {
                    "case_id": case.id,
                    "question": case.question,
                    "expected_status": case.expected_status,
                    "reference_points": " | ".join(case.reference_points),
                    "evidence_anchors": " | ".join(anchors),
                }
            )
    print(f"Created {output}: {len(dataset.cases)} unreviewed rows")


if __name__ == "__main__":
    main()
