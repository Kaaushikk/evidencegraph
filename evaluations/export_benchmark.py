"""Export the benchmark as JSONL with source provenance and prior evaluation exposure."""

import argparse
import json
from pathlib import Path

from backend.config import Settings
from backend.retrieval.index import load_snapshot
from evaluations.development_support import DevelopmentSet, validate_labels


def load(path: str) -> DevelopmentSet:
    return DevelopmentSet.model_validate_json(Path(path).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evaluations/benchmark.jsonl"))
    args = parser.parse_args()
    development = load("evaluations/development-expanded-v2.json")
    comparison = load("evaluations/benchmark-held-out-v3.json")
    previous_revision = load("evaluations/benchmark-held-out-v2.json")
    original = load("evaluations/benchmark-held-out.json")
    corpus_id, passages = load_snapshot(Settings().corpus_dir)
    validate_labels(development, corpus_id, passages)
    validate_labels(comparison, corpus_id, passages)
    prior_by_id = {case.id: case for case in previous_revision.cases}
    if any(prior_by_id[case.id] != case for case in comparison.cases if case.id in prior_by_id):
        parser.error("Expanded comparison set changed a retained benchmark case")
    combined = development.cases + comparison.cases
    if (
        (len(development.cases), len(comparison.cases)) != (20, 80)
        or len({case.id for case in combined}) != 100
        or len({" ".join(case.question.casefold().split()) for case in combined}) != 100
    ):
        parser.error("Expected 100 distinct questions across the two splits")

    previous = {case.id for case in original.cases}
    diagnostic = {case.id for case in original.cases if case.category == "multi_document"}
    parents = {passage.passage_id: passage for passage in passages}
    rows = []
    for dataset in (development, comparison):
        for case in dataset.cases:
            if dataset.split == "development":
                exposure = "development"
            elif case.id in diagnostic:
                exposure = "iterated_answer_diagnostic"
            elif case.id in previous:
                exposure = "measured_retrieval"
            else:
                exposure = "not_yet_evaluated"
            row = case.model_dump()
            row.update(
                split=dataset.split,
                dataset_version=dataset.version,
                corpus_id=corpus_id,
                annotation_review=dataset.annotation_review,
                evaluation_exposure=exposure,
            )
            for group in row["evidence_groups"]:
                for ref in group["alternatives"]:
                    passage = parents[ref["passage_id"]]
                    ref.update(
                        pdf_url=passage.pdf_url,
                        pdf_sha256=passage.pdf_sha256,
                        arxiv_id=passage.arxiv_id,
                    )
            rows.append(json.dumps(row, ensure_ascii=False, sort_keys=True))
    args.output.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"Exported {len(rows)} validated questions")


if __name__ == "__main__":
    main()
