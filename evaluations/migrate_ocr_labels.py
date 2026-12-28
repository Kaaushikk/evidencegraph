"""Version existing benchmark labels for an additive OCR corpus."""

import argparse
import json
from pathlib import Path

from backend.ingestion.pipeline import json_text
from backend.retrieval.index import load_snapshot
from evaluations.development_support import DevelopmentSet, validate_labels


def migrate(
    original: Path,
    candidate: Path,
    dataset_file: Path,
    output: Path,
    *,
    table_metadata: bool = False,
):
    old_id, old_passages = load_snapshot(original)
    new_id, new_passages = load_snapshot(candidate)
    old = {passage.passage_id: passage for passage in old_passages}
    new = {passage.passage_id: passage for passage in new_passages}
    if old_id == new_id or any(new.get(key) != value for key, value in old.items()):
        raise ValueError("OCR candidate must retain every original passage unchanged")
    additions = [passage for key, passage in new.items() if key not in old]
    if not additions or any(not passage.ocr_recovered for passage in additions):
        raise ValueError("Candidate must add only OCR-recovered passages")
    dataset = DevelopmentSet.model_validate_json(dataset_file.read_bytes())
    validate_labels(dataset, old_id, old_passages)
    migrated = dataset.model_copy(
        update={
            "version": f"{dataset.version}-{'ocr-table-v2' if table_metadata else 'ocr-v1'}",
            "corpus_id": new_id,
            "annotation_notes": dataset.annotation_notes
            + (
                " OCR corpus migration: all original passage IDs, offsets, text, questions and "
                "reference points retained exactly. New OCR passages are not annotated "
                "as alternatives."
            )
            + (
                " Coordinate-verified table metadata added without changing reference points."
                if table_metadata
                else ""
            ),
        }
    )
    validate_labels(migrated, new_id, new_passages)
    content = json_text(migrated.model_dump())
    if output.exists() and output.read_text(encoding="utf-8") != content:
        raise ValueError("Refusing to replace a different dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8", newline="\n")
    return {
        "original_id": old_id,
        "candidate_id": new_id,
        "unchanged_passages": len(old),
        "added_passages": len(additions),
        "cases": len(migrated.cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table-metadata", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            migrate(
                args.original,
                args.candidate,
                args.dataset,
                args.output,
                table_metadata=args.table_metadata,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
