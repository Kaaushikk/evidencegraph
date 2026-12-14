"""Compare supplied contexts over frozen baseline rankings, without model generation."""

import argparse
import hashlib
import json
from pathlib import Path

from backend.answers.service import build_context
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.context import evidence_context, with_parent_context
from backend.retrieval.index import load_snapshot
from backend.retrieval.models import SearchHit
from backend.retrieval.service import SearchEngine
from evaluations.development_support import DevelopmentSet, score_case, summarize, validate_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("evaluations/development-expanded.json")
    )
    parser.add_argument(
        "--baseline", type=Path, default=Path("docs/expanded-development-results.json")
    )
    parser.add_argument("--output", type=Path, default=Path("docs/expanded-context-ablation.json"))
    args = parser.parse_args()
    settings = Settings()
    data = args.dataset.read_bytes()
    labels = DevelopmentSet.model_validate_json(data)
    baseline = json.loads(args.baseline.read_text())
    if hashlib.sha256(data).hexdigest() != baseline["dataset_sha256"]:
        raise ValueError("The development labels differ from the frozen baseline")
    corpus_id, passages = load_snapshot(settings.corpus_dir)
    validate_labels(labels, corpus_id, passages)
    parents = {passage.passage_id: passage for passage in passages}
    engine = SearchEngine(settings)
    try:
        if engine.report["index_id"] != baseline["index"]["index_id"]:
            raise ValueError("Active index differs from the frozen baseline")
        payloads, offset = {}, None
        while True:
            points, offset = engine.client.scroll(
                engine.report["collection"], limit=256, offset=offset, with_payload=True
            )
            payloads.update({point.payload["window_id"]: point.payload for point in points})
            if offset is None:
                break
        modes = {}
        for mode, run in baseline["modes"].items():
            conditions = {"matched_window": [], "parent_passage": []}
            reviews = []
            for case, old in zip(labels.cases, run["cases"], strict=True):
                if case.id != old["case_id"]:
                    raise ValueError("Case order differs from baseline")
                hits = []
                for entry in old["hits"]:
                    payload = payloads[entry["window_id"]]
                    for field in [
                        "passage_id",
                        "document_id",
                        "page_number",
                        "char_start",
                        "char_end",
                    ]:
                        if payload[field] != entry[field]:
                            raise ValueError("Saved hit does not match the indexed window")
                    hits.append(
                        SearchHit(**payload, score=entry["score"], score_type=entry["score_type"])
                    )
                expanded = with_parent_context(hits, parents)
                for policy, selected in [("matched_window", hits), ("parent_passage", expanded)]:
                    payload, sources = build_context(
                        case.question, selected, settings.answer_context_max_chars
                    )
                    score = score_case(case, [evidence_context(source) for source in sources])
                    conditions[policy].append(
                        {
                            "case_id": case.id,
                            "score": score,
                            "payload_chars": len(payload),
                            "supplied_source_count": len(sources),
                            "ranked_window_ids": [hit.window_id for hit in selected],
                            "supplied_contexts": [
                                {
                                    "passage_id": source.passage_id,
                                    "char_start": evidence_context(source).char_start,
                                    "char_end": evidence_context(source).char_end,
                                }
                                for source in sources
                            ],
                        }
                    )
                if old["score"]["retrieval_scored"]:
                    before = conditions["matched_window"][-1]["score"]
                    after = conditions["parent_passage"][-1]["score"]
                    recovered = set(after["covered_groups"]) - set(before["covered_groups"])
                    reviews.append(
                        {
                            "case_id": case.id,
                            "matching_window_omitted_annotated_span": sorted(recovered),
                            "remaining_missing_groups": after["missing_groups"],
                            "remaining_gaps_need_alternative_evidence_review": bool(
                                after["missing_groups"]
                            ),
                        }
                    )
            modes[mode] = {
                policy: {
                    "summary": summarize(rows),
                    "mean_payload_chars": sum(row["payload_chars"] for row in rows) / len(rows),
                    "cases": rows,
                }
                for policy, rows in conditions.items()
            }
            modes[mode]["gap_review"] = reviews
        report = {
            "dataset_sha256": baseline["dataset_sha256"],
            "index_id": engine.report["index_id"],
            "corpus_id": corpus_id,
            "annotation_review": labels.annotation_review,
            "retrieval_rankings_frozen": True,
            "labels_changed": False,
            "generation_measured": False,
            "character_budget": settings.answer_context_max_chars,
            "top_k": baseline["top_k"],
            "tradeoff": "More context text; input-token budgets are not matched",
            "limitation": "Incomplete assistant-reviewed development labels; not held out",
            "modes": modes,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json_text(report), encoding="utf-8", newline="\n")
        for mode, run in modes.items():
            print(
                mode,
                [
                    (
                        policy,
                        run[policy]["summary"]["evidence_groups_covered"],
                        round(run[policy]["mean_payload_chars"]),
                    )
                    for policy in conditions
                ],
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
