"""Run retrieval-only development evaluation with corpus-validated evidence spans."""

import argparse
import hashlib
import time
from pathlib import Path

from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.encoder import SentenceEncoder
from backend.retrieval.index import load_snapshot
from backend.retrieval.models import SearchRequest, SearchWindow
from backend.retrieval.service import SearchEngine
from backend.retrieval.windows import make_windows
from evaluations.development_support import (
    DevelopmentSet,
    covers_reference,
    score_case,
    summarize,
    validate_labels,
)


def reciprocal_rank(case, hits):
    references = [ref for group in case.evidence_groups for ref in group.alternatives]
    for rank, hit in enumerate(hits, 1):
        if any(covers_reference(hit, reference) for reference in references):
            return 1 / rank
    return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("evaluations/development-expanded-v2.json")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, choices=range(1, 21), default=5)
    parser.add_argument(
        "--inspect", help="Print annotated source spans for one case without searching"
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check evidence spans and rebuild their windows locally",
    )
    args = parser.parse_args()
    data = args.dataset.read_bytes()
    dataset = DevelopmentSet.model_validate_json(data)
    settings = Settings()
    corpus_id, passages = load_snapshot(settings.corpus_dir)
    validate_labels(dataset, corpus_id, passages)
    if args.validate_only:
        cited = {
            ref.passage_id
            for case in dataset.cases
            for group in case.evidence_groups
            for ref in group.alternatives
        }
        encoder = SentenceEncoder(
            settings.model_cache_dir, settings.retrieval_dir / "vectors.sqlite3"
        )
        windows = [
            window
            for passage in passages
            if passage.passage_id in cited
            for window in make_windows(passage, encoder)
        ]
        validate_labels(dataset, corpus_id, passages, windows)
        print(f"Validated {len(dataset.cases)} {dataset.split} cases against local search windows")
        return
    if args.inspect:
        case = next((case for case in dataset.cases if case.id == args.inspect), None)
        if case is None:
            parser.error("Unknown case ID")
        parents = {passage.passage_id: passage for passage in passages}
        print(case.question)
        for group in case.evidence_groups:
            print(group.description)
            for ref in group.alternatives:
                parent = parents[ref.passage_id]
                print(parent.pdf_url, parent.passage_id)
                print(
                    parent.text[
                        ref.char_start - parent.char_start : ref.char_end - parent.char_start
                    ]
                )
        return
    engine = SearchEngine(settings)
    try:
        windows, offset = [], None
        while True:
            points, offset = engine.client.scroll(
                engine.report["collection"], limit=256, offset=offset, with_payload=True
            )
            windows.extend(SearchWindow.model_validate(point.payload) for point in points)
            if offset is None:
                break
        validate_labels(dataset, corpus_id, passages, windows)
        modes = {}
        for mode in ["dense", "keyword", "hybrid"]:
            rows = []
            for case in dataset.cases:
                start = time.perf_counter()
                response = engine.search(
                    SearchRequest(query=case.question, top_k=args.top_k, mode=mode)
                )
                rows.append(
                    {
                        "case_id": case.id,
                        "category": case.category,
                        "score": score_case(case, response.hits),
                        "reciprocal_rank": reciprocal_rank(case, response.hits),
                        "diagnostic_latency_seconds": round(time.perf_counter() - start, 4),
                        "hits": [
                            {
                                "passage_id": hit.passage_id,
                                "window_id": hit.window_id,
                                "document_id": hit.document_id,
                                "page_number": hit.page_number,
                                "char_start": hit.char_start,
                                "char_end": hit.char_end,
                                "score": hit.score,
                                "score_type": hit.score_type,
                            }
                            for hit in response.hits
                        ],
                    }
                )
            modes[mode] = {"summary": summarize(rows), "cases": rows}
            summary = modes[mode]["summary"]
            eligible = [row["reciprocal_rank"] for row in rows if row["score"]["retrieval_scored"]]
            summary["mean_reciprocal_rank"] = sum(eligible) / len(eligible)
            print(
                mode,
                "evidence groups",
                summary["evidence_groups_covered"],
                "/",
                summary["evidence_groups_total"],
                "fully covered",
                summary["fully_covered_questions"],
                "/",
                summary["answerable_questions"],
            )
        report = {
            "dataset_version": dataset.version,
            "dataset_sha256": hashlib.sha256(data).hexdigest(),
            "annotation_review": dataset.annotation_review,
            "annotation_notes": dataset.annotation_notes,
            "purpose": "Development evidence coverage; not full recall or answer accuracy",
            "top_k": args.top_k,
            "index": engine.report,
            "generation_measured": False,
            "timing_note": "Diagnostic timing includes model warmup and cache reuse",
            "modes": modes,
        }
        default_output = (
            "docs/reviewed-development-results.json"
            if dataset.split == "development"
            else "work/benchmark-retrieval-results.json"
        )
        output = args.output or Path(default_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json_text(report), encoding="utf-8", newline="\n")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
