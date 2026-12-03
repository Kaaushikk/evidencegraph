"""Compare search modes on the unchanged development questions, without claiming answer accuracy."""

import json
import time
from pathlib import Path

from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.models import SearchRequest
from backend.retrieval.service import SearchEngine


def main():
    questions = json.loads(Path("evaluations/dense_dev.json").read_text(encoding="utf-8"))
    engine = SearchEngine(Settings())
    results = {}
    try:
        for mode in ["dense", "keyword", "hybrid"]:
            rows = []
            for question in questions:
                started = time.perf_counter()
                response = engine.search(SearchRequest(query=question["query"], top_k=5, mode=mode))
                rank = next(
                    (
                        rank
                        for rank, hit in enumerate(response.hits, 1)
                        if hit.document_id == question["expected_document"]
                    ),
                    None,
                )
                rows.append(
                    {
                        **question,
                        "first_expected_paper_rank": rank,
                        "latency_seconds": round(time.perf_counter() - started, 4),
                        "results": [
                            {
                                "document_id": hit.document_id,
                                "page_number": hit.page_number,
                                "passage_id": hit.passage_id,
                                "window_id": hit.window_id,
                                "score": hit.score,
                                "score_type": hit.score_type,
                            }
                            for hit in response.hits
                        ],
                    }
                )
            results[mode] = {
                "expected_paper_hits_at_5": sum(
                    row["first_expected_paper_rank"] is not None for row in rows
                ),
                "source_paper_mrr_at_5": sum(
                    1 / row["first_expected_paper_rank"] if row["first_expected_paper_rank"] else 0
                    for row in rows
                )
                / len(rows),
                "queries": rows,
            }
            print(mode, results[mode]["expected_paper_hits_at_5"], "/", len(rows))
        report = {
            "purpose": "Development comparison, not held-out evaluation or answer accuracy",
            "timing_note": (
                "Includes model warmup and query-cache reuse across modes; "
                "not a fair latency benchmark"
            ),
            "fusion": {
                "algorithm": "Qdrant RRF",
                "k": 60,
                "unit": "search window, then parent-passage deduplication",
            },
            "index": engine.report,
            "query_count": len(questions),
            "modes": results,
        }
        Path("docs/hybrid-dev-results.json").write_text(
            json_text(report), encoding="utf-8", newline="\n"
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
