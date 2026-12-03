"""Development smoke check; paper hit rate is not passage recall or answer accuracy."""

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
    rows = []
    try:
        for question in questions:
            started = time.perf_counter()
            response = engine.search(SearchRequest(query=question["query"], top_k=5))
            rows.append(
                {
                    **question,
                    "expected_paper_in_top5": any(
                        hit.document_id == question["expected_document"] for hit in response.hits
                    ),
                    "latency_seconds": round(time.perf_counter() - started, 4),
                    "results": [
                        {
                            "passage_id": hit.passage_id,
                            "window_id": hit.window_id,
                            "document_id": hit.document_id,
                            "page_number": hit.page_number,
                            "char_start": hit.char_start,
                            "char_end": hit.char_end,
                            "score": hit.score,
                        }
                        for hit in response.hits
                    ],
                }
            )
        report = {
            "purpose": "Development smoke check; not held-out evaluation or answer accuracy",
            "metric": "Expected source paper appears among top 5 unique parent passages",
            "query_count": len(rows),
            "paper_hits_at_5": sum(row["expected_paper_in_top5"] for row in rows),
            "index": engine.report,
            "results": rows,
        }
        Path("docs/dense-dev-results.json").write_text(
            json_text(report), encoding="utf-8", newline="\n"
        )
        print(f"Expected paper in top 5: {report['paper_hits_at_5']}/{len(rows)}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
