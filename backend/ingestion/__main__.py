"""Run with python -m backend.ingestion [--download]."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import httpx

from backend.ingestion.download import download_papers
from backend.ingestion.models import ChunkSettings
from backend.ingestion.ocr import LocalOCR
from backend.ingestion.pipeline import ingest, load_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build EvidenceGraph's page-traceable corpus")
    parser.add_argument("--manifest", type=Path, default=Path("corpus/expanded.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--download", action="store_true", help="Download missing pinned PDFs")
    parser.add_argument("--max-words", type=int, default=180)
    parser.add_argument("--overlap-words", type=int, default=30)
    parser.add_argument(
        "--ocr", action="store_true", help="Try local OCR on failed or flagged pages"
    )
    parser.add_argument("--ocr-renderer", default="pdftoppm")
    parser.add_argument("--ocr-engine", default="tesseract")
    args = parser.parse_args()
    try:
        papers = load_manifest(args.manifest)
        settings = ChunkSettings(max_words=args.max_words, overlap_words=args.overlap_words)
        if args.download:
            download_papers(papers, args.raw_dir)
        ocr = LocalOCR(args.ocr_renderer, args.ocr_engine) if args.ocr else None
        report = ingest(papers, args.raw_dir, args.output_dir, settings, ocr)
    except (ValueError, OSError, httpx.HTTPError, subprocess.SubprocessError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in report.items() if key != "documents"}, indent=2))
    print(f"Snapshot: {args.output_dir / report['corpus_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
