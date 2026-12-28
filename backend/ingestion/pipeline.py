"""Build immutable corpus snapshots and publish a pointer only after success."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pypdf
from pydantic import TypeAdapter

from backend.ingestion.chunker import chunk_page
from backend.ingestion.models import ChunkSettings, Paper
from backend.ingestion.ocr import LocalOCR
from backend.ingestion.parser import PIPELINE_VERSION, extract_pages


def load_manifest(path: Path) -> list[Paper]:
    papers = TypeAdapter(list[Paper]).validate_json(path.read_text(encoding="utf-8-sig"))
    if not papers:
        raise ValueError("Corpus manifest is empty")
    if len({paper.document_id for paper in papers}) != len(papers):
        raise ValueError("Duplicate document_id in manifest")
    if len({paper.arxiv_id for paper in papers}) != len(papers):
        raise ValueError("Duplicate arxiv_id in manifest")
    return papers


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def jsonl_text(records: list[dict]) -> str:
    return "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
    )


def ingest(
    papers: list[Paper],
    raw_dir: Path,
    output_dir: Path,
    settings: ChunkSettings,
    ocr: LocalOCR | None = None,
) -> dict:
    if not papers or len({paper.document_id for paper in papers}) != len(papers):
        raise ValueError("Expected nonempty corpus with unique document IDs")
    documents, pages, passages = [], [], []
    for paper in sorted(papers, key=lambda entry: entry.document_id):
        document_pages = extract_pages(raw_dir / paper.filename, paper, ocr)
        document_passages = [
            passage.model_dump(exclude_none=True)
            for page in document_pages
            for passage in chunk_page(page, paper, settings)
        ]
        if not document_passages:
            raise ValueError(
                f"No usable passages in {paper.document_id}; inspect extraction warnings"
            )
        documents.append(
            {
                **paper.model_dump(),
                "sha256": document_pages[0].pdf_sha256,
                "source_url": paper.source_url,
                "pdf_url": paper.pdf_url,
                "filename": paper.filename,
                "page_count": len(document_pages),
                "passage_count": len(document_passages),
                "blank_pages": [page.page_number for page in document_pages if not page.text],
                "quarantined_pages": [
                    page.page_number for page in document_pages if page.quality_warnings
                ],
                "low_text_pages": [
                    page.page_number for page in document_pages if 0 < len(page.text) < 100
                ],
            }
        )
        pages.extend(page.model_dump(exclude_none=True) for page in document_pages)
        passages.extend(document_passages)
    if len({passage["passage_id"] for passage in passages}) != len(passages):
        raise ValueError("Duplicate passage IDs")
    payloads = {
        "documents.jsonl": jsonl_text(documents),
        "pages.jsonl": jsonl_text(pages),
        "passages.jsonl": jsonl_text(passages),
    }
    pipeline = {
        "version": PIPELINE_VERSION,
        "pypdf_version": pypdf.__version__,
        "chunking": settings.model_dump(),
    }
    if ocr is not None:
        pipeline["ocr"] = ocr.signature
    identity = json_text(pipeline) + "".join(payloads.values())
    corpus_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    report = {
        "corpus_id": corpus_id,
        "pipeline": pipeline,
        "document_count": len(documents),
        "page_count": len(pages),
        "passage_count": len(passages),
        "blank_page_count": sum(len(doc["blank_pages"]) for doc in documents),
        "low_text_page_count": sum(len(doc["low_text_pages"]) for doc in documents),
        "quarantined_page_count": sum(len(doc["quarantined_pages"]) for doc in documents),
        "documents": documents,
    }
    if ocr is not None:
        report["ocr_recovered_page_count"] = sum(
            bool(page.get("ocr", {}).get("accepted")) for page in pages
        )
    payloads["report.json"] = json_text(report)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = output_dir / corpus_id
    if snapshot.exists():
        for name, content in payloads.items():
            if (snapshot / name).read_text(encoding="utf-8") != content:
                raise ValueError(f"Existing snapshot is damaged: {name}")
    else:
        with tempfile.TemporaryDirectory(dir=output_dir, prefix=".ingest-") as staging:
            for name, content in payloads.items():
                Path(staging, name).write_text(content, encoding="utf-8", newline="\n")
            # Rename a fully built directory; failed extraction never becomes current.
            os.replace(staging, snapshot)
    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=output_dir,
        prefix=".current-",
        suffix=".json",
        encoding="utf-8",
        delete=False,
    ) as pointer:
        pointer.write(json_text({"corpus_id": corpus_id, "snapshot": corpus_id}))
        pointer_path = Path(pointer.name)
    try:
        os.replace(pointer_path, output_dir / "current.json")
    finally:
        pointer_path.unlink(missing_ok=True)
    return report
