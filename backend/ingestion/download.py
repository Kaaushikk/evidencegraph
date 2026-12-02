"""Sequential, bounded downloads of pinned arXiv PDFs with a local cache."""

import time
from pathlib import Path

import httpx

from backend.ingestion.models import Paper
from backend.ingestion.parser import MAX_PDF_BYTES, file_sha256


def download_papers(papers: list[Paper], raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    previous_request = 0.0
    with httpx.Client(
        timeout=60,
        follow_redirects=True,
        headers={"User-Agent": "EvidenceGraph/0.1 (research portfolio corpus; 10 papers)"},
    ) as client:
        for paper in papers:
            destination = raw_dir / paper.filename
            if destination.exists():
                if paper.sha256 and file_sha256(destination) != paper.sha256:
                    raise ValueError(f"Cached PDF checksum mismatch: {paper.document_id}")
                continue
            # Be conservative about request spacing; never download in parallel.
            time.sleep(max(0, 3 - (time.monotonic() - previous_request)))
            previous_request = time.monotonic()
            temporary = destination.with_suffix(".pdf.part")
            try:
                with client.stream("GET", paper.pdf_url) as response:
                    response.raise_for_status()
                    size = 0
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_bytes():
                            size += len(chunk)
                            if size > MAX_PDF_BYTES:
                                raise ValueError(f"PDF too large: {paper.document_id}")
                            stream.write(chunk)
                with temporary.open("rb") as stream:
                    if stream.read(5) != b"%PDF-":
                        raise ValueError(f"Download is not a PDF: {paper.document_id}")
                if paper.sha256 and file_sha256(temporary) != paper.sha256:
                    raise ValueError(f"Downloaded PDF checksum mismatch: {paper.document_id}")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
