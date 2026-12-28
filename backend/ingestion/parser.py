"""Extract text per physical PDF page; never infer printed page numbers."""

import hashlib
import re
import subprocess
import unicodedata
from pathlib import Path

from pypdf import PdfReader

from backend.ingestion.models import PageText, Paper
from backend.ingestion.ocr import LocalOCR

MAX_PDF_BYTES = 40 * 1024 * 1024
MAX_PAGES = 500
PIPELINE_VERSION = "page-words-v1"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    # Join only alphabetic words hyphenated across a line break.
    text = re.sub(r"(?<=[a-zA-Z])-\s*\n\s*(?=[a-zA-Z])", "", text)
    return " ".join(text.split())


def assess_page_text(text: str) -> list[str]:
    if any(ord(character) < 32 and not character.isspace() for character in text):
        return ["unmapped_control_characters"]
    return []


def extract_pages(path: Path, paper: Paper, ocr: LocalOCR | None = None) -> list[PageText]:
    if not path.exists():
        raise ValueError(f"Missing PDF: {path}. Run with --download first.")
    if path.stat().st_size > MAX_PDF_BYTES:
        raise ValueError(f"PDF exceeds {MAX_PDF_BYTES} bytes: {paper.document_id}")
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError(f"Not a PDF: {paper.document_id}")
    digest = file_sha256(path)
    if paper.sha256 is not None and digest != paper.sha256:
        raise ValueError(f"PDF checksum mismatch: {paper.document_id}")
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported")
        if not 0 < len(reader.pages) <= MAX_PAGES:
            raise ValueError(f"PDF must contain between 1 and {MAX_PAGES} pages")
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = normalize_text(page.extract_text() or "")
                warnings = assess_page_text(text)
            except Exception:
                if ocr is None:
                    raise
                text, warnings = "", ["native_extraction_failed"]
            recovery = None
            if ocr is not None and (warnings or not text):
                try:
                    recovered, recovery = ocr.recover(path, number, text)
                    recovered = normalize_text(recovered)
                    if recovery["accepted"] and recovered and not assess_page_text(recovered):
                        text, warnings = recovered, []
                    else:
                        recovery["accepted"] = False
                        warnings = [*warnings, "ocr_quality_rejected"]
                except (OSError, subprocess.SubprocessError, ValueError):
                    recovery = {"accepted": False, "method": "ocr_execution_failed"}
                    warnings = [*warnings, "ocr_execution_failed"]
            pages.append(
                PageText(
                    document_id=paper.document_id,
                    pdf_sha256=digest,
                    page_number=number,
                    text=text,
                    quality_warnings=warnings,
                    ocr=recovery,
                )
            )
    except Exception as exc:
        raise ValueError(f"Cannot extract {paper.document_id}: {exc}") from exc
    if not any(page.text for page in pages):
        raise ValueError(f"No extractable text in {paper.document_id}; OCR is not implemented")
    return pages
