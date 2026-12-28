"""Deterministic, overlapping chunks that never cross physical page boundaries."""

import hashlib
import json
import re

from backend.ingestion.models import ChunkSettings, PageText, Paper, Passage
from backend.ingestion.parser import PIPELINE_VERSION


def chunk_page(page: PageText, paper: Paper, settings: ChunkSettings) -> list[Passage]:
    if page.document_id != paper.document_id:
        raise ValueError("Page belongs to a different document")
    if page.quality_warnings:
        return []
    words = list(re.finditer(r"\S+", page.text))
    passages = []
    start_word = 0
    while start_word < len(words):
        end_word = min(start_word + settings.max_words, len(words))
        start = words[start_word].start()
        end = words[end_word - 1].end()
        text = page.text[start:end]
        identity = [
            PIPELINE_VERSION,
            settings.model_dump(),
            paper.model_dump(exclude={"sha256"}),
            page.pdf_sha256,
            page.page_number,
            start,
            end,
            text,
        ]
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        passages.append(
            Passage(
                passage_id=f"passage-{digest}",
                document_id=paper.document_id,
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                source_url=paper.source_url,
                pdf_url=f"{paper.pdf_url}#page={page.page_number}",
                pdf_sha256=page.pdf_sha256,
                page_number=page.page_number,
                char_start=start,
                char_end=end,
                word_count=end_word - start_word,
                text=text,
                ocr_recovered=True if page.ocr and page.ocr.get("accepted") else None,
                ocr_table_rows=[
                    row
                    for row in (page.ocr or {}).get("table_rows", [])
                    if row["header"] in text and row["row"] in text
                ]
                or None,
            )
        )
        if end_word == len(words):
            break
        start_word = end_word - settings.overlap_words
    return passages
