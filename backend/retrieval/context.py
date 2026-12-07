"""Expand evidence context without altering the matching window, ranking, or vector."""

from backend.ingestion.models import Passage
from backend.retrieval.models import SearchHit


def with_parent_context(hits: list[SearchHit], parents: dict[str, Passage]) -> list[SearchHit]:
    expanded = []
    for hit in hits:
        parent = parents.get(hit.passage_id)
        if (
            parent is None
            or parent.document_id != hit.document_id
            or parent.page_number != hit.page_number
            or parent.pdf_sha256 != hit.pdf_sha256
            or not parent.char_start <= hit.char_start < hit.char_end <= parent.char_end
            or parent.text[hit.char_start - parent.char_start : hit.char_end - parent.char_start]
            != hit.text
        ):
            raise ValueError("Matching window does not agree with its parent passage")
        expanded.append(hit.model_copy(update={"context_passage": parent.model_copy(deep=True)}))
    return expanded


def evidence_context(hit: SearchHit):
    return hit.context_passage if hit.context_passage is not None else hit
