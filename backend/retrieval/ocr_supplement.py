"""Retain native rankings and admit OCR when it supplies query-specific evidence."""

from backend.retrieval.bm25 import tokenize
from backend.retrieval.context import evidence_context
from backend.retrieval.models import SearchHit, SearchRequest

QUESTION_WORDS = frozenset(
    "what which how why when where does did do give reported paper method".split()
)


def matching_table_row(query: str, hit: SearchHit) -> bool:
    terms = set(tokenize(query)) - QUESTION_WORDS
    context = evidence_context(hit)
    return any(
        tokenize(row.label)
        and tokenize(row.label)[0] in terms
        and any(set(tokenize(column)) <= terms for column in row.cells)
        for row in (context.ocr_table_rows or [])
    )


def supplemental_candidates(request: SearchRequest, recovered: list[SearchHit]) -> list[SearchHit]:
    """Offer a small set of relevant OCR candidates separately from native rankings."""
    terms = set(tokenize(request.query)) - QUESTION_WORDS
    ranked = []
    for rank, hit in enumerate(recovered):
        if not hit.ocr_recovered:
            continue
        matched = terms & set(tokenize(evidence_context(hit).text))
        table = matching_table_row(request.query, hit)
        if table or len(matched) >= 2:
            ranked.append((table, len(matched), -rank, hit))
    ranked.sort(key=lambda row: row[:-1], reverse=True)
    return [row[-1] for row in ranked[:2]]


def supplement_native(
    request: SearchRequest, native: list[SearchHit], recovered: list[SearchHit]
) -> list[SearchHit]:
    """At most one supplemental passage, with native order and top-k bound retained."""
    terms = set(tokenize(request.query)) - QUESTION_WORDS
    if not terms:
        return native[: request.top_k]
    covered = {term for hit in native for term in tokenize(evidence_context(hit).text)}
    candidates = []
    for rank, hit in enumerate(recovered):
        if not hit.ocr_recovered:
            continue
        text = evidence_context(hit).text
        matched = terms & set(tokenize(text))
        novel = matched - covered
        # A verified table can supply a relationship even if the individual terms
        # occur in native prose. Require a row label and a column match in the query.
        table_match = any(
            terms & set(tokenize(row.label))
            and any(set(tokenize(column)) <= terms for column in row.cells)
            and row.header in text
            and row.row in text
            for row in (evidence_context(hit).ocr_table_rows or [])
        )
        if table_match or (len(matched) >= 3 and len(novel) >= 2):
            candidates.append((table_match, len(novel), len(matched), -rank, hit))
    if not candidates:
        return native[: request.top_k]
    best = max(candidates, key=lambda entry: entry[:-1])[-1]
    # Keep the strongest native hits. The OCR source occupies only the final slot.
    return [*native[: request.top_k - 1], best]
