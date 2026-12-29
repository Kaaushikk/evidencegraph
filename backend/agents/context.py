"""Choose a bounded answer context that gives each subquestion a turn."""

import re
from collections import defaultdict

from backend.agents.assessment import QUESTION_WORDS
from backend.agents.models import ResearchState
from backend.retrieval.bm25 import tokenize
from backend.retrieval.models import SearchHit, SearchRequest
from backend.retrieval.ocr_supplement import matching_table_row

CONTEXT_POLICY = "subquestion-balanced-v1"
PAPER_SCOPE_POLICY = "paper-scoped-parents-v1"


def names_paper(question: str, document_id: str) -> bool:
    # Hyphens and spaces differ across document IDs and natural-language names.
    pattern = r"(?<!\w)" + r"[-\s]*".join(map(re.escape, document_id.split("-"))) + r"(?!\w)"
    return re.search(pattern, question, re.IGNORECASE) is not None


def balanced_context(
    state: ResearchState, *, limit: int = 10, ocr_weight: float = 1.0
) -> list[SearchHit]:
    if state.research_plan is None:
        raise ValueError("Balanced context requires a research plan")
    hits: dict[str, SearchHit] = {}
    total_scores: dict[str, float] = defaultdict(float)
    scores_by_question: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    first_by_question: dict[str, set[str]] = {}
    for record in state.tool_history:
        if record.search_result is None:
            continue
        if record.subquestion_id:
            first_by_question.setdefault(
                record.subquestion_id, {hit.window_id for hit in record.search_result.hits}
            )
        for rank, hit in enumerate(record.search_result.hits, 1):
            hits.setdefault(hit.window_id, hit)
            weight = (ocr_weight if hit.ocr_recovered else 1.0) / (60 + rank)
            total_scores[hit.window_id] += weight
            if record.subquestion_id:
                scores_by_question[record.subquestion_id][hit.window_id] += weight

    initial_rankings, rankings = [], []
    for question in state.research_plan.subquestions:
        scores = scores_by_question[question.id]
        terms = set(tokenize(question.question)) - QUESTION_WORDS
        rankings.append(
            sorted(
                scores,
                key=lambda key: (
                    not names_paper(question.question, hits[key].document_id),
                    -len(terms.intersection(tokenize(hits[key].text))),
                    -scores[key],
                    key,
                ),
            )
        )
        initial_keys = first_by_question.get(question.id, set())
        initial_rankings.append(
            [key for key in rankings[-1] if key in initial_keys] or rankings[-1]
        )

    selected: dict[str, SearchHit] = {}
    used_passages = set()
    # Keep an initial candidate for every subquestion, then offer an additional slot.
    for round_rankings in (initial_rankings, rankings):
        for ranking in round_rankings:
            key = next((key for key in ranking if hits[key].passage_id not in used_passages), None)
            if key is not None and len(selected) < limit:
                selected[key] = hits[key]
                used_passages.add(hits[key].passage_id)
    for key in sorted(hits, key=lambda key: (-total_scores[key], key)):
        if len(selected) >= limit:
            break
        hit = hits[key]
        if hit.passage_id not in used_passages:
            selected[key] = hit
            used_passages.add(hit.passage_id)
    return list(selected.values())


def named_paper(question: str, document_ids: set[str]) -> str | None:
    distinct = named_papers(question, document_ids)
    return distinct[0] if len(distinct) == 1 else None


def named_papers(question: str, document_ids: set[str]) -> list[str]:
    matches = {doc for doc in document_ids if names_paper(question, doc)}
    if "tree-of-thoughts" in document_ids and names_paper(question, "tree-of-thought"):
        matches.add("tree-of-thoughts")
    return sorted(
        doc
        for doc in matches
        if not any(doc != other and f"-{doc}-" in f"-{other}-" for other in matches)
    )


def explicit_papers(question: str, document_ids: set[str]) -> list[str]:
    """Avoid interpreting a generic framework mention as a second requested paper."""
    papers = named_papers(question, document_ids)
    if (
        "rag" in papers
        and len(papers) > 1
        and re.search(
            r"\bRAG\s+(?:systems?|pipelines?|architectures?|evaluations?|applications?)\b"
            r"|\b(?:in|for|of)\s+RAG\b(?!\s+(?:paper|model|method|approach))",
            question,
            re.IGNORECASE,
        )
    ):
        papers.remove("rag")
    return papers


def focused_context(state: ResearchState, *, limit: int = 10) -> list[SearchHit]:
    """Reserve space for both full-paper search and overview evidence per paper."""
    groups = [
        record.search_result.hits
        for record in state.tool_history
        if record.search_result is not None
    ]
    if not any(
        record.search_result is not None and record.call.arguments.document_id
        for record in state.tool_history
    ):
        return balanced_context(state, limit=limit)
    selected = {}
    for depth in range(max(map(len, groups), default=0)):
        for group in groups:
            if depth < len(group) and len(selected) < limit:
                hit = group[depth]
                selected.setdefault(hit.passage_id, hit)
    for hit in balanced_context(state, limit=limit):
        if len(selected) >= limit:
            break
        selected.setdefault(hit.passage_id, hit)
    return list(selected.values())


def select_ocr_sidecars(state: ResearchState, *, limit: int = 2) -> list[SearchHit]:
    """Keep supplementary passages from papers that the question explicitly requests."""
    records = [record for record in state.tool_history if record.search_result is not None]
    docs = {
        hit.document_id
        for record in records
        for hit in [*record.search_result.hits, *record.search_result.supplemental_hits]
    }
    papers = set(explicit_papers(state.question, docs))
    if not papers:
        return []
    questions = (
        {q.id: q.question for q in state.research_plan.subquestions} if state.research_plan else {}
    )
    ranked = {}
    for record in records:
        query = questions.get(record.subquestion_id, state.question)
        terms = set(tokenize(query)) - QUESTION_WORDS
        for rank, hit in enumerate(record.search_result.supplemental_hits):
            if hit.document_id not in papers or not hit.ocr_recovered:
                continue
            content_terms = terms - set(tokenize(hit.title))
            matched = content_terms & set(tokenize(hit.text))
            table = matching_table_row(state.question, hit)
            if not table and len(matched) < 2:
                continue
            score = (table, len(matched), -rank)
            previous = ranked.get(hit.document_id)
            if previous is None or score > previous[0]:
                ranked[hit.document_id] = (score, hit)
    return [
        hit for _, hit in sorted(ranked.values(), key=lambda item: item[0], reverse=True)[:limit]
    ]


def paper_scoped_context(
    state: ResearchState, search, document_ids: set[str], *, limit: int = 10
) -> tuple[list[SearchHit], int]:
    """Retrieve parent passages for named papers and interleave the ranked candidates."""
    if state.research_plan is None:
        raise ValueError("Paper-scoped context requires a research plan")
    fallback = balanced_context(state, limit=limit)
    ranked = []
    calls = 0
    for question in state.research_plan.subquestions:
        doc = named_paper(question.question, document_ids)
        if doc is None:
            ranked.append(fallback)
            continue
        hits: dict[str, SearchHit] = {}
        scores: dict[str, float] = defaultdict(float)
        for mode in ("hybrid", "keyword"):
            result = search(
                SearchRequest(
                    query=question.question,
                    mode=mode,
                    document_id=doc,
                    expand_parent=True,
                    top_k=limit,
                )
            )
            calls += 1
            if (result.corpus_id, result.index_id) != (state.corpus_id, state.index_id):
                raise ValueError("Paper-scoped search returned a different corpus or index")
            for rank, hit in enumerate(result.hits, 1):
                if hit.document_id != doc:
                    raise ValueError("Paper-scoped search returned a passage from another paper")
                hits.setdefault(hit.passage_id, hit)
                scores[hit.passage_id] += 1 / (60 + rank)
        ranked.append([hits[key] for key in sorted(hits, key=lambda key: (-scores[key], key))])

    # Duplicate parents can't consume another slot. Round-robin selection gives
    # each paper a chance to enter the prompt before deeper results are considered.
    selected: dict[str, SearchHit] = {}
    for depth in range(max(map(len, ranked), default=0)):
        for group in ranked:
            if depth < len(group) and len(selected) < limit:
                hit = group[depth]
                selected.setdefault(hit.passage_id, hit)
    for hit in fallback:
        if len(selected) >= limit:
            break
        selected.setdefault(hit.passage_id, hit)
    return list(selected.values()), calls
