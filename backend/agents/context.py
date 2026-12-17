"""Choose a bounded answer context that gives each subquestion a turn."""

import re
from collections import defaultdict

from backend.agents.assessment import QUESTION_WORDS
from backend.agents.models import ResearchState
from backend.retrieval.bm25 import tokenize
from backend.retrieval.models import SearchHit

CONTEXT_POLICY = "subquestion-balanced-v1"


def names_paper(question: str, document_id: str) -> bool:
    # Hyphens and spaces differ across document IDs and natural-language names.
    pattern = r"(?<!\w)" + r"[-\s]*".join(map(re.escape, document_id.split("-"))) + r"(?!\w)"
    return re.search(pattern, question, re.IGNORECASE) is not None


def balanced_context(state: ResearchState, *, limit: int = 10) -> list[SearchHit]:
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
            weight = 1 / (60 + rank)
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
