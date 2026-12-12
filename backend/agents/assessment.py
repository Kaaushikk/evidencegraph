"""Estimate provisional coverage from a planned run's recorded retrieval results."""

from backend.agents.models import (
    EvidenceAssessment,
    EvidenceCandidate,
    ResearchPlan,
    SubquestionCoverage,
)
from backend.retrieval.bm25 import tokenize
from backend.tools.models import ToolRecord

QUESTION_WORDS = frozenset(
    "can could did do does how its what when where which who why will would".split()
)


def normalize_query(query: str) -> str:
    return " ".join(query.casefold().split())


def assess_evidence(plan: ResearchPlan, tool_history: list[ToolRecord]) -> EvidenceAssessment:
    fetched = {
        row.passage_result.passage.passage_id: row.passage_result.passage
        for row in tool_history
        if row.passage_result is not None
    }
    coverage = []
    gaps = []
    for subquestion in plan.subquestions:
        queries = {normalize_query(query) for query in subquestion.queries}
        searches = [
            row
            for row in tool_history
            if row.call.tool != "fetch_passage"
            and (
                row.subquestion_id == subquestion.id
                if row.subquestion_id is not None
                else normalize_query(row.call.arguments.query) in queries
            )
        ]
        results = [row.search_result for row in searches if row.search_result is not None]
        hits = [hit for result in results for hit in result.hits]
        terms = set(tokenize(subquestion.question)) - QUESTION_WORDS
        candidates = {}
        for hit in hits:
            parent = fetched.get(hit.passage_id)
            for passage in (hit, parent):
                if passage is not None and terms and terms.issubset(tokenize(passage.text)):
                    candidates.setdefault(
                        passage.passage_id,
                        EvidenceCandidate(
                            passage_id=passage.passage_id,
                            document_id=passage.document_id,
                            page_number=passage.page_number,
                            char_start=passage.char_start,
                            char_end=passage.char_end,
                        ),
                    )
                    break

        if candidates:
            status = "candidate_found"
        elif hits:
            status = "weak_match"
        elif results:
            status = "no_hits"
        elif searches:
            status = "search_failed"
        else:
            status = "not_searched"
        if not candidates:
            gaps.append(subquestion.question)
        coverage.append(
            SubquestionCoverage(
                subquestion_id=subquestion.id,
                status=status,
                search_call_ids=[row.call_id for row in searches],
                candidates=list(candidates.values()),
            )
        )
    return EvidenceAssessment(sufficient=not gaps, gaps=gaps, contradictions=[], coverage=coverage)
