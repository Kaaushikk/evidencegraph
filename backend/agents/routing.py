"""Choose bounded local searches from the plan and its uncovered subquestions."""

from backend.agents.assessment import QUESTION_WORDS, normalize_query
from backend.agents.models import ResearchState, RetrievalStop
from backend.retrieval.bm25 import tokenize
from backend.tools.models import (
    HybridSearchCall,
    KeywordSearchCall,
    SearchArguments,
    SemanticSearchCall,
)

SEARCH_CALLS = {
    "dense": (SemanticSearchCall, "semantic_search"),
    "hybrid": (HybridSearchCall, "hybrid_search"),
    "keyword": (KeywordSearchCall, "keyword_search"),
}


def query_key(query: str) -> str:
    return " ".join(tokenize(query)) or normalize_query(query)


def next_searches(state: ResearchState):
    plan = state.research_plan
    assessment = state.evidence_assessment
    used = {query_key(record.query) for record in state.search_history}
    planned = {query_key(query) for sub in plan.subquestions for query in sub.queries}
    searches = []
    for sub, coverage in zip(plan.subquestions, assessment.coverage, strict=True):
        if coverage.status == "candidate_found":
            continue
        # Use ordered content terms as a compact fallback, never text from search hits.
        terms = list(dict.fromkeys(t for t in tokenize(sub.question) if t not in QUESTION_WORDS))
        compact = " ".join(terms[:12])
        focused = " ".join(terms[:4])
        choices = [(query, sub.mode) for query in sub.queries]
        choices.extend(
            (query, "keyword")
            for query in (compact, focused)
            if query and query_key(query) not in planned
        )
        for query, mode in choices:
            key = query_key(query)
            if key in used:
                continue
            call_type, tool = SEARCH_CALLS[mode]
            searches.append((sub.id, call_type(tool=tool, arguments=SearchArguments(query=query))))
            used.add(key)
            break
    return searches


def stop_reason(state: ResearchState) -> RetrievalStop | None:
    budget = state.remaining_budget
    if budget.wall_seconds <= 0:
        return "time_limit"
    if state.evidence_assessment.sufficient:
        return "coverage_reached"
    if budget.retrieval_rounds <= 0:
        return "round_limit"
    if budget.search_calls <= 0:
        return "search_limit"
    if budget.tool_calls <= 0:
        return "tool_limit"
    if not next_searches(state):
        return "no_new_queries"
    return None
