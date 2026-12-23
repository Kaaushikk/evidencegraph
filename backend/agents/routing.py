"""Choose bounded local searches from the plan and its uncovered subquestions."""

from backend.agents.assessment import QUESTION_WORDS, normalize_query
from backend.agents.context import explicit_papers, named_papers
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


def next_searches(state: ResearchState, catalog: set[str] | None = None):
    plan = state.research_plan
    assessment = state.evidence_assessment
    papers = focused_papers(state, catalog)
    if papers and state.planner_mode == "model":
        return focused_searches(state, papers)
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


def focused_papers(state: ResearchState, catalog: set[str] | None):
    if not state.focus_papers or not catalog:
        return []
    original = explicit_papers(state.question, catalog)
    if not original:
        return []
    excluded = set(named_papers(state.question, catalog)) - set(original)
    additional = [
        paper
        for sub in state.research_plan.subquestions
        for paper in explicit_papers(sub.question, catalog)
        if paper not in original and paper not in excluded
    ]
    return list(dict.fromkeys([*original, *additional]))


def focused_searches(state: ResearchState, papers: list[str]):
    """Search named papers independently, including their overview pages."""
    used = {
        (record.call.arguments.document_id, record.call.arguments.max_page, record.call.tool)
        for record in state.tool_history
        if record.call.tool != "fetch_passage"
    }
    searches = []
    for paper in papers:
        sub = next(
            (
                sub
                for sub in state.research_plan.subquestions
                if paper in named_papers(sub.question, {paper})
            ),
            state.research_plan.subquestions[0],
        )
        for max_page, mode in ((None, "hybrid"), (2, "hybrid"), (None, "keyword")):
            call_type, tool = SEARCH_CALLS[mode]
            if (paper, max_page, tool) not in used:
                query = (
                    sub.queries[0]
                    if paper in named_papers(sub.question, {paper})
                    else state.question
                )
                if max_page is not None or mode == "keyword":
                    query = (
                        sub.question
                        if paper in named_papers(sub.question, {paper})
                        else state.question
                    )
                searches.append(
                    (
                        sub.id,
                        call_type(
                            tool=tool,
                            arguments=SearchArguments(
                                query=query,
                                document_id=paper,
                                max_page=max_page,
                                top_k=10,
                            ),
                        ),
                    )
                )
                break
    # A question can mention a paper and request a second topic without naming
    # its source. Give that subquestion an ordinary corpus-wide search as well.
    for sub in state.research_plan.subquestions:
        if named_papers(sub.question, set(papers)):
            continue
        already = any(
            r.subquestion_id == sub.id
            and r.call.tool != "fetch_passage"
            and r.call.arguments.document_id is None
            for r in state.tool_history
        )
        if not already:
            searches.append(
                (
                    sub.id,
                    HybridSearchCall(
                        tool="hybrid_search",
                        arguments=SearchArguments(query=sub.queries[0], top_k=5),
                    ),
                )
            )
    if not any(
        r.call.tool != "fetch_passage" and r.call.arguments.document_id is None
        for r in state.tool_history
    ) and not any(call.arguments.document_id is None for _, call in searches):
        searches.append(
            (
                state.research_plan.subquestions[0].id,
                HybridSearchCall(
                    tool="hybrid_search",
                    arguments=SearchArguments(query=state.question, top_k=10),
                ),
            )
        )
    return searches


def stop_reason(state: ResearchState, catalog: set[str] | None = None) -> RetrievalStop | None:
    budget = state.remaining_budget
    if budget.wall_seconds <= 0:
        return "time_limit"
    if state.evidence_assessment.sufficient and not (focused_papers(state, catalog)):
        return "coverage_reached"
    if budget.retrieval_rounds <= 0:
        return "round_limit"
    if budget.search_calls <= 0:
        return "search_limit"
    if budget.tool_calls <= 0:
        return "tool_limit"
    if not next_searches(state, catalog):
        return "no_new_queries"
    return None
