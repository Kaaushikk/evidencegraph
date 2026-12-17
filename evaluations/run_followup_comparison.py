"""Compare first-round and full routed retrieval for multi-paper benchmark questions."""

import argparse
import hashlib
from pathlib import Path

from backend.agents.models import ResearchPlan, ResearchRequest
from backend.agents.service import PlanningService
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.index import load_snapshot
from backend.retrieval.models import SearchRequest
from backend.retrieval.service import SearchEngine
from backend.tools.service import RetrievalTools
from evaluations.development_support import DevelopmentSet, score_case, summarize, validate_labels
from evaluations.run_retrieval_integration import FixedPlanner

# Decompositions are phrased from the questions; no annotated passages, filters,
# or reference answers are supplied to the router.
SUBQUESTIONS = {
    "eval-033": ("What triggers retrieval in Adaptive-RAG?", "What triggers retrieval in FLARE?"),
    "eval-034": (
        "What does ALCE measure about answers?",
        "What does FActScore measure about answers?",
    ),
    "eval-035": ("How does ARES use human annotations?", "How does RAGAS use human annotations?"),
    "eval-036": (
        "How many examples did Atlas use on Natural Questions?",
        "What training signal is used by the REALM retriever?",
    ),
    "eval-037": (
        "How broad is the BEIR evaluation?",
        "On how many BEIR datasets did Contriever beat BM25?",
    ),
    "eval-038": (
        "What retrieval representations does BGE M3 support?",
        "What are ColBERTv2 late interaction vectors?",
    ),
    "eval-039": (
        "How does chain-of-thought represent intermediate reasoning?",
        "What search behaviors does Tree of Thoughts add?",
    ),
    "eval-040": (
        "What supplies the retrieval signal in RETRO?",
        "How does FLARE form its search query?",
    ),
    "eval-041": (
        "Why does WebGPT collect references?",
        "Which ALCE evaluation dimension measures references?",
    ),
    "eval-042": (
        "What does the REALM retriever learn from?",
        "How does Contriever train its unsupervised retriever?",
    ),
    "eval-043": (
        "Which issue does ColBERTv2 compression address?",
        "What capability does Atlas report for its index?",
    ),
    "eval-044": (
        "How does ARES train its evaluators?",
        "What does FActScore use for automated scoring?",
    ),
}


def hits_from(records):
    return [hit for record in records if record.search_result for hit in record.search_result.hits]


def retrieve_arms(case, settings, tools):
    subquestions = SUBQUESTIONS[case.id]
    plan = ResearchPlan(
        subquestions=[
            {"id": f"q{i}", "question": text, "queries": [text], "mode": "hybrid"}
            for i, text in enumerate(subquestions, 1)
        ],
        coverage_targets=list(subquestions),
        limitations=[],
    )
    planner = PlanningService(settings, generator_factory=lambda _: FixedPlanner(plan))
    initial = planner.plan(ResearchRequest(question=case.question))
    routed = planner.retrieve(initial.run_id, tools)
    first_round = next(
        (state for state in planner.snapshots(initial.run_id) if state.retrieval_rounds == 2),
        routed,
    )
    if routed.tool_errors:
        raise ValueError(f"Retrieval tool failed for {case.id}: {routed.tool_errors}")
    return first_round, routed


def compare(cases, settings, tools, engine):
    rows = []
    for case in cases:
        first_round, routed = retrieve_arms(case, settings, tools)
        single = engine.search(SearchRequest(query=case.question, top_k=10, mode="hybrid"))
        rows.append(
            {
                "case_id": case.id,
                "single_search": score_case(case, single.hits),
                "first_round": score_case(case, hits_from(first_round.tool_history)),
                "with_followups": score_case(case, hits_from(routed.tool_history)),
                "first_round_calls": first_round.search_calls,
                "total_search_calls": routed.search_calls,
                "rounds": routed.retrieval_rounds,
                "stop_reason": routed.retrieval_stop_reason,
                "queries": [
                    {"query": call.query, "mode": call.mode} for call in routed.search_history
                ],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/followup-retrieval-results.json"))
    args = parser.parse_args()
    data = Path("evaluations/benchmark-held-out.json").read_bytes()
    dataset = DevelopmentSet.model_validate_json(data)
    cases = [case for case in dataset.cases if case.category == "multi_document"]
    if {case.id for case in cases} != SUBQUESTIONS.keys():
        parser.error("Fixed plans do not match the benchmark questions")
    settings = Settings()
    corpus_id, passages = load_snapshot(settings.corpus_dir)
    validate_labels(dataset, corpus_id, passages)
    engine = SearchEngine(settings)
    try:
        if engine.report["corpus_id"] != corpus_id:
            parser.error("Search index does not match the benchmark corpus")
        rows = compare(cases, settings, RetrievalTools(lambda: engine, settings), engine)
        summary = {
            arm: summarize([{"score": row[arm]} for row in rows])
            for arm in ("single_search", "first_round", "with_followups")
        }
        audit = {
            "dataset_sha256": hashlib.sha256(data).hexdigest(),
            "dataset_version": dataset.version,
            "index_id": engine.report["index_id"],
            "corpus_id": corpus_id,
            "scope": "Multi-paper retrieval using fixed question decompositions and no generation.",
            "summary": summary,
            "search_calls": {
                "single_search": len(rows),
                "first_round": sum(row["first_round_calls"] for row in rows),
                "with_followups": sum(row["total_search_calls"] for row in rows),
            },
            "cases": rows,
        }
    finally:
        engine.close()
    args.output.write_text(json_text(audit), encoding="utf-8", newline="\n")
    for arm, result in summary.items():
        print(arm, result["evidence_groups_covered"], result["fully_covered_questions"])


if __name__ == "__main__":
    main()
