from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from test_answers import draft, evidence_response

from backend.answers.models import (
    AskRequest,
    CitedClaim,
    DraftAnswer,
    EvidenceQuote,
    GenerationFailed,
    GenerationUnavailable,
    TokenUsage,
)
from backend.answers.service import AnswerService
from backend.answers.verification import mentioned_methods
from backend.config import Settings
from backend.main import create_app


def service_for_claims(claims, first_text="Reflexion stores verbal feedback."):
    response = evidence_response(first_text)
    response.hits[0].document_id = "reflexion"
    response.hits.append(
        response.hits[0].model_copy(
            update={
                "document_id": "react",
                "passage_id": "other",
                "window_id": "other",
                "text": "ReAct interleaves thoughts and actions.",
            }
        )
    )
    generator = MagicMock()
    generator.generate.return_value = (
        DraftAnswer(status="answered", claims=claims, limitations=[]),
        TokenUsage(input_tokens=100, output_tokens=50),
        "mock-model",
    )
    engine = MagicMock()
    engine.search.return_value = response
    return (
        AnswerService(
            engine,
            Settings(_env_file=None),
            generator=generator,
            method_catalog={"react", "reflexion"},
        ),
        engine,
        generator,
    )


def test_human_reviewed_cross_method_heuristic_claim_is_withheld():
    quote = "The heuristic is simple: if the agent repeats actions, we self-reflect."
    source = quote + " In the baseline runs we skip self-reflection and reset."
    bad = draft(quote=quote, text="ReAct uses a simple heuristic for self-reflection.").claims[0]
    service, engine, generator = service_for_claims([bad], source)
    result = service.answer(AskRequest(question="Compare feedback"), verify_claims=True)
    assert result.status == "insufficient_evidence" and not result.claims
    assert result.claim_verification.removed_claim_indices == [1]
    item = result.claim_verification.assessments[0]
    assert item.verdict == "needs_review" and item.unanchored_methods == ["react"]
    assert result.generation_calls == 1 and result.verification_calls == 0
    generator.generate.assert_called_once()
    generator.generate_structured.assert_not_called()
    engine.search.assert_called_once()


def test_named_method_is_checked_even_when_its_paper_was_not_retrieved():
    quote = "The agent stores verbal feedback."
    bad = draft(quote=quote, text="ReAct stores verbal feedback.").claims[0]
    service, engine, _ = service_for_claims([bad], quote)
    engine.search.return_value.hits.pop()  # Only the Reflexion source was retrieved.
    result = service.answer(AskRequest(question="ReAct?"), verify_claims=True)
    assert result.claim_verification.removed_claim_indices == [1]
    assert "react" in result.claim_verification.recognized_methods


def test_mismatched_catalogue_corpus_fails_closed(monkeypatch):
    service, _, _ = service_for_claims([draft().claims[0]])
    service.method_catalog = None
    service.catalog_injected = False
    monkeypatch.setattr("backend.answers.service.load_snapshot", lambda _: ("wrong-corpus", []))
    with pytest.raises(GenerationUnavailable, match="catalogue"):
        service.answer(AskRequest(question="Feedback?"), verify_claims=True)


def test_own_paper_claim_is_attribution_anchored_without_claiming_entailment():
    claim = draft(
        quote="Reflexion stores verbal feedback", text="Reflexion stores verbal feedback."
    ).claims[0]
    service, _, generator = service_for_claims([claim])
    result = service.answer(AskRequest(question="Feedback?"), verify_claims=True)
    assert result.status == "answered"
    assert result.claim_verification.assessments[0].verdict == "attribution_anchored"
    assert result.claim_verification.method == "citation_attribution_guard"
    assert result.verification_usage.output_tokens == 0
    generator.generate_structured.assert_not_called()


def test_explicit_method_in_cross_paper_quote_can_anchor_attribution():
    text = "ReAct interleaves thoughts and actions. Reflexion stores feedback."
    claim = draft(
        quote="ReAct interleaves thoughts and actions",
        text="ReAct interleaves thoughts and actions.",
    ).claims[0]
    service, _, _ = service_for_claims([claim], text)
    assert service.answer(AskRequest(question="ReAct?"), verify_claims=True).status == "answered"


def test_competing_method_in_quote_does_not_gain_paper_author_attribution():
    claim = draft(
        quote="ReAct interleaves thoughts and actions",
        text="Reflexion interleaves thoughts and actions.",
    ).claims[0]
    service, _, _ = service_for_claims([claim], "ReAct interleaves thoughts and actions.")
    result = service.answer(AskRequest(question="Feedback?"), verify_claims=True)
    assert result.claim_verification.assessments[0].unanchored_methods == ["reflexion"]


def test_baseline_alias_is_conservatively_withheld_not_called_contradicted():
    quote = "In the baseline runs we skip self-reflection and reset."
    claim = draft(quote=quote, text="ReAct baseline runs skip self-reflection and reset.").claims[0]
    service, _, _ = service_for_claims([claim], quote)
    result = service.answer(AskRequest(question="Baseline?"), verify_claims=True)
    assert result.status == "insufficient_evidence"
    assert result.claim_verification.assessments[0].verdict == "needs_review"


def test_comparison_can_anchor_methods_in_different_cited_sources():
    claim = CitedClaim(
        text="ReAct interleaves actions; Reflexion stores feedback.",
        evidence=[
            EvidenceQuote(source_id="S1", quote="Reflexion stores verbal feedback"),
            EvidenceQuote(source_id="S2", quote="ReAct interleaves thoughts and actions"),
        ],
    )
    service, _, _ = service_for_claims([claim])
    result = service.answer(AskRequest(question="Compare"), verify_claims=True)
    assert result.claim_verification.retained_claim_indices == [1]


def test_filtered_claims_preserve_order_original_audit_and_input_isolation():
    good = draft(
        quote="Reflexion stores verbal feedback", text="Reflexion stores verbal feedback."
    ).claims[0]
    bad = good.model_copy(update={"text": "ReAct stores verbal feedback."})
    service, _, _ = service_for_claims([bad, good])
    result = service.answer(AskRequest(question="Compare"), verify_claims=True)
    assert result.claims == [good] and result.claim_verification.retained_claim_indices == [2]
    assert len(result.claim_verification.original_claims) == 2
    result.claim_verification.original_claims[0].text = "Changed audit copy"
    assert bad.text == "ReAct stores verbal feedback."


def test_unknown_or_unnamed_methods_are_explicitly_not_assessed():
    service, _, _ = service_for_claims([draft().claims[0]])
    result = service.answer(AskRequest(question="Feedback?"), verify_claims=True)
    assert result.claim_verification.assessments[0].verdict == "not_assessed"
    assert result.claim_verification.recognized_methods == ["react", "reflexion"]


def test_longest_method_names_do_not_double_count_nested_rag():
    assert mentioned_methods("Self-RAG and RAG differ", {"self-rag", "rag"}) == {"self-rag", "rag"}
    assert mentioned_methods("Self RAG", {"self-rag", "rag"}) == {"self-rag"}
    assert mentioned_methods("CRAG", {"rag"}) == set()


def test_exact_citation_validation_still_precedes_attribution_rules():
    service, _, _ = service_for_claims([draft(source="S99").claims[0]])
    with pytest.raises(GenerationFailed):
        service.answer(AskRequest(question="Feedback?"), verify_claims=True)


def test_original_baseline_keeps_one_generation_and_no_attribution_report():
    service, _, generator = service_for_claims([draft().claims[0]])
    result = service.answer(AskRequest(question="Feedback?"))
    assert result.claim_verification is None and result.verification_calls == 0
    generator.generate.assert_called_once()


def test_verified_api_returns_attribution_report(monkeypatch):
    service, engine, _ = service_for_claims([draft().claims[0]])
    monkeypatch.setattr("backend.main.SearchEngine", MagicMock(return_value=engine))
    monkeypatch.setattr("backend.main.AnswerService", MagicMock(return_value=service))
    with TestClient(create_app(Settings(_env_file=None))) as client:
        result = client.post("/ask/verified", json={"question": "Feedback?"})
        assert result.status_code == 200
        assert result.json()["claim_verification"]["method"] == "citation_attribution_guard"
