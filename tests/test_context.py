from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient
from test_retrieval import FakeEncoder, passage, snapshot

from backend.answers.models import (
    AskRequest,
    CitedClaim,
    DraftAnswer,
    EvidenceQuote,
    GenerationFailed,
    TokenUsage,
)
from backend.answers.service import AnswerService, build_context, validate_draft
from backend.config import Settings
from backend.retrieval.context import evidence_context, with_parent_context
from backend.retrieval.index import build_index
from backend.retrieval.models import SearchHit, SearchRequest, SearchResponse, SearchUnavailable
from backend.retrieval.service import SearchEngine


def sample():
    parent = passage(text="Early evidence. Later evidence establishes feedback memory.")
    text = "Early evidence."
    hit = SearchHit(
        **{
            **parent.model_dump(),
            "text": text,
            "char_end": parent.char_start + len(text),
            "word_count": 2,
        },
        window_id="matching-window",
        token_count=4,
        score=0.8,
    )
    return parent, hit


def test_expansion_preserves_matching_window_and_ranking_metadata():
    parent, hit = sample()
    result = with_parent_context([hit], {parent.passage_id: parent})[0]
    assert result.window_id == hit.window_id and result.text == hit.text
    assert result.score == hit.score and result.char_end == hit.char_end
    assert result.context_passage == parent
    assert hit.context_passage is None
    assert evidence_context(result).text == parent.text


def test_expanded_response_cannot_mutate_the_cached_parent():
    parent, hit = sample()
    result = with_parent_context([hit], {parent.passage_id: parent})[0]
    result.context_passage.text = "changed by a consumer"
    assert parent.text != result.context_passage.text


@pytest.mark.parametrize(
    "change",
    [
        {"document_id": "wrong"},
        {"page_number": 99},
        {"pdf_sha256": "b" * 64},
        {"text": "altered"},
        {"char_end": 9999},
    ],
)
def test_expansion_rejects_mismatched_window_provenance(change):
    parent, hit = sample()
    with pytest.raises(ValueError):
        with_parent_context([hit.model_copy(update=change)], {parent.passage_id: parent})


def test_expansion_rejects_missing_parent():
    _, hit = sample()
    with pytest.raises(ValueError):
        with_parent_context([hit], {})


def test_only_supplied_context_can_support_a_quote():
    parent, hit = sample()
    draft = DraftAnswer(
        status="answered",
        claims=[
            CitedClaim(
                text="Feedback is kept in memory.",
                evidence=[
                    EvidenceQuote(
                        source_id="S1", quote="Later evidence establishes feedback memory."
                    )
                ],
            )
        ],
        limitations=[],
    )
    _, normal = build_context("question", [hit], 2000)
    with pytest.raises(GenerationFailed):
        validate_draft(draft, normal)
    expanded = with_parent_context([hit], {parent.passage_id: parent})
    payload, sources = build_context("question", expanded, 2000)
    assert parent.text in payload
    validate_draft(draft, sources)
    assert sources[0].text == hit.text


def test_expanded_context_respects_payload_budget_without_silent_truncation():
    parent, hit = sample()
    parent = parent.model_copy(
        update={"text": hit.text + "x" * 3000, "char_end": hit.char_start + len(hit.text) + 3000}
    )
    expanded = with_parent_context([hit], {parent.passage_id: parent})
    _, sources = build_context("question", expanded, 2000)
    assert sources == []


def test_expansion_loads_pinned_corpus_and_retains_search_order(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    client = QdrantClient(":memory:")
    build_index(client, FakeEncoder(), root, output)
    engine = SearchEngine(
        Settings(_env_file=None, corpus_dir=root, retrieval_dir=output),
        client=client,
        encoder=FakeEncoder(),
    )
    try:
        plain = engine.search(SearchRequest(query="feedback", top_k=2))
        expanded = engine.search(SearchRequest(query="feedback", top_k=2, expand_parent=True))
        assert [h.window_id for h in plain.hits] == [h.window_id for h in expanded.hits]
        assert expanded.context_policy == "parent_passage"
        assert all(h.context_passage is not None for h in expanded.hits)
    finally:
        engine.close()


def test_wrong_active_corpus_cannot_be_used_for_expansion(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    client = QdrantClient(":memory:")
    build_index(client, FakeEncoder(), root, output)
    engine = SearchEngine(
        Settings(_env_file=None, corpus_dir=tmp_path / "missing", retrieval_dir=output),
        client=client,
        encoder=FakeEncoder(),
    )
    try:
        assert engine.search(SearchRequest(query="feedback")).hits
        with pytest.raises(SearchUnavailable, match="Parent context"):
            engine.search(SearchRequest(query="feedback", expand_parent=True))
    finally:
        engine.close()


def test_answer_option_is_forwarded_without_additional_retrieval_or_generation():
    parent, hit = sample()
    engine = MagicMock()
    engine.search.return_value = SearchResponse(
        query="feedback",
        corpus_id="corpus",
        index_id="index",
        model="fake",
        model_revision="test",
        hits=with_parent_context([hit], {parent.passage_id: parent}),
        context_policy="parent_passage",
    )
    generator = MagicMock()
    generator.generate.return_value = (
        DraftAnswer(status="insufficient_evidence", claims=[], limitations=[]),
        TokenUsage(),
        "test",
    )
    result = AnswerService(engine, Settings(_env_file=None), generator=generator).answer(
        AskRequest(question="feedback", expand_parent=True)
    )
    assert engine.search.call_args.args[0].expand_parent
    assert result.context_policy == "parent_passage"
    engine.search.assert_called_once()
    generator.generate.assert_called_once()
