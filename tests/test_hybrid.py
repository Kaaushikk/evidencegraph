import json
import math
from contextlib import closing
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from test_retrieval import FakeEncoder, snapshot

from backend.config import Settings
from backend.main import create_app
from backend.retrieval.bm25 import BM25, tokenize
from backend.retrieval.index import build_index
from backend.retrieval.models import SearchRequest, SearchUnavailable
from backend.retrieval.service import SearchEngine


def test_bm25_matches_hand_calculated_score():
    bm25 = BM25.fit(["rare rare shared", "shared common"])
    vector = bm25.document_vector("rare rare shared")
    weights = dict(zip(vector.indices, vector.values, strict=True))
    expected = math.log(2) * (2 * 2.2) / (2 + 1.2 * (0.25 + 0.75 * 3 / 2.5))
    assert weights[bm25.vocabulary["rare"]] == pytest.approx(expected)
    query = bm25.query_vector("rare rare")
    assert query.indices == [bm25.vocabulary["rare"]]
    assert query.values == [1.0]


def test_tokenization_is_shared_unicode_aware_and_not_substring_matching():
    assert tokenize("SELF-RAG ﬁnding ALFWorld") == [
        "self",
        "rag",
        "finding",
        "alfworld",
    ]
    bm25 = BM25.fit(["retrieval agent", "retrieving agents"])
    assert bm25.query_vector("agent").indices != bm25.query_vector("agents").indices
    assert not bm25.query_vector("ag").indices


@pytest.mark.parametrize("query", ["zxqnonexistent", "the and of", "!!!"])
def test_keyword_unknown_terms_return_empty_without_encoding(tmp_path, query):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    client = QdrantClient(":memory:")
    build_index(client, FakeEncoder(), root, output)
    engine = SearchEngine(Settings(_env_file=None, retrieval_dir=output), client=client)
    try:
        assert engine._encoder is None
        response = engine.search(SearchRequest(query=query, mode="keyword"))
        assert not response.hits and response.model is None
        assert engine._encoder is None
    finally:
        engine.close()


@pytest.mark.parametrize("mode", ["dense", "keyword", "hybrid"])
def test_all_modes_search_same_windows_and_enforce_filter(tmp_path, mode):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    client = QdrantClient(":memory:")
    build_index(client, FakeEncoder(), root, output)
    engine = SearchEngine(
        Settings(_env_file=None, retrieval_dir=output),
        client=client,
        encoder=FakeEncoder(),
    )
    try:
        response = engine.search(SearchRequest(query="feedback", mode=mode, top_k=2))
        assert response.hits[0].document_id == "example"
        assert (
            response.hits[0].score_type
            == {"dense": "cosine", "keyword": "bm25", "hybrid": "rrf"}[mode]
        )
        assert len({hit.passage_id for hit in response.hits}) == len(response.hits)
        filtered = engine.search(SearchRequest(query="retrieval", mode=mode, document_id="dense"))
        assert filtered.hits and all(hit.document_id == "dense" for hit in filtered.hits)
        assert not engine.search(
            SearchRequest(query="feedback", mode=mode, document_id="missing")
        ).hits
    finally:
        engine.close()


def test_keyword_does_not_load_model_even_for_a_matching_query(tmp_path, monkeypatch):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    client = QdrantClient(":memory:")
    build_index(client, FakeEncoder(), root, output)
    factory = MagicMock(side_effect=AssertionError("Keyword search must not load weights"))
    monkeypatch.setattr("backend.retrieval.service.SentenceEncoder", factory)
    engine = SearchEngine(Settings(_env_file=None, retrieval_dir=output), client=client)
    try:
        assert engine.search(SearchRequest(query="feedback", mode="keyword")).hits
        factory.assert_not_called()
    finally:
        engine.close()


def test_hybrid_without_known_keywords_still_returns_dense_results(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    client = QdrantClient(":memory:")
    build_index(client, FakeEncoder(), root, output)
    engine = SearchEngine(
        Settings(_env_file=None, retrieval_dir=output),
        client=client,
        encoder=FakeEncoder(),
    )
    try:
        response = engine.search(SearchRequest(query="unknownword", mode="hybrid"))
        assert response.hits and response.hits[0].score_type == "rrf"
    finally:
        engine.close()


def test_modified_lexicon_is_rejected(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    with closing(QdrantClient(":memory:")) as client:
        report = build_index(client, FakeEncoder(), root, output)
        (output / f"{report['index_id']}.bm25.json").write_text("corrupt", encoding="utf-8")
        with pytest.raises(SearchUnavailable):
            SearchEngine(
                Settings(_env_file=None, retrieval_dir=output),
                client=client,
                encoder=FakeEncoder(),
            )


def test_sparse_index_rerun_is_identical(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    with closing(QdrantClient(":memory:")) as client:
        report = build_index(client, FakeEncoder(), root, output)
        before = {path.name: path.read_bytes() for path in output.iterdir()}
        assert build_index(client, FakeEncoder(), root, output) == report
        assert before == {path.name: path.read_bytes() for path in output.iterdir()}
        metadata = json.loads((output / f"{report['index_id']}.bm25.json").read_text())
        assert metadata["document_count"] == report["window_count"]


def test_hybrid_reinforces_keyword_candidate_against_dense_only_winner(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "index"
    client = QdrantClient(":memory:")
    build_index(client, FakeEncoder(), root, output)
    encoder = FakeEncoder()
    encoder.encode = lambda texts: np.array([[1.0, 0.0, 0.0] for text in texts])
    engine = SearchEngine(
        Settings(_env_file=None, retrieval_dir=output), client=client, encoder=encoder
    )
    try:
        dense = engine.search(SearchRequest(query="retrieval", mode="dense", top_k=2))
        keyword = engine.search(SearchRequest(query="retrieval", mode="keyword", top_k=2))
        hybrid = engine.search(SearchRequest(query="retrieval", mode="hybrid", top_k=2))
        assert dense.hits[0].document_id == "example"
        assert keyword.hits[0].document_id == "dense"
        assert hybrid.hits[0].document_id == "dense"
        assert hybrid.hits[0].score_type == "rrf"
    finally:
        engine.close()


def test_invalid_mode_is_rejected_by_api():
    with TestClient(create_app(Settings(_env_file=None))) as client:
        assert (
            client.post("/search", json={"query": "feedback", "mode": "unknown"}).status_code == 422
        )
