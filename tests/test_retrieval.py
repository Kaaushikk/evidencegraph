import hashlib
import json
from contextlib import closing
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from backend.config import Settings
from backend.ingestion.models import Passage
from backend.ingestion.pipeline import json_text, jsonl_text
from backend.main import create_app
from backend.retrieval.index import build_index, load_snapshot
from backend.retrieval.models import SearchHit, SearchRequest, SearchResponse, SearchUnavailable
from backend.retrieval.ocr_supplement import supplement_native, supplemental_candidates
from backend.retrieval.service import SearchEngine
from backend.retrieval.windows import make_windows


class FakeEncoder:
    max_tokens = 8
    dimension = 3
    signature = {"model": "fake", "revision": "test", "dimension": 3, "max_tokens": 8}

    def token_count(self, text):
        return len(text.split()) + 2

    def encode(self, texts):
        assert all(self.token_count(text) <= self.max_tokens for text in texts)
        return np.array(
            [
                [1.0, 0.0, 0.0] if "feedback" in text or "memory" in text else [0.0, 1.0, 0.0]
                for text in texts
            ],
            dtype=np.float32,
        )


def test_ocr_supplement_preserves_native_order_and_requires_novel_evidence():
    def hit(doc, text, ocr=False):
        row = passage(doc, text).model_copy(update={"ocr_recovered": ocr})
        return SearchHit(**row.model_dump(), window_id=doc, token_count=6, score=0.5)

    first = hit("first", "retrieval improves accuracy")
    second = hit("second", "retrieval uses evidence")
    duplicate = hit("duplicate", "retrieval improves accuracy", True)
    useful = hit("useful", "retrieval latency throughput memory", True)
    request = SearchRequest(query="retrieval latency throughput memory", top_k=2)
    assert supplement_native(request, [first, second], [duplicate]) == [first, second]
    assert supplement_native(request, [first, second], [useful]) == [first, useful]
    assert supplement_native(request, [first], [useful]) == [first, useful]
    assert supplemental_candidates(request, [first, duplicate, useful]) == [useful]


def passage(
    document_id="example", text="feedback memory improve through repeated attempts and reflections"
):
    return Passage(
        passage_id=f"passage-{document_id}",
        document_id=document_id,
        arxiv_id="2303.11366v4",
        title="Example paper",
        source_url="https://arxiv.org/abs/2303.11366v4",
        pdf_url="https://arxiv.org/pdf/2303.11366v4#page=2",
        pdf_sha256="a" * 64,
        page_number=2,
        char_start=50,
        char_end=50 + len(text),
        word_count=len(text.split()),
        text=text,
    )


def snapshot(tmp_path):
    root = tmp_path / "corpus"
    rows = [
        passage(),
        passage("dense", "dense retrieval passage representations for question answering"),
    ]
    payloads = {
        "documents.jsonl": "",
        "pages.jsonl": "",
        "passages.jsonl": jsonl_text([row.model_dump() for row in rows]),
    }
    pipeline = {"version": "fixture"}
    corpus_id = hashlib.sha256(
        (json_text(pipeline) + "".join(payloads.values())).encode()
    ).hexdigest()
    directory = root / corpus_id
    directory.mkdir(parents=True)
    for name, content in payloads.items():
        (directory / name).write_text(content, encoding="utf-8", newline="\n")
    (directory / "report.json").write_text(json_text({"pipeline": pipeline}), encoding="utf-8")
    (root / "current.json").write_text(
        json_text({"corpus_id": corpus_id, "snapshot": corpus_id}), encoding="utf-8"
    )
    return root


def test_windows_cover_all_text_and_keep_page_offsets():
    row = passage(text=" ".join(f"word{i}" for i in range(25)))
    windows = make_windows(row, FakeEncoder(), overlap_words=2)
    assert len(windows) > 1
    assert len({window.window_id for window in windows}) == len(windows)
    assert windows[0].char_start == row.char_start
    assert windows[-1].char_end == row.char_end
    assert set(" ".join(window.text for window in windows).split()) == set(row.text.split())
    for window in windows:
        assert window.token_count <= FakeEncoder.max_tokens
        assert (
            window.text
            == row.text[window.char_start - row.char_start : window.char_end - row.char_start]
        )
        assert window.passage_id == row.passage_id
        assert window.page_number == row.page_number


def test_short_passage_is_not_modified():
    row = passage(text="Short evidence")
    windows = make_windows(row, FakeEncoder())
    assert len(windows) == 1
    assert windows[0].text == row.text
    assert windows[0].char_start == row.char_start


def test_oversized_word_fails_instead_of_truncating():
    encoder = MagicMock(max_tokens=8)
    encoder.token_count.return_value = 10
    with pytest.raises(ValueError, match="single word"):
        make_windows(passage(text="oversized"), encoder)


def test_snapshot_tampering_is_detected(tmp_path):
    root = snapshot(tmp_path)
    corpus_id, _ = load_snapshot(root)
    (root / corpus_id / "passages.jsonl").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_snapshot(root)


def test_index_rerun_does_not_duplicate_points(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "retrieval"
    with closing(QdrantClient(":memory:")) as client:
        first = build_index(client, FakeEncoder(), root, output)
        pointer = (output / "current.json").read_bytes()
        second = build_index(client, FakeEncoder(), root, output)
        assert first == second
        assert (output / "current.json").read_bytes() == pointer
        assert client.count(first["collection"], exact=True).count == first["window_count"]


def test_failed_index_does_not_publish_a_pointer(tmp_path, monkeypatch):
    root = snapshot(tmp_path)
    output = tmp_path / "retrieval"
    with closing(QdrantClient(":memory:")) as client:
        original = build_index(client, FakeEncoder(), root, output)
        pointer = (output / "current.json").read_bytes()
        monkeypatch.setattr(client, "upsert", MagicMock(side_effect=RuntimeError("interrupted")))
        with pytest.raises(RuntimeError, match="interrupted"):
            build_index(client, FakeEncoder(), root, output)
        assert json.loads(pointer)["index_id"] == original["index_id"]
        assert (output / "current.json").read_bytes() == pointer


def test_search_ranking_deduplication_and_document_filter(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "retrieval"
    client = QdrantClient(":memory:")
    encoder = FakeEncoder()
    build_index(client, encoder, root, output)
    settings = Settings(_env_file=None, retrieval_dir=output)
    engine = SearchEngine(settings, client=client, encoder=encoder)
    try:
        result = engine.search(SearchRequest(query="feedback", top_k=2))
        assert [hit.document_id for hit in result.hits] == ["example", "dense"]
        assert len({hit.passage_id for hit in result.hits}) == 2
        filtered = engine.search(SearchRequest(query="feedback", document_id="dense"))
        assert [hit.document_id for hit in filtered.hits] == ["dense"]
        assert not engine.search(SearchRequest(query="feedback", document_id="missing")).hits
        with pytest.raises(ValueError, match="token limit"):
            engine.search(SearchRequest(query="word " * 8))
    finally:
        engine.close()


def test_model_mismatch_cannot_query_an_old_index(tmp_path):
    root = snapshot(tmp_path)
    output = tmp_path / "retrieval"
    client = QdrantClient(":memory:")
    build_index(client, FakeEncoder(), root, output)
    other_encoder = FakeEncoder()
    other_encoder.signature = {**other_encoder.signature, "revision": "changed"}
    with pytest.raises(SearchUnavailable):
        SearchEngine(
            Settings(_env_file=None, retrieval_dir=output), client=client, encoder=other_encoder
        )


@pytest.mark.parametrize(
    "payload",
    [
        {"query": " "},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 21},
        {"query": "x", "document_id": "../bad"},
        {"query": "x", "extra": "unknown"},
    ],
)
def test_search_api_validates_inputs(payload):
    with TestClient(create_app(Settings(_env_file=None))) as client:
        assert client.post("/search", json=payload).status_code == 422


def test_uninitialized_search_returns_503_without_breaking_health(monkeypatch):
    monkeypatch.setattr(
        "backend.main.SearchEngine", MagicMock(side_effect=SearchUnavailable("Build index"))
    )
    with TestClient(create_app(Settings(_env_file=None))) as client:
        assert client.post("/search", json={"query": "feedback"}).status_code == 503
        assert client.get("/health/live").status_code == 200


def test_search_api_loads_engine_once_and_closes_it(monkeypatch):
    engine = MagicMock()
    engine.search.return_value = SearchResponse(
        query="feedback",
        corpus_id="a" * 64,
        index_id="b" * 64,
        model="fake",
        model_revision="test",
        hits=[],
    )
    factory = MagicMock(return_value=engine)
    monkeypatch.setattr("backend.main.SearchEngine", factory)
    with TestClient(create_app(Settings(_env_file=None))) as client:
        assert client.post("/search", json={"query": "feedback"}).status_code == 200
        assert client.post("/search", json={"query": "feedback"}).status_code == 200
        factory.assert_called_once()
    engine.close.assert_called_once()
