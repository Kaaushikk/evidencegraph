"""Build content-addressed Qdrant collections; publish only complete indexes."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import models

from backend.ingestion.models import Passage
from backend.ingestion.pipeline import json_text
from backend.retrieval.bm25 import BM25
from backend.retrieval.windows import make_windows


def load_snapshot(corpus_dir: Path) -> tuple[str, list[Passage]]:
    pointer = json.loads((corpus_dir / "current.json").read_text(encoding="utf-8"))
    corpus_id = pointer["corpus_id"]
    if not re.fullmatch(r"[0-9a-f]{64}", corpus_id) or pointer["snapshot"] != corpus_id:
        raise ValueError("Invalid corpus pointer")
    snapshot = corpus_dir / corpus_id
    report = json.loads((snapshot / "report.json").read_text(encoding="utf-8"))
    identity = json_text(report["pipeline"]) + "".join(
        (snapshot / name).read_text(encoding="utf-8")
        for name in ["documents.jsonl", "pages.jsonl", "passages.jsonl"]
    )
    if hashlib.sha256(identity.encode()).hexdigest() != corpus_id:
        raise ValueError("Corpus snapshot checksum failed; rerun ingestion")
    passages = [
        Passage.model_validate_json(line)
        for line in (snapshot / "passages.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if not passages or len({row.passage_id for row in passages}) != len(passages):
        raise ValueError("Empty corpus or duplicate passage IDs")
    return corpus_id, passages


def build_index(client, encoder, corpus_dir: Path, index_dir: Path) -> dict:
    corpus_id, passages = load_snapshot(corpus_dir)
    windows = [window for passage in passages for window in make_windows(passage, encoder)]
    bm25 = BM25.fit([window.text for window in windows])
    lexicon_text = json_text(bm25.metadata)
    lexical = {
        **bm25.metadata["config"],
        "lexicon_sha256": hashlib.sha256(lexicon_text.encode()).hexdigest(),
        "vocabulary_size": len(bm25.vocabulary),
        "document_count": bm25.count,
        "average_length": bm25.average_length,
    }
    specification = {
        "corpus_id": corpus_id,
        "encoder": encoder.signature,
        "windowing": {"version": "token-windows-v1", "overlap_words": 20},
        "bm25": lexical,
    }
    index_id = hashlib.sha256(json_text(specification).encode()).hexdigest()
    collection = f"eg_hybrid_{index_id}"
    vectors = encoder.encode([window.text for window in windows])
    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=encoder.dimension, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={"bm25": models.SparseVectorParams()},
        )
    params = client.get_collection(collection).config.params.vectors
    if (
        not isinstance(params, dict)
        or "dense" not in params
        or params["dense"].size != encoder.dimension
        or params["dense"].distance != models.Distance.COSINE
    ):
        raise ValueError("Existing collection has an incompatible vector configuration")
    for start in range(0, len(windows), 64):
        client.upsert(
            collection_name=collection,
            wait=True,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, window.window_id)),
                    vector={
                        "dense": vector.tolist(),
                        "bm25": bm25.document_vector(window.text),
                    },
                    payload=window.model_dump(),
                )
                for window, vector in zip(
                    windows[start : start + 64],
                    vectors[start : start + 64],
                    strict=True,
                )
            ],
        )
    count = client.count(collection, exact=True).count
    if count != len(windows):
        raise ValueError("Index point count differs from the expected window count")
    report = {
        **specification,
        "index_id": index_id,
        "collection": collection,
        "passage_count": len(passages),
        "window_count": count,
        "split_passage_count": sum(
            encoder.token_count(row.text) > encoder.max_tokens for row in passages
        ),
        "max_window_tokens": max(window.token_count for window in windows),
    }
    index_dir.mkdir(parents=True, exist_ok=True)
    lexicon_path = index_dir / f"{index_id}.bm25.json"
    with tempfile.NamedTemporaryFile(
        mode="w", dir=index_dir, encoding="utf-8", delete=False
    ) as stream:
        stream.write(lexicon_text)
        lexicon_temporary = Path(stream.name)
    try:
        os.replace(lexicon_temporary, lexicon_path)
    finally:
        lexicon_temporary.unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=index_dir, encoding="utf-8", delete=False
    ) as stream:
        stream.write(json_text(report))
        temporary = Path(stream.name)
    try:
        os.replace(temporary, index_dir / "current.json")
    finally:
        temporary.unlink(missing_ok=True)
    return report
