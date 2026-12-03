"""Lazy local-model search with unique parent passages and optional document filtering."""

import hashlib
import json
import re

from qdrant_client import QdrantClient, models

from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.encoder import SentenceEncoder
from backend.retrieval.models import SearchHit, SearchRequest, SearchResponse, SearchUnavailable


class SearchEngine:
    def __init__(self, settings: Settings, *, client=None, encoder=None):
        self.client = (
            client if client is not None else QdrantClient(url=settings.qdrant_url, timeout=10)
        )
        try:
            self.report = json.loads(
                (settings.retrieval_dir / "current.json").read_text(encoding="utf-8")
            )
            if not re.fullmatch(r"eg_dense_[0-9a-f]{64}", self.report["collection"]):
                raise ValueError("Invalid index collection")
            specification = {key: self.report[key] for key in ["corpus_id", "encoder", "windowing"]}
            expected_id = hashlib.sha256(json_text(specification).encode()).hexdigest()
            if (
                self.report["index_id"] != expected_id
                or self.report["collection"] != f"eg_dense_{expected_id}"
            ):
                raise ValueError("Index metadata checksum failed")
            self.encoder = (
                encoder
                if encoder is not None
                else SentenceEncoder(
                    settings.model_cache_dir,
                    settings.retrieval_dir / "vectors.sqlite3",
                    local_only=True,
                )
            )
            if self.report["encoder"] != self.encoder.signature:
                raise ValueError("Embedding configuration changed; rebuild the index")
            if not self.client.collection_exists(self.report["collection"]):
                raise ValueError("Indexed collection is missing")
            if (
                self.report["window_count"] <= 0
                or self.client.count(self.report["collection"], exact=True).count
                != self.report["window_count"]
            ):
                raise ValueError("Indexed collection is incomplete")
        except Exception as exc:
            self.client.close()
            raise SearchUnavailable("Build the local search index and check Qdrant") from exc

    def close(self):
        self.client.close()

    def search(self, request: SearchRequest) -> SearchResponse:
        if self.encoder.token_count(request.query) > self.encoder.max_tokens:
            raise ValueError(f"Query exceeds the model's {self.encoder.max_tokens}-token limit")
        try:
            vector = self.encoder.encode([request.query])[0].tolist()
        except Exception as exc:
            raise SearchUnavailable("Local embedding model is unavailable") from exc
        query_filter = None
        if request.document_id:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=request.document_id),
                    )
                ]
            )
        limit = min(self.report["window_count"], request.top_k * 4)
        hits = {}
        try:
            while True:
                points = self.client.query_points(
                    collection_name=self.report["collection"],
                    query=vector,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=True,
                ).points
                for point in points:
                    hit = SearchHit(**point.payload, score=point.score)
                    hits.setdefault(hit.passage_id, hit)
                    if len(hits) >= request.top_k:
                        break
                if (
                    len(hits) >= request.top_k
                    or len(points) < limit
                    or limit >= self.report["window_count"]
                ):
                    break
                limit = min(limit * 2, self.report["window_count"])
        except Exception as exc:
            raise SearchUnavailable("Qdrant search is unavailable") from exc
        return SearchResponse(
            query=request.query,
            corpus_id=self.report["corpus_id"],
            index_id=self.report["index_id"],
            model=self.report["encoder"]["model"],
            model_revision=self.report["encoder"]["revision"],
            hits=list(hits.values())[: request.top_k],
        )
