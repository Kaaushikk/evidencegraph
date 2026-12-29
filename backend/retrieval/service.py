"""Dense, BM25, and native rank fusion over identical citation-bearing windows."""

import hashlib
import json
import re
from threading import Lock

from qdrant_client import QdrantClient, models

from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.bm25 import BM25
from backend.retrieval.context import with_parent_context
from backend.retrieval.encoder import SentenceEncoder
from backend.retrieval.index import load_snapshot
from backend.retrieval.models import (
    SearchHit,
    SearchRequest,
    SearchResponse,
    SearchUnavailable,
)
from backend.retrieval.ocr_supplement import supplement_native, supplemental_candidates

RRF_K = 60


class SearchEngine:
    def __init__(self, settings: Settings, *, client=None, encoder=None):
        self.client = (
            client if client is not None else QdrantClient(url=settings.qdrant_url, timeout=10)
        )
        self.settings = settings
        self._encoder = encoder
        self.encoder_lock = Lock()
        self.context_lock = Lock()
        self.parents = None
        self.native_engine = None
        try:
            self.report = json.loads(
                (settings.retrieval_dir / "current.json").read_text(encoding="utf-8")
            )
            if not re.fullmatch(r"eg_hybrid_[0-9a-f]{64}", self.report["collection"]):
                raise ValueError("Rebuild the index to add dense and BM25 vectors")
            specification = {
                key: self.report[key] for key in ["corpus_id", "encoder", "windowing", "bm25"]
            }
            expected_id = hashlib.sha256(json_text(specification).encode()).hexdigest()
            if (
                self.report["index_id"] != expected_id
                or self.report["collection"] != f"eg_hybrid_{expected_id}"
            ):
                raise ValueError("Index metadata checksum failed")
            lexicon_text = (settings.retrieval_dir / f"{expected_id}.bm25.json").read_text(
                encoding="utf-8"
            )
            if (
                hashlib.sha256(lexicon_text.encode()).hexdigest()
                != self.report["bm25"]["lexicon_sha256"]
            ):
                raise ValueError("BM25 lexicon checksum failed")
            self.bm25 = BM25(json.loads(lexicon_text))
            if encoder is not None and encoder.signature != self.report["encoder"]:
                raise ValueError("Embedding configuration changed; rebuild the index")
            if not self.client.collection_exists(self.report["collection"]):
                raise ValueError("Indexed collection is missing")
            if (
                self.report["window_count"] <= 0
                or self.client.count(self.report["collection"], exact=True).count
                != self.report["window_count"]
            ):
                raise ValueError("Indexed collection is incomplete")
            if settings.ocr_supplemental_context and not (
                settings.ocr_reference_corpus_dir and settings.ocr_reference_retrieval_dir
            ):
                raise ValueError("Supplemental OCR context requires both reference paths")
            if settings.ocr_reference_corpus_dir or settings.ocr_reference_retrieval_dir:
                if (
                    not settings.ocr_reference_corpus_dir
                    or not settings.ocr_reference_retrieval_dir
                ):
                    raise ValueError("Both OCR reference paths are required")
                reference_settings = settings.model_copy(
                    update={
                        "corpus_dir": settings.ocr_reference_corpus_dir,
                        "retrieval_dir": settings.ocr_reference_retrieval_dir,
                        "ocr_reference_corpus_dir": None,
                        "ocr_reference_retrieval_dir": None,
                        "ocr_supplemental_context": False,
                    }
                )
                native_id, native_passages = load_snapshot(reference_settings.corpus_dir)
                candidate_id, candidate_passages = load_snapshot(settings.corpus_dir)
                parents = {p.passage_id: p for p in candidate_passages}
                native_keys = {p.passage_id for p in native_passages}
                if (
                    candidate_id != self.report["corpus_id"]
                    or native_id == candidate_id
                    or any(parents.get(p.passage_id) != p for p in native_passages)
                    or any(
                        not p.ocr_recovered
                        for p in candidate_passages
                        if p.passage_id not in native_keys
                    )
                ):
                    raise ValueError("OCR reference is not an unchanged subset of the candidate")
                self.native_engine = SearchEngine(reference_settings, encoder=encoder)
                if (
                    self.native_engine.report["corpus_id"] != native_id
                    or self.native_engine.report["encoder"] != self.report["encoder"]
                    or self.native_engine.report["windowing"] != self.report["windowing"]
                ):
                    raise ValueError("OCR reference index is incompatible")
                self.parents = parents
        except Exception as exc:
            self.client.close()
            if self.native_engine is not None:
                self.native_engine.close()
            raise SearchUnavailable("Build the hybrid search index and check Qdrant") from exc

    @property
    def encoder(self):
        with self.encoder_lock:
            if self._encoder is None:
                candidate = SentenceEncoder(
                    self.settings.model_cache_dir,
                    self.settings.retrieval_dir / "vectors.sqlite3",
                    local_only=True,
                )
                if candidate.signature != self.report["encoder"]:
                    raise SearchUnavailable("Embedding configuration changed; rebuild the index")
                self._encoder = candidate
        return self._encoder

    def close(self):
        self.client.close()
        if self.native_engine is not None:
            self.native_engine.close()

    def search(self, request: SearchRequest) -> SearchResponse:
        if self.native_engine is None:
            return self._search(request)
        if request.mode != "keyword":
            self.native_engine._encoder = self.encoder
        native = self.native_engine._search(request)
        recovered = self._search(request, ocr_only=True)
        sidecar = []
        if self.settings.ocr_supplemental_context:
            hits = native.hits
            sidecar = supplemental_candidates(request, recovered.hits)
        else:
            hits = supplement_native(request, native.hits, recovered.hits)
        return recovered.model_copy(
            update={
                "hits": hits,
                "ranking_policy": "native_anchored_ocr",
                "reference_index_id": native.index_id,
                "supplemental_hits": sidecar,
            }
        )

    def _search(self, request: SearchRequest, *, ocr_only: bool = False) -> SearchResponse:
        sparse = self.bm25.query_vector(request.query)
        dense = None
        if request.mode != "keyword":
            try:
                encoder = self.encoder
            except Exception as exc:
                raise SearchUnavailable("Local embedding model is unavailable") from exc
            if encoder.token_count(request.query) > encoder.max_tokens:
                raise ValueError(f"Query exceeds the model's {encoder.max_tokens}-token limit")
            try:
                dense = encoder.encode([request.query])[0].tolist()
            except Exception as exc:
                raise SearchUnavailable("Local embedding model is unavailable") from exc
        conditions = []
        if ocr_only:
            conditions.append(
                models.FieldCondition(key="ocr_recovered", match=models.MatchValue(value=True))
            )
        if request.document_id:
            conditions.append(
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=request.document_id)
                )
            )
        if request.max_page is not None:
            conditions.append(
                models.FieldCondition(key="page_number", range=models.Range(lte=request.max_page))
            )
        query_filter = models.Filter(must=conditions) if conditions else None
        hits = {}
        score_type = {"dense": "cosine", "keyword": "bm25", "hybrid": "rrf"}[request.mode]
        limit = min(self.report["window_count"], max(20, request.top_k * 4))
        try:
            while request.mode != "keyword" or sparse.indices:
                if request.mode == "hybrid":
                    prefetch = [
                        models.Prefetch(
                            query=dense, using="dense", filter=query_filter, limit=limit
                        )
                    ]
                    if sparse.indices:
                        prefetch.append(
                            models.Prefetch(
                                query=sparse,
                                using="bm25",
                                filter=query_filter,
                                limit=limit,
                                score_threshold=1e-12,
                            )
                        )
                    points = self.client.query_points(
                        collection_name=self.report["collection"],
                        prefetch=prefetch,
                        query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
                        limit=limit,
                        with_payload=True,
                    ).points
                else:
                    points = self.client.query_points(
                        collection_name=self.report["collection"],
                        query=dense if request.mode == "dense" else sparse,
                        using="dense" if request.mode == "dense" else "bm25",
                        query_filter=query_filter,
                        limit=limit,
                        with_payload=True,
                        score_threshold=1e-12 if request.mode == "keyword" else None,
                    ).points
                # A larger fusion pool may reorder results, so rebuild the ranked map.
                hits = {}
                for point in points:
                    hit = SearchHit(**point.payload, score=point.score, score_type=score_type)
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
        selected_hits = list(hits.values())[: request.top_k]
        if request.expand_parent:
            try:
                with self.context_lock:
                    if self.parents is None:
                        corpus_id, passages = load_snapshot(self.settings.corpus_dir)
                        if corpus_id != self.report["corpus_id"]:
                            raise ValueError("Active corpus differs from the indexed corpus")
                        self.parents = {passage.passage_id: passage for passage in passages}
                selected_hits = with_parent_context(selected_hits, self.parents)
            except Exception as exc:
                raise SearchUnavailable(
                    "Parent context is unavailable; check the corpus and index"
                ) from exc
        return SearchResponse(
            query=request.query,
            corpus_id=self.report["corpus_id"],
            index_id=self.report["index_id"],
            model=self.report["encoder"]["model"] if request.mode != "keyword" else None,
            model_revision=self.report["encoder"]["revision"]
            if request.mode != "keyword"
            else None,
            hits=selected_hits,
            mode=request.mode,
            context_policy="parent_passage" if request.expand_parent else "matched_window",
        )
