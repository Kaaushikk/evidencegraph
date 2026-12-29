from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.ingestion.models import Passage


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9-]{0,79}$")
    max_page: int | None = Field(default=None, ge=1)
    mode: Literal["dense", "keyword", "hybrid"] = "dense"
    expand_parent: bool = False


class SearchWindow(Passage):
    window_id: str
    token_count: int


class SearchHit(SearchWindow):
    score: float
    score_type: Literal["cosine", "bm25", "rrf"] = "cosine"
    context_passage: Passage | None = None


class SearchResponse(BaseModel):
    query: str
    corpus_id: str
    index_id: str
    model: str | None
    model_revision: str | None
    hits: list[SearchHit]
    mode: Literal["dense", "keyword", "hybrid"] = "dense"
    context_policy: Literal["matched_window", "parent_passage"] = "matched_window"
    ranking_policy: Literal["single_index", "native_anchored_ocr"] = "single_index"
    reference_index_id: str | None = None
    supplemental_hits: list[SearchHit] = Field(default_factory=list, max_length=2)


class SearchUnavailable(RuntimeError):
    """The local index, model, or vector service is unavailable."""
