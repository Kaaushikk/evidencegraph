from pydantic import BaseModel, ConfigDict, Field

from backend.ingestion.models import Passage


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9-]{0,79}$")


class SearchWindow(Passage):
    window_id: str
    token_count: int


class SearchHit(SearchWindow):
    score: float


class SearchResponse(BaseModel):
    query: str
    corpus_id: str
    index_id: str
    model: str
    model_revision: str
    hits: list[SearchHit]


class SearchUnavailable(RuntimeError):
    """The local index, model, or vector service is unavailable."""
