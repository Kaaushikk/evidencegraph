from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.ingestion.models import Passage
from backend.retrieval.models import SearchResponse


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchArguments(StrictModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    document_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9-]{0,79}$")
    max_page: int | None = Field(default=None, ge=1)


class FetchArguments(StrictModel):
    passage_id: str = Field(pattern=r"^passage-[0-9a-f]{64}$")


class SemanticSearchCall(StrictModel):
    tool: Literal["semantic_search"]
    arguments: SearchArguments


class KeywordSearchCall(StrictModel):
    tool: Literal["keyword_search"]
    arguments: SearchArguments


class HybridSearchCall(StrictModel):
    tool: Literal["hybrid_search"]
    arguments: SearchArguments


class FetchPassageCall(StrictModel):
    tool: Literal["fetch_passage"]
    arguments: FetchArguments


ToolCall = Annotated[
    SemanticSearchCall | KeywordSearchCall | HybridSearchCall | FetchPassageCall,
    Field(discriminator="tool"),
]


class ToolError(StrictModel):
    code: Literal[
        "invalid_query",
        "not_found",
        "search_unavailable",
        "corpus_unavailable",
        "corpus_mismatch",
        "internal_error",
        "budget_exhausted",
    ]
    message: str = Field(max_length=300)
    http_status: int = Field(ge=400, le=599)


class FetchedPassage(StrictModel):
    corpus_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    index_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    passage: Passage


class ToolRecord(StrictModel):
    call_id: UUID = Field(default_factory=uuid4)
    call: ToolCall
    status: Literal["ok", "error"]
    elapsed_seconds: float = Field(ge=0)
    search_result: SearchResponse | None = None
    passage_result: FetchedPassage | None = None
    error: ToolError | None = None
    generation_calls: Literal[0] = 0
    subquestion_id: str | None = Field(default=None, pattern=r"^q[1-3]$")

    @model_validator(mode="after")
    def consistent_result(self):
        if self.status == "error":
            if (
                self.error is None
                or self.search_result is not None
                or self.passage_result is not None
            ):
                raise ValueError("Failed tools need an error and no result")
        elif self.error is not None:
            raise ValueError("Successful tools cannot contain an error")
        elif self.call.tool == "fetch_passage":
            if self.passage_result is None or self.search_result is not None:
                raise ValueError("Fetch tools need a passage result")
        elif self.search_result is None or self.passage_result is not None:
            raise ValueError("Search tools need a search result")
        return self
