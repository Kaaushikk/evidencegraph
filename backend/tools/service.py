"""Allowlisted local tools; external URLs and arbitrary file access are not accepted."""

import logging
from threading import Lock
from time import monotonic

from backend.config import Settings
from backend.retrieval.index import load_snapshot
from backend.retrieval.models import SearchRequest, SearchUnavailable
from backend.tools.models import FetchedPassage, ToolCall, ToolError, ToolRecord

logger = logging.getLogger(__name__)
SEARCH_MODES = {"semantic_search": "dense", "keyword_search": "keyword", "hybrid_search": "hybrid"}


class ToolFailure(RuntimeError):
    def __init__(self, code, message, http_status=503):
        self.error = ToolError(code=code, message=message, http_status=http_status)


def failed_record(call: ToolCall, code: str, message: str, http_status: int, elapsed=0.0):
    return ToolRecord(
        call=call.model_copy(deep=True),
        status="error",
        elapsed_seconds=elapsed,
        error=ToolError(code=code, message=message, http_status=http_status),
    )


class RetrievalTools:
    def __init__(self, engine_factory, settings: Settings):
        self.engine_factory = engine_factory
        self.settings = settings
        self._parents = None
        self._corpus_id = None
        self._lock = Lock()

    def _fetch(self, engine, passage_id):
        with self._lock:
            if self._parents is None:
                try:
                    corpus_id, passages = load_snapshot(self.settings.corpus_dir)
                except Exception as exc:
                    raise ToolFailure(
                        "corpus_unavailable", "Passage corpus is unavailable; check its snapshot"
                    ) from exc
                self._parents = {passage.passage_id: passage for passage in passages}
                self._corpus_id = corpus_id
            if self._corpus_id != engine.report["corpus_id"]:
                raise ToolFailure(
                    "corpus_mismatch", "Passage corpus differs from the indexed corpus"
                )
            passage = self._parents.get(passage_id)
            if passage is None:
                raise ToolFailure("not_found", "Passage ID is not in the indexed corpus", 404)
            return FetchedPassage(
                corpus_id=self._corpus_id,
                index_id=engine.report["index_id"],
                passage=passage.model_copy(deep=True),
            )

    def execute(self, call: ToolCall, *, corpus_id=None, index_id=None) -> ToolRecord:
        call = call.model_copy(deep=True)
        start = monotonic()
        try:
            engine = self.engine_factory()
            if (corpus_id is not None and corpus_id != engine.report["corpus_id"]) or (
                index_id is not None and index_id != engine.report["index_id"]
            ):
                raise ToolFailure(
                    "corpus_mismatch", "Tool index differs from this run's pinned corpus or index"
                )
            if call.tool == "fetch_passage":
                passage = self._fetch(engine, call.arguments.passage_id)
                return ToolRecord(
                    call=call,
                    status="ok",
                    elapsed_seconds=monotonic() - start,
                    passage_result=passage,
                )
            result = engine.search(
                SearchRequest(**call.arguments.model_dump(), mode=SEARCH_MODES[call.tool])
            )
            if (
                result.corpus_id != engine.report["corpus_id"]
                or result.index_id != engine.report["index_id"]
            ):
                raise ToolFailure("corpus_mismatch", "Search result differs from the loaded index")
            return ToolRecord(
                call=call, status="ok", elapsed_seconds=monotonic() - start, search_result=result
            )
        except ToolFailure as exc:
            return ToolRecord(
                call=call, status="error", elapsed_seconds=monotonic() - start, error=exc.error
            )
        except SearchUnavailable:
            return failed_record(
                call,
                "search_unavailable",
                "Local search is unavailable; check the index and services",
                503,
                monotonic() - start,
            )
        except ValueError:
            return failed_record(
                call,
                "invalid_query",
                "Search query is invalid or exceeds the embedding token limit",
                422,
                monotonic() - start,
            )
        except Exception as exc:
            logger.warning("Research tool failed (%s)", type(exc).__name__)
            return failed_record(
                call,
                "internal_error",
                "Research tool failed; check local service health",
                500,
                monotonic() - start,
            )
