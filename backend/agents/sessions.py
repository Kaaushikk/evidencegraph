"""Durable local research sessions with PostgreSQL-owned worker claims."""

from dataclasses import dataclass
from datetime import datetime
from threading import Lock
from typing import Literal
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from backend.agents.models import ResearchRequest, ResearchState, TraceEvent
from backend.agents.workflow import ResearchResult
from backend.config import Settings

SessionStatus = Literal["pending", "running", "interrupted", "failed", "completed"]


class SessionConflict(RuntimeError):
    pass


class SessionProgress(BaseModel):
    search_calls: int = 0
    retrieval_rounds: int = 0
    model_calls: int = 0
    elapsed_seconds: float = 0
    trace: list[TraceEvent] = Field(default_factory=list)


class SessionSummary(BaseModel):
    session_id: UUID
    question: str
    status: SessionStatus
    revision: int
    updated_at: datetime
    error: str | None = None
    progress: SessionProgress = Field(default_factory=SessionProgress)


class SessionDetail(SessionSummary):
    result: ResearchResult | None = None


@dataclass
class StoredSession:
    session_id: UUID
    request: ResearchRequest
    status: SessionStatus
    revision: int
    updated_at: datetime
    checkpoint: ResearchState | None
    result: ResearchResult | None
    error: str | None

    @classmethod
    def from_row(cls, row):
        return cls(
            session_id=row["session_id"],
            request=ResearchRequest.model_validate(row["request"]),
            status=row["status"],
            revision=row["revision"],
            updated_at=row["updated_at"],
            checkpoint=ResearchState.model_validate(row["checkpoint"])
            if row["checkpoint"]
            else None,
            result=ResearchResult.model_validate(row["result"]) if row["result"] else None,
            error=row["error"],
        )

    def summary(self):
        checkpoint = self.checkpoint
        return SessionSummary(
            session_id=self.session_id,
            question=self.request.question,
            status=self.status,
            revision=self.revision,
            updated_at=self.updated_at,
            error=self.error,
            progress=SessionProgress(
                search_calls=checkpoint.search_calls,
                retrieval_rounds=checkpoint.retrieval_rounds,
                model_calls=checkpoint.model_calls,
                elapsed_seconds=checkpoint.elapsed_seconds,
                trace=checkpoint.trace,
            )
            if checkpoint
            else SessionProgress(),
        )

    def detail(self):
        return SessionDetail(**self.summary().model_dump(), result=self.result)


@dataclass
class ClaimedSession:
    connection: psycopg.Connection
    record: StoredSession


class SessionStore:
    """Each worker holds a session-scoped advisory lock on its own connection.

    Checkpoints are committed independently of generation. A dead process releases
    its lock, allowing a reader to recognize and a new worker to resume the run.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._initialized = False
        self._init_lock = Lock()

    def _connect(self):
        connection = psycopg.connect(
            self.settings.postgres_dsn.get_secret_value(),
            autocommit=True,
            row_factory=dict_row,
            connect_timeout=3,
            options="-c statement_timeout=5000",
        )
        try:
            with self._init_lock:
                if not self._initialized:
                    connection.execute("SELECT pg_advisory_lock(20261224, 1)")
                    try:
                        connection.execute("""
                            CREATE TABLE IF NOT EXISTS evidencegraph_research_sessions (
                                session_id UUID PRIMARY KEY,
                                request JSONB NOT NULL,
                                status TEXT NOT NULL CHECK (status IN
                                    ('pending','running','interrupted','failed','completed')),
                                revision BIGINT NOT NULL DEFAULT 0,
                                checkpoint JSONB,
                                result JSONB,
                                error TEXT,
                                updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                            )
                        """)
                    finally:
                        connection.execute("SELECT pg_advisory_unlock(20261224, 1)")
                    self._initialized = True
            return connection
        except BaseException:
            connection.close()
            raise

    @staticmethod
    def _read(connection, session_id: UUID):
        row = connection.execute(
            "SELECT * FROM evidencegraph_research_sessions WHERE session_id = %s", (session_id,)
        ).fetchone()
        return StoredSession.from_row(row) if row else None

    @staticmethod
    def _try_lock(connection, session_id: UUID) -> bool:
        return connection.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired", (str(session_id),)
        ).fetchone()["acquired"]

    def create(self, session_id: UUID, request: ResearchRequest):
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO evidencegraph_research_sessions (session_id, request, status)
                VALUES (%s, %s, 'pending') ON CONFLICT (session_id) DO NOTHING
            """,
                (session_id, Jsonb(request.model_dump(mode="json"))),
            )
            record = self._read(connection, session_id)
            if record.request != request:
                raise SessionConflict("Session ID is already associated with another question")
        return self.get(session_id)

    def get(self, session_id: UUID):
        with self._connect() as connection:
            record = self._read(connection, session_id)
            if record and record.status == "running" and self._try_lock(connection, session_id):
                connection.execute(
                    """
                    UPDATE evidencegraph_research_sessions
                    SET status='interrupted', error=%s, revision=revision+1, updated_at=now()
                    WHERE session_id=%s AND status='running'
                """,
                    ("Research was interrupted. Resume from the saved checkpoint.", session_id),
                )
                record = self._read(connection, session_id)
            return record

    def list_recent(self, limit=20):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT session_id, request->>'question' AS question, status, revision,
                       updated_at, error
                FROM evidencegraph_research_sessions ORDER BY updated_at DESC, session_id LIMIT %s
            """,
                (limit,),
            ).fetchall()
        return [
            self.get(row["session_id"]).summary()
            if row["status"] == "running"
            else SessionSummary.model_validate(row)
            for row in rows
        ]

    def claim(self, session_id: UUID):
        connection = self._connect()
        try:
            if not self._try_lock(connection, session_id):
                connection.close()
                return None
            record = self._read(connection, session_id)
            if record is None or record.status in {"completed", "failed"}:
                connection.close()
                return None
            connection.execute(
                """
                UPDATE evidencegraph_research_sessions
                SET status='running', error=NULL, revision=revision+1, updated_at=now()
                WHERE session_id=%s
            """,
                (session_id,),
            )
            return ClaimedSession(connection, self._read(connection, session_id))
        except BaseException:
            connection.close()
            raise

    @staticmethod
    def checkpoint(claim: ClaimedSession, state: ResearchState):
        if state.status == "completed":
            # The final answer and checkpoint have to commit together.
            return
        claim.connection.execute(
            """
            UPDATE evidencegraph_research_sessions
            SET checkpoint=%s, revision=revision+1, updated_at=now()
            WHERE session_id=%s AND status='running'
        """,
            (Jsonb(state.model_dump(mode="json")), claim.record.session_id),
        )

    @staticmethod
    def complete(claim: ClaimedSession, result: ResearchResult):
        claim.connection.execute(
            """
            UPDATE evidencegraph_research_sessions
            SET status='completed', checkpoint=%s, result=%s, error=NULL,
                revision=revision+1, updated_at=now() WHERE session_id=%s AND status='running'
        """,
            (
                Jsonb(result.state.model_dump(mode="json")),
                Jsonb(result.model_dump(mode="json")),
                claim.record.session_id,
            ),
        )

    @staticmethod
    def fail(claim: ClaimedSession, message: str, *, interrupted=False):
        claim.connection.execute(
            """
            UPDATE evidencegraph_research_sessions
            SET status=%s, error=%s, revision=revision+1, updated_at=now()
            WHERE session_id=%s AND status='running'
        """,
            ("interrupted" if interrupted else "failed", message, claim.record.session_id),
        )
