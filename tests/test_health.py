import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend import health
from backend.config import Settings
from backend.main import create_app


@pytest.fixture
def settings():
    return Settings(_env_file=None, health_timeout_seconds=0.1)


def test_liveness_does_not_need_databases(settings, monkeypatch):
    probe = AsyncMock(side_effect=AssertionError("Liveness must not probe databases"))
    monkeypatch.setattr("backend.main.check_services", probe)
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/live").json() == {"status": "alive"}
    probe.assert_not_awaited()


@pytest.mark.parametrize(
    "pg_status,qdrant_status,expected",
    [("up", "up", 200), ("down", "up", 503), ("up", "down", 503), ("down", "down", 503)],
)
def test_readiness_requires_both_services(
    settings, monkeypatch, pg_status, qdrant_status, expected
):
    monkeypatch.setattr(
        health, "check_postgres", AsyncMock(return_value=health.ServiceHealth(status=pg_status))
    )
    monkeypatch.setattr(
        health, "check_qdrant", AsyncMock(return_value=health.ServiceHealth(status=qdrant_status))
    )
    with TestClient(create_app(settings)) as client:
        response = client.get("/health")
    assert response.status_code == expected
    assert response.json()["status"] == ("ready" if expected == 200 else "not_ready")
    assert set(response.json()["services"]) == {"postgres", "qdrant"}


@pytest.mark.parametrize("status_code", [200, 503])
def test_qdrant_http_probe(settings, monkeypatch, status_code):
    def handle(request):
        assert request.url.path == "/readyz"
        return httpx.Response(status_code)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(health.httpx, "AsyncClient", lambda **kwargs: client)
    result = asyncio.run(health.check_qdrant(settings))
    assert result.status == ("up" if status_code == 200 else "down")


def test_postgres_failure_does_not_expose_credentials(settings, monkeypatch):
    connect = MagicMock(side_effect=RuntimeError("password=super-secret"))
    monkeypatch.setattr(health.psycopg, "connect", connect)
    result = asyncio.run(health.check_postgres(settings))
    assert result.status == "down"
    assert "super-secret" not in result.model_dump_json()


def test_postgres_probe_executes_query(settings, monkeypatch):
    cursor = MagicMock()
    cursor.fetchone.return_value = (1,)
    connection = MagicMock()
    connection.__enter__.return_value = connection
    cursor_context = MagicMock()
    cursor_context.__enter__.return_value = cursor
    connection.cursor = MagicMock(return_value=cursor_context)
    monkeypatch.setattr(health.psycopg, "connect", MagicMock(return_value=connection))
    assert asyncio.run(health.check_postgres(settings)).status == "up"
    cursor.execute.assert_called_once_with("SELECT 1")


def test_postgres_probe_timeout(settings, monkeypatch):
    def slow_query(*args, **kwargs):
        time.sleep(0.2)

    monkeypatch.setattr(health, "_postgres_query", slow_query)
    assert asyncio.run(health.check_postgres(settings)).status == "down"


def test_invalid_timeout_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, health_timeout_seconds=0)
