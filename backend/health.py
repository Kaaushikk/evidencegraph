"""Readiness probes with bounded execution and sanitized public errors."""

import asyncio
import logging
import math
from typing import Literal

import httpx
import psycopg
from pydantic import BaseModel

from backend.config import Settings

logger = logging.getLogger(__name__)


class ServiceHealth(BaseModel):
    status: Literal["up", "down"]
    detail: str | None = None


class HealthReport(BaseModel):
    status: Literal["ready", "not_ready"]
    services: dict[str, ServiceHealth]


def _postgres_query(settings: Settings) -> None:
    # A worker thread avoids psycopg's async event-loop restrictions on Windows.
    with psycopg.connect(
        settings.postgres_dsn.get_secret_value(),
        connect_timeout=max(2, math.ceil(settings.health_timeout_seconds)),
        options=f"-c statement_timeout={math.ceil(settings.health_timeout_seconds * 1000)}",
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            if cursor.fetchone() != (1,):
                raise RuntimeError("Unexpected probe response")


async def check_postgres(settings: Settings) -> ServiceHealth:
    try:
        async with asyncio.timeout(settings.health_timeout_seconds):
            await asyncio.to_thread(_postgres_query, settings)
        return ServiceHealth(status="up")
    except Exception as exc:
        logger.warning("PostgreSQL readiness failed (%s)", type(exc).__name__)
        return ServiceHealth(status="down", detail="PostgreSQL probe failed")


async def check_qdrant(settings: Settings) -> ServiceHealth:
    try:
        async with asyncio.timeout(settings.health_timeout_seconds):
            async with httpx.AsyncClient(timeout=settings.health_timeout_seconds) as client:
                response = await client.get(f"{settings.qdrant_url.rstrip('/')}/readyz")
                response.raise_for_status()
        return ServiceHealth(status="up")
    except Exception as exc:
        logger.warning("Qdrant readiness failed (%s)", type(exc).__name__)
        return ServiceHealth(status="down", detail="Qdrant probe failed")


async def check_services(settings: Settings) -> HealthReport:
    postgres, qdrant = await asyncio.gather(check_postgres(settings), check_qdrant(settings))
    services = {"postgres": postgres, "qdrant": qdrant}
    ready = all(service.status == "up" for service in services.values())
    return HealthReport(status="ready" if ready else "not_ready", services=services)
