"""Day 1 API: application liveness and dependency readiness."""

from fastapi import FastAPI, Response

from backend.config import Settings
from backend.health import HealthReport, check_services


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    app = FastAPI(
        title="EvidenceGraph",
        version="0.1.0",
        description="Evidence-grounded research assistant. Day 1: service foundation.",
    )

    @app.get("/health/live", tags=["health"])
    async def liveness() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health", response_model=HealthReport, tags=["health"])
    async def readiness(response: Response) -> HealthReport:
        report = await check_services(settings)
        if report.status != "ready":
            response.status_code = 503
        return report

    return app


app = create_app()
