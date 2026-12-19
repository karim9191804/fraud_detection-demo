"""Minimal V2 application. It does not score or approve transactions."""

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from fraudguard import __version__
from fraudguard.core.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings.from_environment()
    app = FastAPI(title="FraudGuard AI V2", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "alive", "service": config.service_name}

    @app.get("/ready")
    def ready() -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "No validated scoring route configured"},
        )

    return app


app = create_app()
