"""
FastAPI application entry-point for the ad-creative API.

Run with:  uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from ..creative.analyzer import CreativeAnalyzer
from ..creative.classifier import CreativeClassifier, get_classifier
from ..creative.dataset import save_dataset
from ..creative.generator import CreativeGenerator
from .errors import ErrorCode, make_error
from .routes.v1.creatives import create_router
from .routes.v1.health import router as health_v1_router
from .versioning import CURRENT_VERSION, VersionHeaderMiddleware

# ── Logging ────────────────────────────────────────────────────────────────
class JsonFormatter(logging.Formatter):
    """Emit every log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, val in record.__dict__.items():
            if key not in (
                "name", "msg", "args", "created", "relativeCreated",
                "exc_info", "exc_text", "stack_info", "levelname",
                "levelno", "pathname", "filename", "module", "funcName",
                "lineno", "msecs", "thread", "threadName", "process",
                "processName", "message", "taskName",
            ):
                payload[key] = val
        return json.dumps(payload, default=str, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with :class:`JsonFormatter`."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


# ── SLA constant ───────────────────────────────────────────────────────────
ANALYZE_SLA_S = 5.0

# ── Prometheus (optional) ──────────────────────────────────────────────────
try:
    from prometheus_client import make_asgi_app as _make_metrics_app

    _HAS_PROMETHEUS = True
except ImportError:
    _HAS_PROMETHEUS = False

# ── Data paths ─────────────────────────────────────────────────────────────
_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
_DATASET_PATH = _DATA_DIR / "synthetic_ads.csv"

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Lifespan
# ═══════════════════════════════════════════════════════════════════════════
@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: load data, train classifier, store components on app.state."""
    if _DATASET_PATH.exists():
        logger.info("Loading dataset from %s", _DATASET_PATH)
        df = pd.read_csv(_DATASET_PATH)
    else:
        logger.info("Dataset not found — generating synthetic data.")
        df = save_dataset(_DATASET_PATH)
    logger.info("Dataset: %d rows", len(df))

    CreativeClassifier._instance = None
    clf = get_classifier(df)
    logger.info(
        "Classifier ready: model=%s, train_AUC=%.4f",
        clf._best_model_type, clf.train_auc,
    )

    app.state.analyzer = CreativeAnalyzer(clf)
    app.state.generator = CreativeGenerator(clf, df)
    logger.info("Startup complete.")

    yield

    logger.info("Shutting down.")


# ═══════════════════════════════════════════════════════════════════════════
# App factory
# ═══════════════════════════════════════════════════════════════════════════
def create_app() -> FastAPI:
    """Build and return the fully-configured FastAPI application."""

    setup_logging()

    app = FastAPI(
        title="Ad-Creative Analysis API",
        version="1.0.0",
        description="AI-powered ad-creative analysis and generation for gambling/betting verticals.",
        lifespan=_lifespan,
    )

    # ── CORS ───────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Version header middleware ──────────────────────────────────────
    app.add_middleware(VersionHeaderMiddleware)

    # ── Request logging + SLA timeout middleware ───────────────────────
    @app.middleware("http")
    async def log_and_timeout(request: Request, call_next: Any) -> JSONResponse:
        t0 = time.perf_counter()
        path = request.url.path
        method = request.method

        try:
            if path.endswith("/creatives/analyze"):
                response = await asyncio.wait_for(
                    call_next(request),
                    timeout=ANALYZE_SLA_S,
                )
            else:
                response = await call_next(request)

        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.warning(
                "SLA breach",
                extra={
                    "method": method,
                    "path": path,
                    "status": 504,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "sla_ok": False,
                    "sla_breach": True,
                },
            )
            return make_error(
                ErrorCode.SLA_BREACH,
                f"Request timed out after {ANALYZE_SLA_S}s",
                details={"sla_seconds": ANALYZE_SLA_S},
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        status = getattr(response, "status_code", 0)
        sla_ok = elapsed_ms < ANALYZE_SLA_S * 1000 if path.endswith("/creatives/analyze") else True

        logger.info(
            "%s %s → %d (%.0fms)",
            method, path, status, elapsed_ms,
            extra={
                "method": method,
                "path": path,
                "status": status,
                "elapsed_ms": round(elapsed_ms, 1),
                "sla_ok": sla_ok,
            },
        )

        return response

    # ── Root health (backward compat → redirect to /v1/health) ────────
    @app.get("/health")
    async def health_redirect() -> RedirectResponse:
        return RedirectResponse(url="/v1/health", status_code=307)

    # ── Prometheus /metrics ───────────────────────────────────────────
    if _HAS_PROMETHEUS:
        metrics_app = _make_metrics_app()
        app.mount("/metrics", metrics_app)

    # ── v1 routes ─────────────────────────────────────────────────────
    class _LazyAnalyzer:
        async def analyze(self, request: Any) -> Any:
            return await app.state.analyzer.analyze(request)

    class _LazyGenerator:
        async def generate(self, request: Any) -> Any:
            return await app.state.generator.generate(request)

    creatives_router = create_router(_LazyAnalyzer(), _LazyGenerator())

    # Mount under /v1
    from fastapi import APIRouter

    v1_router = APIRouter(prefix="/v1")
    v1_router.include_router(health_v1_router)
    v1_router.include_router(creatives_router)
    app.include_router(v1_router)

    # ── Validation error handler ──────────────────────────────────────
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        def _safe(v):
            if isinstance(v, Exception):
                return str(v)
            if isinstance(v, dict):
                return {k: _safe(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_safe(i) for i in v]
            return v

        safe_errors = [_safe(e) for e in exc.errors()]
        return make_error(
            ErrorCode.VALIDATION_ERROR,
            "Validation error",
            details={"errors": safe_errors},
        )

    # ── Catch-all error handler ───────────────────────────────────────
    @app.exception_handler(Exception)
    async def generic_error_handler(
        request: Request, exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled exception: %s", exc)
        return make_error(
            ErrorCode.INTERNAL_ERROR,
            "Internal server error",
        )

    return app


# ── Module-level app instance ──────────────────────────────────────────────
try:
    from fastapi import FastAPI as _FA  # noqa: F811

    app = create_app()
except ImportError:
    app = None  # type: ignore[assignment]
