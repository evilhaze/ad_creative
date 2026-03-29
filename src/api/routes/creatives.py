"""
FastAPI routes for the ad-creative analysis & generation API.

Includes drift monitoring, token-bucket rate limiting, Prometheus
metrics, and API-key authentication.
"""

from __future__ import annotations

import collections
import logging
import math
import os
import threading
import time
import uuid
from enum import Enum
from typing import Any

import numpy as np
from fastapi import APIRouter, Header, HTTPException

from ..errors import ErrorCode, ErrorResponse, make_error
from ...creative.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    GenerateRequest,
    GenerateResponse,
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# Prometheus metrics (graceful no-op if not installed)
# ═══════════════════════════════════════════════════════════════════════════
try:
    from prometheus_client import Counter, Gauge, Histogram

    REQUEST_COUNT = Counter(
        "creatives_requests_total",
        "Total requests to creative endpoints",
        ["endpoint", "status"],
    )
    REQUEST_LATENCY = Histogram(
        "creatives_request_duration_seconds",
        "Request latency in seconds",
        ["endpoint"],
    )
    PREDICTION_GAUGE = Gauge(
        "creatives_last_ctr_percentile",
        "Last predicted CTR percentile",
    )
    _HAS_PROMETHEUS = True
except ImportError:

    class _NoOp:
        """Drop-in stub that silently ignores all calls."""
        def __getattr__(self, _: str) -> Any:
            return self
        def __call__(self, *a: Any, **kw: Any) -> "_NoOp":
            return self

    REQUEST_COUNT = _NoOp()    # type: ignore[assignment]
    REQUEST_LATENCY = _NoOp()  # type: ignore[assignment]
    PREDICTION_GAUGE = _NoOp() # type: ignore[assignment]
    _HAS_PROMETHEUS = False


# ═══════════════════════════════════════════════════════════════════════════
# DriftMonitor
# ═══════════════════════════════════════════════════════════════════════════
class DriftMonitor:
    """
    Sliding-window drift detector for predicted CTR percentiles.

    Collects a baseline from the first 200 observations, then checks
    whether the recent window mean deviates by more than 2 σ.
    """

    WINDOW = 100

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: collections.deque[float] = collections.deque(maxlen=self.WINDOW)
        self._baseline_vals: list[float] = []
        self._baseline_mean: float | None = None
        self._baseline_std: float | None = None
        self._drift_detected: bool = False
        self._total: int = 0

    def record(self, percentile: float) -> None:
        with self._lock:
            self._history.append(percentile)
            self._total += 1

            # Build baseline from first 200 observations
            if self._baseline_mean is None:
                self._baseline_vals.append(percentile)
                if len(self._baseline_vals) >= 200:
                    arr = np.array(self._baseline_vals)
                    self._baseline_mean = float(arr.mean())
                    self._baseline_std = float(arr.std())
                    self._baseline_vals = []  # free memory
                return

            self._check_drift()

    def _check_drift(self) -> None:
        """Flag drift when z-score > 2.0 and baseline has meaningful variance."""
        if self._baseline_mean is None or self._baseline_std is None:
            return
        if self._baseline_std < 0.5:
            self._drift_detected = False
            return
        if len(self._history) < 10:
            return

        window_mean = float(np.mean(list(self._history)))
        z = abs(window_mean - self._baseline_mean) / self._baseline_std

        if z > 2.0:
            if not self._drift_detected:
                logger.warning(
                    "DRIFT DETECTED: window_mean=%.2f baseline_mean=%.2f z=%.2f",
                    window_mean, self._baseline_mean, z,
                )
            self._drift_detected = True
        else:
            self._drift_detected = False

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            window = list(self._history)
            return {
                "total_observations": self._total,
                "window_size": len(window),
                "window_mean": round(float(np.mean(window)), 2) if window else None,
                "window_std": round(float(np.std(window)), 2) if window else None,
                "baseline_mean": round(self._baseline_mean, 2) if self._baseline_mean is not None else None,
                "baseline_std": round(self._baseline_std, 2) if self._baseline_std is not None else None,
                "drift_detected": self._drift_detected,
            }


# ═══════════════════════════════════════════════════════════════════════════
# TokenBucketRateLimiter
# ═══════════════════════════════════════════════════════════════════════════
class TokenBucketRateLimiter:
    """
    Thread-safe token-bucket rate limiter.

    Parameters
    ----------
    rate : float
        Tokens replenished per second.
    capacity : float
        Maximum burst size (bucket capacity).
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self._lock = threading.Lock()
        self.rate = rate
        self.capacity = capacity
        self._tokens = capacity
        self._last_refill = time.monotonic()

    def consume(self) -> tuple[bool, float]:
        """
        Try to consume one token.

        Returns
        -------
        (allowed, retry_after_seconds)
            *allowed* is True when the request can proceed;
            *retry_after_seconds* is 0.0 when allowed, otherwise the
            estimated wait until a token is available.
        """
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last_refill = now

            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True, 0.0

            retry_after = (1.0 - self._tokens) / self.rate
            return False, round(retry_after, 2)


# ═══════════════════════════════════════════════════════════════════════════
# Global instances
# ═══════════════════════════════════════════════════════════════════════════
_drift_monitor = DriftMonitor()
_analyze_limiter = TokenBucketRateLimiter(rate=10.0, capacity=20.0)
_generate_limiter = TokenBucketRateLimiter(rate=5.0, capacity=10.0)


# ═══════════════════════════════════════════════════════════════════════════
# Auth
# ═══════════════════════════════════════════════════════════════════════════
def verify_api_key(x_api_key: str = Header(...), _request_id: str = "") -> str:
    """Validate the ``X-API-Key`` header against the ``API_KEY`` env var."""
    expected = os.environ.get("API_KEY", "")
    if not expected or x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return x_api_key


# ═══════════════════════════════════════════════════════════════════════════
# Serialization helper
# ═══════════════════════════════════════════════════════════════════════════
def _serialize(obj: Any) -> Any:
    """Recursively convert Pydantic models / dataclasses / enums to dicts."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, list):
        return [_serialize(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    return obj


# ═══════════════════════════════════════════════════════════════════════════
# Router factory
# ═══════════════════════════════════════════════════════════════════════════
def create_router(analyzer: Any, generator: Any) -> APIRouter:
    """
    Build the ``/creatives`` router.

    Parameters
    ----------
    analyzer : CreativeAnalyzer
    generator : CreativeGenerator
    """
    router = APIRouter(prefix="/creatives", tags=["creatives"])

    # ── POST /analyze ──────────────────────────────────────────────
    @router.post(
        "/analyze",
        response_model=AnalyzeResponse,
        responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    async def analyze(
        request: AnalyzeRequest,
        api_key: str = Header(..., alias="X-API-Key"),
    ) -> Any:
        request_id = str(uuid.uuid4())[:8]

        verify_api_key(api_key)

        # Rate limit
        allowed, retry_after = _analyze_limiter.consume()
        if not allowed:
            REQUEST_COUNT.labels(endpoint="/analyze", status="429").inc()
            return make_error(
                ErrorCode.RATE_LIMIT_EXCEEDED,
                f"Rate limit exceeded. Retry after {retry_after}s",
                request_id=request_id,
                details={"retry_after_seconds": retry_after},
                headers={"Retry-After": str(math.ceil(retry_after))},
            )

        t0 = time.perf_counter()

        try:
            with REQUEST_LATENCY.labels(endpoint="/analyze").time():
                response = await analyzer.analyze(request)

            pct = response.prediction.predicted_ctr_percentile
            _drift_monitor.record(pct)
            PREDICTION_GAUGE.set(pct)
            REQUEST_COUNT.labels(endpoint="/analyze", status="200").inc()

            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "[%s] /analyze  label=%s  ctr_pct=%.1f  elapsed=%.0fms",
                request_id,
                response.prediction.label.value,
                pct,
                elapsed_ms,
            )

            return _serialize(response)

        except HTTPException:
            raise
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="/analyze", status="500").inc()
            logger.exception("[%s] /analyze failed: %s", request_id, exc)
            return make_error(
                ErrorCode.INTERNAL_ERROR,
                "Internal analysis error",
                request_id=request_id,
            )

    # ── POST /generate ─────────────────────────────────────────────
    @router.post(
        "/generate",
        response_model=GenerateResponse,
        responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    async def generate(
        request: GenerateRequest,
        api_key: str = Header(..., alias="X-API-Key"),
    ) -> Any:
        request_id = str(uuid.uuid4())[:8]

        verify_api_key(api_key)

        allowed, retry_after = _generate_limiter.consume()
        if not allowed:
            REQUEST_COUNT.labels(endpoint="/generate", status="429").inc()
            return make_error(
                ErrorCode.RATE_LIMIT_EXCEEDED,
                f"Rate limit exceeded. Retry after {retry_after}s",
                request_id=request_id,
                details={"retry_after_seconds": retry_after},
                headers={"Retry-After": str(math.ceil(retry_after))},
            )

        t0 = time.perf_counter()

        try:
            with REQUEST_LATENCY.labels(endpoint="/generate").time():
                response = await generator.generate(request)

            if response.variants:
                top_pct = response.variants[0].predicted_ctr_percentile
                _drift_monitor.record(top_pct)
                PREDICTION_GAUGE.set(top_pct)

            REQUEST_COUNT.labels(endpoint="/generate", status="200").inc()

            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "[%s] /generate  n_variants=%d  top_pct=%.1f  elapsed=%.0fms",
                request_id,
                len(response.variants),
                response.variants[0].predicted_ctr_percentile if response.variants else 0,
                elapsed_ms,
            )

            return _serialize(response)

        except HTTPException:
            raise
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="/generate", status="500").inc()
            logger.exception("[%s] /generate failed: %s", request_id, exc)
            return make_error(
                ErrorCode.INTERNAL_ERROR,
                "Internal generation error",
                request_id=request_id,
            )

    # ── GET /drift ─────────────────────────────────────────────────
    @router.get("/drift")
    async def drift_stats(
        api_key: str = Header(..., alias="X-API-Key"),
    ) -> dict[str, Any]:
        verify_api_key(api_key)
        return _drift_monitor.stats

    return router
