"""v1 health endpoint with model metadata and circuit breaker status."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter

from ...versioning import CURRENT_VERSION

_start_time = time.monotonic()

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_v1() -> dict[str, Any]:
    """Versioned health check with model metadata."""
    from ....creative.classifier import CreativeClassifier
    from ....creative.circuit_breaker import get_claude_circuit_breaker

    result: dict[str, Any] = {
        "status": "ok",
        "version": CURRENT_VERSION,
        "uptime_seconds": round(time.monotonic() - _start_time, 2),
    }

    clf = CreativeClassifier._instance
    if clf is not None and clf._initialized:
        result["model"] = clf._best_model_type
        result["train_auc"] = round(clf.train_auc, 4)

    result["circuit_breaker"] = get_claude_circuit_breaker().stats

    return result
