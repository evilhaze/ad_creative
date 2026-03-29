"""API versioning utilities."""

from __future__ import annotations

from dataclasses import dataclass

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

CURRENT_VERSION = "1.0"
SUPPORTED_VERSIONS = ["1.0"]


@dataclass
class APIVersion:
    major: int
    minor: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}"


def get_latest_version() -> str:
    return CURRENT_VERSION


class VersionHeaderMiddleware(BaseHTTPMiddleware):
    """Add ``X-API-Version`` header to every response."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers["X-API-Version"] = CURRENT_VERSION
        return response
