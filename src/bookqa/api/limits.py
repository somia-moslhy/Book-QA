"""In-process request rate limiting for API clients."""

import math
import threading
import time
from collections import OrderedDict

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class RequestBodyLimitMiddleware:
    """Limit ask-endpoint JSON bodies before parsing them."""

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        if max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be positive")
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        is_ask_request = (
            scope["type"] == "http" and scope["method"] == "POST" and scope["path"] == "/api/v1/ask"
        )
        if not is_ask_request:
            await self.app(scope, receive, send)
            return

        content_length = next(
            (
                value.decode("latin-1")
                for name, value in scope.get("headers", [])
                if name.lower() == b"content-length"
            ),
            None,
        )
        if content_length is not None:
            if not content_length.isascii() or not content_length.isdigit():
                await self._invalid_content_length(scope, receive, send)
                return
            if int(content_length) > self.max_body_bytes:
                await self._too_large(scope, receive, send)
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body.extend(message.get("body", b""))
            if len(body) > self.max_body_bytes:
                await self._too_large(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay_body() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay_body, send)

    async def _too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            status_code=413,
            content={"detail": "Request body exceeds the configured size limit."},
        )
        await response(scope, receive, send)

    async def _invalid_content_length(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            status_code=400,
            content={"detail": "Content-Length header must be a non-negative integer."},
        )
        await response(scope, receive, send)


class RequestRateLimiter:
    """Apply a per-client fixed-window request limit within one API process."""

    def __init__(
        self,
        requests_per_minute: int,
        window_seconds: float = 60.0,
        max_tracked_clients: int = 10_000,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.requests_per_minute = requests_per_minute
        self.window_seconds = window_seconds
        self.max_tracked_clients = max_tracked_clients
        self._windows: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, client_id: str) -> int | None:
        """Return retry-after seconds when limited; otherwise record the request."""
        now = time.monotonic()
        with self._lock:
            window = self._windows.get(client_id)
            if window is None or now - window[0] >= self.window_seconds:
                self._windows[client_id] = (now, 1)
                self._windows.move_to_end(client_id)
                if len(self._windows) > self.max_tracked_clients:
                    self._windows.popitem(last=False)
                return None

            window_start, request_count = window
            if request_count >= self.requests_per_minute:
                return max(1, math.ceil(self.window_seconds - (now - window_start)))

            self._windows[client_id] = (window_start, request_count + 1)
            self._windows.move_to_end(client_id)
            return None
