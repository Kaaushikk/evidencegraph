"""Local HTTP safety bounds shared by the research and baseline APIs."""

import asyncio
import logging
from math import ceil
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
MAX_REQUEST_BYTES = 16_384


class RequestLimits:
    def __init__(self, app, *, requests_per_minute: int, burst: int):
        self.app = app
        self.rate = requests_per_minute / 60
        self.burst = burst
        self.tokens = float(burst)
        self.updated = monotonic()
        self.lock = Lock()

    def admit(self):
        with self.lock:
            now = monotonic()
            self.tokens = min(self.burst, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens < 1:
                return max(1, ceil((1 - self.tokens) / self.rate))
            self.tokens -= 1
            return None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def secured_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                headers["X-Frame-Options"] = "DENY"
            await send(message)

        async def reject(status, detail, headers=None):
            await JSONResponse({"detail": detail}, status, headers=headers)(
                scope, receive, secured_send
            )

        headers = Headers(scope=scope)
        try:
            host = urlsplit("//" + headers.get("host", ""))
            # TestClient's synthetic host is accepted only for its in-process transport.
            client = scope.get("client") or (None, None)
            test_host = host.hostname == "testserver" and client[0] == "testclient"
            if (host.hostname not in LOCAL_HOSTS and not test_host) or host.username or host.path:
                await reject(400, "Use a local EvidenceGraph address")
                return
            origin = headers.get("origin")
            if origin is not None:
                parsed = urlsplit(origin)
                if (
                    parsed.scheme not in {"http", "https"}
                    or parsed.hostname not in LOCAL_HOSTS
                    or parsed.username is not None
                    or parsed.path
                    or parsed.query
                    or parsed.fragment
                ):
                    await reject(403, "Cross-origin requests are restricted to local addresses")
                    return
        except ValueError:
            await reject(400, "Invalid request address")
            return

        if scope["method"] in {"POST", "PUT", "PATCH", "DELETE"}:
            retry = self.admit()
            if retry is not None:
                await reject(
                    429, "Request rate exceeded; retry shortly", {"Retry-After": str(retry)}
                )
                return
            body = bytearray()
            try:
                size = int(headers.get("content-length", "0"))
                if size < 0:
                    raise ValueError
            except ValueError:
                await reject(400, "Invalid Content-Length")
                return
            if size > MAX_REQUEST_BYTES:
                await reject(413, "Request body is too large")
                return
            try:
                async with asyncio.timeout(10):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                            await reject(413, "Request body is too large")
                            return
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await reject(408, "Request body timed out")
                return
            if (
                body
                and headers.get("content-type", "").split(";", 1)[0].strip().lower()
                != "application/json"
            ):
                await reject(415, "Send request bodies as application/json")
                return
            original_receive = receive

            async def receive():
                nonlocal body
                if body is not None:
                    message = {"type": "http.request", "body": bytes(body), "more_body": False}
                    body = None
                    return message
                return await original_receive()

        try:
            await self.app(scope, receive, secured_send)
        except Exception as exc:
            logger.warning("HTTP request failed (%s)", type(exc).__name__)
            if not started:
                await reject(500, "Internal service error; check local service health")
