"""Loopback HTTP/WebSocket boundary, without cookie authentication or a DB."""
from __future__ import annotations

import ipaddress
import re
import secrets
from urllib.parse import urlsplit
from uuid import uuid4

from starlette.responses import JSONResponse, Response


SESSION_HEADER = b"x-workbench-session"
METHODS = {"GET", "HEAD", "POST", "PATCH", "DELETE", "OPTIONS"}
REQUEST_HEADERS = {"content-type", "x-workbench-session", "if-match", "idempotency-key"}


def normalize_origin(value: str) -> str:
    """Only explicitly configured loopback web origins; no paths or wildcards."""
    if not isinstance(value, str) or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("Origin must be a loopback HTTP(S) origin")
    try:
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost"}
                or parsed.username is not None or parsed.password is not None
                or parsed.path or "?" in value or "#" in value):
            raise ValueError
        port = parsed.port if parsed.port is not None else (80 if parsed.scheme == "http" else 443)
        if not 1 <= port <= 65535 or parsed.netloc.endswith(":"):
            raise ValueError
        suffix = "" if port == (80 if parsed.scheme == "http" else 443) else f":{port}"
        return f"{parsed.scheme}://{parsed.hostname}{suffix}"
    except ValueError:
        raise ValueError("Origin must be a loopback HTTP(S) origin") from None


def error_response(status: int, code: str, message: str, request_id: str, details=None):
    return JSONResponse({"code": code, "message": message, "request_id": request_id,
                         "details": details or []}, status_code=status,
                        headers={"X-Request-ID": request_id, "Cache-Control": "no-store"})


class LocalBoundary:
    """Use raw headers so duplicate Host/Origin/session values fail closed.

    WebSocket events are opt-in. Browser clients exchange their HTTP session
    for a short-lived, single-use ticket; the endpoint consumes that ticket.
    """

    def __init__(self, app, *, port: int, session_token: str, origins: tuple[str, ...],
                 enable_websocket_events: bool = False, enable_frontend: bool = False):
        self.app = app
        self.authorities = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            self.authorities.update({"127.0.0.1", "localhost"})
        self.token = session_token.encode("ascii")
        self.origins = set(origins)
        self.enable_websocket_events = enable_websocket_events
        self.enable_frontend = enable_frontend

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        headers = {}
        for name, value in scope.get("headers", []):
            headers.setdefault(name.lower(), []).append(value)

        def one(name):
            values = headers.get(name, [])
            return values[0] if len(values) == 1 else None

        issue = None
        try:
            peer = (scope.get("client") or (None, None))[0]
            local = ipaddress.ip_address(peer).is_loopback
        except (ValueError, TypeError):
            local = False
        host = one(b"host")
        if not local:
            issue = (403, "LOOPBACK_REQUIRED", "Only local clients are allowed.")
        elif host is None or host.decode("latin-1").lower() not in self.authorities:
            issue = (400, "INVALID_HOST", "Host does not match this Workbench instance.")
        origin = None
        if b"origin" in headers:
            raw_origin = one(b"origin")
            if raw_origin is not None:
                try:
                    origin = normalize_origin(raw_origin.decode("ascii"))
                except (ValueError, UnicodeDecodeError):
                    pass
            if origin is None or origin not in self.origins:
                issue = issue or (403, "ORIGIN_REJECTED", "Origin is not allowed.")
                origin = None

        if scope["type"] == "websocket":
            # Uvicorn 0.37 SansIO supplies an unsplit header line in the ASGI
            # subprotocol list. Parse the single bounded wire header ourselves;
            # keep duplicate headers, extra protocols and URL credentials denied.
            raw_protocols = one(b"sec-websocket-protocol")
            protocols = ([value.strip() for value in raw_protocols.decode("ascii", errors="replace").split(",")]
                         if raw_protocols is not None and len(raw_protocols) <= 256 else [])
            tickets = [value[7:] for value in protocols if value.startswith("ticket.")]
            valid_protocols = (len(protocols) == 2 and protocols.count("cell-insight.v1") == 1
                               and len(tickets) == 1 and re.fullmatch(r"[A-Za-z0-9_-]{43}", tickets[0]))
            if (issue or not self.enable_websocket_events or scope["path"] != "/api/v1/ws/events"
                    or origin is None or scope.get("query_string") or b"cookie" in headers
                    or SESSION_HEADER in headers or one(b"sec-websocket-protocol") is None or not valid_protocols):
                await send({"type": "websocket.close", "code": 1008, "reason": "WebSocket authorization rejected."})
                return
            # Never expose the long-lived session token in URLs or negotiated
            # protocols. The opaque ticket is checked and removed by the route.
            scope.setdefault("state", {})["websocket_ticket"] = tickets[0]
            scope["subprotocols"] = protocols
            await self.app(scope, receive, send)
            return

        response_started = False

        async def decorated_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                replace = {b"x-request-id", b"cache-control", b"access-control-allow-origin",
                           b"access-control-expose-headers"}
                outgoing = [(k, v) for k, v in message.get("headers", []) if k.lower() not in replace]
                outgoing.extend([(b"x-request-id", request_id.encode()), (b"cache-control", b"no-store")])
                if origin is not None:
                    outgoing.extend([(b"access-control-allow-origin", origin.encode()),
                                     (b"access-control-expose-headers", b"X-Request-ID"), (b"vary", b"Origin")])
                message = {**message, "headers": outgoing}
            await send(message)

        if issue:
            await error_response(*issue, request_id)(scope, receive, decorated_send)
            return
        method = scope["method"]
        if method == "OPTIONS" and b"access-control-request-method" in headers:
            requested = one(b"access-control-request-method")
            raw_headers = one(b"access-control-request-headers")
            duplicate = len(headers.get(b"access-control-request-headers", [])) > 1
            names = {s.strip().lower() for s in (raw_headers or b"").decode("latin-1").split(",") if s.strip()}
            if origin is None or requested is None or requested.decode("latin-1") not in METHODS or duplicate or not names <= REQUEST_HEADERS:
                await error_response(403, "PREFLIGHT_REJECTED", "CORS preflight is not allowed.", request_id)(scope, receive, decorated_send)
                return
            await Response(status_code=204, headers={"Access-Control-Allow-Methods": ", ".join(sorted(METHODS)),
                           "Access-Control-Allow-Headers": ", ".join(sorted(REQUEST_HEADERS)),
                           "Access-Control-Max-Age": "600"})(scope, receive, decorated_send)
            return
        public_health = scope["path"] == "/api/v1/health" and method in {"GET", "HEAD"}
        from .frontend import is_frontend_path
        public_ui = self.enable_frontend and method in {"GET", "HEAD"} and is_frontend_path(scope["path"])
        if not (public_health or public_ui):
            token = one(SESSION_HEADER)
            if token is None or not secrets.compare_digest(token, self.token):
                await error_response(401, "SESSION_REQUIRED", "A valid local session is required.", request_id)(scope, receive, decorated_send)
                return
        try:
            await self.app(scope, receive, decorated_send)
        except Exception:
            if response_started:
                raise
            # Neither exception text nor validation inputs are safe to echo.
            await error_response(500, "INTERNAL_ERROR", "The request could not be completed.", request_id)(scope, receive, decorated_send)
