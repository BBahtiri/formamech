"""Zero-dependency stateless Streamable HTTP transport for FormaMech MCP (W1.2).

Serves JSON-RPC 2.0 MCP frames over ``POST /mcp`` and health telemetry over
``GET /health`` using Python's stdlib :class:`http.server.ThreadingHTTPServer`,
binding strictly to localhost (``127.0.0.1``) by default with bounded payload
sizes and thread-safe dispatch into :class:`~piginot.mcp_server.FormaMechMcpServer`.

Every request passes the same guards as the Workbench API before it reaches a
tool, so a web page open in the user's browser cannot drive the server:

* the ``Host`` header must name an allowed host (blocks DNS rebinding);
* a request that carries an ``Origin`` header must come from an allowed origin,
  otherwise it is refused with ``403`` as the MCP transport spec requires;
* ``POST /mcp`` needs the session token as ``Authorization: Bearer <token>``;
* the body must be sent as ``application/json``, so a browser cannot post it as
  a CORS "simple request" (``text/plain``) that skips the preflight.

Modern (2026-07-28) requests must also mirror the protocol version, method and
name of the body into the ``MCP-Protocol-Version``, ``Mcp-Method`` and
``Mcp-Name`` headers; a mismatch is refused with ``HeaderMismatch``.
"""

from __future__ import annotations

import base64
import binascii
import json
import threading
from collections.abc import Iterable, Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, Final

from piginot.workbench_api.security import token_matches

if TYPE_CHECKING:
    from piginot.mcp_server import FormaMechMcpServer

MAX_MCP_HTTP_BODY_BYTES: Final = 2 * 1024 * 1024  # 2 MiB hard request cap
LOOPBACK_HOSTS: Final[tuple[str, ...]] = ("127.0.0.1", "localhost", "[::1]")
_NAME_HEADER_METHODS: Final = {
    "tools/call": "name",
    "prompts/get": "name",
    "resources/read": "uri",
}


def _host_name(host_header: str) -> str:
    """Strip the port from a ``Host`` header value (``[::1]:8765`` -> ``[::1]``)."""
    value = host_header.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        return value[: end + 1] if end != -1 else value
    return value.split(":", 1)[0]


def _decode_header_value(raw: str) -> str | None:
    """Decode the ``=?base64?...?=`` sentinel form used by ``Mcp-Name``; None if malformed."""
    if raw.startswith("=?base64?") and raw.endswith("?=") and len(raw) >= 11:
        try:
            return base64.b64decode(raw[9:-2], validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return None
    return raw


class FormaMechMcpHttpServer(ThreadingHTTPServer):
    """Thread-safe stateless Streamable HTTP MCP server wrapping ``FormaMechMcpServer``."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        mcp_server: FormaMechMcpServer,
        *,
        token: str | None,
        allowed_hosts: Iterable[str] = LOOPBACK_HOSTS,
        allowed_origins: Iterable[str] = (),
        max_body_bytes: int = MAX_MCP_HTTP_BODY_BYTES,
    ) -> None:
        if token is not None and not token:
            raise ValueError("token must be a non-empty string or None")
        self.mcp_server = mcp_server
        self.token = token
        self.allowed_hosts = frozenset(_host_name(h) for h in allowed_hosts)
        self.allowed_origins = frozenset(
            o.strip().rstrip("/").lower() for o in allowed_origins
        )
        self.max_body_bytes = int(max_body_bytes)
        self.dispatch_lock = threading.Lock()
        super().__init__(server_address, _McpStreamableHandler)


class _McpStreamableHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 handler for stateless Streamable HTTP MCP (``POST /mcp``, ``GET /health``)."""

    server: FormaMechMcpHttpServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep stdout/stderr clean during CLI & test execution

    def _send_json(
        self,
        status: int,
        payload: Mapping[str, Any] | None,
        *,
        protocol_version: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        body = (
            b""
            if payload is None
            else (json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8"))
        )
        self.send_response(status)
        if payload is not None:
            self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if protocol_version is not None:
            self.send_header("MCP-Protocol-Version", protocol_version)
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_rpc_error(
        self,
        status: int,
        code: int,
        message: str,
        *,
        req_id: Any = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._send_json(
            status,
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": code, "message": message},
            },
            extra_headers=extra_headers,
        )

    def _origin_and_host_ok(self) -> bool:
        """Refuse foreign ``Host`` names and browser origins; True when the request may go on."""
        host = self.headers.get("Host")
        if host is None or _host_name(host) not in self.server.allowed_hosts:
            self._send_rpc_error(
                HTTPStatus.FORBIDDEN,
                -32600,
                "host not allowed; start the server with --allow-host to add it",
            )
            return False
        origin = self.headers.get("Origin")
        if (
            origin is not None
            and origin.strip().rstrip("/").lower() not in self.server.allowed_origins
        ):
            self._send_rpc_error(
                HTTPStatus.FORBIDDEN,
                -32600,
                f"origin {origin!r} not allowed; start the server with "
                "--allow-origin to add it",
            )
            return False
        return True

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization", "")
        supplied = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        if token_matches(self.server.token, supplied):
            return True
        self._send_rpc_error(
            HTTPStatus.UNAUTHORIZED,
            -32001,
            "missing or invalid token; send 'Authorization: Bearer <token>' "
            "with the token printed by 'formamech mcp serve --transport http'",
            extra_headers={"WWW-Authenticate": 'Bearer realm="formamech-mcp"'},
        )
        return False

    def _method_not_allowed(self) -> None:
        self._send_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {
                "error": "method_not_allowed",
                "hint": "This stateless server takes POST /mcp only (no SSE stream or sessions)",
            },
            extra_headers={"Allow": "POST"},
        )

    def do_GET(self) -> None:
        if not self._origin_and_host_ok():
            return
        path = self.path.rstrip("/")
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "transport": "streamable-http",
                    "auth": "bearer" if self.server.token is not None else "none",
                    "tool_count": len(self.server.mcp_server.list_tools()),
                    "profile": self.server.mcp_server.profile,
                },
            )
            return
        if path == "/mcp":
            self._method_not_allowed()
            return
        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "not_found", "hint": "Use POST /mcp or GET /health"},
        )

    def do_DELETE(self) -> None:
        if not self._origin_and_host_ok():
            return
        self._method_not_allowed()

    def do_POST(self) -> None:
        if not self._origin_and_host_ok():
            return
        if self.path.rstrip("/") != "/mcp":
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "error": "not_found",
                    "hint": "Send JSON-RPC 2.0 payloads to POST /mcp",
                },
            )
            return
        if not self._authorized():
            return
        content_type = self.headers.get("Content-Type", "")
        if content_type.split(";", 1)[0].strip().lower() != "application/json":
            self._send_rpc_error(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                -32600,
                "Content-Type must be application/json",
            )
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_rpc_error(
                HTTPStatus.BAD_REQUEST, -32700, "invalid Content-Length"
            )
            return
        if length < 0 or length > self.server.max_body_bytes:
            self._send_rpc_error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                -32600,
                f"payload size {length} exceeds max {self.server.max_body_bytes} bytes",
            )
            return
        raw = self.rfile.read(length)
        try:
            msg = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            self._send_rpc_error(HTTPStatus.BAD_REQUEST, -32700, f"parse error: {exc}")
            return
        if not isinstance(msg, Mapping):
            self._send_rpc_error(
                HTTPStatus.BAD_REQUEST, -32600, "JSON-RPC message must be an object"
            )
            return
        self._serve_message(msg)

    def _serve_message(self, msg: Mapping[str, Any]) -> None:
        from piginot.mcp_server import (
            HEADER_MISMATCH_ERROR,
            LEGACY_PROTOCOL_VERSIONS,
            META_PROTOCOL_VERSION,
            MODERN_PROTOCOL_VERSIONS,
            UNSUPPORTED_PROTOCOL_VERSION_ERROR,
        )

        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params")
        meta = params.get("_meta") if isinstance(params, Mapping) else None
        body_version = (
            meta.get(META_PROTOCOL_VERSION) if isinstance(meta, Mapping) else None
        )
        header_version = self.headers.get("MCP-Protocol-Version")
        modern = body_version is not None

        if modern:
            mismatch = self._header_mismatch(
                method, params, body_version, header_version
            )
            if mismatch is not None:
                self._send_rpc_error(
                    HTTPStatus.BAD_REQUEST,
                    HEADER_MISMATCH_ERROR,
                    f"Header mismatch: {mismatch}",
                    req_id=req_id,
                )
                return
        elif header_version is not None:
            legacy_header = header_version.strip()
            if legacy_header in MODERN_PROTOCOL_VERSIONS:
                self._send_rpc_error(
                    HTTPStatus.BAD_REQUEST,
                    HEADER_MISMATCH_ERROR,
                    "Header mismatch: MCP-Protocol-Version names a modern revision "
                    f"but params._meta[{META_PROTOCOL_VERSION!r}] is missing",
                    req_id=req_id,
                )
                return
            if legacy_header not in LEGACY_PROTOCOL_VERSIONS:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    self.server.mcp_server.unsupported_version_error(
                        req_id, legacy_header
                    ),
                )
                return

        with self.server.dispatch_lock:
            response = self.server.mcp_server.handle_message(msg)
        echo_version = body_version if isinstance(body_version, str) else header_version
        if response is None:
            self._send_json(HTTPStatus.ACCEPTED, None, protocol_version=echo_version)
            return
        error = response.get("error")
        status = HTTPStatus.OK
        if isinstance(error, Mapping):
            code = error.get("code")
            if code in (UNSUPPORTED_PROTOCOL_VERSION_ERROR, HEADER_MISMATCH_ERROR):
                status = HTTPStatus.BAD_REQUEST
            elif modern and code == -32601:
                status = HTTPStatus.NOT_FOUND
        self._send_json(status, response, protocol_version=echo_version)

    def _header_mismatch(
        self,
        method: Any,
        params: Any,
        body_version: Any,
        header_version: str | None,
    ) -> str | None:
        """Why the mirrored headers disagree with the body, or None when they agree."""
        if header_version is None:
            return "MCP-Protocol-Version header is missing"
        if header_version.strip() != body_version:
            return (
                f"MCP-Protocol-Version header {header_version.strip()!r} does not "
                f"match body value {body_version!r}"
            )
        header_method = self.headers.get("Mcp-Method")
        if header_method is None:
            return "Mcp-Method header is missing"
        if header_method.strip() != method:
            return (
                f"Mcp-Method header value {header_method.strip()!r} does not match "
                f"body value {method!r}"
            )
        field = _NAME_HEADER_METHODS.get(str(method))
        if field is None:
            return None
        body_name = params.get(field) if isinstance(params, Mapping) else None
        raw_name = self.headers.get("Mcp-Name")
        if raw_name is None:
            return "Mcp-Name header is missing"
        header_name = _decode_header_value(raw_name.strip())
        if header_name is None:
            return "Mcp-Name header has a malformed base64 value"
        if header_name != body_name:
            return (
                f"Mcp-Name header value {header_name!r} does not match body "
                f"value {body_name!r}"
            )
        return None


def create_mcp_http_server(
    mcp_server: FormaMechMcpServer,
    *,
    token: str | None,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_hosts: Iterable[str] = (),
    allowed_origins: Iterable[str] = (),
    max_body_bytes: int = MAX_MCP_HTTP_BODY_BYTES,
) -> FormaMechMcpHttpServer:
    """Create a bound :class:`FormaMechMcpHttpServer` ready for ``serve_forever()``.

    ``token`` is the bearer token clients must send; ``None`` turns
    authentication off and is refused unless ``host`` is a loopback address.
    The loopback names are always allowed as ``Host``; a non-loopback bind
    address is added too. ``allowed_origins`` lists browser origins (for
    example ``http://localhost:6274`` for a local inspector) that may call the
    server; requests without an ``Origin`` header, which is how desktop and
    CLI clients connect, are not affected.
    """
    loopback = host in ("127.0.0.1", "localhost", "::1")
    if token is None and not loopback:
        raise ValueError("authentication can only be turned off on a loopback host")
    hosts = [*LOOPBACK_HOSTS, *allowed_hosts]
    if not loopback:
        hosts.append(f"[{host}]" if ":" in host else host)
    return FormaMechMcpHttpServer(
        (host, int(port)),
        mcp_server,
        token=token,
        allowed_hosts=hosts,
        allowed_origins=allowed_origins,
        max_body_bytes=max_body_bytes,
    )


def serve_mcp_http(
    mcp_server: FormaMechMcpServer,
    *,
    token: str | None,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_hosts: Iterable[str] = (),
    allowed_origins: Iterable[str] = (),
) -> None:
    """Run the stateless Streamable HTTP MCP server until interrupted."""
    httpd = create_mcp_http_server(
        mcp_server,
        token=token,
        host=host,
        port=port,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


__all__ = (
    "LOOPBACK_HOSTS",
    "MAX_MCP_HTTP_BODY_BYTES",
    "FormaMechMcpHttpServer",
    "create_mcp_http_server",
    "serve_mcp_http",
)
