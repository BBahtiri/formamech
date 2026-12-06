"""Zero-dependency stateless Streamable HTTP transport for FormaMech MCP (W1.2).

Serves JSON-RPC 2.0 MCP frames over ``POST /mcp`` and health telemetry over
``GET /health`` using Python's stdlib :class:`http.server.ThreadingHTTPServer`,
binding strictly to localhost (``127.0.0.1``) by default with bounded payload
sizes and thread-safe dispatch into :class:`~piginot.mcp_server.FormaMechMcpServer`.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from piginot.mcp_server import FormaMechMcpServer

MAX_MCP_HTTP_BODY_BYTES: Final = 2 * 1024 * 1024  # 2 MiB hard request cap


class FormaMechMcpHttpServer(ThreadingHTTPServer):
    """Thread-safe stateless Streamable HTTP MCP server wrapping ``FormaMechMcpServer``."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        mcp_server: FormaMechMcpServer,
        *,
        max_body_bytes: int = MAX_MCP_HTTP_BODY_BYTES,
    ) -> None:
        self.mcp_server = mcp_server
        self.max_body_bytes = int(max_body_bytes)
        self.dispatch_lock = threading.Lock()
        super().__init__(server_address, _McpStreamableHandler)


class _McpStreamableHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 handler for stateless Streamable HTTP MCP (``POST /mcp``, ``GET /health``)."""

    server: FormaMechMcpHttpServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep stdout/stderr clean during CLI & test execution

    def _send_json(self, status: int, payload: Mapping[str, Any] | None) -> None:
        from piginot.mcp_server import MCP_PROTOCOL_VERSION

        body = (
            b""
            if payload is None
            else (json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8"))
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Mcp-Protocol-Version", MCP_PROTOCOL_VERSION)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "transport": "streamable-http",
                    "tool_count": len(self.server.mcp_server.list_tools()),
                    "profile": self.server.mcp_server.profile,
                },
            )
            return
        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "not_found", "hint": "Use POST /mcp or GET /health"},
        )

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/mcp":
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "error": "not_found",
                    "hint": "Send JSON-RPC 2.0 payloads to POST /mcp",
                },
            )
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "invalid Content-Length"},
                },
            )
            return
        if length < 0 or length > self.server.max_body_bytes:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": f"payload size {length} exceeds max {self.server.max_body_bytes} bytes",
                    },
                },
            )
            return
        raw = self.rfile.read(length)
        try:
            msg = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"parse error: {exc}"},
                },
            )
            return
        if not isinstance(msg, Mapping):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": "JSON-RPC message must be an object",
                    },
                },
            )
            return

        with self.server.dispatch_lock:
            response = self.server.mcp_server.handle_message(msg)
        if response is None:
            self._send_json(HTTPStatus.ACCEPTED, None)
            return
        self._send_json(HTTPStatus.OK, response)


def create_mcp_http_server(
    mcp_server: FormaMechMcpServer,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    max_body_bytes: int = MAX_MCP_HTTP_BODY_BYTES,
) -> FormaMechMcpHttpServer:
    """Create a bound :class:`FormaMechMcpHttpServer` ready for ``serve_forever()``."""
    return FormaMechMcpHttpServer(
        (host, int(port)), mcp_server, max_body_bytes=max_body_bytes
    )


def serve_mcp_http(
    mcp_server: FormaMechMcpServer,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Run the stateless Streamable HTTP MCP server until interrupted."""
    httpd = create_mcp_http_server(mcp_server, host=host, port=port)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


__all__ = (
    "MAX_MCP_HTTP_BODY_BYTES",
    "FormaMechMcpHttpServer",
    "create_mcp_http_server",
    "serve_mcp_http",
)
