"""Security guards and protocol-version handling of the Streamable HTTP MCP transport.

The server must not be drivable by a web page open in the user's browser
(DNS rebinding, CORS "simple" requests), and it must speak both the stateless
2026-07-28 revision and the legacy ``initialize``-based revisions.
"""

from __future__ import annotations

import base64
import http.client
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from piginot.mcp.http_transport import FormaMechMcpHttpServer, create_mcp_http_server
from piginot.mcp_server import (
    HEADER_MISMATCH_ERROR,
    LEGACY_PROTOCOL_VERSIONS,
    MODERN_PROTOCOL_VERSIONS,
    SUPPORTED_PROTOCOL_VERSIONS,
    UNSUPPORTED_PROTOCOL_VERSION_ERROR,
    FormaMechMcpServer,
)

TOKEN = "s3cret-token"
MODERN = MODERN_PROTOCOL_VERSIONS[0]
AUTH = {"Authorization": f"Bearer {TOKEN}"}
JSON = {"Content-Type": "application/json"}


@pytest.fixture
def httpd(tmp_path: Path) -> Iterator[FormaMechMcpHttpServer]:
    server = create_mcp_http_server(
        FormaMechMcpServer(tmp_path, profile="oracle"),
        token=TOKEN,
        host="127.0.0.1",
        port=0,
        allowed_origins=("http://localhost:6274",),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _request(
    server: FormaMechMcpHttpServer,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any] | None]:
    port = int(server.server_address[1])
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        return (
            resp.status,
            {k.lower(): v for k, v in resp.getheaders()},
            json.loads(raw) if raw else None,
        )
    finally:
        conn.close()


def _post(
    server: FormaMechMcpHttpServer,
    message: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any] | None]:
    merged = {**JSON, **AUTH, **(headers or {})}
    return _request(
        server, "POST", "/mcp", body=json.dumps(message).encode(), headers=merged
    )


def _modern(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    body_params = dict(params or {})
    body_params["_meta"] = {
        "io.modelcontextprotocol/protocolVersion": MODERN,
        "io.modelcontextprotocol/clientInfo": {"name": "probe", "version": "1"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    return {"jsonrpc": "2.0", "id": 7, "method": method, "params": body_params}


def _modern_headers(method: str, name: str | None = None) -> dict[str, str]:
    headers = {"MCP-Protocol-Version": MODERN, "Mcp-Method": method}
    if name is not None:
        headers["Mcp-Name"] = name
    return headers


TOOLS_LIST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}


# ---- browser and network guards ------------------------------------------


def test_missing_or_wrong_token_is_refused(httpd: FormaMechMcpHttpServer) -> None:
    status, headers, body = _post(httpd, TOOLS_LIST, headers={"Authorization": ""})
    assert status == 401
    assert headers["www-authenticate"].startswith("Bearer")
    assert body is not None and "token" in body["error"]["message"]

    status, _, _ = _post(httpd, TOOLS_LIST, headers={"Authorization": "Bearer nope"})
    assert status == 401


def test_foreign_origin_is_forbidden_before_auth(
    httpd: FormaMechMcpHttpServer,
) -> None:
    # A page on another site, even one that somehow learned the token.
    status, _, body = _post(httpd, TOOLS_LIST, headers={"Origin": "https://evil.test"})
    assert status == 403
    assert body is not None and body["id"] is None
    assert "origin" in body["error"]["message"]


def test_allowed_origin_and_no_origin_pass(httpd: FormaMechMcpHttpServer) -> None:
    status, _, body = _post(
        httpd, TOOLS_LIST, headers={"Origin": "http://localhost:6274"}
    )
    assert status == 200 and body is not None and len(body["result"]["tools"]) == 5
    status, _, _ = _post(httpd, TOOLS_LIST)
    assert status == 200


def test_dns_rebinding_host_is_forbidden(httpd: FormaMechMcpHttpServer) -> None:
    status, _, body = _post(httpd, TOOLS_LIST, headers={"Host": "attacker.test:8765"})
    assert status == 403
    assert body is not None and "host" in body["error"]["message"]
    status, _, _ = _request(
        httpd, "GET", "/health", headers={"Host": "attacker.test:8765"}
    )
    assert status == 403


def test_text_plain_simple_request_is_refused(httpd: FormaMechMcpHttpServer) -> None:
    # A browser fetch with text/plain skips the CORS preflight; refuse it.
    status, _, body = _request(
        httpd,
        "POST",
        "/mcp",
        body=json.dumps(TOOLS_LIST).encode(),
        headers={**AUTH, "Content-Type": "text/plain"},
    )
    assert status == 415
    assert body is not None and "application/json" in body["error"]["message"]


def test_json_with_charset_is_accepted(httpd: FormaMechMcpHttpServer) -> None:
    status, _, _ = _post(
        httpd,
        TOOLS_LIST,
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    assert status == 200


def test_get_and_delete_on_mcp_are_405(httpd: FormaMechMcpHttpServer) -> None:
    for verb in ("GET", "DELETE"):
        status, headers, _ = _request(httpd, verb, "/mcp")
        assert status == 405
        assert headers["allow"] == "POST"


def test_health_needs_no_token_but_reports_auth(
    httpd: FormaMechMcpHttpServer,
) -> None:
    status, _, body = _request(httpd, "GET", "/health")
    assert status == 200 and body is not None
    assert body["auth"] == "bearer"


def test_auth_off_is_refused_on_a_public_bind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="loopback"):
        create_mcp_http_server(
            FormaMechMcpServer(tmp_path, profile="oracle"),
            token=None,
            host="0.0.0.0",
            port=0,
        )


# ---- modern (2026-07-28) requests -----------------------------------------


def test_server_discover_lists_every_supported_version(
    httpd: FormaMechMcpHttpServer,
) -> None:
    status, headers, body = _post(
        httpd, _modern("server/discover"), _modern_headers("server/discover")
    )
    assert status == 200 and body is not None
    result = body["result"]
    assert result["supportedVersions"] == list(SUPPORTED_PROTOCOL_VERSIONS)
    assert result["resultType"] == "complete"
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == (
        "formamech-mcp"
    )
    assert result["ttlMs"] > 0 and result["cacheScope"] == "private"
    assert headers["mcp-protocol-version"] == MODERN


def test_modern_tools_call_without_handshake(httpd: FormaMechMcpHttpServer) -> None:
    message = _modern(
        "tools/call",
        {
            "name": "verify_cad_physics",
            "arguments": {
                "brick_dims_mm": {"lx": 20.0, "ly": 10.0, "lz": 10.0},
                "nx": 2,
                "ny": 2,
                "nz": 2,
                "loads": {"ux_mm": 0.1},
                "youngs_modulus_mpa": 1000.0,
                "poisson_ratio": 0.30,
                "allowable_von_mises_mpa": 50.0,
            },
        },
    )
    status, _, body = _post(
        httpd, message, _modern_headers("tools/call", "verify_cad_physics")
    )
    assert status == 200 and body is not None
    assert body["result"]["isError"] is False
    assert body["result"]["resultType"] == "complete"
    assert "ttlMs" not in body["result"]


def test_base64_encoded_name_header_is_decoded(
    httpd: FormaMechMcpHttpServer,
) -> None:
    uri = "formamech://session/status"
    encoded = "=?base64?" + base64.b64encode(uri.encode()).decode() + "?="
    status, _, body = _post(
        httpd,
        _modern("resources/read", {"uri": uri}),
        _modern_headers("resources/read", encoded),
    )
    assert status == 200, body


@pytest.mark.parametrize(
    ("headers", "fragment"),
    [
        ({"Mcp-Method": "tools/list"}, "MCP-Protocol-Version header is missing"),
        (
            {"MCP-Protocol-Version": "2025-11-25", "Mcp-Method": "tools/list"},
            "does not match body value",
        ),
        ({"MCP-Protocol-Version": MODERN}, "Mcp-Method header is missing"),
        (
            {"MCP-Protocol-Version": MODERN, "Mcp-Method": "prompts/list"},
            "Mcp-Method header value",
        ),
    ],
)
def test_header_body_mismatch_is_rejected(
    httpd: FormaMechMcpHttpServer, headers: dict[str, str], fragment: str
) -> None:
    status, _, body = _post(httpd, _modern("tools/list"), headers)
    assert status == 400 and body is not None
    assert body["error"]["code"] == HEADER_MISMATCH_ERROR
    assert fragment in body["error"]["message"]


def test_name_header_must_match_tool_name(httpd: FormaMechMcpHttpServer) -> None:
    message = _modern("tools/call", {"name": "verify_cad_physics", "arguments": {}})
    status, _, body = _post(httpd, message, _modern_headers("tools/call", "other"))
    assert status == 400 and body is not None
    assert body["error"]["code"] == HEADER_MISMATCH_ERROR
    status, _, body = _post(httpd, message, _modern_headers("tools/call"))
    assert status == 400 and body is not None
    assert "Mcp-Name header is missing" in body["error"]["message"]


def test_unknown_modern_version_is_unsupported(
    httpd: FormaMechMcpHttpServer,
) -> None:
    message = _modern("tools/list")
    message["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] = "2099-01-01"
    status, _, body = _post(
        httpd,
        message,
        {"MCP-Protocol-Version": "2099-01-01", "Mcp-Method": "tools/list"},
    )
    assert status == 400 and body is not None
    assert body["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION_ERROR
    assert body["error"]["data"]["requested"] == "2099-01-01"
    assert body["error"]["data"]["supported"] == list(SUPPORTED_PROTOCOL_VERSIONS)


def test_modern_unknown_method_is_404(httpd: FormaMechMcpHttpServer) -> None:
    status, _, body = _post(httpd, _modern("ping"), _modern_headers("ping"))
    assert status == 404 and body is not None
    assert body["error"]["code"] == -32601


# ---- legacy (initialize-based) requests ------------------------------------


def test_legacy_initialize_negotiates_the_requested_version(
    httpd: FormaMechMcpHttpServer,
) -> None:
    for requested in LEGACY_PROTOCOL_VERSIONS:
        status, _, body = _post(
            httpd,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": requested, "capabilities": {}},
            },
        )
        assert status == 200 and body is not None
        assert body["result"]["protocolVersion"] == requested


def test_legacy_initialize_with_unknown_version_gets_newest_legacy(
    httpd: FormaMechMcpHttpServer,
) -> None:
    status, _, body = _post(
        httpd,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": MODERN},
        },
    )
    assert status == 200 and body is not None
    assert body["result"]["protocolVersion"] == LEGACY_PROTOCOL_VERSIONS[0]


def test_legacy_header_with_unknown_version_is_400(
    httpd: FormaMechMcpHttpServer,
) -> None:
    status, _, body = _post(httpd, TOOLS_LIST, {"MCP-Protocol-Version": "1999-01-01"})
    assert status == 400 and body is not None
    assert body["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION_ERROR


def test_modern_header_with_legacy_body_is_a_mismatch(
    httpd: FormaMechMcpHttpServer,
) -> None:
    status, _, body = _post(httpd, TOOLS_LIST, {"MCP-Protocol-Version": MODERN})
    assert status == 400 and body is not None
    assert body["error"]["code"] == HEADER_MISMATCH_ERROR


def test_legacy_notification_gets_202(httpd: FormaMechMcpHttpServer) -> None:
    status, _, body = _post(
        httpd,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"MCP-Protocol-Version": "2025-06-18"},
    )
    assert status == 202 and body is None


# ---- formamech mcp serve --transport http ----------------------------------


class _FakeHttpd:
    """Stands in for the HTTP server so the CLI returns instead of serving."""

    server_address = ("127.0.0.1", 8765)

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def serve_forever(self) -> None:
        return None

    def server_close(self) -> None:
        return None


def _run_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str
) -> tuple[int, dict[str, Any]]:
    import piginot.mcp.http_transport as transport
    from piginot.cli import main

    seen: dict[str, Any] = {}

    def fake_create(_server: Any, **kwargs: Any) -> _FakeHttpd:
        if kwargs["token"] is None and kwargs["host"] not in ("127.0.0.1", "::1"):
            raise ValueError("authentication can only be turned off on a loopback host")
        seen.update(kwargs)
        return _FakeHttpd(**kwargs)

    monkeypatch.setattr(transport, "create_mcp_http_server", fake_create)
    code = main(
        [
            "mcp",
            "serve",
            "--workspace",
            str(tmp_path),
            "--transport",
            "http",
            "--profile",
            "oracle",
            *extra,
        ]
    )
    return code, seen


def test_cli_generates_and_prints_a_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("FORMAMECH_MCP_TOKEN", raising=False)
    code, seen = _run_cli(
        monkeypatch, tmp_path, "--allow-origin", "http://localhost:6274"
    )
    assert code == 0
    status = json.loads(capsys.readouterr().out.splitlines()[0])
    assert status["auth"] == "bearer" and status["token_source"] == "generated"
    assert status["token"] == seen["token"] and len(seen["token"]) >= 32
    assert status["url"] == "http://localhost:8765/mcp"
    assert seen["allowed_origins"] == ("http://localhost:6274",)


def test_cli_reads_the_token_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FORMAMECH_MCP_TOKEN", "fixed-token")
    code, seen = _run_cli(monkeypatch, tmp_path)
    assert code == 0 and seen["token"] == "fixed-token"
    captured = capsys.readouterr()
    status = json.loads(captured.out.splitlines()[0])
    # The token from the environment is never echoed.
    assert status["token_source"] == "env" and "token" not in status
    assert "fixed-token" not in captured.out + captured.err


def test_cli_refuses_no_auth_on_a_public_bind(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _ = _run_cli(monkeypatch, tmp_path, "--host", "0.0.0.0", "--no-auth")
    assert code != 0
    assert "loopback" in capsys.readouterr().err
