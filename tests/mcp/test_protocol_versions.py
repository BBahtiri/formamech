"""Dual-era protocol handling in ``FormaMechMcpServer`` itself (any transport, stdio too)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from piginot.mcp_server import (
    LEGACY_PROTOCOL_VERSIONS,
    MODERN_PROTOCOL_VERSIONS,
    UNSUPPORTED_PROTOCOL_VERSION_ERROR,
    FormaMechMcpServer,
    negotiate_legacy_protocol_version,
)

MODERN = MODERN_PROTOCOL_VERSIONS[0]


def _meta(version: str = MODERN) -> dict[str, Any]:
    return {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientInfo": {"name": "modern-agent", "version": "3"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }


def test_negotiation_echoes_supported_and_falls_back() -> None:
    assert negotiate_legacy_protocol_version("2025-06-18") == "2025-06-18"
    assert negotiate_legacy_protocol_version("2024-11-05") == "2024-11-05"
    assert (
        negotiate_legacy_protocol_version("1999-01-01") == LEGACY_PROTOCOL_VERSIONS[0]
    )
    assert negotiate_legacy_protocol_version(None) == LEGACY_PROTOCOL_VERSIONS[0]


def test_modern_request_skips_strict_lifecycle(tmp_path: Path) -> None:
    server = FormaMechMcpServer(tmp_path, profile="oracle", strict_lifecycle=True)
    # A legacy request before initialize is refused under strict lifecycle ...
    legacy = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert legacy is not None and legacy["error"]["code"] == -32002
    # ... a modern one is stateless and served.
    modern = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {"_meta": _meta()},
        }
    )
    assert modern is not None
    assert len(modern["result"]["tools"]) == 5
    assert modern["result"]["resultType"] == "complete"


def test_modern_client_info_names_the_ledger_client(tmp_path: Path) -> None:
    server = FormaMechMcpServer(tmp_path, profile="oracle")
    server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {"_meta": _meta()},
        }
    )
    assert server._client_info == {"name": "modern-agent", "version": "3"}


def test_modern_resource_not_found_is_invalid_params(tmp_path: Path) -> None:
    server = FormaMechMcpServer(tmp_path, profile="full")
    params = {"uri": "formamech://nope", "_meta": _meta()}
    modern = server.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": params}
    )
    assert modern is not None and modern["error"]["code"] == -32602
    legacy = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "resources/read",
            "params": {"uri": "formamech://nope"},
        }
    )
    assert legacy is not None and legacy["error"]["code"] == -32002


def test_unsupported_modern_version_lists_supported(tmp_path: Path) -> None:
    server = FormaMechMcpServer(tmp_path, profile="oracle")
    response = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {"_meta": _meta("2025-11-25")},
        }
    )
    # 2025-11-25 is legacy: it negotiates with initialize, not per-request _meta.
    assert response is not None
    assert response["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION_ERROR
    assert MODERN in response["error"]["data"]["supported"]


def test_stdio_dual_era_probe_then_modern_call(tmp_path: Path) -> None:
    server = FormaMechMcpServer(tmp_path, profile="oracle")
    lines = "\n".join(
        json.dumps(m)
        for m in (
            {
                "jsonrpc": "2.0",
                "id": "d",
                "method": "server/discover",
                "params": {"_meta": _meta()},
            },
            {
                "jsonrpc": "2.0",
                "id": "l",
                "method": "prompts/list",
                "params": {"_meta": _meta()},
            },
        )
    )
    out = io.StringIO()
    server.serve_stdio(stdin=io.StringIO(lines + "\n"), stdout=out)
    discover, prompts = (json.loads(x) for x in out.getvalue().splitlines())
    assert MODERN in discover["result"]["supportedVersions"]
    assert "2024-11-05" in discover["result"]["supportedVersions"]
    assert prompts["result"]["cacheScope"] == "private"


def test_session_status_reports_negotiated_version(tmp_path: Path) -> None:
    server = FormaMechMcpServer(tmp_path, profile="oracle")
    assert server.session_snapshot().metadata["protocol_version"] is None
    server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )
    assert server.session_snapshot().metadata["protocol_version"] == "2025-06-18"
