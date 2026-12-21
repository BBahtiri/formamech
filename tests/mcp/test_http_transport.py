"""Tests for stateless Streamable HTTP MCP transport (W1.2)."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

from piginot.mcp.http_transport import create_mcp_http_server
from piginot.mcp_server import FormaMechMcpServer

TOKEN = "test-token"


def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {TOKEN}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw else {})


def test_streamable_http_mcp_health_tools_list_and_call(tmp_path: Path) -> None:
    mcp_srv = FormaMechMcpServer(tmp_path, profile="oracle")
    httpd = create_mcp_http_server(mcp_srv, token=TOKEN, host="127.0.0.1", port=0)
    port = int(httpd.server_address[1])
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=5.0
        ) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["profile"] == "oracle"
            assert health["tool_count"] == 5

        status, init_res = _post_json(
            f"http://127.0.0.1:{port}/mcp",
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        assert status == 200
        assert init_res["result"]["serverInfo"]["name"] == "formamech-mcp"

        status, list_res = _post_json(
            f"http://127.0.0.1:{port}/mcp",
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert status == 200
        assert len(list_res["result"]["tools"]) == 5

        status, call_res = _post_json(
            f"http://127.0.0.1:{port}/mcp",
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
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
            },
        )
        assert status == 200
        assert call_res["result"]["isError"] is False
        assert call_res["result"]["structuredContent"]["structural_pass"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)
