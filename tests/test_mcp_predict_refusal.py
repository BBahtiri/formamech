"""A refused prediction says why and claims nothing, over MCP and the agent harness."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from formamech.mcp_server import FormaMechMcpServer

from piginot.harness import FormaMechAgentHarness

ROOT = Path(__file__).resolve().parents[1]
NOTCHED_REQUEST = ROOT / "bundles" / "requests" / "notched-in-domain.json"
OUT_OF_ENVELOPE = ROOT / "bundles" / "requests" / "notched-out-of-envelope.json"


def _inputs(path: Path) -> dict[str, dict[str, object]]:
    return dict(json.loads(path.read_text(encoding="utf-8"))["inputs"])


def test_mcp_refusal_carries_reason_codes_and_no_claim() -> None:
    server = FormaMechMcpServer(ROOT)
    refused = server.call_tool(
        "predict_verified",
        {
            "bundle_path": "bundles/notched-v1-cp-freeze",
            "inputs": _inputs(OUT_OF_ENVELOPE),
            "mode": "fast",
        },
    )
    assert refused["verdict"] == "REFUSED"
    assert refused["reason_codes"] == ["PARAMETER_OUT_OF_BOUNDS"]
    assert refused["claim_level"] == "NOT_VERIFIED"
    assert "not experimental validation" in refused["limitations"]
    [outside] = refused["out_of_envelope"]
    assert outside["name"] == "nominal_axial_strain"
    assert outside["value"] == 0.30
    assert outside["lower"] <= outside["upper"] < 0.30
    assert outside["unit"] == "1"
    receipt = refused["trust_receipt"]
    assert receipt["verification_tier"] == "REFUSED"
    assert receipt["claim_level"] == "NOT_VERIFIED"
    assert receipt["epistemic_scope"]["experimental_validation"] is False
    assert server.call_tool("verify_receipt", {"receipt": receipt})["verified"]


def test_mcp_served_prediction_keeps_the_bundle_claim() -> None:
    server = FormaMechMcpServer(ROOT)
    served = server.call_tool(
        "predict_verified",
        {
            "bundle_path": "bundles/notched-v1-cp-freeze",
            "inputs": _inputs(NOTCHED_REQUEST),
            "mode": "fast",
        },
    )
    assert served["verdict"] == "IN_DOMAIN"
    assert served["reason_codes"] == []
    assert served["out_of_envelope"] == []
    assert served["claim_level"] == "DEVELOPMENT_VERIFIED"
    assert served["trust_receipt"]["claim_level"] == "DEVELOPMENT_VERIFIED"


def test_harness_refusal_carries_reason_codes_and_no_claim(tmp_path: Path) -> None:
    shutil.copytree(
        ROOT / "bundles" / "notched-v1-cp-freeze",
        tmp_path / "bundles" / "notched-v1-cp-freeze",
    )
    harness = FormaMechAgentHarness(tmp_path)
    env = harness.invoke(
        "surrogate.predict_verified",
        {
            "bundle_path": "bundles/notched-v1-cp-freeze",
            "inputs": _inputs(OUT_OF_ENVELOPE),
            "mode": "fast",
        },
    )
    assert env.ok
    assert env.result["verdict"] == "REFUSED"
    assert env.result["reason_codes"] == ["PARAMETER_OUT_OF_BOUNDS"]
    assert env.result["claim_level"] == "NOT_VERIFIED"
    assert [o["name"] for o in env.result["out_of_envelope"]] == [
        "nominal_axial_strain"
    ]
    assert env.result["trust_receipt"]["claim_level"] == "NOT_VERIFIED"
