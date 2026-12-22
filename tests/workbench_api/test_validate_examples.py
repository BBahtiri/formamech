"""The synthetic examples behind the Validate page must be accepted by the capabilities."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from piginot.workbench_api.app import API_PREFIX, create_app  # noqa: E402
from piginot.workbench_api.validation_examples import EXAMPLE_KINDS  # noqa: E402

TOKEN = "t0ken"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        tmp_path / "ws", token=TOKEN, allowed_hosts=("testserver",), start_jobs=False
    )
    return TestClient(app)


def _install(client: TestClient, kind: str) -> str:
    doc = client.get(f"{API_PREFIX}/examples/{kind}", headers=AUTH)
    assert doc.status_code == 200
    assert "SYNTHETIC" in doc.json()["_note"]
    up = client.put(
        f"{API_PREFIX}/project/uploads/example_{kind}.json",
        headers=AUTH,
        content=json.dumps(doc.json()),
    )
    assert up.status_code == 200
    return str(up.json()["path"])


def _invoke(
    client: TestClient, name: str, args: dict[str, object]
) -> dict[str, object]:
    resp = client.post(
        f"{API_PREFIX}/capabilities/{name}/invoke",
        headers=AUTH,
        json={"arguments": args},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()  # type: ignore[no-any-return]


def test_unknown_example_is_404(client: TestClient) -> None:
    resp = client.get(f"{API_PREFIX}/examples/nope", headers=AUTH)
    assert resp.status_code == 404


def test_component_test_example_grounds_and_plans(client: TestClient) -> None:
    path = _install(client, "component_tests")
    grounded = _invoke(
        client, "validate.ground_surrogate_with_tests", {"dataset_json": path}
    )
    assert grounded["ok"] is True
    assert grounded["result"]["grounding_dossier"]["passed"] is True  # type: ignore[index]
    plan = _invoke(
        client,
        "active.recommend_physical_test",
        {"dataset_json": path, "batch_size": 2},
    )
    assert plan["ok"] is True
    assert len(plan["result"]["recommendations"]) == 2  # type: ignore[index]


def test_coupon_example_calibrates(client: TestClient) -> None:
    path = _install(client, "coupons")
    out = _invoke(client, "validate.experimental_vv10", {"dataset_path": path})
    assert out["ok"] is True
    result = out["result"]
    assert result["passed"] is True  # type: ignore[index]
    assert {p["name"] for p in result["calibrated_parameters"]} == {"c10", "c01"}  # type: ignore[index]


def test_external_surrogate_example_qualifies_without_a_physical_claim(
    client: TestClient,
) -> None:
    path = _install(client, "external_surrogate")
    out = _invoke(client, "validate.qualify_external_picp", {"input_path": path})
    assert out["ok"] is True
    result = out["result"]
    assert result["qualified"] is True  # type: ignore[index]
    tier = result["epistemic_assurance"]["2_experimental_validation"]  # type: ignore[index]
    assert tier["experimental_validation_tier"] == "UNVALIDATED"


def test_every_kind_has_an_example() -> None:
    assert set(EXAMPLE_KINDS) == {
        "component_tests",
        "coupons",
        "external_surrogate",
        "wrench_trace",
    }


def test_wrench_trace_example_imports(client: TestClient) -> None:
    path = _install(client, "wrench_trace")
    out = _invoke(client, "robotics.import_wrench_trace", {"input_path": path})
    assert out["ok"] is True
    result = out["result"]
    assert result["sample_count"] == 240  # type: ignore[index]
    assert result["peak_force_n"] > 2.0  # type: ignore[index]
    # The next step finds the slip and the jam the example was made with.
    out = _invoke(client, "robotics.contact_log_check", {"input_path": path})
    assert out["ok"] is True
    result = out["result"]
    assert result["verdict"] == "slip_and_jam"  # type: ignore[index]
    assert result["slip"]["event_count"] == 1  # type: ignore[index]
    assert result["jam"]["jam_count"] == 1  # type: ignore[index]
    assert result["robot"] is None  # type: ignore[index]
