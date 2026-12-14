"""The reference solver over HTTP, and in the jobs that spend the solves."""

from __future__ import annotations

import stat
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from piginot.reference_solvers import CALCULIX_ENV_VAR  # noqa: E402
from piginot.workbench_api import doctor  # noqa: E402
from piginot.workbench_api.app import API_PREFIX, create_app  # noqa: E402
from piginot.workbench_api.jobs import JobStore  # noqa: E402

POSIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32", reason="script stand-in for ccx"
)
TOKEN = "t0ken"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _fake_ccx(path: Path) -> Path:
    path.write_text(
        f"#!{sys.executable}\nprint('This is Version 9.9')\n", encoding="utf-8"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        tmp_path / "ws", token=TOKEN, allowed_hosts=("testserver",), start_jobs=False
    )
    return TestClient(app)


def test_the_solver_list_needs_the_token_and_defaults_to_the_built_in_solver(
    client: TestClient,
) -> None:
    assert client.get(f"{API_PREFIX}/reference-solvers").status_code == 401
    body = client.get(f"{API_PREFIX}/reference-solvers", headers=AUTH).json()
    assert body["selected"] == body["default"] == "formamech-fem-3d"
    by_id = {s["id"]: s for s in body["solvers"]}
    assert by_id["formamech-fem-3d"]["status"] == "ready"
    assert by_id["abaqus-cli"]["selectable"] is False and by_id["abaqus-cli"]["reason"]


def test_reading_the_list_does_not_touch_the_ledger(client: TestClient) -> None:
    for _ in range(3):
        client.get(f"{API_PREFIX}/reference-solvers", headers=AUTH)
    assert client.get(f"{API_PREFIX}/ledger", headers=AUTH).json()["total"] == 0


@POSIX_ONLY
def test_choosing_a_solver_is_a_ledger_entry_and_shows_in_the_list(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv(CALCULIX_ENV_VAR, str(_fake_ccx(tmp_path / "bin" / "ccx")))
    resp = client.post(
        f"{API_PREFIX}/capabilities/validate.select_reference_solver/invoke",
        json={"arguments": {"solver": "calculix-ccx"}},
        headers=AUTH,
    )
    assert resp.status_code == 200 and resp.json()["ok"] is True
    listed = client.get(f"{API_PREFIX}/reference-solvers", headers=AUTH).json()
    assert listed["selected"] == "calculix-ccx"
    ccx = next(s for s in listed["solvers"] if s["id"] == "calculix-ccx")
    assert ccx["version"] == "9.9" and ccx["status"] == "ready"
    ledger = client.get(f"{API_PREFIX}/ledger", headers=AUTH).json()
    assert ledger["total"] == 1
    assert ledger["entries"][0]["capability"] == "validate.select_reference_solver"
    assert ledger["entries"][0]["resolved_arguments"] == {
        "reference_solver": "calculix-ccx"
    }
    assert client.post(f"{API_PREFIX}/ledger/verify", headers=AUTH).json()["ok"] is True


def test_a_refused_choice_is_a_422_envelope_with_the_reason(client: TestClient) -> None:
    resp = client.post(
        f"{API_PREFIX}/capabilities/validate.select_reference_solver/invoke",
        json={"arguments": {"solver": "abaqus-cli"}},
        headers=AUTH,
    )
    body = resp.json()
    assert resp.status_code == 422 and body["ok"] is False
    assert (
        body["error_code"] == "BACKEND_UNAVAILABLE"
        and "licensed Abaqus" in body["error_message"]
    )
    listed = client.get(f"{API_PREFIX}/reference-solvers", headers=AUTH).json()
    assert listed["selected"] == "formamech-fem-3d"


def test_the_capabilities_belong_to_the_validate_page(client: TestClient) -> None:
    caps = client.get(
        f"{API_PREFIX}/capabilities", params={"page": "validate"}, headers=AUTH
    ).json()
    names = {c["name"] for c in caps}
    assert {
        "validate.list_reference_solvers",
        "validate.select_reference_solver",
    } <= names


def test_the_preflight_report_lists_solvers_without_counting_them_against_all_ok() -> (
    None
):
    report = doctor.run_checks()
    ids = [s["id"] for s in report["reference_solvers"]]
    assert ids[0] == "formamech-fem-3d" and "calculix-ccx" in ids
    assert report["all_ok"] == all(c["ok"] for c in report["checks"])


@POSIX_ONLY
def test_a_job_sees_the_choice_made_in_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qualification runs as a job, in another process: it must use the project's solver."""
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv(CALCULIX_ENV_VAR, str(_fake_ccx(tmp_path / "bin" / "ccx")))
    root = tmp_path / "ws"
    app = create_app(root, token=None, allowed_hosts=("localhost",), start_jobs=True)
    with TestClient(app, base_url="http://localhost") as client:
        chose = client.post(
            f"{API_PREFIX}/capabilities/validate.select_reference_solver/invoke",
            json={"arguments": {"solver": "calculix-ccx"}},
        )
        assert chose.json()["ok"] is True
        job = client.post(
            f"{API_PREFIX}/jobs", json={"capability": "validate.list_reference_solvers"}
        ).json()
        store: JobStore = app.state.jobs
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if store.get(job["id"])["state"] in (
                "SUCCEEDED",
                "FAILED",
                "REFUSED",
                "CANCELLED",
            ):
                break
            time.sleep(0.3)
        result = store.result(job["id"])
    assert result is not None and result["ok"] is True, result
    assert result["result"]["selected"] == "calculix-ccx"
