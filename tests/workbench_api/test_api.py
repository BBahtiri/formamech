"""HTTP contract tests for the Workbench API."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from piginot.workbench_api.app import API_PREFIX, create_app  # noqa: E402

TOKEN = "t0ken"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        tmp_path / "ws",
        token=TOKEN,
        allowed_hosts=("testserver",),
        start_jobs=False,
    )
    return TestClient(app)


def test_health_is_open_but_api_needs_token(client: TestClient) -> None:
    assert client.get(f"{API_PREFIX}/health").status_code == 200
    assert client.get(f"{API_PREFIX}/capabilities").status_code == 401
    assert client.get(f"{API_PREFIX}/capabilities", headers=AUTH).status_code == 200


def test_unknown_host_header_is_refused(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws", token=None, start_jobs=False)
    resp = TestClient(app).get(f"{API_PREFIX}/health")
    assert resp.status_code == 400  # DNS-rebinding guard: host "testserver" not allowed


def test_capability_list_matches_registry_and_has_pages(client: TestClient) -> None:
    from piginot.harness.catalog import build_default_registry

    expected = {c["name"] for c in build_default_registry().list_capabilities()}
    items = client.get(f"{API_PREFIX}/capabilities", headers=AUTH).json()
    assert {c["name"] for c in items} == expected
    assert all(c["page"] for c in items)
    filtered = client.get(
        f"{API_PREFIX}/capabilities", params={"page": "analysis"}, headers=AUTH
    ).json()
    assert filtered and all(c["page"] == "analysis" for c in filtered)
    found = client.get(
        f"{API_PREFIX}/capabilities", params={"search": "reuse"}, headers=AUTH
    ).json()
    assert any(c["name"] == "governance.decide_reuse" for c in found)


def test_describe_carries_schema_and_cost_class(client: TestClient) -> None:
    doc = client.get(
        f"{API_PREFIX}/capabilities/governance.decide_reuse", headers=AUTH
    ).json()
    assert doc["input_schema"]["required"] == ["costs", "expected_queries"]
    assert doc["cost_class"] == "ZERO_SOLVE"
    assert doc["page"] == "surrogate"
    assert (
        client.get(f"{API_PREFIX}/capabilities/nope.nope", headers=AUTH).status_code
        == 404
    )


def test_invoke_reuse_gate_and_refuse_bad_args(client: TestClient) -> None:
    ok = client.post(
        f"{API_PREFIX}/capabilities/governance.decide_reuse/invoke",
        headers=AUTH,
        json={
            "arguments": {
                "costs": {
                    "fem_seconds": 12.0,
                    "inference_seconds": 0.015,
                    "lora_adapt_seconds": 6.0,
                    "retrain_seconds": 1800.0,
                },
                "expected_queries": 500,
            }
        },
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["ok"] is True
    bad = client.post(
        f"{API_PREFIX}/capabilities/governance.decide_reuse/invoke",
        headers=AUTH,
        json={"arguments": {}},
    )
    assert bad.status_code == 422
    assert bad.json()["ok"] is False and bad.json()["error_code"]


def test_session_ledger_verifies_after_invoke(client: TestClient) -> None:
    client.post(
        f"{API_PREFIX}/capabilities/discover.capabilities/invoke",
        headers=AUTH,
        json={"arguments": {}},
    )
    ledger = client.get(f"{API_PREFIX}/ledger", headers=AUTH).json()
    assert ledger["total"] >= 1
    assert client.post(f"{API_PREFIX}/ledger/verify", headers=AUTH).json()["ok"] is True


def test_busy_session_returns_409(client: TestClient) -> None:
    jobs = client.app.state.jobs  # type: ignore[attr-defined]
    job = jobs.submit("discover.capabilities", {})
    import json

    path = jobs.jobs_dir / job["id"] / "job.json"
    doc = json.loads(path.read_text())
    doc["state"] = "RUNNING"
    path.write_text(json.dumps(doc))
    resp = client.post(
        f"{API_PREFIX}/capabilities/discover.capabilities/invoke",
        headers=AUTH,
        json={"arguments": {}},
    )
    assert resp.status_code == 409
    assert resp.json()["detail"]["error"] == "session_busy"


def test_upload_artifact_roundtrip_and_confinement(client: TestClient) -> None:
    up = client.put(
        f"{API_PREFIX}/project/uploads/part.step",
        headers=AUTH,
        content=b"ISO-10303-21;",
    )
    assert up.status_code == 200, up.text
    rel = up.json()["path"]
    assert rel == "uploads/part.step"
    got = client.get(f"{API_PREFIX}/project/artifacts/{rel}", headers=AUTH)
    assert got.content == b"ISO-10303-21;"
    esc = client.get(
        f"{API_PREFIX}/project/artifacts/%2e%2e/%2e%2e/etc/passwd", headers=AUTH
    )
    assert esc.status_code in (403, 404)
    bad_ext = client.put(
        f"{API_PREFIX}/project/uploads/evil.exe", headers=AUTH, content=b"x"
    )
    assert bad_ext.status_code == 415
    proj = client.get(f"{API_PREFIX}/project", headers=AUTH).json()
    assert [g["path"] for g in proj["geometry"]] == ["uploads/part.step"]


def test_unknown_job_is_404(client: TestClient) -> None:
    assert client.get(f"{API_PREFIX}/jobs/deadbeef", headers=AUTH).status_code == 404
    assert client.get(f"{API_PREFIX}/jobs/..%2f..", headers=AUTH).status_code in (
        404,
        422,
    )


def test_static_app_served_with_spa_fallback(tmp_path: Path) -> None:
    static = tmp_path / "dist"
    static.mkdir()
    (static / "index.html").write_text("<html>app</html>")
    (static / "a.js").write_text("console.log(1)")
    app = create_app(
        tmp_path / "ws",
        token=TOKEN,
        static_dir=static,
        allowed_hosts=("testserver",),
        start_jobs=False,
    )
    c = TestClient(app)
    assert c.get("/").text == "<html>app</html>"
    assert c.get("/projects/x").text == "<html>app</html>"
    assert c.get("/a.js").text == "console.log(1)"
    assert c.get("/api/v1/nope").status_code == 404


def test_measurements_and_reuse_curves_endpoints(client: TestClient) -> None:
    empty = client.get(f"{API_PREFIX}/project/measurements", headers=AUTH).json()
    assert empty["fem_seconds"] is None
    resp = client.post(
        f"{API_PREFIX}/reuse/curves",
        headers=AUTH,
        json={
            "costs": {
                "fem_seconds": 12.0,
                "inference_seconds": 0.015,
                "lora_adapt_seconds": 6.0,
                "retrain_seconds": 1800.0,
            },
            "revision": "parameter_shift",
            "expected_queries": 500,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["decision"]["option"] and len(body["queries"]) > 10
    bad = client.post(
        f"{API_PREFIX}/reuse/curves",
        headers=AUTH,
        json={"costs": {"fem_seconds": 1.0}, "revision": "none"},
    )
    assert bad.status_code == 422


def test_fields_endpoint_returns_arrays_and_confines_paths(client: TestClient) -> None:
    np = pytest.importorskip("numpy")
    root = Path(client.app.state.project.root)  # type: ignore[attr-defined]
    target = root / "study_3d" / "results_3d"
    target.mkdir(parents=True)
    np.savez(
        target / "latest.npz",
        nodal_von_mises_mpa=np.array([1.0, 2.5, 4.0]),
        nodal_displacement=np.zeros((3, 3)),
        label=np.array(["skip-me"]),
        solid_element_mask=np.array([True, False, True]),
    )
    rel = "study_3d/results_3d/latest.npz"
    got = client.get(f"{API_PREFIX}/project/fields", params={"path": rel}, headers=AUTH)
    assert got.status_code == 200, got.text
    fields = got.json()["fields"]
    assert fields["nodal_von_mises_mpa"]["max"] == 4.0
    assert fields["nodal_displacement"]["shape"] == [3, 3]
    assert "label" not in fields
    assert fields["solid_element_mask"]["data"] == [1.0, 0.0, 1.0]
    esc = client.get(
        f"{API_PREFIX}/project/fields", params={"path": "../x.npz"}, headers=AUTH
    )
    assert esc.status_code == 403
    notnpz = client.get(
        f"{API_PREFIX}/project/fields", params={"path": "a.txt"}, headers=AUTH
    )
    assert notnpz.status_code == 404


def test_project_files_lists_filters_and_hides_metadata(
    client: TestClient, tmp_path: Path
) -> None:
    root = tmp_path / "ws"
    (root / "data").mkdir()
    (root / "data" / "obs.npz").write_bytes(b"x")
    (root / "data" / "op.pt").write_bytes(b"x")
    (root / "notes.txt").write_text("hi")
    (root / ".formamech-agent").mkdir()
    (root / ".formamech-agent" / "secret.pt").write_bytes(b"x")
    everything = client.get(f"{API_PREFIX}/project/files", headers=AUTH).json()
    paths = {r["path"] for r in everything}
    assert {"data/obs.npz", "data/op.pt", "notes.txt"} <= paths
    assert not any(p.startswith(".formamech-agent") for p in paths)
    only = client.get(
        f"{API_PREFIX}/project/files", headers=AUTH, params={"suffix": ".pt, .pth"}
    ).json()
    assert [r["path"] for r in only] == ["data/op.pt"]
    assert client.get(f"{API_PREFIX}/project/files").status_code == 401


def test_upload_accepts_safetensors_but_not_pickle_checkpoints(
    client: TestClient, tmp_path: Path
) -> None:
    res = client.put(
        f"{API_PREFIX}/project/uploads/op.safetensors", headers=AUTH, content=b"weights"
    )
    assert res.status_code == 200, res.text
    assert (tmp_path / "ws" / res.json()["path"]).read_bytes() == b"weights"
    for name in ("op.pt", "op.pth"):
        refused = client.put(
            f"{API_PREFIX}/project/uploads/{name}", headers=AUTH, content=b"weights"
        )
        assert refused.status_code == 415, name


def test_sha256_endpoint_hashes_and_confines(
    client: TestClient, tmp_path: Path
) -> None:
    import hashlib

    root = tmp_path / "ws"
    (root / "a").mkdir()
    (root / "a" / "model.bin").write_bytes(b"abc")
    ok = client.get(
        f"{API_PREFIX}/project/sha256", headers=AUTH, params={"path": "a/model.bin"}
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert ok.json()["bytes"] == 3
    esc = client.get(
        f"{API_PREFIX}/project/sha256", headers=AUTH, params={"path": "../x"}
    )
    assert esc.status_code == 403
    missing = client.get(
        f"{API_PREFIX}/project/sha256", headers=AUTH, params={"path": "nope"}
    )
    assert missing.status_code == 404
    folder = client.get(
        f"{API_PREFIX}/project/sha256", headers=AUTH, params={"path": "a"}
    )
    assert folder.status_code == 404


def test_ledger_tail_returns_the_newest_entries(client: TestClient) -> None:
    for _ in range(3):
        res = client.post(
            f"{API_PREFIX}/capabilities/governance.verify_session_ledger/invoke",
            headers=AUTH,
            json={"arguments": {}},
        )
        assert res.status_code == 200, res.text
    everything = client.get(f"{API_PREFIX}/ledger", headers=AUTH).json()
    assert everything["total"] == 3
    tail = client.get(
        f"{API_PREFIX}/ledger", headers=AUTH, params={"limit": 2, "tail": True}
    ).json()
    assert [e["index"] for e in tail["entries"]] == [
        e["index"] for e in everything["entries"][-2:]
    ]


def test_robot_status_endpoint_reads_the_project_and_confines_paths(
    client: TestClient, tmp_path: Path
) -> None:
    url = f"{API_PREFIX}/robot/status"
    empty = client.get(url, headers=AUTH).json()
    assert empty["robot"] is None
    assert empty["next_steps"][0]["capability"] == "robotics.import_robot"

    imported = client.post(
        f"{API_PREFIX}/capabilities/robotics.import_robot/invoke",
        json={"arguments": {"builtin": "demo_arm_6dof"}},
        headers=AUTH,
    ).json()
    assert imported["ok"], imported
    doc = client.get(url, headers=AUTH).json()
    file = doc["robot"]["file"]
    assert (doc["robot"]["joints"], doc["robots"]) == (6, [file])
    absolute = client.get(
        url, params={"robot": str(tmp_path / "ws" / file)}, headers=AUTH
    )
    assert absolute.json()["robot"]["file"] == file
    # Showing the card is not a run: only the import is in the ledger.
    entries = client.get(f"{API_PREFIX}/ledger", headers=AUTH).json()["entries"]
    assert [e["capability"] for e in entries] == ["robotics.import_robot"]

    def status(robot: str) -> int:
        return client.get(url, params={"robot": robot}, headers=AUTH).status_code

    assert status("robots/none.robot.json") == 404
    assert status("../other/arm.robot.json") == 403
    (tmp_path / "ws" / "robots" / "bad.robot.json").write_text("{}")
    assert status("robots/bad.robot.json") == 422


def test_part_check_capabilities_are_listed_on_their_pages(client: TestClient) -> None:
    items = {
        c["name"]: c
        for c in client.get(f"{API_PREFIX}/capabilities", headers=AUTH).json()
    }
    assert items["cad.set_design_brief_3d"]["page"] == "geometry"
    assert items["cad.list_faces_3d"]["page"] == "geometry"
    assert items["certify.check_part_3d"]["page"] == "certify"
    assert items["certify.check_part_3d"]["cost_class"] == "SOLVER_ORACLE"
    doc = client.get(
        f"{API_PREFIX}/capabilities/cad.set_design_brief_3d", headers=AUTH
    ).json()
    presets = doc["input_schema"]["properties"]["material"]["properties"]["preset"][
        "x-presets"
    ]
    assert presets["steel-s355"]["allowable_von_mises_mpa"] == 355.0


def test_candidate_capabilities_are_listed_on_the_design_page(
    client: TestClient,
) -> None:
    items = {
        c["name"]: c
        for c in client.get(f"{API_PREFIX}/capabilities", headers=AUTH).json()
    }
    assert items["design.rank_candidates_3d"]["page"] == "design"
    assert items["design.rank_candidates_3d"]["cost_class"] == "SOLVER_ORACLE"
    assert items["design.adopt_candidate_3d"]["page"] == "design"
    doc = client.get(
        f"{API_PREFIX}/capabilities/design.rank_candidates_3d", headers=AUTH
    ).json()
    family = doc["input_schema"]["properties"]["families"]["items"]["properties"][
        "family"
    ]
    assert "parametric-l-bracket" in family["enum"]


def test_ledger_lineage_lists_the_files_runs_wrote(client: TestClient) -> None:
    resp = client.post(
        f"{API_PREFIX}/capabilities/cad.generate_sample_3d/invoke",
        json={"arguments": {"template": "box", "mesh_size_mm": 9.0}},
        headers=AUTH,
    )
    assert resp.status_code == 200 and resp.json()["ok"], resp.text
    before = client.get(f"{API_PREFIX}/ledger", headers=AUTH).json()["total"]
    doc = client.get(f"{API_PREFIX}/ledger/lineage", headers=AUTH).json()
    files = {f["path"]: f for f in doc["files"]}
    mesh = files["study_3d/geometry_3d/preview_3d.json"]
    assert mesh["status"] == "current"
    assert mesh["versions"][0]["made_by"]["capability"] == "cad.generate_sample_3d"
    assert doc["jsonld"]["@context"]["prov"] == "http://www.w3.org/ns/prov#"
    # Read-only: looking at the lineage writes nothing to the ledger.
    assert client.get(f"{API_PREFIX}/ledger", headers=AUTH).json()["total"] == before
    assert client.get(f"{API_PREFIX}/ledger/lineage").status_code == 401


def test_more_solves_are_allowed_and_recorded(client: TestClient) -> None:
    before = client.get(f"{API_PREFIX}/session", headers=AUTH).json()["budget"]
    url = f"{API_PREFIX}/session/budget"
    assert client.post(url, json={"fem_solves": 90}).status_code == 401
    assert client.post(url, headers=AUTH, json={"fem_solves": 0}).status_code == 422
    done = client.post(
        url, headers=AUTH, json={"fem_solves": 90, "seconds": 7200}
    ).json()
    assert done["granted"]
    assert before["fem_solves_remaining"] < 90
    assert done["budget"]["fem_solves_remaining"] == 90
    assert done["budget"]["max_wall_time_s"] >= 7200
    assert done["budget"]["max_training_epochs"] == before["max_training_epochs"]
    # Nothing is taken away, and a grant of nothing is not recorded.
    less = client.post(url, headers=AUTH, json={"fem_solves": 5}).json()
    assert not less["granted"]
    assert less["budget"]["fem_solves_remaining"] == 90
    said = [
        str(e)
        for e in client.get(f"{API_PREFIX}/ledger", headers=AUTH).json()["entries"]
    ]
    assert sum("90 FEM solves allowed in the Workbench" in e for e in said) == 1


def test_more_solves_wait_for_a_run(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot._filelock import exclusive_lock

    monkeypatch.setattr("piginot.workbench_api.app.SYNC_LOCK_TIMEOUT_S", 0.0)
    client.get(f"{API_PREFIX}/session", headers=AUTH)
    with exclusive_lock(tmp_path / "ws/.formamech-agent/session.lock", timeout_s=1.0):
        busy = client.post(
            f"{API_PREFIX}/session/budget", headers=AUTH, json={"fem_solves": 90}
        )
    assert busy.status_code == 409
    assert busy.json()["detail"]["error"] == "SESSION_BUSY"
