"""Tests for MIT-safe external Gmsh CLI subprocess isolation & path sandboxing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from piginot.cad._errors import CadImportError
from piginot.cad.kernel_protocol import ExternalMesherProtocol
from piginot.cad.subprocess_gmsh import (
    SubprocessGmshMesher,
    diagnose_mesher_environment,
)


def test_subprocess_mesher_satisfies_protocol() -> None:
    mesher = SubprocessGmshMesher()
    assert isinstance(mesher, ExternalMesherProtocol)
    assert mesher.isolation_mode == "subprocess_cli"
    assert "GPL" in mesher.license_spdx


def test_path_traversal_outside_workspace_refused(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside_step = tmp_path / "escape.step"
    outside_step.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")

    mesher = SubprocessGmshMesher()
    with pytest.raises(CadImportError) as exc:
        mesher.mesh_step_to_msh(
            Path("../escape.step"),
            Path("out.msh"),
            dim=3,
            mesh_size_mm=5.0,
            workspace_root=ws,
        )
    assert exc.value.rule == "sandbox"

    inside_step = ws / "part.step"
    inside_step.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    with pytest.raises(CadImportError) as exc2:
        mesher.mesh_step_to_msh(
            inside_step,
            tmp_path / "escape.msh",
            dim=3,
            mesh_size_mm=5.0,
            workspace_root=ws,
        )
    assert exc2.value.rule == "sandbox"


def test_subprocess_gmsh_invocation_uses_shell_false_and_emits_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    step = ws / "cube.step"
    step.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    out_msh = ws / "mesh" / "cube.msh"

    captured_cmds: list[tuple[list[str], bool]] = []

    def fake_probe(_exe: str | None = None) -> tuple[str | None, str | None]:
        return ("/usr/bin/gmsh", "4.15.2")

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append((list(cmd), bool(kwargs.get("shell", False))))
        out_msh.parent.mkdir(parents=True, exist_ok=True)
        out_msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr("piginot.cad.subprocess_gmsh._probe_gmsh_cli", fake_probe)
    monkeypatch.setattr("piginot.cad.subprocess_gmsh.subprocess.run", fake_run)
    monkeypatch.setattr(
        "piginot.cad.subprocess_gmsh._read_meshio_msh_counts",
        lambda path, dim: (42, 18),
    )

    mesher = SubprocessGmshMesher()
    receipt = mesher.mesh_step_to_msh(
        step,
        out_msh,
        dim=3,
        mesh_size_mm=4.0,
        order=2,
        workspace_root=ws,
        seed=7,
    )
    assert len(captured_cmds) == 1
    cmd, shell_flag = captured_cmds[0]
    assert shell_flag is False
    assert "-3" in cmd and "-order" in cmd and "msh41" in cmd
    assert receipt.node_count == 42
    assert receipt.cell_count == 18
    assert receipt.isolation_mode == "subprocess_cli"
    assert len(receipt.receipt_sha256) == 64


def test_diagnose_mesher_environment_returns_structured_report() -> None:
    report = diagnose_mesher_environment()
    doc = report.document()
    assert doc["schema"] == "formamech.mesher-environment-v1"
    assert doc["license_posture"] in (
        "PURE_MIT_CLEAN",
        "MIT_CORE_WITH_DYNAMIC_LGPL_CAD",
        "GPLv2+_OPT_IN_PRESENT_IN_ENV",
    )


@pytest.mark.skipif(
    shutil.which("gmsh") is None, reason="external gmsh CLI not installed on PATH"
)
def test_live_external_gmsh_cli_meshes_box(tmp_path: Path) -> None:
    from piginot.cad.subprocess_gmsh import load_3d_msh_via_meshio

    geo = tmp_path / "box.geo"
    geo.write_text(
        'SetFactory("OpenCASCADE");\nBox(1)={0,0,0,10,10,10};\n', encoding="utf-8"
    )
    mesher = SubprocessGmshMesher()
    msh_path = tmp_path / "box.msh"
    receipt = mesher.mesh_step_to_msh(
        geo,
        msh_path,
        dim=3,
        mesh_size_mm=5.0,
        order=2,
        workspace_root=tmp_path,
    )
    assert receipt.node_count > 0 and receipt.cell_count > 0
    mesh3d = load_3d_msh_via_meshio(msh_path, element_order=2)
    assert len(mesh3d.nodes) == receipt.node_count
    assert len(mesh3d.cells) == receipt.cell_count


def test_load_3d_msh_via_meshio_and_error_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import meshio  # type: ignore[import-untyped]
    import numpy as np

    from piginot.cad.subprocess_gmsh import (
        _probe_gmsh_cli,
        _read_meshio_msh_counts,
        load_3d_msh_via_meshio,
    )

    # Write a minimal valid TET4 .msh via meshio (with inverted tet to exercise orientation flip)
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    tet4_msh = tmp_path / "tet4.msh"
    meshio.write(
        tet4_msh,
        meshio.Mesh(points=pts, cells=[("tetra", np.array([[0, 1, 2, 3]]))]),
        file_format="gmsh",
        binary=False,
    )
    n_nodes, n_cells = _read_meshio_msh_counts(tet4_msh, 3)
    assert n_nodes == 4 and n_cells == 1
    cm4 = load_3d_msh_via_meshio(tet4_msh, element_order=1)
    assert len(cm4.cells) == 1 and len(cm4.surface_triangles) == 4
    assert "exterior" in cm4.semantic_face_tags

    # Write a minimal TET10 .msh with tagged surface triangle
    mid_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    tet10_msh = tmp_path / "tet10.msh"
    meshio.write(
        tet10_msh,
        meshio.Mesh(
            points=mid_pts,
            cells=[
                ("tetra10", np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])),
                ("triangle", np.array([[0, 1, 2]])),
            ],
            cell_data={"gmsh:physical": [np.array([1]), np.array([2])]},
            field_data={"vol": np.array([1, 3]), "base": np.array([2, 2])},
        ),
        file_format="gmsh22",
        binary=False,
    )
    cm10 = load_3d_msh_via_meshio(tet10_msh, element_order=2)
    assert len(cm10.cells) == 1 and "base" in cm10.semantic_face_tags

    # Corrupted .msh triggers CadImportError instead of SystemExit
    bad_msh = tmp_path / "corrupt.msh"
    bad_msh.write_text("not a msh file\n", encoding="utf-8")
    with pytest.raises(CadImportError) as bad_exc:
        _read_meshio_msh_counts(bad_msh, 3)
    assert bad_exc.value.rule == "mesh"
    with pytest.raises(CadImportError):
        load_3d_msh_via_meshio(bad_msh, element_order=1)

    # Validation & CLI error paths
    ws = tmp_path / "ws_err"
    ws.mkdir()
    src = ws / "part.step"
    src.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    mesher = SubprocessGmshMesher()

    with pytest.raises(CadImportError):
        mesher.mesh_step_to_msh(
            src, ws / "o.msh", dim=1, mesh_size_mm=5.0, workspace_root=ws
        )  # type: ignore[arg-type]
    with pytest.raises(CadImportError):
        mesher.mesh_step_to_msh(
            src, ws / "o.msh", dim=3, mesh_size_mm=5.0, order=3, workspace_root=ws
        )  # type: ignore[arg-type]
    with pytest.raises(CadImportError):
        mesher.mesh_step_to_msh(
            src, ws / "o.msh", dim=3, mesh_size_mm=-1.0, workspace_root=ws
        )
    with pytest.raises(CadImportError):
        mesher.mesh_step_to_msh(
            src, ws / "o.msh", dim=3, mesh_size_mm=5.0, timeout_s=0.0, workspace_root=ws
        )
    with pytest.raises(CadImportError):
        mesher.mesh_step_to_msh(
            src,
            ws / "o.msh",
            dim=3,
            mesh_size_mm=5.0,
            workspace_root=tmp_path / "missing_dir",
        )
    with pytest.raises(CadImportError):
        mesher.mesh_step_to_msh(
            ws / "missing.step",
            ws / "o.msh",
            dim=3,
            mesh_size_mm=5.0,
            workspace_root=ws,
        )
    bad_ext = ws / "part.stl"
    bad_ext.write_text("solid x\nendsolid x\n", encoding="utf-8")
    with pytest.raises(CadImportError):
        mesher.mesh_step_to_msh(
            bad_ext, ws / "o.msh", dim=3, mesh_size_mm=5.0, workspace_root=ws
        )

    # Probe missing & non-existent binary
    assert _probe_gmsh_cli("/nonexistent/gmsh_missing_bin")[1] is None
    monkeypatch.setattr(
        "piginot.cad.subprocess_gmsh._probe_gmsh_cli", lambda _e=None: (None, None)
    )
    with pytest.raises(CadImportError) as dep_exc:
        mesher.mesh_step_to_msh(
            src, ws / "o.msh", dim=3, mesh_size_mm=5.0, workspace_root=ws
        )
    assert dep_exc.value.rule == "dependency"

    # Nonzero exit & timeout handling
    monkeypatch.setattr(
        "piginot.cad.subprocess_gmsh._probe_gmsh_cli",
        lambda _e=None: ("/usr/bin/gmsh", "4.15"),
    )
    monkeypatch.setattr(
        "piginot.cad.subprocess_gmsh.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 2, "", "boom"),
    )
    with pytest.raises(CadImportError) as rc_exc:
        mesher.mesh_step_to_msh(
            src, ws / "o.msh", dim=3, mesh_size_mm=5.0, workspace_root=ws
        )
    assert rc_exc.value.rule == "meshing"

    def _raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["gmsh"], timeout=1.0)

    monkeypatch.setattr("piginot.cad.subprocess_gmsh.subprocess.run", _raise_timeout)
    with pytest.raises(CadImportError) as to_exc:
        mesher.mesh_step_to_msh(
            src, ws / "o.msh", dim=3, mesh_size_mm=5.0, workspace_root=ws
        )
    assert to_exc.value.rule == "timeout"

    # Diagnose branches (pure MIT clean vs netgen)
    monkeypatch.setattr(
        "piginot.cad.subprocess_gmsh._is_importable", lambda name: name == "meshio"
    )
    rep_clean = diagnose_mesher_environment()
    assert rep_clean.license_posture == "PURE_MIT_CLEAN"
    monkeypatch.setattr(
        "piginot.cad.subprocess_gmsh._probe_gmsh_cli", lambda _e=None: (None, None)
    )
    monkeypatch.setattr(
        "piginot.cad.subprocess_gmsh._is_importable", lambda name: name == "netgen"
    )
    rep_netgen = diagnose_mesher_environment()
    assert rep_netgen.recommended_mit_safe_backend == "netgen-lgpl-dynamic"
    assert rep_netgen.license_posture == "MIT_CORE_WITH_DYNAMIC_LGPL_CAD"
