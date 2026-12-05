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
    geo = tmp_path / "box.geo"
    geo.write_text(
        'SetFactory("OpenCASCADE");\nBox(1)={0,0,0,10,10,10};\n', encoding="utf-8"
    )
    mesher = SubprocessGmshMesher()
    receipt = mesher.mesh_step_to_msh(
        geo,
        tmp_path / "box.msh",
        dim=3,
        mesh_size_mm=5.0,
        order=2,
        workspace_root=tmp_path,
    )
    assert receipt.node_count > 0 and receipt.cell_count > 0
