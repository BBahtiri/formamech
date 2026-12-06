"""Unit & integration tests for ``CadKernelProtocol`` and ``Build123dOcpKernel`` (W0.3)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from piginot.cad._errors import CadImportError
from piginot.cad.importing_3d import generate_3d_box_step, generate_3d_mounting_lug_step
from piginot.cad.kernel_protocol import BREP_INSPECTION_SCHEMA, CadKernelProtocol
from piginot.cad.ocp_kernel import (
    Build123dOcpKernel,
    GmshOccOptInKernel,
    is_in_process_gmsh_available,
    resolve_cad_kernel,
)


class _FakeVec:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.X = x
        self.Y = y
        self.Z = z


class _FakeBBox:
    def __init__(
        self, mn: tuple[float, float, float], mx: tuple[float, float, float]
    ) -> None:
        self.min = _FakeVec(*mn)
        self.max = _FakeVec(*mx)


class _FakeFace:
    def __init__(self, kind: str, area: float, label: str) -> None:
        self._kind = kind
        self.area = area
        self.label = label

    def geom_type(self) -> str:
        return self._kind

    def bounding_box(self) -> _FakeBBox:
        return _FakeBBox((0.0, 0.0, 0.0), (20.0, 10.0, 10.0))

    def center(self) -> _FakeVec:
        return _FakeVec(10.0, 5.0, 5.0)

    def normal_at(self) -> _FakeVec:
        return _FakeVec(0.0, 0.0, 1.0)


class _FakeSolid:
    def __init__(self, volume: float = 2000.0, area: float = 1000.0) -> None:
        self.volume = volume
        self.area = area

    def __add__(self, other: _FakeSolid) -> _FakeSolid:
        return _FakeSolid(self.volume + other.volume, self.area + other.area)

    def __sub__(self, other: _FakeSolid) -> _FakeSolid:
        return _FakeSolid(max(1.0, self.volume - 0.1 * other.volume), self.area)

    def solids(self) -> list[_FakeSolid]:
        return [self]

    def faces(self) -> list[_FakeFace]:
        return [
            _FakeFace("GeomAbs_Plane", 200.0, "top"),
            _FakeFace("GeomAbs_Cylinder", 85.0, "bore"),
        ]

    def edges(self) -> list[int]:
        return list(range(12))

    def vertices(self) -> list[int]:
        return list(range(8))

    def bounding_box(self) -> _FakeBBox:
        return _FakeBBox((0.0, 0.0, 0.0), (20.0, 10.0, 10.0))

    def center(self) -> _FakeVec:
        return _FakeVec(10.0, 5.0, 5.0)

    def is_valid(self) -> bool:
        return True


class _FakeTransform:
    def __mul__(self, other: Any) -> Any:
        return other


def _install_fake_build123d(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("build123d")
    mod.Align = types.SimpleNamespace(MIN="MIN")  # type: ignore[attr-defined]
    mod.Box = lambda lx, ly, lz, align=None: _FakeSolid(
        lx * ly * lz, 2 * (lx * ly + ly * lz + lz * lx)
    )  # type: ignore[attr-defined]
    mod.Cylinder = lambda r, h: _FakeSolid(3.14 * r * r * h, 6.28 * r * h)  # type: ignore[attr-defined]
    mod.Pos = lambda x, y, z: _FakeTransform()  # type: ignore[attr-defined]
    mod.Rot = lambda rx, ry, rz: _FakeTransform()  # type: ignore[attr-defined]

    def _export_step(part: Any, out: str) -> None:
        Path(out).write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")

    mod.export_step = _export_step  # type: ignore[attr-defined]
    mod.import_step = lambda p: _FakeSolid()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "build123d", mod)
    monkeypatch.setattr("piginot.cad.ocp_kernel.is_build123d_available", lambda: True)


def test_build123d_ocp_kernel_protocol_export_and_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_build123d(monkeypatch)
    kernel = resolve_cad_kernel(prefer="auto", allow_gpl_fallback=False)
    assert isinstance(kernel, Build123dOcpKernel)
    assert isinstance(kernel, CadKernelProtocol)
    assert kernel.isolation_mode == "in_process_lgpl_dynamic"
    assert "LGPL-2.1" in kernel.license_spdx

    for tmpl in ("box", "l-bracket", "mounting-lug"):
        step = tmp_path / f"{tmpl}.step"
        out = kernel.export_primitive_step(tmpl, step)
        assert out.is_file()
        insp = kernel.inspect_step_solid(out)
        doc = insp.document()
        assert doc["schema"] == BREP_INSPECTION_SCHEMA
        assert insp.kernel_id == "build123d-ocp"
        assert insp.face_count == 2
        assert insp.faces[0].surface_kind == "planar"
        assert insp.faces[1].surface_kind == "cylindrical"
        assert len(insp.receipt_sha256) == 64

    with pytest.raises(CadImportError):
        kernel.export_primitive_step("unknown-shape", tmp_path / "x.step")


def test_resolve_cad_kernel_refuses_gpl_when_disallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("piginot.cad.ocp_kernel.is_build123d_available", lambda: False)
    with pytest.raises(CadImportError, match="cad-occ"):
        resolve_cad_kernel(prefer="auto", allow_gpl_fallback=False)


@pytest.mark.skipif(
    not is_in_process_gmsh_available(),
    reason="opt-in gmsh kernel not installed in this environment",
)
def test_live_step_export_and_brep_inspection_round_trip(tmp_path: Path) -> None:
    box_step = generate_3d_box_step(tmp_path / "box.step", lx=20.0, ly=10.0, lz=10.0)
    lug_step = generate_3d_mounting_lug_step(tmp_path / "lug.step")

    kernel = resolve_cad_kernel(prefer="gmsh-occ-opt-in")
    assert isinstance(kernel, GmshOccOptInKernel)
    insp_box = kernel.inspect_step_solid(box_step)
    assert insp_box.solid_count == 1
    assert insp_box.face_count == 6
    assert abs(insp_box.volume_mm3 - 2000.0) < 1.0e-3
    assert insp_box.is_valid_manifold is True

    insp_lug = kernel.inspect_step_solid(lug_step)
    assert insp_lug.solid_count == 1
    assert insp_lug.face_count >= 8
    assert insp_lug.volume_mm3 > 0.0
    assert any(f.surface_kind == "cylindrical" for f in insp_lug.faces)
