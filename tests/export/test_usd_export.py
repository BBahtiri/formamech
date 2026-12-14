"""OpenUSD (.usda) export of a solved 3D result."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from piginot.export import USD_EXPORT_SCHEMA, export_deformed_usd
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D


def _tet_mesh() -> CanonicalMesh3D:
    return CanonicalMesh3D(
        nodes=((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0)),
        cells=((0, 1, 2, 3),),
        cell_type=CellType3D.TET4,
        surface_triangles=((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)),
        semantic_face_tags={},
    )


_DISP = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, -0.3]])
_VM = np.array([1.0, 4.0, 2.0, 3.0])


def test_usda_text_is_ascii_hashed_and_deterministic(tmp_path: Path) -> None:
    rec = export_deformed_usd(
        _tet_mesh(), tmp_path / "a.usda", displacement=_DISP, scalar_field=_VM
    )
    raw = (tmp_path / "a.usda").read_bytes()
    assert raw.startswith(b"#usda 1.0\n")
    raw.decode("ascii")
    assert rec["schema"] == USD_EXPORT_SCHEMA
    assert rec["file_sha256"] == hashlib.sha256(raw).hexdigest()
    assert rec["byte_length"] == len(raw)
    assert (rec["vertex_count"], rec["triangle_count"], rec["frame_count"]) == (4, 4, 2)
    again = export_deformed_usd(
        _tet_mesh(), tmp_path / "b.usda", displacement=_DISP, scalar_field=_VM
    )
    assert again["file_sha256"] == rec["file_sha256"]


def test_without_a_displacement_the_points_are_static(tmp_path: Path) -> None:
    rec = export_deformed_usd(_tet_mesh(), tmp_path / "s.usda")
    text = (tmp_path / "s.usda").read_text(encoding="ascii")
    assert "points.timeSamples" not in text
    assert "point3f[] points = [" in text
    assert rec["frame_count"] == 1 and rec["has_displacement"] is False
    assert rec["scalar_field"] is None


def test_the_layer_opens_in_openusd_with_units_frames_and_primvars(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom

    path = tmp_path / "r.usda"
    export_deformed_usd(
        _tet_mesh(),
        path,
        displacement=_DISP,
        scalar_field=_VM,
        displacement_scale=2.0,
        provenance={"results_sha256": "ab" * 32, "scope": 'say "hi"\\now\n\u00e9'},
    )
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageMetersPerUnit(stage) == pytest.approx(0.001)
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0.0, 1.0)
    assert stage.GetDefaultPrim().GetName() == "FormaMech"

    layer_data = stage.GetRootLayer().customLayerData
    assert layer_data["producer"] == "FormaMech"
    assert layer_data["results_sha256"] == "ab" * 32
    assert layer_data["displacementScale"] == pytest.approx(2.0)
    assert layer_data["scope"].startswith('say "hi"\\now')

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/FormaMech/part"))
    assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3, 3, 3, 3]
    rest = np.asarray(mesh.GetPointsAttr().Get(0.0), dtype=np.float64)
    bent = np.asarray(mesh.GetPointsAttr().Get(1.0), dtype=np.float64)
    np.testing.assert_allclose(rest, np.asarray(_tet_mesh().nodes), atol=1e-6)
    np.testing.assert_allclose(bent, rest + 2.0 * _DISP, atol=1e-6)

    api = UsdGeom.PrimvarsAPI(mesh)
    vm = api.GetPrimvar("von_mises_mpa")
    assert vm.GetInterpolation() == "vertex"
    np.testing.assert_allclose(np.asarray(vm.Get()), _VM, atol=1e-6)
    assert len(api.GetPrimvar("displacement_mm").Get()) == 4
    assert len(api.GetPrimvar("displayColor").Get()) == 4
    extent = mesh.GetExtentAttr().Get()
    assert extent[1][0] >= 10.0 + 2.0 * 0.5 - 1e-6


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"displacement": np.zeros((3, 3))}, "displacement has shape"),
        ({"scalar_field": np.zeros(3)}, "scalar field has 3 values"),
        ({"scalar_field": np.array([1.0, np.nan, 0.0, 0.0])}, "non-finite"),
        ({"length_unit_m": 0.0}, "length_unit_m"),
        ({"displacement_scale": -1.0}, "displacement_scale"),
    ],
)
def test_bad_inputs_are_refused(
    tmp_path: Path, kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        export_deformed_usd(_tet_mesh(), tmp_path / "x.usda", **kwargs)  # type: ignore[arg-type]


def test_only_the_ascii_flavour_is_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.usda"):
        export_deformed_usd(_tet_mesh(), tmp_path / "x.usdc")
