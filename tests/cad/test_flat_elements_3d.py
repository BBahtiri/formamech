"""Now and then the mesher leaves one tetrahedron with almost no volume. It is mended."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import piginot.cad.importing_3d as importing
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.harness.circuit_breaker import audit_mesh_3d_pathology

pytest.importorskip("gmsh")


@pytest.fixture(scope="module")
def plate(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A thin plate with three holes, of which one mesh in ten has such an element."""
    import gmsh

    path = tmp_path_factory.mktemp("plate") / "plate.step"
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        plate = occ.addBox(1.8, 1.8, 1.8, 116.6, 56.4, 4.4)
        holes = [
            (3, occ.addCylinder(x, y, -1.0, 0.0, 0.0, 10.0, r))
            for x, y, r in ((105, 30, 8), (12, 12, 4), (12, 48, 4))
        ]
        occ.cut([(3, plate)], holes)
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _mesh(step: Path, size: float, kind: CellType3D) -> CanonicalMesh3D:
    return importing.import_cad_3d(step, mesh_size_mm=size, element_type=kind).mesh


def _healthy(mesh: CanonicalMesh3D) -> bool:
    return audit_mesh_3d_pathology(
        mesh.nodes, mesh.cells, raise_on_failure=False
    ).passed


@pytest.mark.parametrize("kind", [CellType3D.TET4, CellType3D.TET10])
def test_a_nearly_flat_element_is_mended(
    plate: Path, kind: CellType3D, monkeypatch: pytest.MonkeyPatch
) -> None:
    mended = _mesh(plate, 5.6, kind)
    assert _healthy(mended)
    with monkeypatch.context() as patched:
        patched.setattr(importing, "_mend_flat_elements", lambda *_: None)
        raw = _mesh(plate, 5.6, kind)
    assert mended.cell_type is raw.cell_type is kind
    # The part is the same, with the same triangles on every face.
    assert {t: len(on) for t, on in mended.semantic_face_tags.items()} == {
        t: len(on) for t, on in raw.semantic_face_tags.items()
    }
    assert _volume(mended) == pytest.approx(_volume(raw), rel=1.0e-9)


def test_a_good_mesh_stays_as_it_is(
    plate: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = _mesh(plate, 6.0, CellType3D.TET4)
    monkeypatch.setattr(importing, "_mend_flat_elements", lambda *_: None)
    assert _mesh(plate, 6.0, CellType3D.TET4).mesh_id == kept.mesh_id


def _volume(mesh: CanonicalMesh3D) -> float:
    corners = np.asarray(mesh.nodes)[np.asarray(mesh.cells)[:, :4]]
    edges = corners[:, 1:] - corners[:, :1]
    return float(np.abs(np.linalg.det(edges)).sum() / 6.0)
