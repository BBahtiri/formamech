"""MIT-safe external Gmsh CLI subprocess mesher and environment diagnostics.

Preserves a strict separate-program boundary for user-installed GPLv2+ Gmsh
executables by invoking ``gmsh`` exclusively via ``subprocess.run(..., shell=False)``
and exchanging workspace-sandboxed ``.step`` / ``.geo`` / ``.msh`` files ingested
through MIT-licensed ``meshio``. Never imports Python ``gmsh`` in-process.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from piginot.cad._errors import CadImportError
from piginot.cad.kernel_protocol import (
    IsolationMode,
    MesherEnvironmentReport,
    SubprocessMeshReceipt,
)
from piginot.contracts import Unit
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    CellType3D,
    _tet_signed_volume,
)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _require_sandboxed_path(
    target: Path,
    workspace_root: Path,
    *,
    label: str,
    must_exist: bool,
) -> Path:
    """Resolve ``target`` and refuse any symlink or path escaping ``workspace_root``."""
    root = workspace_root.resolve()
    if not root.is_dir():
        raise CadImportError(
            "sandbox", f"workspace_root must be an existing directory: {root}"
        )
    candidate = target if target.is_absolute() else (root / target)
    if candidate.is_symlink():
        raise CadImportError(
            "sandbox", f"{label} must not be a symbolic link: {candidate}"
        )
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise CadImportError(
            "sandbox",
            f"{label} escapes workspace_root {root}: {resolved}",
        ) from exc
    if must_exist and not resolved.is_file():
        raise CadImportError("source", f"{label} does not exist: {resolved}")
    return resolved


def _probe_gmsh_cli(executable: str | None = None) -> tuple[str | None, str | None]:
    """Locate an external ``gmsh`` CLI executable and query its version string."""
    binary = executable or shutil.which("gmsh")
    if not binary:
        return None, None
    try:
        proc = subprocess.run(
            [binary, "-version"],
            capture_output=True,
            text=True,
            timeout=15.0,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return binary, None
    raw = (proc.stdout or proc.stderr or "").strip().splitlines()
    ver = raw[0].strip() if raw else None
    return binary, ver


def _is_importable(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def diagnose_mesher_environment(
    executable: str | None = None,
) -> MesherEnvironmentReport:
    """Inspect external CLI meshers, optional dynamic LGPL kernels, and license posture."""
    gmsh_bin, gmsh_ver = _probe_gmsh_cli(executable)
    in_proc_gmsh = _is_importable("gmsh")
    meshio_ok = _is_importable("meshio")
    ezdxf_ok = _is_importable("ezdxf")
    netgen_ok = _is_importable("netgen")
    build123d_ok = _is_importable("build123d")
    ocp_ok = _is_importable("OCP")

    notes: list[str] = []
    if build123d_ok and ocp_ok:
        notes.append(
            "GPL-free B-Rep kernel `build123d-ocp` (Apache-2.0 + dynamically linked LGPL-2.1 OCP) detected."
        )
    if gmsh_bin and meshio_ok:
        recommended = "subprocess-gmsh-cli"
        notes.append(
            f"MIT-safe external Gmsh CLI detected at {gmsh_bin} (version {gmsh_ver or 'unknown'})."
        )
    elif build123d_ok and ocp_ok:
        recommended = "build123d-ocp"
    elif netgen_ok:
        recommended = "netgen-lgpl-dynamic"
        notes.append("Dynamically linked LGPL-2.1 netgen package detected.")
    else:
        recommended = "none-installed"
        notes.append(
            "Install `pip install formamech[cad-occ]` (Apache-2.0 build123d + LGPL-2.1 OCP) or place an external "
            "`gmsh` executable on PATH for MIT-safe subprocess meshing."
        )

    if in_proc_gmsh:
        posture = "GPLv2+_OPT_IN_PRESENT_IN_ENV"
        notes.append(
            "Warning: Python `gmsh` (GPL-2.0-or-later) is installed in this environment. "
            "Use `SubprocessGmshMesher` or uninstall Python `gmsh` for strict pure-MIT commercial distribution."
        )
    elif netgen_ok or ocp_ok:
        posture = "MIT_CORE_WITH_DYNAMIC_LGPL_CAD"
    else:
        posture = "PURE_MIT_CLEAN"

    return MesherEnvironmentReport(
        external_gmsh_path=gmsh_bin,
        external_gmsh_version=gmsh_ver,
        in_process_gmsh_installed=in_proc_gmsh,
        meshio_installed=meshio_ok,
        ezdxf_installed=ezdxf_ok,
        netgen_installed=netgen_ok,
        build123d_installed=build123d_ok,
        ocp_installed=ocp_ok,
        recommended_mit_safe_backend=recommended,
        license_posture=posture,
        notes=tuple(notes),
    )


def _orient_tet4_pos(
    nodes: list[tuple[float, float, float]], conn: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    v0, v1, v2, v3 = conn
    if _tet_signed_volume(nodes[v0], nodes[v1], nodes[v2], nodes[v3]) < 0.0:
        return (v0, v2, v1, v3)
    return conn


def _orient_gmsh_tet10_pos(
    nodes: list[tuple[float, float, float]], raw: tuple[int, ...]
) -> tuple[int, ...]:
    v0, v1, v2, v3, e01, e12, e20, e03, e23_g, e13_g = raw
    if _tet_signed_volume(nodes[v0], nodes[v1], nodes[v2], nodes[v3]) < 0.0:
        return (v0, v2, v1, v3, e20, e12, e01, e03, e23_g, e13_g)
    return (v0, v1, v2, v3, e01, e12, e20, e03, e13_g, e23_g)


def _read_meshio_msh_counts(msh_path: Path, dim: Literal[2, 3]) -> tuple[int, int]:
    """Read node and primary-element counts via MIT ``meshio``."""
    try:
        import meshio  # type: ignore[import-untyped]
    except ImportError as exc:
        raise CadImportError(
            "dependency", "Reading .msh files requires `formamech[cad]` (`meshio`)."
        ) from exc
    try:
        raw = meshio.read(msh_path, file_format="gmsh")
    except (Exception, SystemExit) as exc:
        raise CadImportError(
            "mesh", f"failed to read Gmsh .msh file {msh_path}: {exc}"
        ) from exc
    n_nodes = int(len(raw.points))
    target_prefixes = ("tetra",) if dim == 3 else ("triangle",)
    n_cells = sum(
        int(len(block.data))
        for block in raw.cells
        if any(block.type.startswith(pref) for pref in target_prefixes)
    )
    return n_nodes, n_cells


def load_3d_msh_via_meshio(
    msh_path: Path,
    *,
    unit: Unit = Unit.MM,
    element_order: Literal[1, 2] = 2,
) -> CanonicalMesh3D:
    """Ingest a Gmsh v4.1 3D ``.msh`` file into :class:`CanonicalMesh3D` using MIT ``meshio``."""
    try:
        import meshio
    except ImportError as exc:
        raise CadImportError(
            "dependency",
            "Ingesting 3D .msh files requires `formamech[cad]` (`meshio`).",
        ) from exc

    try:
        raw: Any = meshio.read(msh_path, file_format="gmsh")
    except (Exception, SystemExit) as exc:
        raise CadImportError(
            "mesh", f"failed to read 3D Gmsh .msh file {msh_path}: {exc}"
        ) from exc
    pts = np.asarray(raw.points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise CadImportError("mesh", f"expected 3D points (N, 3), got {pts.shape}")
    nodes = [(float(p[0]), float(p[1]), float(p[2])) for p in pts]

    expected_type = "tetra10" if element_order == 2 else "tetra"
    cell_type = CellType3D.TET10 if element_order == 2 else CellType3D.TET4
    cells_list: list[tuple[int, ...]] = []
    surface_tris: list[tuple[int, int, int]] = []
    surface_tags: list[str] = []

    id_to_name: dict[int, str] = {}
    if isinstance(raw.field_data, dict):
        for name, vals in raw.field_data.items():
            if len(vals) >= 2 and int(vals[1]) == 2:
                id_to_name[int(vals[0])] = str(name)

    phys_blocks = raw.cell_data.get("gmsh:physical") if raw.cell_data else None
    for idx, block in enumerate(raw.cells):
        data = np.asarray(block.data, dtype=np.int64)
        if block.type == expected_type:
            for row in data:
                tup = tuple(int(v) for v in row)
                if element_order == 2:
                    cells_list.append(_orient_gmsh_tet10_pos(nodes, tup))
                else:
                    cells_list.append(
                        _orient_tet4_pos(nodes, (tup[0], tup[1], tup[2], tup[3]))
                    )
        elif block.type in ("triangle", "triangle6"):
            tags_arr = phys_blocks[idx] if phys_blocks is not None else None
            for r_i, row in enumerate(data):
                surface_tris.append((int(row[0]), int(row[1]), int(row[2])))
                if tags_arr is not None:
                    pid = int(tags_arr[r_i])
                    surface_tags.append(id_to_name.get(pid, f"face_{pid}"))
                else:
                    surface_tags.append("surface_0")

    if not cells_list:
        raise CadImportError(
            "mesh", f"no {expected_type!r} volume elements found in {msh_path}"
        )

    # Extract exterior boundary faces if .msh omitted triangle surface blocks
    if not surface_tris:
        face_count: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        seen_counts: dict[tuple[int, int, int], int] = {}
        for cell in cells_list:
            v0, v1, v2, v3 = cell[0], cell[1], cell[2], cell[3]
            for tri in ((v0, v2, v1), (v0, v1, v3), (v1, v2, v3), (v0, v3, v2)):
                s0, s1, s2 = sorted(tri)
                key = (s0, s1, s2)
                seen_counts[key] = seen_counts.get(key, 0) + 1
                face_count[key] = tri
        for key, cnt in seen_counts.items():
            if cnt == 1:
                surface_tris.append(face_count[key])
                surface_tags.append("exterior")

    semantic_tags: dict[str, list[int]] = {}
    for tri_idx, tag_name in enumerate(surface_tags):
        semantic_tags.setdefault(tag_name, []).append(tri_idx)

    return CanonicalMesh3D(
        nodes=tuple(nodes),
        cells=tuple(cells_list),
        cell_type=cell_type,
        surface_triangles=tuple(surface_tris),
        semantic_face_tags={k: tuple(v) for k, v in sorted(semantic_tags.items())},
        unit=unit,
        metadata={
            "adapter": "subprocess-gmsh-meshio",
            "format": "gmsh-v4.1",
            "isolation_mode": "subprocess_cli",
        },
    )


class SubprocessGmshMesher:
    """External CLI ``gmsh`` mesher enforcing strict process & workspace isolation."""

    def __init__(self, executable: str | None = None) -> None:
        self._executable = executable

    @property
    def backend_id(self) -> str:
        return "subprocess-gmsh-cli"

    @property
    def license_spdx(self) -> str:
        return "GPL-2.0-or-later (external CLI process boundary)"

    @property
    def isolation_mode(self) -> IsolationMode:
        return "subprocess_cli"

    def mesh_step_to_msh(
        self,
        step_path: Path,
        output_msh: Path,
        *,
        dim: Literal[2, 3],
        mesh_size_mm: float,
        order: Literal[1, 2] = 2,
        workspace_root: Path,
        seed: int = 0,
        timeout_s: float = 120.0,
    ) -> SubprocessMeshReceipt:
        """Mesh a workspace-local STEP file via external ``gmsh`` CLI (``shell=False``)."""
        if dim not in (2, 3):
            raise CadImportError("dimension", f"dim must be 2 or 3, got {dim!r}")
        if order not in (1, 2):
            raise CadImportError("order", f"order must be 1 or 2, got {order!r}")
        if (
            isinstance(mesh_size_mm, bool)
            or not math.isfinite(float(mesh_size_mm))
            or float(mesh_size_mm) <= 0.0
        ):
            raise CadImportError(
                "mesh_size", "mesh_size_mm must be finite and strictly positive"
            )
        if not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise CadImportError("timeout", "timeout_s must be finite and positive")

        src_step = _require_sandboxed_path(
            Path(step_path), workspace_root, label="step_path", must_exist=True
        )
        dst_msh = _require_sandboxed_path(
            Path(output_msh), workspace_root, label="output_msh", must_exist=False
        )
        if src_step.suffix.lower() not in (".step", ".stp", ".brep", ".geo"):
            raise CadImportError(
                "format",
                f"SubprocessGmshMesher accepts STEP/BREP/GEO inputs, got {src_step.suffix!r}",
            )

        gmsh_bin, gmsh_ver = _probe_gmsh_cli(self._executable)
        if not gmsh_bin:
            raise CadImportError(
                "dependency",
                "External `gmsh` executable not found on PATH. Install Gmsh CLI "
                "or run `formamech doctor --check-mesher` for setup guidance.",
            )

        dst_msh.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=dst_msh.parent) as tmp_dir:
            geo_path = Path(tmp_dir) / "driver.geo"
            escaped_step = src_step.as_posix().replace('"', '\\"')
            if src_step.suffix.lower() == ".geo":
                geo_lines = [
                    f'Merge "{escaped_step}";',
                    f"Mesh.CharacteristicLengthMin = {float(mesh_size_mm):.12g};",
                    f"Mesh.CharacteristicLengthMax = {float(mesh_size_mm):.12g};",
                    f"Mesh.ElementOrder = {int(order)};",
                    f"Mesh.RandomSeed = {int(seed)};",
                    "Mesh.MshFileVersion = 4.1;",
                    "Mesh.Binary = 0;",
                ]
            else:
                geo_lines = [
                    'SetFactory("OpenCASCADE");',
                    'Geometry.OCCTargetUnit = "MM";',
                    f'ShapeFromFile("{escaped_step}");',
                    f"Mesh.CharacteristicLengthMin = {float(mesh_size_mm):.12g};",
                    f"Mesh.CharacteristicLengthMax = {float(mesh_size_mm):.12g};",
                    f"Mesh.ElementOrder = {int(order)};",
                    f"Mesh.RandomSeed = {int(seed)};",
                    "Mesh.MshFileVersion = 4.1;",
                    "Mesh.Binary = 0;",
                ]
            geo_path.write_text("\n".join(geo_lines) + "\n", encoding="utf-8")

            cmd = [
                gmsh_bin,
                str(geo_path),
                f"-{int(dim)}",
                "-order",
                str(int(order)),
                "-format",
                "msh41",
                "-o",
                str(dst_msh),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace_root.resolve()),
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_s),
                    shell=False,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise CadImportError(
                    "timeout",
                    f"external gmsh CLI timed out after {timeout_s:.1f}s",
                ) from exc
            except OSError as exc:
                raise CadImportError(
                    "execution", f"failed to launch external gmsh CLI: {exc}"
                ) from exc

            if proc.returncode != 0 or not dst_msh.is_file():
                stderr_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise CadImportError(
                    "meshing",
                    f"external gmsh CLI exited with code {proc.returncode}: {stderr_tail}",
                )

        wall_s = time.perf_counter() - t0
        n_nodes, n_cells = _read_meshio_msh_counts(dst_msh, dim)
        return SubprocessMeshReceipt(
            backend_id=self.backend_id,
            license_spdx=self.license_spdx,
            isolation_mode=self.isolation_mode,
            tool_version=gmsh_ver or "unknown",
            step_path=src_step.resolve()
            .relative_to(workspace_root.resolve())
            .as_posix(),
            msh_path=dst_msh.resolve().relative_to(workspace_root.resolve()).as_posix(),
            step_sha256=_sha256_file(src_step),
            msh_sha256=_sha256_file(dst_msh),
            dim=dim,
            element_order=order,
            mesh_size_mm=float(mesh_size_mm),
            seed=int(seed),
            node_count=n_nodes,
            cell_count=n_cells,
            wall_time_s=wall_s,
        )


__all__ = (
    "SubprocessGmshMesher",
    "diagnose_mesher_environment",
    "load_3d_msh_via_meshio",
)
