"""Run the exported ``calculix`` UMAT inside a CalculiX build and check it against PyTorch.

``export.umat`` checks the generated Fortran at single material points. That does not say what
CalculiX does with it: CalculiX's nonlinear Abaqus adapter (``ABAQUSNL``) hands a user routine the
corotational Cauchy stress and rotates the result back itself, so a routine that returns the spatial
stress comes out rotated twice. This script links the exported file into a CalculiX you built from
source and runs two one-element tests (one C3D8 element, ``NLGEOM``):

1. ``homogeneous``: every node is prescribed so that ``F = Rz(theta) diag(1.25, 0.9, 0.95)``. The
   Cauchy stress CalculiX prints at the 8 integration points and the resultant nodal force on the
   loaded face are compared with PyTorch's (``J sigma F^-T e1``).
2. ``equilibrium``: the fixed face follows a rigid rotation, the loaded face is pulled along the
   rotated axis with free lateral motion. The stress must be the rotated stress of the unrotated run,
   ``sigma(theta) = R sigma(0) R^T``, and the Newton iteration count is reported.

Build CalculiX once (for example ``apt-get source calculix-ccx`` and ``make`` in ``ccx_2.xx/src``
with the flags of the Debian package), then::

    python scripts/verify_umat_calculix.py --ccx-build path/to/ccx_2.21/src

``--target abaqus`` runs the Abaqus file instead; it is expected to fail from 30 degrees on.
Needs gfortran, torch and a CalculiX build tree with ``ccx_<version>.o`` and ``ccx_<version>.a``.
This is a one-element check of the frame convention, not a validation of the material, and it was run
against CalculiX 2.21 only.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from piginot.export.umat_export import render_umat_source  # noqa: E402
from piginot.materials.neural_polyconvex import (  # noqa: E402
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
    load_neural_material,
)

NODES = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=float,
)
FIXED, LOADED = [1, 4, 5, 8], [2, 3, 6, 7]
STRETCH = np.diag([1.25, 0.90, 0.95])
VOIGT = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
LIBS = [
    "-lspooles",
    "-lpthread",
    "-larpack",
    "-llapack",
    "-lblas",
    "-lm",
    "-lc",
    "-fopenmp",
]


def default_material() -> PolyconvexNeuralMaterial:
    """The material the repository tests use: coupled basis, hidden (6, 5), seed 3, noise 0.1."""
    seed = 3
    mat = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(6, 5),
            invariant_basis="coupled",
            seed=seed,
            initial_icnn_scale=0.3,
        )
    )
    gen = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for p in mat.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    return mat


def _tag(angle: float) -> str:
    return str(int(angle)).replace("-", "m")


def rot_z(deg: float) -> np.ndarray:
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def cauchy(mat: PolyconvexNeuralMaterial, f: np.ndarray) -> np.ndarray:
    p = mat.first_piola(torch.as_tensor(f, dtype=torch.float64)).detach().numpy()
    return np.asarray(p @ f.T / np.linalg.det(f))


def voigt(t: np.ndarray) -> np.ndarray:
    return np.array([t[i, j] for i, j in VOIGT])


def tensor(v: np.ndarray) -> np.ndarray:
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def build_ccx(ccx_build: Path, source: str, work: Path) -> Path:
    """Compile the exported file and link it ahead of the CalculiX archive."""
    mains = sorted(glob.glob(str(ccx_build / "ccx_[0-9]*.o")))
    archives = sorted(glob.glob(str(ccx_build / "ccx_[0-9]*.a")))
    if not mains or not archives:
        raise SystemExit(
            f"no ccx_<version>.o / .a in {ccx_build}: build CalculiX there first"
        )
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        raise SystemExit("gfortran is needed to compile the exported UMAT")
    src = work / "umat_export.f90"
    src.write_text(source, encoding="utf-8")
    obj = work / "umat_export.o"
    subprocess.run([gfortran, "-O2", "-w", "-c", str(src), "-o", str(obj)], check=True)
    exe = work / "ccx_umat_check"
    # The exported object defines umat_ first, so the archive's stub umat.o is never pulled in.
    subprocess.run(
        [gfortran, "-o", str(exe), mains[0], str(obj), archives[0], *LIBS], check=True
    )
    return exe


def deck(
    f_rot: np.ndarray | None,
    delta: float,
    angle: float,
    mat_name: str,
    homogeneous: bool,
    incr: str,
) -> str:
    lines = ["*NODE"] + [
        f"{i + 1}, {x[0]}, {x[1]}, {x[2]}" for i, x in enumerate(NODES)
    ]
    lines += [
        "*ELEMENT, TYPE=C3D8, ELSET=EALL",
        "1, 1,2,3,4,5,6,7,8",
        "*NSET, NSET=NALL, GENERATE",
        "1,8",
    ]
    if not homogeneous:
        r = rot_z(angle)
        n, ey = r[:, 0], r[:, 1]
        lines += ["*NSET, NSET=NLOAD", ",".join(map(str, LOADED))]
        lines += ["*TRANSFORM, NSET=NLOAD, TYPE=R"]
        lines += [
            f"{n[0]:.14g},{n[1]:.14g},{n[2]:.14g},{ey[0]:.14g},{ey[1]:.14g},{ey[2]:.14g}"
        ]
    lines += [
        f"*MATERIAL, NAME={mat_name}",
        "*USER MATERIAL, CONSTANTS=1",
        "0.,",
        f"*SOLID SECTION, ELSET=EALL, MATERIAL={mat_name}",
        "*STEP, NLGEOM",
        "*STATIC",
        incr,
        "*BOUNDARY",
    ]
    if homogeneous:
        assert f_rot is not None
        for i, x in enumerate(NODES):
            u = (f_rot - np.eye(3)) @ x
            lines += [f"{i + 1}, {d + 1}, {d + 1}, {u[d]:.14g}" for d in range(3)]
    else:
        r = rot_z(angle)
        n = r[:, 0]
        for nid in FIXED:
            u = (r - np.eye(3)) @ NODES[nid - 1]
            lines += [f"{nid}, {d + 1}, {d + 1}, {u[d]:.14g}" for d in range(3)]
        for nid in LOADED:
            lines.append(f"{nid}, 1, 1, {1 + delta - n @ NODES[nid - 1]:.14g}")
    lines += ["*EL PRINT, ELSET=EALL", "S"]
    if homogeneous:
        lines += ["*NODE PRINT, NSET=NALL", "RF"]
    lines += ["*END STEP"]
    return "\n".join(lines) + "\n"


TET10 = np.array(
    [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0, 0.5], [0, 0.5, 0.5],
    ],
    dtype=float,
)  # fmt: skip


def tet10_deck(f_rot: np.ndarray, mat_name: str) -> str:
    """One C3D10 element with every node prescribed to the homogeneous deformation ``f_rot``."""
    lines = ["*NODE"] + [
        f"{i + 1}, {x[0]}, {x[1]}, {x[2]}" for i, x in enumerate(TET10)
    ]
    lines += [
        "*ELEMENT, TYPE=C3D10, ELSET=EALL",
        "1, " + ",".join(str(i) for i in range(1, 11)),
        f"*MATERIAL, NAME={mat_name}",
        "*USER MATERIAL, CONSTANTS=1",
        "0.,",
        f"*SOLID SECTION, ELSET=EALL, MATERIAL={mat_name}",
        "*STEP, NLGEOM",
        "*STATIC",
        "1.,1.,1e-5,1.",
        "*BOUNDARY",
    ]
    for i, x in enumerate(TET10):
        u = (f_rot - np.eye(3)) @ x
        lines += [f"{i + 1}, {d + 1}, {d + 1}, {u[d]:.14g}" for d in range(3)]
    lines += ["*EL PRINT, ELSET=EALL", "S", "*END STEP"]
    return "\n".join(lines) + "\n"


def run_ccx(
    exe: Path, work: Path, job: str, text: str
) -> tuple[np.ndarray, int, str, np.ndarray]:
    (work / f"{job}.inp").write_text(text)
    proc = subprocess.run(
        [str(exe), job],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    dat = work / f"{job}.dat"
    stresses: np.ndarray = np.empty((0, 6))
    forces: np.ndarray = np.zeros((8, 3))
    if dat.exists():
        text_dat = dat.read_text()
        blocks = re.findall(r"stresses .*?\n\n(.*?)(?:\n\n|\Z)", text_dat, re.S)
        if blocks:
            rows = [
                ln.split() for ln in blocks[-1].splitlines() if len(ln.split()) == 8
            ]
            stresses = np.array([[float(x) for x in r[2:]] for r in rows])
        force_blocks = re.findall(r"forces .*?\n\n(.*?)(?:\n\n|\Z)", text_dat, re.S)
        if force_blocks:
            for ln in force_blocks[-1].splitlines():
                parts = ln.split()
                if len(parts) == 4 and parts[0].isdigit():
                    forces[int(parts[0]) - 1] = [float(x) for x in parts[1:]]
    iterations = 0
    sta = work / f"{job}.sta"
    if sta.exists():
        for ln in sta.read_text().splitlines():
            parts = ln.split()
            if len(parts) >= 4 and parts[0] == "1" and parts[1].isdigit():
                iterations += int(parts[3])
    problems = [ln.strip() for ln in proc.stdout.splitlines() if "ERROR" in ln][:2]
    return stresses, iterations, "; ".join(problems), forces


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--ccx-build",
        type=Path,
        required=True,
        help="CalculiX src directory with ccx_<version>.o and .a",
    )
    ap.add_argument(
        "--material",
        type=Path,
        help="a saved neural material (.safetensors); default: the test material",
    )
    ap.add_argument("--target", choices=("calculix", "abaqus"), default="calculix")
    ap.add_argument(
        "--angles", default="0,30,60,90,-45", help="rotations about z in degrees"
    )
    ap.add_argument("--tet10-angles", default="0,30,-45")
    ap.add_argument("--equilibrium-angles", default="0,30,60")
    ap.add_argument(
        "--stress-tolerance",
        type=float,
        default=1.0e-5,
        help="homogeneous test, relative to max |stress|",
    )
    ap.add_argument(
        "--force-tolerance",
        type=float,
        default=1.0e-5,
        help="resultant force on the loaded face",
    )
    ap.add_argument(
        "--objectivity-tolerance",
        type=float,
        default=1.0e-3,
        help="equilibrium test, relative to max |stress|",
    )
    ap.add_argument(
        "--workdir",
        type=Path,
        help="keep the decks and results here (default: a temporary directory)",
    )
    ap.add_argument("--json", type=Path, help="write the numbers to this file")
    args = ap.parse_args()

    mat = load_neural_material(args.material) if args.material else default_material()
    work = args.workdir or Path(tempfile.mkdtemp(prefix="fm_ccx_umat_"))
    work.mkdir(parents=True, exist_ok=True)
    source = render_umat_source(mat, name="check", target=args.target)
    exe = build_ccx(args.ccx_build, source, work)
    mat_name = "ABAQUSNL_CHECK"
    report: dict[str, Any] = {
        "target": args.target,
        "homogeneous": {},
        "tet10": {},
        "equilibrium": {},
    }
    ok = True

    force_sign: float | None = None
    print(
        f"target {args.target}; homogeneous F = Rz(theta) diag(1.25, 0.9, 0.95), 8 integration points"
    )
    for angle in (float(a) for a in args.angles.split(",")):
        f = rot_z(angle) @ STRETCH
        ref = voigt(cauchy(mat, f))
        ips, _, problem, forces = run_ccx(
            exe,
            work,
            f"hom_{_tag(angle)}",
            deck(f, 0.0, angle, mat_name, True, "1.,1.,1e-5,1."),
        )
        if len(ips) != 8:
            print(f"  theta {angle:6.1f}: no result ({problem})")
            ok = False
            continue
        err = float(np.abs(ips - ref).max() / np.abs(ref).max())
        # The four nodes of the face X = 1 carry the nominal traction P e1 = J sigma F^-T e1 (face area 1).
        # CalculiX reports reaction forces, so the sign is taken from the first (unrotated) case.
        expected_force = (
            np.linalg.det(f)
            * cauchy(mat, f)
            @ np.linalg.inv(f).T
            @ np.array([1.0, 0.0, 0.0])
        )
        force = forces[[n - 1 for n in LOADED]].sum(axis=0)
        if force_sign is None:
            force_sign = 1.0 if force @ expected_force >= 0.0 else -1.0
        force_err = float(
            np.abs(force - force_sign * expected_force).max()
            / np.abs(expected_force).max()
        )
        good = err <= args.stress_tolerance and force_err <= args.force_tolerance
        ok &= good
        report["homogeneous"][angle] = {
            "relative_error": err,
            "force_relative_error": force_err,
            "reference": ref.tolist(),
            "ccx": ips[0].tolist(),
        }
        print(
            f"  theta {angle:6.1f}: stress error {err:.2e}, face force error {force_err:.2e} {'ok' if good else 'FAILS'}   "
            f"Sxx,Syy,Sxy ccx {ips[0][0]:.5f} {ips[0][1]:.5f} {ips[0][3]:.5f} | torch {ref[0]:.5f} {ref[1]:.5f} {ref[3]:.5f}"
        )

    print("homogeneous, one C3D10 element (4 integration points)")
    for angle in (float(a) for a in args.tet10_angles.split(",")):
        f = rot_z(angle) @ STRETCH
        ref = voigt(cauchy(mat, f))
        ips, _, problem, _ = run_ccx(
            exe, work, f"tet10_{_tag(angle)}", tet10_deck(f, mat_name)
        )
        if len(ips) != 4:
            print(f"  theta {angle:6.1f}: no result ({problem})")
            ok = False
            continue
        err = float(np.abs(ips - ref).max() / np.abs(ref).max())
        good = err <= args.stress_tolerance
        ok &= good
        report["tet10"][angle] = {"relative_error": err}
        print(
            f"  theta {angle:6.1f}: stress error {err:.2e} {'ok' if good else 'FAILS'}"
        )

    print("equilibrium (20 increments): sigma(theta) must equal R sigma(0) R^T")
    base: np.ndarray | None = None
    for angle in (float(a) for a in args.equilibrium_angles.split(",")):
        ips, its, problem, _ = run_ccx(
            exe,
            work,
            f"eq_{_tag(angle)}",
            deck(None, 0.25, angle, mat_name, False, "0.05,1.,1e-5,0.05"),
        )
        if len(ips) != 8:
            print(f"  theta {angle:6.1f}: no result ({problem})")
            ok = False
            continue
        if base is None:
            base = ips
        r = rot_z(angle - float(args.equilibrium_angles.split(",")[0]))
        expected = np.array([voigt(r @ tensor(v) @ r.T) for v in base])
        err = float(np.abs(ips - expected).max() / np.abs(base).max())
        good = err <= args.objectivity_tolerance
        ok &= good
        report["equilibrium"][angle] = {"relative_error": err, "newton_iterations": its}
        print(
            f"  theta {angle:6.1f}: objectivity error {err:.2e} {'ok' if good else 'FAILS'}   Newton iterations {its}"
        )

    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
