"""Study 5: a neural operator says at which load a jet engine bracket breaks, and where.

2,138 brackets of the open DeepJEB dataset, all held at the same four bolts and loaded at the
same pin. The operator learns the elastic stress that DeepJEB gives for them. FormaMech's
phase-field solver breaks brackets of grey cast iron that the operator has not seen: some
give the factor and the error band of the judge, and others, chosen before anything was
trained, are its exam. The exam also has simpler methods, for comparison.

Each stage keeps its work in ``.formamech-runs/datasets/deepjeb`` and goes on where it stopped:

    python scripts/studies_3d/study5_bracket_judge_3d.py lessons   # streams 122 GB
    python scripts/studies_3d/study5_bracket_judge_3d.py teach     # hours, less with --device cuda
    python scripts/studies_3d/study5_bracket_judge_3d.py break     # about 5 minutes a bracket
    python scripts/studies_3d/study5_bracket_judge_3d.py exam
    python scripts/studies_3d/study5_bracket_judge_3d.py starts    # about an hour

``break`` can run several times at once. Reading the dataset takes ``pip install h5py pyarrow``.

DeepJEB: S. Hong, Y. Kwon, D. Shin, J. Park, N. Kang, "DeepJEB: 3D Deep Learning-Based
Synthetic Jet Engine Bracket Dataset", J. Mech. Des. 147(4), 041703 (2025). Open Data Commons
Attribution License (ODC-By) 1.0. Neither the data nor weights trained on it are in the
repository.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import math
import os
import re
import tarfile
import time
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.cad.importing_3d import import_cad_3d
from piginot.cad.skin_3d import Skin3D, read_stl
from piginot.contracts import Unit, canonical_json_bytes
from piginot.geometry.filled_cells_3d import CellGrid
from piginot.serving.design_judge_3d import (
    BrittleLaw,
    BrokenDesign,
    DesignFamily,
    DesignJudge3D,
    FamilyHole,
    FamilyLoad,
    JudgeBand,
    LikelyBreak,
    OtherFamilyError,
    clear,
    likely_breaks,
    look,
)
from piginot.training.design_family_3d import break_design, crack_length_mm
from piginot.training.design_judge_3d import (
    DesignLesson,
    JudgeTraining,
    averaged_over_balls,
    teach_operator,
)

FloatArray = NDArray[np.float64]

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / ".formamech-runs" / "datasets" / "deepjeb"
SUMMARY = REPO_ROOT / "docs/assets/studies_3d/study5_bracket_judge_3d_summary.json"
STARTS = SUMMARY.with_name("study5_bracket_starts_3d_summary.json")
REVISION: Final = "160424ca2a5095315ff9ead8a5fc36d2667fd3c6"
SOURCE: Final = (
    "https://huggingface.co/datasets/KAIST-SmartDesignLab/DeepJEB/resolve/" + REVISION
)

UP: Final = (0.0, 0.0, 1.0)
BOLTS: Final = ((1.33, 3.02), (53.85, 4.49), (40.34, -146.7), (1.22, -147.6))
#: The loads as DeepJEB has them. The first one breaks the brackets.
VERTICAL_N: Final = 35_585.77
#: Grey cast iron GJL-250, as in FormaMech's design brief.
IRON: Final = BrittleLaw(110_000.0, 0.26, 1.9, 250.0)
FAMILY: Final = DesignFamily(
    name="jet engine brackets (DeepJEB)",
    grid=CellGrid((-42.0, -168.0, -2.0), (58, 96, 36), 2.0),
    holes=(
        *(
            FamilyHole(f"bolt{k + 1}", UP, (x, y, 0.0), 5.08)
            for k, (x, y) in enumerate(BOLTS)
        ),
        FamilyHole("pin", (0.0, 1.0, 0.0), (-19.92, 0.0, 46.76), 9.53, loaded=True),
    ),
    loads=(
        FamilyLoad("vertical", (0.0, 0.0, VERTICAL_N)),
        # Lessons only: what they do to a bracket helps the operator, and is not judged.
        FamilyLoad("horizontal"),
        FamilyLoad("diagonal"),
        FamilyLoad("torsion"),
    ),
    law=IRON,
    ball_mm=2.0,
    intact_within_mm=8.0,
)
HELD_BACK: Final = 80
#: Drawn from DeepJEB's own test brackets before anything was trained.
EXAM: Final = tuple(
    """
    12_525 14_107 34_20 72_497 107_95 125_58 129_400 140_447 149_561
    173_147 187_187 200_570 200_610 240_257 248_339 248_507 256_319 257_324
    270_454 291_416 293_295 306_8 321_348 323_113 342_241 348_459 371_342
    377_551 406_150 417_14 422_291 427_208 439_488 449_249 454_485 483_421
    486_6 486_77 494_624 527_472 533_630 548_234 559_14 565_79 616_205
    """.split()
)
MAX_NODES: Final = 60_000
FINER_NODES: Final = 160_000
MESH_SIZE_MM: Final = 8.0
_COORDS: Final = ("coord_x(mm)", "coord_y(mm)", "coord_z(mm)")
_STRESS: Final = tuple(f"{c}_stress(MPa)" for c in ("ver", "hor", "dia", "tor"))


# -- the dataset ------------------------------------------------------------------------------


def _members(archive: str, pattern: str) -> Iterator[tuple[str, bytes]]:
    """The files of an archive one after the other, without keeping the archive."""
    with (
        urllib.request.urlopen(f"{SOURCE}/{archive}.tar.gz", timeout=120) as stream,
        tarfile.open(fileobj=stream, mode="r|gz", bufsize=1 << 20) as tar,
    ):
        for member in tar:
            found = re.fullmatch(pattern, member.name)
            if member.isreg() and found:
                body = tar.extractfile(member)
                assert body is not None
                yield found[1], body.read()


def _keep(path: Path, write: Callable[[Path], object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(f".{os.getpid()}-{path.name}")
    write(fresh)
    os.replace(fresh, path)


def splits() -> tuple[list[str], list[str]]:
    """The lessons and the brackets held back from them, from DeepJEB's random split."""
    kept = DATA / "splits.json"
    if not kept.is_file():
        named = r"(?:\./)?Metadata/(train|test)_split_random\.json"
        found = {n: json.loads(b) for n, b in _members("Metadata", named)}
        _keep(kept, lambda p: p.write_text(json.dumps(found), encoding="utf-8"))
    found = json.loads(kept.read_text("utf-8"))
    learn = sorted(found["train"])
    np.random.default_rng(0).shuffle(learn)
    if not set(EXAM) <= set(found["test"]):
        raise ValueError("the exam is not among the test brackets of this revision")
    return learn[HELD_BACK:], learn[:HELD_BACK]


def fetch_surfaces() -> None:
    for name, body in _members(
        "SurfaceMesh", r"(?:\./)?SurfaceMesh/(?:.*/)?(\d+_\d+)\.stl"
    ):
        path = DATA / "surfaces" / f"{name}.stl"
        if not path.is_file():
            _keep(path, lambda p, b=body: p.write_bytes(b))  # type: ignore[misc]


def fetch_meshes() -> None:
    """Corners of the elements that the stress belongs to."""
    import h5py  # type: ignore[import-not-found]

    for name, body in _members("FieldMesh", r"(?:\./)?FieldMesh/(\d+_\d+)\.h5"):
        path = DATA / "meshes" / f"{name}.npz"
        if path.is_file():
            continue
        with h5py.File(io.BytesIO(body), "r") as h:
            cells, nodes = h["cells"][:, :4], h["vertices"][:]
        used, cells = np.unique(cells, return_inverse=True)
        kept = {
            "nodes": nodes[used].astype(np.float32),
            "cells": cells.reshape(-1, 4).astype(np.int32),
        }
        _keep(path, lambda p, k=kept: np.savez(p.open("wb"), **k))  # type: ignore[misc]


def make_lessons() -> None:
    """The averaged stress on the grid, from the tables of DeepJEB."""
    import pyarrow as pa  # type: ignore[import-not-found]
    import pyarrow.csv as pc  # type: ignore[import-not-found]
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    folder, wanted = DATA / "lessons", [*_COORDS, *_STRESS]
    types = pc.ConvertOptions(
        include_columns=wanted, column_types=dict.fromkeys(wanted, pa.float32())
    )
    for name, body in _members("Field", r"(?:\./)?Field/(\d+_\d+)\.csv"):
        mesh = DATA / "meshes" / f"{name}.npz"
        surface = DATA / "surfaces" / f"{name}.stl"
        if (folder / f"{name}.npz").is_file() or not (
            mesh.is_file() and surface.is_file()
        ):
            continue
        table = pc.read_csv(pa.py_buffer(body), convert_options=types)
        at, stress = (
            np.column_stack([table[c].to_numpy() for c in names]).astype(np.float64)
            for names in (_COORDS, _STRESS)
        )
        with np.load(mesh) as kept:
            nodes, cells = kept["nodes"].astype(np.float64), kept["cells"]
        # The table lists the nodes in another order.
        away, row = cKDTree(at).query(nodes)
        if away.max() > 0.01:
            print(f"{name}: the table and the mesh have other nodes, left out")
            continue
        lesson = lesson_of(name, read_stl(surface, Unit.MM), nodes, cells, stress[row])
        if lesson is not None:
            lesson.save(folder)


def lesson_of(
    name: str,
    skin: Skin3D,
    nodes: FloatArray,
    cells: NDArray[Any],
    stress_mpa: FloatArray,
) -> DesignLesson | None:
    try:
        design = FAMILY.read(skin)
    except OtherFamilyError as exc:
        print(f"{name}: left out, {exc}")
        return None
    averaged = averaged_over_balls(
        nodes,
        cells.astype(np.int64),
        stress_mpa,
        FAMILY.grid.middles(design.cells),
        FAMILY.ball_mm,
    )
    values = (averaged / IRON.tensile_strength_mpa).T.astype(np.float32)
    return DesignLesson(name, design, values)


def lessons_of(names: Sequence[str]) -> list[DesignLesson]:
    folder = DATA / "lessons"
    paths = [folder / f"{n}.npz" for n in names]
    return [DesignLesson.load(p) for p in paths if p.is_file()]


# -- the judge --------------------------------------------------------------------------------


def teach(device: str, passes: int) -> None:
    from safetensors.torch import save_file

    learn, back = splits()
    taught = teach_operator(
        FAMILY,
        lessons_of(learn),
        lessons_of(back),
        JudgeTraining(passes=passes, half_precision=device != "cpu"),
        device=device,
        keep_at=DATA / "teaching.safetensors",
        on_pass=lambda r: print(
            f"pass {r.number}: {r.seconds:.0f} s, highest stress off by "
            f"{r.median_error:.1%} in the median, {r.most_errors:.1%} at 90 %, place "
            f"right in {r.place_right:.0%}",
            flush=True,
        ),
    )
    # The band follows once brackets are broken (:func:`judge`).
    save_file(taught.network.state_dict(), DATA / "network.safetensors")
    known = taught.shapes
    np.savez(
        DATA / "shapes.npz",
        mean=known.mean,
        axes=known.axes,
        limit=np.asarray(known.limit),
    )


def _operator() -> tuple[Any, Any]:
    from safetensors.torch import load_file

    from piginot.operators.filled_cells_operator_3d import (
        FilledCellsConfig,
        FilledCellsOperator3D,
    )
    from piginot.serving.design_judge_3d import ShapeRange

    network = FilledCellsOperator3D(
        FilledCellsConfig.fitting(FAMILY.grid.cells, len(FAMILY.loads))
    )
    network.load_state_dict(load_file(DATA / "network.safetensors"))
    with np.load(DATA / "shapes.npz") as z:
        shapes = ShapeRange(z["mean"], z["axes"], float(z["limit"]))
    return network.eval(), shapes


def broken_of(names: Sequence[str]) -> list[BrokenDesign]:
    out = []
    for name in names:
        path = DATA / "broken" / f"{name}.json"
        if path.is_file():
            doc = json.loads(path.read_text("utf-8"))
            if "load_factor" in doc:
                out.append(BrokenDesign(name, doc["load_factor"], tuple(doc["at_mm"])))
    return out


def break_brackets(count_held_back: int) -> None:
    """Break the exam and the brackets for the band, without any help of the operator.

    So the exam says nothing in its favour.
    """
    _, back = splits()
    for name in (*EXAM, *back[:count_held_back]):
        path = DATA / "broken" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Another run of this stage may be at it.
            os.close(os.open(path.with_suffix(".begun"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        began = time.perf_counter()
        doc: dict[str, Any]
        try:
            mesh = import_cad_3d(
                DATA / "surfaces" / f"{name}.stl", mesh_size_mm=MESH_SIZE_MM
            ).mesh
            broken = break_design(FAMILY, name, mesh, max_nodes=MAX_NODES)
            assert broken is not None
            doc = {"load_factor": broken.load_factor, "at_mm": list(broken.at_mm)}
        except (ValueError, RuntimeError) as exc:
            doc = {"not_broken": str(exc)}
        doc["seconds"] = time.perf_counter() - began
        path.write_text(json.dumps(doc) + "\n", encoding="utf-8")
        print(name, doc, flush=True)


Judged = tuple[float, tuple[LikelyBreak, ...]]


def _elastic(lessons: Sequence[DesignLesson]) -> dict[str, Judged]:
    """What the stress of DeepJEB's own solve says about each bracket."""
    out = {}
    for x in lessons:
        stress = x.stress[0].astype(np.float64)
        top = float(stress[clear(FAMILY, x.design)].max())
        out[x.name] = (top, likely_breaks(FAMILY, x.design, stress))
    return out


def judge() -> tuple[DesignJudge3D, dict[str, Judged]]:
    """The operator with its band, from the brackets that were held back and broken."""
    network, shapes = _operator()
    learn, back = splits()
    lessons = {x.name: x for x in lessons_of(back)}
    broken = [b for b in broken_of(back) if b.name in lessons]
    values, _ = look(network, [lessons[b.name].design for b in broken])
    said = {}
    for b, v in zip(broken, values, strict=True):
        design = lessons[b.name].design
        top = float(v[0][clear(FAMILY, design)].max())
        said[b.name] = (top, likely_breaks(FAMILY, design, v[0]))
    band = JudgeBand.of(
        broken, [said[b.name][0] for b in broken], [said[b.name][1] for b in broken]
    )
    have = sum((DATA / "lessons" / f"{n}.npz").is_file() for n in learn)
    about = {
        "lessons": have,
        "source": "elastic stress of DeepJEB (ODC-By 1.0), phase-field solves by FormaMech",
        "solver": {
            "max_nodes": MAX_NODES,
            "length_scale_lc_mm": crack_length_mm(IRON),
        },
    }
    return DesignJudge3D(FAMILY, network, shapes, band, about), said


# -- the exam ---------------------------------------------------------------------------------


def _marks(
    factors: Sequence[float], places: Sequence[FloatArray], exam: Sequence[BrokenDesign]
) -> dict[str, float]:
    """``places``: for each bracket, the ones that a method names, the first first."""
    off = np.array(
        [abs(f / b.load_factor - 1.0) for f, b in zip(factors, exam, strict=True)]
    )
    away = [
        np.linalg.norm(np.atleast_2d(p) - np.asarray(b.at_mm), axis=1)
        for p, b in zip(places, exam, strict=True)
    ]
    return {
        "load_error_median": float(np.median(off)),
        "load_error_90": float(np.quantile(off, 0.9)),
        "load_error_largest": float(off.max()),
        "first_place_within_10_mm": float(np.mean([a[0] < 10.0 for a in away])),
        "one_place_within_10_mm": float(np.mean([a.min() < 10.0 for a in away])),
    }


def _at(places: Sequence[LikelyBreak]) -> FloatArray:
    return np.array([p.at_mm for p in places])


def _factor(broken: Sequence[BrokenDesign], said: dict[str, Judged]) -> float:
    """Averaged stress over the strength at which brackets break, by one method."""
    return float(
        np.exp(np.median([math.log(b.load_factor * said[b.name][0]) for b in broken]))
    )


def _coarse(lessons: Sequence[DesignLesson]) -> FloatArray:
    """The shapes on cells twice as large, one row for each."""
    return np.stack(
        [
            x.design.share.reshape(29, 2, 48, 2, 18, 2).mean(axis=(1, 3, 5)).ravel()
            for x in lessons
        ]
    )


def _shape_modes(
    learn: FloatArray, targets: FloatArray, asked: FloatArray, kept: int = 40
) -> FloatArray:
    """Gaussian process on the main modes of the shapes, as a plain surrogate would do it."""
    mean = learn.mean(axis=0)
    size, ways = np.linalg.eigh((learn - mean) @ (learn - mean).T)
    first = np.argsort(-size)[:kept]
    modes = (learn - mean).T @ ways[:, first] / np.sqrt(size[first])
    a, b = (learn - mean) @ modes, (asked - mean) @ modes
    spread = a.std(axis=0)
    a, b = a / spread, b / spread

    def near(p: FloatArray, q: FloatArray, length: float) -> FloatArray:
        gap = np.sum(p**2, 1)[:, None] + np.sum(q**2, 1)[None] - 2.0 * p @ q.T
        return np.asarray(np.exp(-gap / (8.0 * length**2)))

    check = np.arange(len(a)) % 5 == 0
    best = (math.inf, 0.0, 0.0)
    for length in (3.0, 6.0, 10.0, 20.0):
        for noise in (0.03, 0.1, 0.3, 1.0):
            k = near(a[~check], a[~check], length) + noise * np.eye(int((~check).sum()))
            middle = targets[~check].mean(axis=0)
            fit = np.linalg.solve(k, targets[~check] - middle)
            guess = near(a[check], a[~check], length) @ fit + middle
            off = float(np.mean((guess - targets[check])[:, 0] ** 2))
            best = min(best, (off, length, noise))
    _, length, noise = best
    middle = targets.mean(axis=0)
    fit = np.linalg.solve(near(a, a, length) + noise * np.eye(len(a)), targets - middle)
    return np.asarray(near(b, a, length) @ fit + middle)


def exam() -> dict[str, Any]:
    """Ask every method about the brackets of the exam, and write the summary."""
    learn, back = splits()
    the_judge, held = judge()
    band = the_judge.band
    tested = {x.name: x for x in lessons_of(EXAM)}
    broken = [b for b in broken_of(EXAM) if b.name in tested]
    apart = [b for b in broken_of(back) if b.name in held]
    began, answers = time.perf_counter(), []
    for b in broken:
        # From the file, as someone with a new bracket would ask.
        skin = read_stl(DATA / "surfaces" / f"{b.name}.stl", Unit.MM)
        answers.append(the_judge.judge(skin))
    seconds = (time.perf_counter() - began) / len(broken)
    known = [(a, b) for a, b in zip(answers, broken, strict=True) if a.trusted]
    methods = {
        "operator": _marks(
            [a.load_factor or 0.0 for a, _ in known],
            [_at(a.places) for a, _ in known],
            [b for _, b in known],
        )
    }
    inside = [(a.low or 0.0) <= b.load_factor <= (a.high or 0.0) for a, b in known]
    elastic = _elastic([*tested.values(), *lessons_of([b.name for b in apart])])
    factor = _factor(apart, elastic)
    methods["one elastic solve of the bracket"] = _marks(
        [factor / elastic[b.name][0] for b in broken],
        [_at(elastic[b.name][1]) for b in broken],
        broken,
    )
    lessons = lessons_of(learn)
    learned = _elastic(lessons)
    targets = np.array(
        [[math.log(t), *np.asarray(p[0].at_mm) / 20.0] for t, p in learned.values()]
    )
    shapes, asked = _coarse(lessons), _coarse([tested[b.name] for b in broken])
    gap = np.sum(shapes**2, 1)[:, None] + np.sum(asked**2, 1) - 2.0 * shapes @ asked.T
    for name, guess in (
        ("the most similar bracket with a known stress", targets[gap.argmin(axis=0)]),
        ("regression on 40 shape modes", _shape_modes(shapes, targets, asked)),
    ):
        methods[name] = _marks(
            factor / np.exp(guess[:, 0]), list(20.0 * guess[:, 1:]), broken
        )
    loads = [b.load_factor for b in apart]
    middle = np.median([b.at_mm for b in apart], axis=0)
    methods["the same answer for all"] = _marks(
        [float(np.median(loads))] * len(broken), [middle] * len(broken), broken
    )
    doc = {
        "study": "study5_bracket_judge_3d",
        "dataset": {
            "name": "DeepJEB",
            "revision": REVISION,
            "licence": "ODC-By 1.0",
            "doi": "10.1115/1.4067089",
        },
        "material": dataclasses.asdict(IRON),
        "lessons": len(lessons),
        "broken_for_the_band": band.designs,
        "exam": len(broken),
        "answered": len(known),
        "band": dataclasses.asdict(band),
        "within_band": float(np.mean(inside)),
        "seconds_per_bracket": seconds,
        "solver_seconds_median": _solver_seconds([b.name for b in broken]),
        "methods": methods,
        "brackets": [
            {
                "name": b.name,
                "solver": b.load_factor,
                "judge": a.load_factor,
                "low": a.low,
                "high": a.high,
                "off_mm": min(math.dist(p.at_mm, b.at_mm) for p in a.places),
            }
            for a, b in known
        ],
        "experimental_validation": False,
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_bytes(canonical_json_bytes(doc) + b"\n")
    the_judge.save(DATA / "judge")
    return doc


def starts() -> dict[str, Any]:
    """Does the solver find a weaker place when it starts where the judge says?

    Ten of the brackets that gave the band, each on one mesh of its own and solved twice:
    with the search of the solver, and with small elements at the places of the judge. The
    first of them again on a mesh with more nodes.
    """
    _, back = splits()
    the_judge = DesignJudge3D.load(DATA / "judge")
    names, solved = [b.name for b in broken_of(back)][::6], []
    for name in names:
        path = DATA / "starts" / f"{name}.json"
        if not path.is_file():
            surface = DATA / "surfaces" / f"{name}.stl"
            named = [
                p.at_mm for p in the_judge.judge(read_stl(surface, Unit.MM)).places
            ]
            mesh = import_cad_3d(surface, mesh_size_mm=MESH_SIZE_MM).mesh
            found = []
            for most in (MAX_NODES, FINER_NODES)[: 2 if name == names[0] else 1]:
                doc: dict[str, Any] = {"name": name, "max_nodes": most}
                for way, places in (("search", []), ("judge", named)):
                    broken = break_design(
                        FAMILY, name, mesh, max_nodes=most, starts_near_mm=places
                    )
                    assert broken is not None
                    doc[way] = {
                        "load_factor": broken.load_factor,
                        "at_mm": list(broken.at_mm),
                    }
                found.append(doc)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(found) + "\n", encoding="utf-8")
        solved.extend(json.loads(path.read_text("utf-8")))
    out = {"study": "study5_bracket_starts_3d", "brackets": solved}
    STARTS.write_bytes(canonical_json_bytes(out) + b"\n")
    return out


def _solver_seconds(names: Sequence[str]) -> float:
    docs = [
        json.loads((DATA / "broken" / f"{n}.json").read_text("utf-8")) for n in names
    ]
    return float(np.median([d["seconds"] for d in docs]))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "stage", choices=("lessons", "teach", "break", "exam", "starts")
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--passes", type=int, default=30)
    parser.add_argument("--held-back", type=int, default=60)
    args = parser.parse_args()
    if args.stage == "lessons":
        splits()
        fetch_surfaces()
        fetch_meshes()
        make_lessons()
    elif args.stage == "teach":
        teach(args.device, args.passes)
    elif args.stage == "break":
        break_brackets(args.held_back)
    elif args.stage == "starts":
        for x in starts()["brackets"]:
            a, b = x["search"], x["judge"]
            print(
                f"{x['name']} within {x['max_nodes']} nodes: "
                f"{b['load_factor'] / a['load_factor'] - 1.0:+.1%}, "
                f"{math.dist(a['at_mm'], b['at_mm']):.0f} mm apart"
            )
    else:
        doc = exam()
        for name, marks in doc["methods"].items():
            print(name, {k: round(v, 3) for k, v in marks.items()})
        print(f"{doc['within_band']:.0%} of the exam lie within the band")


if __name__ == "__main__":
    main()
