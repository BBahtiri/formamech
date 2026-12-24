"""Project service: one view over today's separate 2D and 3D workspace folders.

A project is a workspace directory. ``<root>/.formamech-workbench/project.json``
holds the name and creation time; everything else (geometry, bundles, receipts,
the audit ledger, legacy 2D/3D state) is discovered by scanning, so existing
workspaces created by the Streamlit Workbench, the CLI or the MCP server open
without migration and without being modified.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from piginot.harness.artifacts import saved_robots

PROJECT_SCHEMA: Final = "formamech.workbench-project-v1"
META_DIR: Final = ".formamech-workbench"
_GEOMETRY_SUFFIXES: Final = {".step", ".stp", ".dxf", ".brep"}
_SKIP_DIRS: Final = {
    META_DIR,
    ".formamech-agent",
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
}
_MAX_SCAN_FILES: Final = 5000
# Variants written while ranking candidates. They are alternatives under test, not the
# project's geometry, so they neither list as geometry nor make results look stale.
_CANDIDATE_STEP_DIR: Final = "candidates_3d/steps/"


def _is_candidate_step(rel: str, root: Path) -> bool:
    """True for a variant STEP written by ``design.rank_candidates_3d``.

    The default output folder is matched by name. A ranking run with its own
    ``output_dir`` is recognised by the ``ranking.json`` next to its ``steps/``
    folder, so a second ranking round does not turn its variants into part files.
    """
    if rel.startswith(_CANDIDATE_STEP_DIR) or f"/{_CANDIDATE_STEP_DIR}" in rel:
        return True
    parts = Path(rel).parts
    return any(
        part == "steps" and (root.joinpath(*parts[:i]) / "ranking.json").is_file()
        for i, part in enumerate(parts[:-1])
        if i > 0
    )


def _newest_geometry_for(
    result_rel: str, geometry_times: Sequence[tuple[float, str]]
) -> float:
    """Newest geometry time that a result at ``result_rel`` can be stale against.

    A result in ``<part>/results*/`` belongs to the part workspace ``<part>``, so
    only geometry inside that workspace counts: regenerating or importing another
    part (an adopted candidate, a finer mesh in its own folder) does not make it
    stale. A result at the project root, or in a workspace with no geometry of its
    own, is compared against the newest geometry in the whole project.
    """
    newest_anywhere = max((t for t, _ in geometry_times), default=0.0)
    owner = Path(result_rel).parts[:-2]
    if not owner:
        return newest_anywhere
    prefix = "/".join(owner) + "/"
    own = [t for t, r in geometry_times if r.startswith(prefix)]
    return max(own) if own else newest_anywhere


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _scan_briefs(root: Path, files: Sequence[Path]) -> list[dict[str, Any]]:
    """Design briefs in the project with whether each still matches its geometry."""
    rows: list[dict[str, Any]] = []
    for path in files:
        if path.name != "design_brief_3d.json":
            continue
        doc = _read_json(path)
        if doc is None:
            continue
        preview = _read_json(path.parent / "geometry_3d" / "preview_3d.json")
        current = preview is not None and str(preview.get("geometry_id")) == str(
            doc.get("geometry_id")
        )
        state = _read_json(path.parent / "state_3d.json")
        in_sync = state is not None and str(state.get("draft_revision")) == str(
            doc.get("state_revision")
        )
        faces = doc.get("faces")
        material = doc.get("material")
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "workspace": path.parent.relative_to(root).as_posix() or ".",
                "status": ("present" if in_sync else "drifted") if current else "stale",
                "face_count": len(faces) if isinstance(faces, list) else 0,
                "material": material.get("name")
                if isinstance(material, dict)
                else None,
                "safety_factor_target": doc.get("safety_factor_target"),
                "mtime": path.stat().st_mtime,
            }
        )
    rows.sort(key=lambda r: float(r["mtime"]), reverse=True)
    return rows


def _scan_part_checks(files: Sequence[Path], root: Path) -> list[dict[str, Any]]:
    """Saved part checks: where, for which workspace, and the verdict."""
    rows: list[dict[str, Any]] = []
    for path in files:
        if path.name != "part_check.json":
            continue
        doc = _read_json(path)
        if doc is None or doc.get("schema") != "formamech.part-check-3d-v1":
            continue
        ws_dir = path.parent.parent
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "workspace": ws_dir.relative_to(root).as_posix() or ".",
                "verdict": doc.get("verdict"),
                "receipt_sha256": doc.get("receipt_sha256"),
                "mtime": path.stat().st_mtime,
            }
        )
    rows.sort(key=lambda r: float(r["mtime"]), reverse=True)
    return rows


def _scan_contracts(files: Sequence[Path], root: Path) -> list[dict[str, Any]]:
    """Requirement contracts: where, how many windows, and whether the current one is closed."""
    rows: list[dict[str, Any]] = []
    for path in files:
        if path.name != "requirement_contract_3d.json":
            continue
        doc = _read_json(path)
        if doc is None or doc.get("schema") != "formamech.requirement-contract-v1":
            continue
        closure = _read_json(path.parent / "certification_3d" / "contract_closure.json")
        sha = doc.get("contract_sha256")
        closed_contract = (closure or {}).get("contract") or {}
        reqs = doc.get("requirements")
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "workspace": path.parent.relative_to(root).as_posix() or ".",
                "title": doc.get("title") or "",
                "revision": doc.get("revision", 1),
                "requirement_count": len(reqs) if isinstance(reqs, list) else 0,
                "contract_sha256": sha,
                "closed": isinstance(closed_contract, dict)
                and closed_contract.get("contract_sha256") == sha,
                "mtime": path.stat().st_mtime,
            }
        )
    rows.sort(key=lambda r: float(r["mtime"]), reverse=True)
    return rows


def _scan_rankings(files: Sequence[Path], root: Path) -> list[dict[str, Any]]:
    """Saved candidate rankings: where, for which workspace, and what they found."""
    rows: list[dict[str, Any]] = []
    for path in files:
        if path.name != "ranking.json":
            continue
        doc = _read_json(path)
        if doc is None or doc.get("schema") != "formamech.candidate-ranking-3d-v1":
            continue
        summary = doc.get("summary")
        summary = summary if isinstance(summary, dict) else {}
        ws_dir = path.parent.parent
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "workspace": ws_dir.relative_to(root).as_posix() or ".",
                "n_candidates": summary.get("n_candidates"),
                "certified_parts": summary.get("certified_parts"),
                "best_candidate_id": summary.get("best_candidate_id"),
                "receipt_sha256": doc.get("receipt_sha256"),
                "mtime": path.stat().st_mtime,
            }
        )
    rows.sort(key=lambda r: float(r["mtime"]), reverse=True)
    return rows


def _utc_now() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _walk(root: Path, max_depth: int = 4) -> list[Path]:
    """Bounded, symlink-safe file walk under ``root``."""
    out: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack and len(out) < _MAX_SCAN_FILES:
        directory, depth = stack.pop()
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name in _SKIP_DIRS or depth + 1 > max_depth:
                    continue
                stack.append((entry, depth + 1))
            elif entry.is_file():
                out.append(entry)
    return out


class ProjectStore:
    """Read-mostly project view over a workspace directory."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_dir = self.root / META_DIR
        self.meta_path = self.meta_dir / "project.json"

    def _read_meta(self) -> dict[str, Any]:
        if self.meta_path.is_file():
            try:
                raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {}
            if isinstance(raw, dict):
                return raw
        return {}

    def ensure(self, name: str | None = None) -> dict[str, Any]:
        """Create ``project.json`` on first use and return it."""
        meta = self._read_meta()
        if meta.get("schema") == PROJECT_SCHEMA:
            return meta
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema": PROJECT_SCHEMA,
            "name": name or self.root.name,
            "created_at": _utc_now(),
        }
        self.meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return meta

    def rename(self, name: str) -> dict[str, Any]:
        clean = name.strip()
        if not clean or len(clean) > 120:
            raise ValueError("project name must be 1-120 characters")
        meta = self.ensure()
        meta["name"] = clean
        self.meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return meta

    def list_files(
        self, suffixes: Sequence[str] = (), limit: int = 500
    ) -> list[dict[str, Any]]:
        """Project files (relative paths) filtered by suffix, newest first.

        Feeds the path pickers in capability forms; never leaves the root and
        skips the Workbench and harness metadata folders.
        """
        wanted = {("." + s.strip().lower().lstrip(".")) for s in suffixes if s.strip()}
        rows: list[dict[str, Any]] = []
        for p in _walk(self.root):
            if wanted and p.suffix.lower() not in wanted:
                continue
            stat = p.stat()
            rows.append(
                {
                    "path": p.relative_to(self.root).as_posix(),
                    "bytes": stat.st_size,
                    "mtime": stat.st_mtime,
                }
            )
        rows.sort(key=lambda r: float(r["mtime"]), reverse=True)
        return rows[: max(1, min(limit, 2000))]

    def describe(self) -> dict[str, Any]:
        """Scan the workspace and return the project document."""
        meta = self._read_meta()
        files = _walk(self.root)
        rel = [(p, p.relative_to(self.root).as_posix()) for p in files]

        geometry = [
            {"path": r, "kind": p.suffix.lower().lstrip("."), "bytes": p.stat().st_size}
            for p, r in rel
            if p.suffix.lower() in _GEOMETRY_SUFFIXES
            and not _is_candidate_step(r, self.root)
        ]
        bundles = sorted(
            {
                p.parent.relative_to(self.root).as_posix() or "."
                for p, _ in rel
                if p.name == "bundle.json"
            }
        )
        receipts = [r for _, r in rel if "receipt" in Path(r).name.lower()]
        receipts = [r for r in receipts if r.endswith(".json")]
        preview_files = [(p, r) for p, r in rel if p.name == "preview_3d.json"]
        result_files = [
            (p, r)
            for p, r in rel
            if p.suffix.lower() == ".npz"
            and len(Path(r).parts) >= 2
            and "results" in Path(r).parts[-2]
        ]
        previews = [{"path": r, "mtime": p.stat().st_mtime} for p, r in preview_files]
        results = [{"path": r, "mtime": p.stat().st_mtime} for p, r in result_files]
        geometry_times = [(p.stat().st_mtime, r) for p, r in preview_files] + [
            (p.stat().st_mtime, r)
            for p, r in rel
            if p.suffix.lower() in _GEOMETRY_SUFFIXES
            and not _is_candidate_step(r, self.root)
        ]
        stale_results = [
            r
            for p, r in result_files
            if p.stat().st_mtime < _newest_geometry_for(r, geometry_times)
        ]

        briefs = _scan_briefs(self.root, [p for p, _ in rel])
        part_checks = _scan_part_checks([p for p, _ in rel], self.root)
        rankings = _scan_rankings([p for p, _ in rel], self.root)
        contracts = _scan_contracts([p for p, _ in rel], self.root)

        ledger = self.root / "audit-ledger.jsonl"
        harness_ledger = self.root / ".formamech-agent" / "ledger.jsonl"
        legacy_2d = (self.root / "physics.json").is_file() or (
            self.root / "geometry"
        ).is_dir()
        legacy_3d = (self.root / "state_3d.json").is_file() or (
            self.root / "geometry_3d"
        ).is_dir()
        robots = saved_robots(self.root)
        jobs_dir = self.meta_dir / "jobs"
        job_count = len(list(jobs_dir.glob("*/job.json"))) if jobs_dir.is_dir() else 0

        return {
            "schema": PROJECT_SCHEMA,
            "name": str(meta.get("name") or self.root.name),
            "created_at": meta.get("created_at"),
            "root": str(self.root),
            "geometry": geometry,
            "previews": previews,
            "results": results,
            "briefs": briefs,
            "part_checks": part_checks,
            "rankings": rankings,
            "contracts": contracts,
            "robots": robots,
            "stale_results": stale_results,
            "bundles": bundles,
            "receipts": receipts[:200],
            "ledger": {
                "serving": ledger.is_file(),
                "harness": harness_ledger.is_file(),
            },
            "legacy": {"two_d": legacy_2d, "three_d": legacy_3d},
            "job_count": job_count,
            "next_action": _next_action(
                # A part is ready once it is meshed (it has a preview). A STEP file on its own,
                # for example after a meshing run failed, is not a part an analysis can use.
                has_geometry=bool(previews) or legacy_2d or legacy_3d,
                has_unmeshed_geometry=bool(geometry),
                has_results=bool(results),
                has_robot=bool(robots),
                stale=bool(stale_results),
                has_bundle=bool(bundles),
                has_receipt=bool(receipts),
                has_open_brief=any(
                    b["status"] == "present"
                    and not any(c["workspace"] == b["workspace"] for c in part_checks)
                    for b in briefs
                ),
                has_open_contract=any(
                    not c["closed"]
                    and any(k["workspace"] == c["workspace"] for k in part_checks)
                    for c in contracts
                ),
            ),
        }


def _next_action(
    *,
    has_geometry: bool,
    has_results: bool,
    stale: bool,
    has_bundle: bool,
    has_receipt: bool,
    has_open_brief: bool = False,
    has_unmeshed_geometry: bool = False,
    has_open_contract: bool = False,
    has_robot: bool = False,
) -> dict[str, str]:
    """One recommended next step, shown on the Home page."""
    if not has_geometry and has_unmeshed_geometry:
        return {
            "page": "geometry",
            "title": "Mesh your part",
            "detail": "A CAD file is in the project but it has not been meshed, so it cannot be analysed yet.",
        }
    if not has_geometry and has_robot:
        return {
            "page": "robotics",
            "title": "Continue with your robot",
            "detail": "The Robotics page shows what was run on it, what is out of date and what comes next.",
        }
    if not has_geometry:
        return {
            "page": "geometry",
            "title": "Add geometry",
            "detail": "Generate a sample part or import a STEP or STL file.",
        }
    if has_open_brief:
        return {
            "page": "certify",
            "title": "Check your part",
            "detail": "You stated the supports, loads and material. Check the part against them.",
        }
    if has_open_contract:
        return {
            "page": "certify",
            "title": "Prove the requirements",
            "detail": "The part was checked, but its requirement contract is not closed yet. See which windows still need evidence.",
        }
    if stale:
        return {
            "page": "analysis",
            "title": "Re-run the analysis",
            "detail": "The geometry changed after the last result, so that result is stale.",
        }
    if has_bundle and has_receipt:
        return {
            "page": "deliver",
            "title": "Export your results",
            "detail": "Download STEP, field data, FMU or the evidence package.",
        }
    if has_bundle:
        return {
            "page": "certify",
            "title": "Verify a prediction",
            "detail": "Run a certified prediction to get a trust receipt.",
        }
    if has_results:
        return {
            "page": "surrogate",
            "title": "Train a surrogate",
            "detail": "A qualified surrogate answers new designs in milliseconds.",
        }
    return {
        "page": "analysis",
        "title": "Run a first analysis",
        "detail": "Solve your part with exact FEM to get fields and a baseline.",
    }
