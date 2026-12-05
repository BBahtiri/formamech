"""Static packaging & license-boundary tests verifying pure-MIT default/extras."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _dep_names(specs: list[str]) -> set[str]:
    names: set[str] = set()
    for spec in specs:
        head = spec.split(";")[0].strip()
        for sep in (">=", "<=", "==", "!=", "~=", ">", "<", "["):
            head = head.split(sep)[0]
        names.add(head.strip().lower().replace("_", "-"))
    return names


def test_default_and_mit_extras_contain_zero_gpl_packages() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    opt = project["optional-dependencies"]

    forbidden_copyleft = {"gmsh", "jax-fem", "tetgen", "deepxde", "dolfinx"}
    mit_safe_groups = (
        "fem",
        "geometry",
        "cad",
        "physics",
        "ml",
        "runtime",
        "verify-lite",
        "trust-sign",
        "gpu-fem",
        "plot",
        "mcp",
        "export",
        "scale",
        "verify",
        "all-mit",
    )

    assert _dep_names(project["dependencies"]).isdisjoint(forbidden_copyleft)
    for group in mit_safe_groups:
        assert group in opt, f"expected optional extra [{group}] in pyproject.toml"
        names = _dep_names(opt[group])
        assert names.isdisjoint(forbidden_copyleft), (
            f"extra [{group}] contains forbidden copyleft dependency: "
            f"{names & forbidden_copyleft}"
        )

    # GPLv2+ gmsh is strictly isolated to explicit opt-in [cad-gpl]
    assert "gmsh" in _dep_names(opt["cad-gpl"])
    assert "scikit-fem>=12.0.2,<13" in opt["fem"]


def test_third_party_licenses_and_ci_gate_present() -> None:
    notices = ROOT / "THIRD_PARTY_LICENSES.md"
    workflow = ROOT / ".github" / "workflows" / "license-audit.yml"
    assert notices.is_file()
    assert workflow.is_file()
    text = notices.read_text(encoding="utf-8")
    assert "GPL-2.0-or-later" in text
    assert "cad-gpl" in text
    assert "Apache-2.0" in text
