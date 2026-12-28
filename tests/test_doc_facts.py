"""The numbers the docs state about FormaMech match the code."""

from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import sys
import tomllib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sync_doc_facts", ROOT / "scripts" / "sync_doc_facts.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up here
    spec.loader.exec_module(module)
    return module


def test_docs_state_the_registry_capability_count_and_the_release() -> None:
    tool = _tool()
    stale = tool.stale_files(ROOT)
    assert not stale, (
        f"docs out of date with the code: {stale}; run `python scripts/sync_doc_facts.py`"
    )


def test_facts_come_from_the_registry_and_pyproject() -> None:
    from piginot.harness.catalog import DOMAIN_REGISTRARS, build_default_registry

    tool = _tool()
    facts = tool.read_facts(ROOT)
    reg = build_default_registry()
    assert facts.capability_count == len(reg) > 0
    assert sum(facts.domain_counts.values()) == facts.capability_count
    assert facts.registrars == tuple(name for name, _ in DOMAIN_REGISTRARS)
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert facts.release == pyproject["project"]["version"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"same {facts.capability_count} capabilities" in readme


def test_sync_rewrites_a_stale_count_and_release(tmp_path: Path) -> None:
    tool = _tool()
    for rel in {
        *tool.CAPABILITY_COUNT_FILES,
        *tool.RELEASE_FILES,
        *tool.TABLE_FILES,
    }:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst)
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    facts = tool.read_facts(ROOT)
    n = facts.capability_count

    readme = tmp_path / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace(
            f"same {n} capabilities", "same 84 capabilities"
        ),
        encoding="utf-8",
    )
    guide = tmp_path / "docs" / "user-guide.md"
    guide.write_text(
        guide.read_text(encoding="utf-8").replace(
            f"FormaMech {facts.release}", "FormaMech 0.2.0.dev0"
        ),
        encoding="utf-8",
    )
    assert set(tool.stale_files(tmp_path, facts)) == {"README.md", "docs/user-guide.md"}

    for path, _old, new in tool._plan(tmp_path, facts):
        path.write_text(new, encoding="utf-8")
    assert tool.stale_files(tmp_path, facts) == []
    assert f"same {n} capabilities" in readme.read_text(encoding="utf-8")
    assert f"FormaMech {facts.release}," in guide.read_text(encoding="utf-8")


def test_no_page_states_another_capability_count() -> None:
    tool = _tool()
    n = tool.read_facts(ROOT).capability_count
    stated = re.compile(r"\b(\d{2,4})\+? (?:harness |built-in )?capabilities\b")
    wrong = [
        f"{page.relative_to(ROOT)}: {match.group(0)}"
        for page in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
        for match in stated.finditer(page.read_text(encoding="utf-8"))
        if int(match.group(1)) != n
    ]
    assert not wrong, wrong


def test_sync_rewrites_an_edited_solver_table(tmp_path: Path) -> None:
    tool = _tool()
    facts = tool.read_facts(ROOT)
    for rel in {
        *tool.CAPABILITY_COUNT_FILES,
        *tool.RELEASE_FILES,
        *tool.TABLE_FILES,
    }:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst)
    page = tmp_path / "docs" / "compatibility.md"
    original = page.read_text(encoding="utf-8")
    assert facts.solver_table in original
    page.write_text(
        original.replace("| Nastran |", "| Nastran (runs it) |"), encoding="utf-8"
    )
    assert tool.stale_files(tmp_path, facts) == ["docs/compatibility.md"]
    for path, _old, new in tool._plan(tmp_path, facts):
        path.write_text(new, encoding="utf-8")
    assert page.read_text(encoding="utf-8") == original


def test_solver_table_lists_every_solver_format_the_ingest_command_takes() -> None:
    from formamech.cli import build_parser

    tool = _tool()
    commands = next(
        a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction)
    )
    formats = next(
        a for a in commands.choices["ingest"]._actions if a.dest == "format"
    ).choices
    assert formats is not None
    # "auto", VTU and XDMF are solver-neutral; the table is about named solvers.
    assert {row.ingest_format for row in tool.SOLVER_ROWS if row.ingest_format} == set(
        formats
    ) - {"auto", "vtu", "xdmf"}
    for row in tool.SOLVER_ROWS:
        python_only = bool(row.readers) and row.ingest_format is None
        assert ("Python only" in row.reads) == python_only, row.name


def test_contact_status_is_the_same_in_readme_and_limitations() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    limits = (ROOT / "docs" / "limitations.md").read_text(encoding="utf-8")
    row = next(
        line
        for line in limits.splitlines()
        if "Deformable-to-Deformable & Self-Contact" in line
    )
    assert "Implemented, not verified" in row
    assert "not part of the verified interface" in readme
    assert "deformable–deformable & self-contact" not in limits
