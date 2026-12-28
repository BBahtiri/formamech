"""Keep the numbers the docs state about FormaMech equal to the code.

The README, the architecture page and the architecture diagram state how many
capabilities the harness registers, the user guide states which release it
follows, and a table says which solvers FormaMech can read from, write for and
run. Those drifted (84, 106 and 143 capabilities in one README). This tool
reads them from the code instead:

* the capability count, the per-domain counts and the list of domain
  registrars from ``build_default_registry()`` (built-in capabilities only;
  plugins installed through entry points are not counted),
* the release from ``pyproject.toml``,
* the solver table from ``SOLVER_ROWS`` below, whose "run" column comes from
  ``REFERENCE_SOLVERS`` and whose readers and writers are imported, so a
  removed one breaks the check.

``python scripts/sync_doc_facts.py`` rewrites the files in place;
``--check`` only reports what is out of date and exits 1 (used by
``tests/test_doc_facts.py``).
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Files that state the capability count. Each holds the count as "<N> capabilities".
CAPABILITY_COUNT_FILES: tuple[str, ...] = (
    "README.md",
    "docs/architecture.md",
    "docs/capabilities.md",
    "docs/assets/architecture/formamech-architecture.archify.json",
    "docs/assets/architecture/formamech-architecture.html",
    "docs/assets/architecture/formamech-architecture-light.svg",
    "docs/assets/architecture/formamech-architecture-dark.svg",
)
# Files that state the release the reader is looking at.
RELEASE_FILES: tuple[str, ...] = ("docs/user-guide.md", "docs/architecture.md")
# Files that hold the generated solver table between the two markers.
TABLE_FILES: tuple[str, ...] = ("README.md", "docs/compatibility.md")
TABLE_START = "<!-- solver-table:start (python scripts/sync_doc_facts.py) -->"
TABLE_END = "<!-- solver-table:end -->"


@dataclass(frozen=True)
class SolverRow:
    """What FormaMech does with one outside solver's files and program."""

    name: str
    solver_id: str | None  # id in piginot.reference_solvers, if it has one
    reads: str
    writes: str
    readers: tuple[str, ...] = ()  # "module:function"
    writers: tuple[str, ...] = ()
    ingest_format: str | None = None  # `formamech ingest --format` value


SOLVER_ROWS: tuple[SolverRow, ...] = (
    SolverRow(
        "CalculiX",
        "calculix-ccx",
        "`.inp` mesh with `.frd` results",
        "`.inp` input file, for its own reference solves",
        ("piginot.ingest.readers:read_calculix_inp_frd",),
        ("piginot.fem.external_solvers:write_calculix_inp_3d",),
        "calculix-frd",
    ),
    SolverRow(
        "Abaqus",
        "abaqus-cli",
        "`.inp` mesh with results as CSV or JSON (not `.odb`)",
        "shares the CalculiX writer, not tested in Abaqus",
        ("piginot.ingest.readers:read_abaqus_inp_and_fields",),
        ("piginot.fem.external_solvers:write_calculix_inp_3d",),
        "abaqus-inp",
    ),
    SolverRow(
        "Ansys",
        "pyansys-mapdl",
        "`.cdb` mesh with results as CSV or JSON (Python only)",
        "no",
        ("piginot.ingest.simops_fabric:read_ansys_cdb_and_fields",),
    ),
    SolverRow(
        "LS-DYNA",
        None,
        "`.k` mesh with results as CSV or JSON (Python only)",
        "no",
        ("piginot.ingest.simops_fabric:read_lsdyna_k_and_fields",),
    ),
    SolverRow(
        "Nastran",
        None,
        "`.bdf` mesh with results as CSV or JSON",
        "no",
        ("piginot.ingest.readers:read_nastran_bdf_and_fields",),
        ingest_format="nastran-bdf",
    ),
    SolverRow("DOLFINx", "dolfinx-subprocess", "no", "no"),
)

# How the adapter state of a reference solver reads in the "run" column.
_RUN_TEXT = {
    "verified": "**yes**, as the reference solver (install it yourself)",
    "unverified": "no, the adapter has not been tested against it",
    "stub": "no, the adapter is not written yet",
}


def solver_table() -> str:
    """The read / write / run table, checked against the code it describes."""
    from piginot.reference_solvers import reference_solver_spec

    lines = [
        "| Solver | FormaMech reads | FormaMech writes | FormaMech runs it |",
        "| --- | --- | --- | --- |",
    ]
    for row in SOLVER_ROWS:
        for target in (*row.readers, *row.writers):
            module, name = target.split(":")
            getattr(importlib.import_module(module), name)
        run = "no"
        if row.solver_id is not None:
            spec = reference_solver_spec(row.solver_id)
            run = _RUN_TEXT["stub" if spec.adapter == "stub" else "unverified"]
            if spec.adapter == "verified" and spec.blocker is None:
                run = _RUN_TEXT["verified"]
        lines.append(f"| {row.name} | {row.reads} | {row.writes} | {run} |")
    return "\n".join(lines)


_NUMBER_WORDS = (
    "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve "
    "Thirteen Fourteen Fifteen Sixteen"
).split()

# Order of domains in the diagram's explanation (the Workbench journey order).
_DOMAIN_ORDER = (
    "cad",
    "fem",
    "multiphysics",
    "surrogate",
    "optimize",
    "robotics",
    "ingest_validate",
    "governance",
    "export",
    "discover",
)


@dataclass(frozen=True)
class DocFacts:
    """Facts read from the code."""

    capability_count: int
    domain_counts: dict[str, int]
    registrars: tuple[str, ...]
    release: str
    solver_table: str

    @property
    def domain_count(self) -> int:
        return len(self.domain_counts)

    def domain_breakdown(self) -> str:
        names = [d for d in _DOMAIN_ORDER if d in self.domain_counts]
        names += sorted(d for d in self.domain_counts if d not in _DOMAIN_ORDER)
        return ", ".join(
            f"{name.replace('_', '/')} {self.domain_counts[name]}" for name in names
        )

    def registrar_phrase(self) -> str:
        n = len(self.registrars)
        word = _NUMBER_WORDS[n] if n < len(_NUMBER_WORDS) else str(n)
        return f"{word} domain registrars ({', '.join(self.registrars)})"


def read_facts(root: Path = ROOT) -> DocFacts:
    """Read the capability registry and the release version."""
    from piginot.harness.catalog import DOMAIN_REGISTRARS, build_default_registry

    reg = build_default_registry()
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return DocFacts(
        capability_count=len(reg),
        domain_counts=reg.domains_summary(),
        registrars=tuple(name for name, _ in DOMAIN_REGISTRARS),
        release=str(pyproject["project"]["version"]),
        solver_table=solver_table(),
    )


_Rewrite = Callable[[str, DocFacts], str]


def _rewrite_capability_text(text: str, facts: DocFacts) -> str:
    n = facts.capability_count
    text = re.sub(
        r"\b[A-Z][a-z]+ domain registrars \([a-z0-9_, ]+\)",
        facts.registrar_phrase(),
        text,
    )
    text = re.sub(
        r"register \d+ capabilities: [a-z/_ 0-9,]+?(?=\.)",
        f"register {n} capabilities: {facts.domain_breakdown()}",
        text,
    )
    text = re.sub(
        r"\b\d+ capabilities in \d+ domains",
        f"{n} capabilities in {facts.domain_count} domains",
        text,
    )
    # Also the hand-written forms that slipped past before: "60+" and "106 harness".
    return re.sub(
        r"\b\d{2,4}\+? ((?:harness |built-in )?)capabilities\b",
        rf"{n} \g<1>capabilities",
        text,
    )


def _rewrite_release_text(text: str, facts: DocFacts) -> str:
    v = facts.release
    text = re.sub(
        r"This guide follows FormaMech [0-9][0-9A-Za-z.]*",
        f"This guide follows FormaMech {v}",
        text,
    )
    return re.sub(
        r"to FormaMech `v[0-9][0-9A-Za-z.]*`|FormaMech \(`v[0-9][0-9A-Za-z.]*`\)",
        lambda m: (
            f"to FormaMech `v{v}`"
            if m.group(0).startswith("to")
            else f"FormaMech (`v{v}`)"
        ),
        text,
    )


def _rewrite_solver_table(text: str, facts: DocFacts) -> str:
    start = text.index(TABLE_START) + len(TABLE_START)
    end = text.index(TABLE_END, start)
    return f"{text[:start]}\n{facts.solver_table}\n{text[end:]}"


def _plan(root: Path, facts: DocFacts) -> list[tuple[Path, str, str]]:
    """Return ``(path, old, new)`` for every file this tool keeps in sync."""
    jobs: dict[str, list[_Rewrite]] = {}
    for rel in CAPABILITY_COUNT_FILES:
        jobs.setdefault(rel, []).append(_rewrite_capability_text)
    for rel in RELEASE_FILES:
        jobs.setdefault(rel, []).append(_rewrite_release_text)
    for rel in TABLE_FILES:
        jobs.setdefault(rel, []).append(_rewrite_solver_table)
    out: list[tuple[Path, str, str]] = []
    for rel, rewrites in jobs.items():
        path = root / rel
        old = path.read_text(encoding="utf-8")
        new = old
        for rewrite in rewrites:
            new = rewrite(new, facts)
        out.append((path, old, new))
    return out


def stale_files(root: Path = ROOT, facts: DocFacts | None = None) -> list[str]:
    """Files whose stated facts differ from the code (relative paths)."""
    facts = facts or read_facts(root)
    return [
        path.relative_to(root).as_posix()
        for path, old, new in _plan(root, facts)
        if old != new
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="report stale files and exit 1, write nothing",
    )
    args = parser.parse_args(argv)
    facts = read_facts(ROOT)
    changed = 0
    for path, old, new in _plan(ROOT, facts):
        if old == new:
            continue
        changed += 1
        rel = path.relative_to(ROOT).as_posix()
        if args.check:
            print(f"stale: {rel}")
        else:
            path.write_text(new, encoding="utf-8")
            print(f"updated: {rel}")
    print(
        f"{facts.capability_count} capabilities in {facts.domain_count} domains; "
        f"release {facts.release}"
    )
    return 1 if (args.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
