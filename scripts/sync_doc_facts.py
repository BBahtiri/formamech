"""Keep the numbers the docs state about FormaMech equal to the code.

The README, the architecture page and the architecture diagram state how many
capabilities the harness registers, and the user guide states which release it
follows. Those numbers drifted (84 and 111 for the same registry). This tool
reads them from the code instead:

* the capability count, the per-domain counts and the list of domain
  registrars from ``build_default_registry()`` (built-in capabilities only;
  plugins installed through entry points are not counted),
* the release from ``pyproject.toml``.

``python scripts/sync_doc_facts.py`` rewrites the files in place;
``--check`` only reports what is out of date and exits 1 (used by
``tests/test_doc_facts.py``).
"""

from __future__ import annotations

import argparse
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
    "docs/assets/architecture/formamech-architecture.archify.json",
    "docs/assets/architecture/formamech-architecture.html",
    "docs/assets/architecture/formamech-architecture-light.svg",
    "docs/assets/architecture/formamech-architecture-dark.svg",
)
# Files that state the release the reader is looking at.
RELEASE_FILES: tuple[str, ...] = ("docs/user-guide.md", "docs/architecture.md")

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
    return re.sub(r"\b\d{2,4} capabilities\b", f"{n} capabilities", text)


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


def _plan(root: Path, facts: DocFacts) -> list[tuple[Path, str, str]]:
    """Return ``(path, old, new)`` for every file this tool keeps in sync."""
    jobs: dict[str, list[_Rewrite]] = {}
    for rel in CAPABILITY_COUNT_FILES:
        jobs.setdefault(rel, []).append(_rewrite_capability_text)
    for rel in RELEASE_FILES:
        jobs.setdefault(rel, []).append(_rewrite_release_text)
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
