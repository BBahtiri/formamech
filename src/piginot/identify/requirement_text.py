"""Read the requirements in a statement into the windows of a requirement contract.

"Mount must keep a stiffness of 180-220 N/mm, deflect at most 0.4 mm and weigh under
150 g, FE-verified including the held-out loads" holds three windows. This reader
finds them, shows the words each came from, and returns the arguments of
``cad.set_requirement_contract_3d``. Like the statement reader it is small and
deterministic: a window needs a quantity word, a bound ("at most", "under",
"between ... and ...", "180-220", "200 ± 20") and a unit, so "carries 50 kg" stays a
load. The spans it reads are blanked before the statement reader sees the text, so
"180 N/mm" of a stiffness is not mistaken for a line load.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

_UNUM: Final = r"\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?"
_STIFFNESS_UNITS: Final[dict[str, float]] = {
    "kn/mm": 1000.0,
    "n/mm": 1.0,
    "kn/m": 1.0,
    "n/m": 1.0e-3,
}
_LENGTH_UNITS: Final[dict[str, float]] = {"mm": 1.0, "um": 1.0e-3, "cm": 10.0}
_MASS_UNITS: Final[dict[str, float]] = {"kg": 1000.0, "g": 1.0}

_KINDS: Final[tuple[tuple[str, str, dict[str, float]], ...]] = (
    (
        "stiffness_n_per_mm",
        r"\b(?:stiff(?:ness)?|spring\s+rate)\b",
        _STIFFNESS_UNITS,
    ),
    (
        "max_displacement_mm",
        r"\b(?:deflect(?:ion|s|ed)?|displace(?:ment|s|d)?|sag(?:s|ging)?|mov(?:e|es|ement))\b",
        _LENGTH_UNITS,
    ),
    ("mass_g", r"\b(?:mass|weigh(?:s|t|ing)?|heav(?:y|ier))\b", _MASS_UNITS),
)

_LE: Final = (
    r"(?:at\s+most|no\s+more\s+than|not\s+more\s+than|less\s+than|max(?:imum)?(?:\s+of)?|"
    r"below|under|up\s+to|within|<=|≤|<)"
)
_GE: Final = (
    r"(?:at\s+least|no\s+less\s+than|not\s+less\s+than|more\s+than|min(?:imum)?(?:\s+of)?|"
    r"above|over|>=|≥|>)"
)
_GAP: Final = r"[^.;\n]{0,40}?"
_NEGATION: Final = re.compile(r"\b(?:not|never|no)\b|n't\b", re.IGNORECASE)

_HELD_OUT_CUE: Final = re.compile(
    r"\b(?:held[- ]out|overload|robust(?:ly)?|worst[- ]case|turned\s+load|all\s+load\s+cases)\b",
    re.IGNORECASE,
)
_CERTIFIED_CUE: Final = re.compile(
    r"\b(?:certified|guaranteed|proven\s+bound|rigorous(?:ly)?|bounded)\b",
    re.IGNORECASE,
)
_FEM_CUE: Final = re.compile(
    r"\b(?:FE[- ]?verified|FEM|finite[- ]element)\b", re.IGNORECASE
)


def _num(raw: str) -> float:
    return float(raw.replace(",", "."))


def _unit_alt(units: Mapping[str, float]) -> str:
    return "|".join(re.escape(u) for u in sorted(units, key=len, reverse=True))


def read_requirements(text: str) -> dict[str, Any]:
    """Windows read from ``text``, the words each came from, and the spans to blank.

    Returns ``requirements`` (arguments for ``cad.set_requirement_contract_3d``),
    ``findings`` (one per window, with its span and words), ``assumptions`` and
    ``blank_spans`` (character ranges the statement reader should not read again).
    """
    norm = (
        text.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("µ", "u")
        .replace("μ", "u")
    )
    findings: list[dict[str, Any]] = []
    requirements: list[dict[str, Any]] = []
    assumptions: list[str] = []
    spans: list[tuple[int, int]] = []

    def taken(a: int, b: int) -> bool:
        return any(s < b and a < e for s, e in spans)

    for qoi, cue, units in _KINDS:
        alt = _unit_alt(units)

        def unit(k: int, alt: str = alt) -> str:
            return rf"(?P<u{k}>{alt})(?![\w/²])"

        shapes = (
            rf"(?:between\s+)?(?P<a>{_UNUM})\s*(?:{_unit_alt(units)})?\s*(?:-|to|and)\s*(?P<b>{_UNUM})\s*{unit(1)}",
            rf"(?P<c>{_UNUM})\s*(?:±|\+/-|\+-)\s*(?P<d>{_UNUM})\s*{unit(2)}",
            rf"(?P<le>{_LE})\s*(?P<x>{_UNUM})\s*{unit(3)}",
            rf"(?P<ge>{_GE})\s*(?P<y>{_UNUM})\s*{unit(4)}",
        )
        pattern = re.compile(
            rf"(?P<cue>{cue}){_GAP}(?:{'|'.join(f'(?:{s})' for s in shapes)})",
            re.IGNORECASE,
        )
        for m in pattern.finditer(norm):
            if taken(m.start(), m.end()):
                continue
            unit_text = next(m[f"u{k}"] for k in (1, 2, 3, 4) if m[f"u{k}"])
            scale = units[unit_text.lower()]
            lo: float | None
            hi: float | None
            if m["a"] is not None:
                lo, hi = sorted((_num(m["a"]) * scale, _num(m["b"]) * scale))
            elif m["c"] is not None:
                mid, tol = _num(m["c"]) * scale, abs(_num(m["d"])) * scale
                lo, hi = mid - tol, mid + tol
            elif m["x"] is not None:
                lo, hi = None, _num(m["x"]) * scale
                if _NEGATION.search(norm, max(0, m.start() - 12), m.start("le")):
                    lo, hi = hi, None  # "not below 100 N/mm"
            else:
                lo, hi = _num(m["y"]) * scale, None
                if _NEGATION.search(norm, max(0, m.start() - 12), m.start("ge")):
                    lo, hi = None, lo  # "must not move more than 0.5 mm"
            if lo is not None and hi is not None and not lo < hi:
                continue
            if lo is not None and lo <= 0.0 and qoi != "max_displacement_mm":
                lo = None
            if lo is None and hi is None:
                continue
            spans.append((m.start(), m.end()))
            rid = qoi.split("_")[0] if qoi != "max_displacement_mm" else "displacement"
            n = sum(1 for r in requirements if r["qoi"] == qoi)
            requirements.append(
                {
                    "id": rid if n == 0 else f"{rid}-{n + 1}",
                    "qoi": qoi,
                    "min": lo,
                    "max": hi,
                }
            )
            findings.append(
                {
                    "field": f"requirement.{qoi}",
                    "value": {"min": lo, "max": hi},
                    "span": [m.start(), m.end()],
                    "text": text[m.start() : m.end()],
                    "how": "read",
                }
            )

    if not requirements:
        return {
            "requirements": [],
            "findings": [],
            "assumptions": [],
            "blank_spans": [],
        }

    held = _HELD_OUT_CUE.search(norm)
    cert = _CERTIFIED_CUE.search(norm)
    fem = _FEM_CUE.search(norm)
    for r in requirements:
        if r["qoi"] == "mass_g":
            r["evidence"] = "FEM"
        elif cert and r["qoi"] == "stiffness_n_per_mm":
            r["evidence"] = "CERTIFIED_BOUND"
        elif held:
            r["evidence"] = "FEM_HELD_OUT"
        elif fem:
            r["evidence"] = "FEM"
        else:
            r["evidence"] = "FEM_HELD_OUT"
    if cert:
        others = [
            r["id"]
            for r in requirements
            if r["qoi"] not in ("stiffness_n_per_mm", "mass_g")
        ]
        if others:
            assumptions.append(
                f"'{cert.group(0)}' was applied to the stiffness only, the one quantity "
                f"with a certified interval; exact FEM proves the others ({', '.join(others)})"
                + (" with the held-out loads" if held or not fem else "")
            )
    if not (held or cert or fem) and any(r["qoi"] != "mass_g" for r in requirements):
        assumptions.append(
            "the evidence was not stated, so the stricter one was assumed: exact FEM "
            "under the briefed load and the held-out loads"
        )
    for f, r in zip(findings, requirements, strict=True):
        f["value"]["evidence"] = r["evidence"]
    return {
        "requirements": requirements,
        "findings": findings,
        "assumptions": assumptions,
        "blank_spans": [list(s) for s in sorted(spans)],
    }


def blank(text: str, spans: list[list[int]]) -> str:
    """``text`` with the given spans replaced by spaces, so other spans keep their offsets."""
    chars = list(text)
    for a, b in spans:
        for i in range(a, min(b, len(chars))):
            if chars[i] not in "\n":
                chars[i] = " "
    return "".join(chars)


__all__ = ("blank", "read_requirements")
