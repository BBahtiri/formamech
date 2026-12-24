"""Read a load case written in words into a proposed design brief.

A person describes the part the way they would to a colleague: "S355 bracket,
bolted at the left end, 2 kN down at the free end, safety factor 2". This
reader turns that into the arguments of ``cad.set_design_brief_3d``, and shows
for every value the words it came from. It is deterministic and small on
purpose: it reads the phrasings engineers commonly use and says what it could
not read instead of guessing. Any language model connected over MCP can call
it, read its questions and fill the gaps with the person.

The rules it follows:

* every number with a unit in the text is either used, with its words shown,
  or listed as unused, so no number is dropped silently;
* a value it had to assume (a direction left implicit, "pinned" read as
  clamped, a generic "steel") makes the result ``NEEDS_CONFIRMATION``;
* a missing piece (no support, no load, no material, a load without a
  direction) makes it ``INSUFFICIENT``; nothing is applied in either case
  until the person or the agent calls ``cad.set_design_brief_3d``.

Directions follow the part's coordinate frame: left and right are -x and +x,
front and back are -y and +y, bottom and top are -z and +z.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

STATEMENT_READER_VERSION: Final = "statement-reader-v0"
MAX_STATEMENT_CHARS: Final = 20_000
STANDARD_GRAVITY_M_S2: Final = 9.80665

CONVENTIONS: Final = (
    "left/right are the x_min/x_max sides, front/back y_min/y_max, bottom/top "
    "z_min/z_max; 'down' is -z; the ends of the part are the two sides of its "
    "longest dimension"
)

_FORCE_TO_N: Final[dict[str, float]] = {
    "n": 1.0,
    "kn": 1.0e3,
    "mn": 1.0e6,
    "lbf": 4.4482216152605,
    "lb": 4.4482216152605,
    "lbs": 4.4482216152605,
    "kip": 4448.2216152605,
    "kips": 4448.2216152605,
    "kgf": STANDARD_GRAVITY_M_S2,
}
_STRESS_TO_MPA: Final[dict[str, float]] = {
    "pa": 1.0e-6,
    "kpa": 1.0e-3,
    "mpa": 1.0,
    "gpa": 1.0e3,
    "n/mm2": 1.0,
    "n/mm²": 1.0,
    "bar": 0.1,
    "mbar": 1.0e-4,
    "psi": 0.0068947572931783,
    "ksi": 6.8947572931783,
}
_MASS_TO_KG: Final[dict[str, float]] = {
    "kg": 1.0,
    "t": 1000.0,
    "tonne": 1000.0,
    "tonnes": 1000.0,
}
_LINE_LOAD_UNITS: Final = ("n/mm", "kn/m", "n/m", "lbf/in")
_MOMENT_UNITS: Final = (
    "n·m",
    "n·mm",
    "kn·m",
    "nm",
    "nmm",
    "knm",
    "n-m",
    "kn-m",
    "lbf·in",
    "lbf-in",
    "lbf-ft",
    "ft-lb",
)
_ANGLE_UNITS: Final = ("°", "deg", "degree", "degrees")

_NUM = r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?"
_UNIT_ALT = "|".join(
    sorted(
        (
            re.escape(u)
            for u in (
                *_FORCE_TO_N,
                *_STRESS_TO_MPA,
                *_MASS_TO_KG,
                *_LINE_LOAD_UNITS,
                *_MOMENT_UNITS,
                *_ANGLE_UNITS,
            )
        ),
        key=len,
        reverse=True,
    )
)
_QUANTITY_RE: Final = re.compile(
    rf"(?<![\w.])(?P<num>{_NUM})\s*(?P<unit>{_UNIT_ALT})(?![\w/²·-])", re.IGNORECASE
)
_VECTOR_RE: Final = re.compile(
    rf"\(\s*(?P<a>{_NUM})\s*[,;]\s*(?P<b>{_NUM})\s*[,;]\s*(?P<c>{_NUM})\s*\)\s*(?P<unit>{_UNIT_ALT})(?![\w/])",
    re.IGNORECASE,
)
_COMPONENT_RE: Final = re.compile(
    rf"\bF\s*_?\s*(?P<axis>[xyz])\s*[=:]\s*(?P<num>{_NUM})\s*(?P<unit>{_UNIT_ALT})(?![\w/])",
    re.IGNORECASE,
)

_SIDE_WORDS: Final[dict[str, str]] = {
    "left": "x_min",
    "right": "x_max",
    "front": "y_min",
    "back": "y_max",
    "rear": "y_max",
    "bottom": "z_min",
    "lower": "z_min",
    "underside": "z_min",
    "base": "z_min",
    "floor": "z_min",
    "ground": "z_min",
    "top": "z_max",
    "upper": "z_max",
}
_FACE_NOUN = r"(?:end|face|side|surface|flange|edge|plate|hole|bore|eye|boss)s?"
_SIDE_ALT = "|".join(sorted(_SIDE_WORDS, key=len, reverse=True))

_CLAMP_RE: Final = re.compile(
    r"\b(?:clamp(?:ed|s|ing)?|fix(?:ed|es)?|held|hold(?:s|ing)?|bolted|welded|built[- ]in|"
    r"encastr[eé]|mounted|glued|anchored|restrained|bonded|constrained|pinned|supported|"
    r"attached)\b",
    re.IGNORECASE,
)
_ASSUMED_CLAMP: Final[dict[str, str]] = {
    "pinned": "a pin was read as a clamp (all motion held); FormaMech holds a face fully",
    "supported": "'supported' was read as a clamp (all motion held)",
}
_ALLOWABLE_CUE: Final = re.compile(
    r"\b(?:allowable|allowed|limit(?:ed)?|yield|strength|von\s+mises|admissible|max(?:imum)?\s+stress)\b",
    re.IGNORECASE,
)
_MODULUS_CUE: Final = re.compile(
    r"(?:\bE\s*[=:]|young'?s|\bmodulus\b|\bstiffness\b)", re.IGNORECASE
)
_PRESSURE_CUE: Final = re.compile(
    r"\b(?:pressure|pressuri[sz]ed|suction|vacuum)\b", re.IGNORECASE
)
_MASS_CUE: Final = re.compile(
    r"\b(?:mass|weight|weighs|hang(?:s|ing)?|carr(?:y|ies))\b", re.IGNORECASE
)

_SAFETY_RE: Final = re.compile(
    rf"\b(?:safety\s+factor|factor\s+of\s+safety|fos|sf)\s*(?:of|=|:|to|is)?\s*(?P<num>{_NUM})(?![\w.]*\s*(?:{_UNIT_ALT})\b)",
    re.IGNORECASE,
)
_NU_RE: Final = re.compile(
    rf"(?:poisson'?s?\s*(?:ratio)?|\bnu\b|ν)\s*(?:of|=|:|is)?\s*(?P<num>{_NUM})",
    re.IGNORECASE,
)

# "1 million load cycles", "2e6 cycles", "500,000 repetitions".
_CYCLES_RE: Final = re.compile(
    r"(?<![\w.,])(?:10\s*\^\s*(?P<power>\d{1,2})|(?P<num>\d{1,3}(?:[, ]\d{3})+|"
    r"\d+(?:[.,]\d+)?(?:e\+?\d+)?))"
    r"\s*(?P<size>thousand|k|million|mio\.?|m|billion|bn)?\s*"
    r"(?:(?:load|stress|fatigue|duty|loading)\s+)?(?:cycles|repetitions|load\s+changes)\b",
    re.IGNORECASE,
)
_CYCLES_SIZE: Final[dict[str, float]] = {
    "": 1.0,
    "thousand": 1.0e3,
    "k": 1.0e3,
    "million": 1.0e6,
    "mio": 1.0e6,
    "m": 1.0e6,
    "billion": 1.0e9,
    "bn": 1.0e9,
}
_TURNS_AROUND_RE: Final = re.compile(
    r"\b(?:fully\s+revers(?:ed|ing)|alternating|back\s+and\s+forth|turns?\s+around)\b",
    re.IGNORECASE,
)
# Not "R = 5 mm", which is a radius.
_LOAD_RATIO_RE: Final = re.compile(
    rf"\b(?:load\s+ratio|stress\s+ratio|R)\s*(?:=|:|of|is)\s*(?P<num>{_NUM})"
    r"(?![\w/]|[.,]\d|\s*(?:mm|cm|m|um|µm|in|inch|inches)\b)"
)

# Material names, most specific first.
_MATERIAL_PATTERNS: Final[tuple[tuple[re.Pattern[str], str, str | None], ...]] = (
    (re.compile(r"\bs\s?355\b", re.IGNORECASE), "steel-s355", None),
    (re.compile(r"\b316\s?l\b", re.IGNORECASE), "steel-316l", None),
    (re.compile(r"\b6061\b", re.IGNORECASE), "aluminium-6061-t6", None),
    (re.compile(r"\b7075\b", re.IGNORECASE), "aluminium-7075-t6", None),
    (
        re.compile(
            r"\bti[- ]?6\s?al[- ]?4\s?v\b|\bgrade\s?5\s+titanium\b", re.IGNORECASE
        ),
        "titanium-ti-6al-4v",
        None,
    ),
    (
        re.compile(r"\btitanium\b", re.IGNORECASE),
        "titanium-ti-6al-4v",
        "'titanium' was read as Ti-6Al-4V",
    ),
    (
        re.compile(r"\bstainless\b", re.IGNORECASE),
        "steel-316l",
        "'stainless' was read as 316L",
    ),
    (
        re.compile(r"\balumin(?:i)?um\b|\bal\b", re.IGNORECASE),
        "aluminium-6061-t6",
        "'aluminium' was read as 6061-T6; 7075-T6 is the other preset",
    ),
    (re.compile(r"\bsteel\b", re.IGNORECASE), "steel-s355", "'steel' was read as S355"),
)


@dataclass(frozen=True)
class Finding:
    """One value read from the statement, with the words it came from."""

    field: str
    value: Any
    span: tuple[int, int]
    text: str
    assumed: str | None = None

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "field": self.field,
            "value": self.value,
            "span": list(self.span),
            "text": self.text,
            "how": "assumed" if self.assumed else "read",
        }
        if self.assumed:
            doc["assumption"] = self.assumed
        return doc


@dataclass
class _Mention:
    """Words that name one or more faces."""

    start: int
    end: int
    tags: tuple[str, ...]
    text: str
    opposite: bool = False  # "free end", "tip": the side across from the clamp
    note: str | None = None


@dataclass
class _Quantity:
    start: int
    end: int
    kind: str  # force | stress | mass | line | vector | component
    value: float  # N, MPa or kg
    text: str
    vector: tuple[float, float, float] | None = None
    axis: str | None = None
    note: str | None = None
    used: bool = False
    direction: tuple[float, float, float] | None = None
    sense: str | None = None  # "out" (tension) or "in" (compression)
    direction_note: str | None = None


@dataclass
class _Load:
    tags: tuple[str, ...]
    mention: _Mention
    quantities: list[_Quantity] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _number(raw: str) -> tuple[float, str | None]:
    """The value of ``raw``; a comma followed by three digits is read as a thousands separator."""
    note = None
    txt = raw
    if "," in txt and "." not in txt:
        head, _, tail = txt.partition(",")
        if len(tail.split("e")[0].split("E")[0]) == 3:
            txt = head + tail
            note = (
                f"'{raw}' was read as {txt.lstrip('+')} (comma as thousands separator)"
            )
        else:
            txt = head + "." + tail
    return float(txt), note


def _part_frame(
    faces: Sequence[Mapping[str, Any]],
) -> tuple[str, dict[str, list[Mapping[str, Any]]]]:
    """The longest axis of the part and the faces on each bounding-box side."""
    by_side: dict[str, list[Mapping[str, Any]]] = {}
    for f in faces:
        for side in f.get("bbox_sides", []) or []:
            by_side.setdefault(str(side), []).append(f)
    spans = []
    for k, axis in enumerate("xyz"):
        vals = [float(f.get("centroid_mm", [0, 0, 0])[k]) for f in faces]
        spans.append((max(vals) - min(vals) if vals else 0.0, axis))
    return max(spans)[1], by_side


class _Reader:
    def __init__(self, text: str, faces: Sequence[Mapping[str, Any]]) -> None:
        self.raw = text
        # Same length as the original, so spans point into the person's own words.
        self.text = (
            text.replace("−", "-")
            .replace("–", "-")
            .replace("’", "'")
            .replace("µ", "u")
            .replace("ε", "e")
        )
        self.faces = list(faces)
        self.tags = {str(f["face_tag"]) for f in faces}
        self.long_axis, self.by_side = _part_frame(self.faces)
        self.findings: list[Finding] = []
        self.questions: list[str] = []
        self.assumptions: list[str] = []
        self.masked: list[tuple[int, int]] = []

    # -- helpers ----------------------------------------------------------------------

    def snippet(self, start: int, end: int) -> str:
        return self.raw[start:end]

    def find(
        self,
        field_name: str,
        value: Any,
        start: int,
        end: int,
        assumed: str | None = None,
    ) -> None:
        self.findings.append(
            Finding(field_name, value, (start, end), self.snippet(start, end), assumed)
        )
        if assumed:
            self.assumptions.append(assumed)

    def is_masked(self, start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in self.masked)

    def side_faces(
        self, side: str, *, for_load: bool
    ) -> tuple[tuple[str, ...], str | None]:
        found = self.by_side.get(side, [])
        if not found:
            return (), None
        if len(found) == 1 or not for_load:
            return tuple(str(f["face_tag"]) for f in found), None
        best = max(found, key=lambda f: float(f.get("area_mm2", 0.0)))
        return (str(best["face_tag"]),), (
            f"several faces lie on the {side} side; the largest, {best['face_tag']}, was taken"
        )

    def holes(self) -> list[Mapping[str, Any]]:
        return [f for f in self.faces if "cylind" in str(f.get("kind", "")).lower()]

    # -- face mentions ----------------------------------------------------------------

    def mentions(self) -> list[_Mention]:
        t = self.text
        out: list[_Mention] = []

        def add(m: re.Match[str], tags: tuple[str, ...], **kw: Any) -> None:
            if not self.is_masked(m.start(), m.end()):
                out.append(
                    _Mention(
                        m.start(), m.end(), tags, self.snippet(m.start(), m.end()), **kw
                    )
                )
                self.masked.append((m.start(), m.end()))

        axis = self.long_axis
        ends = (f"{axis}_min", f"{axis}_max")
        for m in re.finditer(
            r"\b(?:both|each|either|the\s+two)\s+ends\b", t, re.IGNORECASE
        ):
            add(
                m,
                tuple(
                    tag for s in ends for tag in self.side_faces(s, for_load=False)[0]
                ),
            )
        for m in re.finditer(
            rf"\b(?P<a>{_SIDE_ALT})\s+and\s+(?P<b>{_SIDE_ALT})\s+{_FACE_NOUN}",
            t,
            re.IGNORECASE,
        ):
            tags = tuple(
                tag
                for w in (m["a"], m["b"])
                for tag in self.side_faces(_SIDE_WORDS[w.lower()], for_load=False)[0]
            )
            add(m, tags)
        for m in re.finditer(r"\bface[-_ ]?(?P<n>\d{1,6})\b", t, re.IGNORECASE):
            tag = f"face-{int(m['n']):04d}"
            if self.is_masked(m.start(), m.end()):
                continue
            if tag in self.tags:
                add(m, (tag,))
            else:
                self.questions.append(
                    f"'{m.group(0)}' is not a face of this part; see the face list"
                )
        for m in re.finditer(
            r"\b(?P<axis>[xyz])[_ -]?(?P<mm>min|max)\b", t, re.IGNORECASE
        ):
            side = f"{m['axis'].lower()}_{m['mm'].lower()}"
            add(
                m,
                self.side_faces(side, for_load=True)[0],
                note=self.side_faces(side, for_load=True)[1],
            )
        for m in re.finditer(
            r"(?<![\w])(?P<sign>[+-])\s?(?P<axis>[xyz])\s+(?:face|side|end)\b",
            t,
            re.IGNORECASE,
        ):
            side = f"{m['axis'].lower()}_{'max' if m['sign'] == '+' else 'min'}"
            add(m, self.side_faces(side, for_load=True)[0])
        for m in re.finditer(
            r"\b(?:the\s+)?(?:free|far|other|opposite|loaded)\s+(?:end|face|side)\b|\btip\b",
            t,
            re.IGNORECASE,
        ):
            add(m, (), opposite=True)
        # Holes: "left hole", "the bore".
        holes = self.holes()
        for m in re.finditer(
            rf"\b(?:(?P<side>{_SIDE_ALT})\s+)?(?:pin\s+|bolt\s+|mounting\s+)?(?:hole|bore|eye)s?\b",
            t,
            re.IGNORECASE,
        ):
            if not holes:
                self.questions.append(
                    f"'{m.group(0)}': the part has no cylindrical face"
                )
                continue
            if m["side"]:
                side = _SIDE_WORDS[m["side"].lower()]
                k = "xyz".index(side[0])
                pick = (min if side.endswith("min") else max)(
                    holes, key=lambda f: float(f.get("centroid_mm", [0, 0, 0])[k])
                )
                add(m, (str(pick["face_tag"]),))
            elif len(holes) == 1:
                add(m, (str(holes[0]["face_tag"]),))
            else:
                add(
                    m,
                    tuple(str(h["face_tag"]) for h in holes),
                    note="several holes match; all were taken",
                )
        # Side words with a noun ("left end"), after a preposition ("at the left"),
        # or right after a clamp word ("clamped left"). "to the right" is a direction.
        side_re = re.compile(
            rf"\b(?P<side>{_SIDE_ALT})(?:\s+(?P<noun>{_FACE_NOUN}))?\b", re.IGNORECASE
        )
        for m in side_re.finditer(t):
            before = t[max(0, m.start() - 12) : m.start()].lower()
            if re.search(r"\b(?:to|towards?)\s+(?:the\s+)?$", before) and not m["noun"]:
                continue
            word = m["side"].lower()
            if not m["noun"]:
                prev = re.search(r"(\w+)\s+(?:\w+\s+)?$", before)
                prev_word = prev.group(1) if prev else ""
                if word in {
                    "back",
                    "base",
                    "ground",
                    "lower",
                    "upper",
                } and prev_word not in {"the", "its", "on", "at"}:
                    continue
                if not (
                    re.search(r"\b(?:at|on|from|by|to)\s+(?:the|its)?\s*$", before)
                    or _CLAMP_RE.search(before.split()[-1] if before.split() else "")
                    or word in {"floor", "ground"}
                ):
                    continue
            tags, note = self.side_faces(_SIDE_WORDS[word], for_load=True)
            if not tags:
                self.questions.append(
                    f"'{m.group(0)}': no face lies on the {_SIDE_WORDS[word]} side"
                )
                continue
            add(m, tags, note=note)
        out.sort(key=lambda x: x.start)
        return out

    # -- quantities ---------------------------------------------------------------------

    def quantities(self) -> list[_Quantity]:
        t = self.text
        out: list[_Quantity] = []
        for m in _VECTOR_RE.finditer(t):
            unit = m["unit"].lower()
            if unit not in _FORCE_TO_N:
                continue
            scale = _FORCE_TO_N[unit]
            vec = (
                _number(m["a"])[0] * scale,
                _number(m["b"])[0] * scale,
                _number(m["c"])[0] * scale,
            )
            out.append(
                _Quantity(
                    m.start(),
                    m.end(),
                    "vector",
                    float(math.sqrt(sum(v * v for v in vec))),
                    self.snippet(m.start(), m.end()),
                    vector=vec,
                )
            )
            self.masked.append((m.start(), m.end()))
        for m in _COMPONENT_RE.finditer(t):
            unit = m["unit"].lower()
            if unit not in _FORCE_TO_N:
                continue
            val, note = _number(m["num"])
            out.append(
                _Quantity(
                    m.start(),
                    m.end(),
                    "component",
                    val * _FORCE_TO_N[unit],
                    self.snippet(m.start(), m.end()),
                    axis=m["axis"].lower(),
                    note=note,
                )
            )
            self.masked.append((m.start(), m.end()))
        for m in _QUANTITY_RE.finditer(t):
            if self.is_masked(m.start(), m.end()):
                continue
            unit = m["unit"].lower()
            val, note = _number(m["num"])
            text = self.snippet(m.start(), m.end())
            if unit in _FORCE_TO_N:
                if unit in {"lb", "lbs"}:
                    note = f"'{text}' was read as pound-force"
                q = _Quantity(
                    m.start(),
                    m.end(),
                    "force",
                    val * _FORCE_TO_N[unit],
                    text,
                    note=note,
                )
            elif unit in _STRESS_TO_MPA:
                q = _Quantity(
                    m.start(),
                    m.end(),
                    "stress",
                    val * _STRESS_TO_MPA[unit],
                    text,
                    note=note,
                )
            elif unit in _MASS_TO_KG:
                if unit == "t" and not _MASS_CUE.search(t):
                    continue
                q = _Quantity(
                    m.start(), m.end(), "mass", val * _MASS_TO_KG[unit], text, note=note
                )
            elif unit in _MOMENT_UNITS:
                q = _Quantity(m.start(), m.end(), "moment", val, text)
            elif unit in _ANGLE_UNITS:
                q = _Quantity(m.start(), m.end(), "angle", val, text)
            else:
                q = _Quantity(m.start(), m.end(), "line", val, text)
            out.append(q)
            # "face 1 MPa" must not read as face 1.
            self.masked.append((m.start(), m.end()))
        out.sort(key=lambda q: q.start)
        return out

    # -- chunks -----------------------------------------------------------------------------

    def chunks(self) -> list[tuple[int, int, int]]:
        """``(start, end, sentence)`` of each clause; separators inside a vector are ignored."""
        t = self.text
        protected = [(q0, q1) for q0, q1 in self.masked]
        cuts: list[tuple[int, int, bool]] = []  # (start, end, ends_sentence)
        pattern = re.compile(
            r"(?:\.(?=\s|$)|;|\n|!|\?)|(?:,\s+)|(?:\s+(?:and|while|whereas|but)\s+)"
        )
        for m in pattern.finditer(t):
            if any(s <= m.start() < e for s, e in protected):
                continue
            ends_sentence = m.group(0).strip() in {
                ".",
                ";",
                "!",
                "?",
                "",
            } and "," not in m.group(0)
            # "and" between two face words is a list of faces, handled as a mention.
            cuts.append((m.start(), m.end(), ends_sentence))
        out: list[tuple[int, int, int]] = []
        pos = 0
        sentence = 0
        for s, e, end_sent in cuts:
            if s > pos:
                out.append((pos, s, sentence))
            pos = e
            if end_sent:
                sentence += 1
        if pos < len(t):
            out.append((pos, len(t), sentence))
        return out

    # -- reading ----------------------------------------------------------------------------

    def read(self) -> dict[str, Any]:
        quantities = self.quantities()
        mentions = self.mentions()
        chunks = self.chunks()

        def chunk_of(pos: int) -> int:
            for i, (s, e, _) in enumerate(chunks):
                if s <= pos < e:
                    return i
            return -1

        clamp_hits = [m for m in _CLAMP_RE.finditer(self.text)]
        clamped: dict[str, _Mention] = {}
        clamped_mentions: set[int] = set()
        for c in clamp_hits:
            ci = chunk_of(c.start())
            cands = [
                i
                for i, mm in enumerate(mentions)
                if chunk_of(mm.start) == ci and not mm.opposite
            ]
            if not cands:
                continue

            def gap(i: int, c: re.Match[str] = c) -> tuple[int, int]:
                mm = mentions[i]
                d = mm.start - c.end() if mm.start >= c.end() else c.start() - mm.end
                return (max(d, 0), 0 if mm.start >= c.end() else 1)

            loads_in_chunk = any(
                chunk_of(q.start) == ci
                and q.kind in {"force", "vector", "component", "mass"}
                or (
                    chunk_of(q.start) == ci
                    and q.kind == "stress"
                    and _PRESSURE_CUE.search(self.text[chunks[ci][0] : chunks[ci][1]])
                )
                for q in quantities
            )
            picks = [min(cands, key=gap)] if loads_in_chunk else cands
            word = c.group(0).lower()
            for i in picks:
                mm = mentions[i]
                clamped_mentions.add(i)
                for tag in mm.tags:
                    clamped.setdefault(tag, mm)
                self.find(
                    "clamped",
                    list(mm.tags),
                    min(c.start(), mm.start),
                    max(c.end(), mm.end),
                    _ASSUMED_CLAMP.get(word) or mm.note,
                )

        clamped_sides = {
            side
            for side, fs in self.by_side.items()
            if any(str(f["face_tag"]) in clamped for f in fs)
        }
        for mm in mentions:
            if mm.opposite:
                opp = {
                    f"{s[0]}_{'max' if s.endswith('min') else 'min'}"
                    for s in clamped_sides
                }
                if len(opp) == 1:
                    side = next(iter(opp))
                    mm.tags, mm.note = self.side_faces(side, for_load=True)
                    mm.note = (
                        mm.note
                        or f"'{mm.text}' was read as the {side} side, across from the clamp"
                    )
                else:
                    self.questions.append(
                        f"which face is '{mm.text}'? Name the side, for example 'the right end'"
                    )

        # Loads: each load quantity goes to the closest unclamped face in its clause,
        # then in the clauses next to it in the same sentence.
        loads: dict[str, _Load] = {}
        material_stress: list[_Quantity] = []
        last_load: _Load | None = None
        for k, q in enumerate(quantities):
            ci = chunk_of(q.start)
            s0, s1, sent = chunks[ci] if ci >= 0 else (0, len(self.text), 0)
            clause = self.text[s0:s1]
            if q.kind == "stress":
                prev_end = max(
                    [s0, *(p.end for p in quantities[:k] if p.end <= q.start)]
                )
                nxt = [p.start for p in quantities[k + 1 :] if p.start >= q.end]
                before = self.text[prev_end : q.start]
                after = self.text[q.end : min([s1, *nxt])]
                cue_before = _MODULUS_CUE.search(before) or _ALLOWABLE_CUE.search(
                    before
                )
                cue_after = re.match(
                    r"\s*(?:\)|,)?\s*(?:allowable|yield|limit|strength|modulus)",
                    after,
                    re.IGNORECASE,
                )
                if (cue_before or cue_after) and not _PRESSURE_CUE.search(before[-25:]):
                    material_stress.append(q)
                    q.kind = "modulus" if _MODULUS_CUE.search(before) else "allowable"
                    continue
            if q.kind in {"line", "moment", "angle"}:
                what = {
                    "line": "is a load per length; give the total force on the face instead",
                    "moment": "is a moment; the brief takes forces and pressures, so give the force and the face",
                    "angle": "is an angle; give the direction as components, for example (0, -500, -866) N",
                }[q.kind]
                self.questions.append(f"'{q.text}' {what}")
                continue

            def usable(i: int) -> bool:
                return i not in clamped_mentions and bool(mentions[i].tags)

            here = [
                i
                for i, mm in enumerate(mentions)
                if chunk_of(mm.start) == ci and usable(i)
            ]
            borrowed = False
            if not here and q.kind == "component" and last_load is not None:
                target: _Load | None = last_load
                face_clause = clause
            else:
                if not here:
                    here = [
                        i
                        for i, mm in enumerate(mentions)
                        if usable(i)
                        and 0 <= chunk_of(mm.start) < len(chunks)
                        and chunks[chunk_of(mm.start)][2] == sent
                        and abs(chunk_of(mm.start) - ci) == 1
                    ]
                    borrowed = True
                if not here:
                    continue
                pick = min(
                    here,
                    key=lambda i: (
                        max(mentions[i].start - q.end, q.start - mentions[i].end, 0),
                        0 if mentions[i].start >= q.end else 1,
                    ),
                )
                mm = mentions[pick]
                mc = chunks[chunk_of(mm.start)]
                face_clause = self.text[mc[0] : mc[1]]
                if borrowed and any(
                    chunk_of(p.start) == chunk_of(mm.start)
                    for p in quantities
                    if p is not q
                ):
                    # The next clause has its own load: tying this one to it is a guess.
                    note = f"'{q.text}' names no face; it was tied to {', '.join(mm.tags)} next to it"
                    q.note = f"{q.note}; {note}" if q.note else note
                key = ",".join(mm.tags)
                target = loads.setdefault(key, _Load(tags=mm.tags, mention=mm))
            assert target is not None
            target.quantities.append(q)
            q.used = True
            last_load = target
            # A trailing clause such as ", pointing downward" belongs to the load before it.
            spare = [
                self.text[c0:c1]
                for j, (c0, c1, cs) in enumerate(chunks)
                if cs == sent
                and abs(j - ci) == 1
                and not any(chunk_of(p.start) == j for p in quantities)
                and not any(chunk_of(mm.start) == j for mm in mentions)
            ]
            self.direction_for(q, clause, face_clause, *spare)

        return self.assemble(clamped, loads, material_stress, quantities)

    def direction_for(
        self, q: _Quantity, clause: str, face_clause: str, *spare: str
    ) -> None:
        """The direction of a force from the words of its own clause, else of its face's clause."""
        if q.kind != "force" and q.kind != "mass":
            return
        if q.kind == "mass":
            q.direction = (0.0, 0.0, -1.0)
            return
        for words in dict.fromkeys((clause, face_clause, *spare)):
            found = _explicit_direction(words)
            if found is not None:
                q.direction, _, q.direction_note = found
                return
            low = words.lower()
            if re.search(r"\b(?:tension|tensile|pull(?:ed|s|ing)?)\b", low):
                q.sense = "out"
                return
            if re.search(r"\b(?:compress(?:ed|ion|ive|es)?|push(?:ed|es|ing)?)\b", low):
                q.sense = "in"
                return
            if re.search(r"\bvertical(?:ly)?\b", low):
                q.direction = (0.0, 0.0, -1.0)
                q.direction_note = "'vertical' was read as downward (-z)"
                return
            if re.search(r"\b(?:weight|hang(?:s|ing)?|gravity)\b", low):
                q.direction = (0.0, 0.0, -1.0)
                return

    def outward_normal(self, tags: Sequence[str]) -> tuple[float, float, float] | None:
        for f in self.faces:
            if str(f["face_tag"]) == tags[0]:
                n = f.get("normal_mm")
                if n is None:
                    return None
                v = [float(x) for x in n]
                norm = math.sqrt(sum(x * x for x in v))
                if norm < 1.0e-9:
                    return None
                return (v[0] / norm, v[1] / norm, v[2] / norm)
        return None

    def assemble(
        self,
        clamped: Mapping[str, _Mention],
        loads: Mapping[str, _Load],
        material_stress: Sequence[_Quantity],
        quantities: Sequence[_Quantity],
    ) -> dict[str, Any]:
        faces_out: list[dict[str, Any]] = [
            {"face_tag": tag, "role": "clamped"} for tag in sorted(clamped)
        ]
        missing: list[str] = []
        if not clamped:
            missing.append("clamped faces")
            self.questions.append(
                "Which face of the part is held (clamped, bolted, welded)?"
            )

        for ld in loads.values():
            overlap = [t for t in ld.tags if t in clamped]
            if overlap:
                self.questions.append(
                    f"{', '.join(overlap)} is named both as held and as loaded"
                )
                continue
            forces = [q for q in ld.quantities if q.kind in {"force", "mass"}]
            vectors = [q for q in ld.quantities if q.kind == "vector"]
            comps = [q for q in ld.quantities if q.kind == "component"]
            pressures = [q for q in ld.quantities if q.kind == "stress"]
            span0 = min([ld.mention.start, *(q.start for q in ld.quantities)])
            span1 = max([ld.mention.end, *(q.end for q in ld.quantities)])
            notes = [
                n for n in (ld.mention.note, *(q.note for q in ld.quantities)) if n
            ]
            if len(ld.tags) > 1:
                self.questions.append(
                    f"'{ld.mention.text}' names {len(ld.tags)} faces; say how the load is shared"
                )
                continue
            tag = ld.tags[0]
            if pressures and not (forces or vectors or comps):
                p = sum(q.value for q in pressures)
                if re.search(
                    r"\b(?:suction|vacuum)\b", self.text[span0:span1], re.IGNORECASE
                ):
                    p = -abs(p)
                faces_out.append(
                    {"face_tag": tag, "role": "loaded", "pressure_mpa": round(p, 12)}
                )
                self.find(
                    "load",
                    {"face_tag": tag, "pressure_mpa": p},
                    span0,
                    span1,
                    "; ".join(notes) or None,
                )
                continue
            if pressures:
                self.questions.append(
                    f"{tag} carries both a force and a pressure; give one"
                )
                continue
            vec: list[float] | None = None
            if vectors:
                vec = list(vectors[0].vector or (0.0, 0.0, 0.0))
            elif comps:
                vec = [0.0, 0.0, 0.0]
                for q in comps:
                    vec["xyz".index(q.axis or "x")] = q.value
            else:
                vec = [0.0, 0.0, 0.0]
                lacking = False
                for q in forces:
                    size = q.value * (
                        STANDARD_GRAVITY_M_S2 if q.kind == "mass" else 1.0
                    )
                    if q.kind == "mass":
                        notes.append(f"{q.text} was turned into its weight, {size:g} N")
                    direction = q.direction
                    if direction is None and q.sense is not None:
                        n = self.outward_normal(ld.tags)
                        if n is not None:
                            sign = 1.0 if q.sense == "out" else -1.0
                            direction = (sign * n[0], sign * n[1], sign * n[2])
                    if direction is None:
                        self.questions.append(
                            f"In which direction does the {abs(size):g} N on {tag} act (for example 'down', '+x', 'pulling')?"
                        )
                        missing.append(f"direction of the load on {tag}")
                        lacking = True
                        continue
                    if q.direction_note:
                        notes.append(q.direction_note)
                    if size < 0.0:
                        notes.append(
                            f"the sign of '{q.text}' was dropped: its direction is stated in words"
                        )
                        size = abs(size)
                    vec = [v + size * c for v, c in zip(vec, direction, strict=True)]
                if lacking:
                    continue
                if len(forces) > 1:
                    notes.append(
                        f"{len(forces)} forces on {tag} were added: "
                        + ", ".join(q.text for q in forces)
                    )
            clean = [0.0 if abs(v) < 1.0e-12 else round(v, 9) for v in vec]
            faces_out.append({"face_tag": tag, "role": "loaded", "force_n": clean})
            self.find(
                "load",
                {"face_tag": tag, "force_n": clean},
                span0,
                span1,
                "; ".join(notes) or None,
            )

        if not any(f["role"] == "loaded" for f in faces_out) and not any(
            m.startswith("direction of") for m in missing
        ):
            missing.append("loads")
            self.questions.append(
                "Which face carries the load, how large is it and in which direction?"
            )

        material = self.material(material_stress, missing)
        safety = self.safety_factor()
        cycles = self.load_cycles()
        unused = [
            q.text
            for q in quantities
            if not q.used
            and q not in material_stress
            and q.kind not in {"line", "moment", "angle"}
        ]
        for u in unused:
            self.questions.append(
                f"'{u}' was not tied to a face; say which face it acts on"
            )
        if missing:
            status = "INSUFFICIENT"
        elif self.assumptions or self.questions or unused:
            status = "NEEDS_CONFIRMATION"
        else:
            status = "COMPLETE"
        proposed: dict[str, Any] = {"faces": faces_out}
        if material is not None:
            proposed["material"] = material
        if safety is not None:
            proposed["safety_factor_target"] = safety
        if cycles is not None:
            proposed["load_cycles"] = cycles
        return {
            "reader": STATEMENT_READER_VERSION,
            "status": status,
            "proposed_brief": proposed,
            "findings": [
                f.document() for f in sorted(self.findings, key=lambda f: f.span)
            ],
            "assumptions": list(dict.fromkeys(self.assumptions)),
            "questions": list(dict.fromkeys(self.questions)),
            "missing": missing,
            "unused_quantities": unused,
            "conventions": CONVENTIONS,
        }

    def material(
        self, stresses: Sequence[_Quantity], missing: list[str]
    ) -> dict[str, Any] | None:
        doc: dict[str, Any] = {}
        for pattern, preset, note in _MATERIAL_PATTERNS:
            m = pattern.search(self.text)
            if m:
                doc["preset"] = preset
                self.find("material", preset, m.start(), m.end(), note)
                break
        for q in stresses:
            key = (
                "youngs_modulus_mpa"
                if q.kind == "modulus"
                else "allowable_von_mises_mpa"
            )
            if key in doc:
                self.questions.append(
                    f"two values were given for {key.replace('_', ' ')}; the last, {q.text}, was kept"
                )
            doc[key] = q.value
            self.find(key, q.value, q.start, q.end, q.note)
            q.used = True
        nu = _NU_RE.search(self.text)
        if nu:
            val, _ = _number(nu["num"])
            if 0.0 <= val <= 0.49:
                doc["poisson_ratio"] = val
                self.find("poisson_ratio", val, nu.start(), nu.end())
        if "preset" not in doc:
            need = [
                k
                for k in (
                    "youngs_modulus_mpa",
                    "poisson_ratio",
                    "allowable_von_mises_mpa",
                )
                if k not in doc
            ]
            if len(need) == 3:
                missing.append("material")
                self.questions.append(
                    "What is the part made of (a preset such as S355 steel or 6061-T6 aluminium, or E, Poisson's ratio and the allowable stress)?"
                )
                return None
            if "poisson_ratio" in need:
                doc["poisson_ratio"] = 0.3
                self.assumptions.append("Poisson's ratio was taken as 0.3")
                need.remove("poisson_ratio")
            if need:
                missing.append("material " + ", ".join(need))
                self.questions.append(
                    "The material needs " + " and ".join(need).replace("_", " ")
                )
                return None
        return doc

    def safety_factor(self) -> float | None:
        m = _SAFETY_RE.search(self.text)
        if not m:
            return None
        val, _ = _number(m["num"])
        if not 1.0 <= val <= 20.0:
            self.questions.append(f"a safety factor of {val:g} is outside 1 to 20")
            return None
        self.find("safety_factor_target", val, m.start(), m.end())
        return val

    def load_cycles(self) -> dict[str, float] | None:
        """How often the load comes, and how low it goes between two of them."""
        m = _CYCLES_RE.search(self.text)
        if not m:
            return None
        if m["power"]:
            count = 10.0 ** int(m["power"])
        else:
            raw = m["num"]
            grouped = re.fullmatch(r"\d{1,3}(?:[, ]\d{3})+", raw)
            count = float(
                re.sub(r"[, ]", "", raw) if grouped else raw.replace(",", ".")
            )
        count *= _CYCLES_SIZE[(m["size"] or "").lower().rstrip(".")]
        if count < 1.0:
            return None
        out = {"planned_cycles": count}
        self.find("load_cycles.planned_cycles", count, m.start(), m.end())
        ratio = _LOAD_RATIO_RE.search(self.text)
        turned = _TURNS_AROUND_RE.search(self.text)
        if ratio is not None and -1.0 <= (value := _number(ratio["num"])[0]) < 1.0:
            out["load_ratio"] = value
            self.find("load_cycles.load_ratio", value, ratio.start(), ratio.end())
        elif turned is not None:
            out["load_ratio"] = -1.0
            self.find("load_cycles.load_ratio", -1.0, turned.start(), turned.end())
        else:
            self.assumptions.append(
                "the load was read as coming and going between zero and its full size in "
                "every cycle"
            )
        return out


_DIR_WORDS: Final[tuple[tuple[str, tuple[float, float, float]], ...]] = (
    (
        r"\b(?:down(?:ward|wards)?|pointing\s+down|pressing\s+down|pushes\s+down)\b",
        (0.0, 0.0, -1.0),
    ),
    (r"\bup(?:ward|wards)?\b", (0.0, 0.0, 1.0)),
    (r"\b(?:to|towards?)\s+(?:the\s+)?right\b|\brightwards?\b", (1.0, 0.0, 0.0)),
    (r"\b(?:to|towards?)\s+(?:the\s+)?left\b|\bleftwards?\b", (-1.0, 0.0, 0.0)),
    (r"\b(?:to|towards?)\s+(?:the\s+)?back\b|\bbackwards?\b", (0.0, 1.0, 0.0)),
    (r"\b(?:to|towards?)\s+(?:the\s+)?front\b|\bforwards?\b", (0.0, -1.0, 0.0)),
)


def _explicit_direction(
    clause: str,
) -> tuple[tuple[float, float, float], str, str | None] | None:
    m = re.search(
        r"(?<![\w])(?P<sign>[+-])\s?(?P<axis>[xyz])\b(?!\s*(?:face|side|end))",
        clause,
        re.IGNORECASE,
    )
    if m:
        v = [0.0, 0.0, 0.0]
        v["xyz".index(m["axis"].lower())] = 1.0 if m["sign"] == "+" else -1.0
        return (v[0], v[1], v[2]), m.group(0), None
    m = re.search(
        r"\b(?P<sign>positive|negative)\s+(?P<axis>[xyz])\b", clause, re.IGNORECASE
    )
    if m:
        v = [0.0, 0.0, 0.0]
        v["xyz".index(m["axis"].lower())] = (
            1.0 if m["sign"].lower() == "positive" else -1.0
        )
        return (v[0], v[1], v[2]), m.group(0), None
    for pattern, vec in _DIR_WORDS:
        m = re.search(pattern, clause, re.IGNORECASE)
        if m:
            return vec, m.group(0), None
    m = re.search(
        r"\b(?:along|in)\s+(?:the\s+)?(?P<axis>[xyz])(?:\s+direction)?\b",
        clause,
        re.IGNORECASE,
    )
    if m:
        v = [0.0, 0.0, 0.0]
        v["xyz".index(m["axis"].lower())] = 1.0
        return (
            (v[0], v[1], v[2]),
            m.group(0),
            f"'{m.group(0)}' was read as +{m['axis'].lower()}",
        )
    return None


def read_statement(text: str, faces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Read ``text`` against the faces of the part (as ``cad.list_faces_3d`` lists them)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the statement is empty")
    if len(text) > MAX_STATEMENT_CHARS:
        raise ValueError(
            f"the statement is longer than {MAX_STATEMENT_CHARS} characters"
        )
    if not faces:
        raise ValueError("the part has no faces to name")
    return _Reader(text, faces).read()


def brief_matches(
    proposed: Mapping[str, Any], expected: Mapping[str, Any], *, rel_tol: float = 1.0e-6
) -> bool:
    """Whether a proposed brief states exactly the expected supports, loads, material and margin."""
    faces = list(proposed.get("faces", []))
    clamped = sorted(f["face_tag"] for f in faces if f["role"] == "clamped")
    if clamped != sorted(expected["clamped"]):
        return False
    got = {f["face_tag"]: f for f in faces if f["role"] == "loaded"}
    want = {f["face_tag"]: f for f in expected["loads"]}
    if set(got) != set(want):
        return False

    def close(a: float, b: float) -> bool:
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=1.0e-9)

    for tag, w in want.items():
        g = got[tag]
        if "force_n" in w:
            if "force_n" not in g or not all(
                close(a, b) for a, b in zip(g["force_n"], w["force_n"], strict=True)
            ):
                return False
        elif "pressure_mpa" not in g or not close(g["pressure_mpa"], w["pressure_mpa"]):
            return False
    mat = proposed.get("material")
    if mat is None:
        return False
    for k, v in expected["material"].items():
        if (
            k not in mat
            or (isinstance(v, str) and mat[k] != v)
            or (not isinstance(v, str) and not close(mat[k], v))
        ):
            return False
    extra = set(mat) - set(expected["material"])
    if extra - {"poisson_ratio"} or (
        "poisson_ratio" in extra and "preset" in expected["material"]
    ):
        return False
    if proposed.get("load_cycles") != expected.get("load_cycles"):
        return False
    sf = expected.get("safety_factor_target")
    got_sf = proposed.get("safety_factor_target")
    return (sf is None and got_sf is None) or (
        sf is not None and got_sf is not None and close(got_sf, sf)
    )


__all__ = (
    "CONVENTIONS",
    "MAX_STATEMENT_CHARS",
    "STATEMENT_READER_VERSION",
    "Finding",
    "brief_matches",
    "read_statement",
)
