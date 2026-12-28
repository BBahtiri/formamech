"""What a project can show about a robot, for the person who has to judge whether it is safe.

A safety engineer asks of every number where it comes from, what was assumed, and what was not
looked at. The runs of a project know all that, each for itself. This puts them on one page: the
requirements and what answers each, every check with the run behind it, and before all that what
speaks against the robot and what is still open.

It decides nothing. It names no clause of a standard and claims no conformity with one, and that a
check answers a requirement is what the person who wrote the requirement says.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import stat
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final

from piginot.contracts.canonical import canonical_json_bytes

ROBOT_EVIDENCE_SCHEMA: Final = "formamech.robot-evidence-v1"
CLAIM: Final = "a record of what was checked, not a safety assessment"
SCOPE: Final = (
    "This collects what was computed and logged in one project. It is no risk assessment, no "
    "certificate and no statement of conformity with a standard. Which hazards there are, which "
    "checks they need and how much evidence is enough is for the person who assesses the robot. "
    "Computed results hold for the models named with them and not for the real robot, unless a log "
    "or a test of it is named."
)
PAGE: Final = "evidence.html"
DOCUMENT: Final = "evidence.json"
LEDGER: Final = "ledger_entries.jsonl"
#: Folder of the results, each under the hash that its ledger entry names.
RESULTS: Final = "results"
SUMS: Final = "SHA256SUMS"
_ZIP_TIME: Final = (1980, 1, 1, 0, 0, 0)


class State(StrEnum):
    #: Looked at, and the answer was yes.
    HOLDS = "HOLDS"
    #: Looked at, and the answer was no.
    AGAINST = "AGAINST"
    #: The check gives a number and no yes or no.
    ANSWERED = "ANSWERED"
    #: Looked at, and the check could not say.
    UNPROVEN = "UNPROVEN"
    #: The robot, the part or a file has changed since.
    OUT_OF_DATE = "OUT_OF_DATE"
    NOT_MADE = "NOT_MADE"


#: The same for a reader.
IN_WORDS: Final[Mapping[State, str]] = {
    State.HOLDS: "holds",
    State.AGAINST: "does not hold",
    State.ANSWERED: "for you to judge",
    State.UNPROVEN: "not shown",
    State.OUT_OF_DATE: "out of date",
    State.NOT_MADE: "not made",
}
#: For a requirement: only its checks have an answer, whether they are enough is not known here.
OF_REQUIREMENT: Final[Mapping[State, str]] = {
    State.HOLDS: "its checks hold",
    State.AGAINST: "a check says no",
    State.ANSWERED: IN_WORDS[State.ANSWERED],
    State.UNPROVEN: IN_WORDS[State.UNPROVEN],
}
#: Nothing can be read from these about the robot as it is.
_SAYS_NOTHING: Final = frozenset({State.UNPROVEN, State.OUT_OF_DATE, State.NOT_MADE})


@dataclass(frozen=True, slots=True)
class EarlierRun:
    """A run that a newer one stands in for. One that did not hold is not left out."""

    entry: Mapping[str, Any]
    state: State
    answer: str
    #: How many runs gave this very answer; this is the newest of them.
    times: int = 1


@dataclass(frozen=True, slots=True)
class Check:
    """One check of the project, with the run behind it if there is one."""

    capability: str
    label: str
    asks: str
    state: State
    #: The answer in one line.
    answer: str | None = None
    #: Nothing is missing when it was not made.
    optional: bool = True
    #: Entry of the session ledger.
    entry: Mapping[str, Any] | None = None
    result: Mapping[str, Any] | None = None
    #: What the check covers, when the result does not say.
    scope: str = ""
    #: Runs before this one on the same robot, the newest first.
    earlier: Sequence[EarlierRun] = ()


@dataclass(frozen=True, slots=True)
class Requirement:
    """What the robot has to do, in the words of the person who asks for it."""

    text: str
    #: Capabilities whose checks answer it.
    shown_by: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PartEvidence:
    """The strength of the part on the robot, as its own page checks it."""

    workspace_dir: str
    #: ``None`` while the part has no check that holds for it as it is.
    credibility_table: Mapping[str, Any] | None = None
    #: Its requirement contract, evaluated.
    contract: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Collected:
    """Everything a package is made from."""

    robot: Mapping[str, Any]
    #: The robot itself: the part on it and its drives, each a ``label``, ``text`` and ``open``.
    facts: Sequence[Mapping[str, Any]]
    checks: Sequence[Check]
    #: What was made to run on the robot, such as a safety node.
    handed_on: Sequence[Check] = ()
    part: PartEvidence | None = None
    requirements: Sequence[Requirement] = ()
    intended_use: str = ""
    ledger_intact: bool = True
    version: str = ""
    #: Files in the package and those left out, as :func:`file_row` gives them.
    files: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    left_out: Sequence[Mapping[str, Any]] = field(default_factory=tuple)


def build_evidence(c: Collected) -> dict[str, Any]:
    """The document. :func:`evidence_page` makes a page from it."""
    checks = [_check_row(f"C{n}", x) for n, x in enumerate(c.checks, 1)]
    handed_on = [_check_row(f"H{n}", x) for n, x in enumerate(c.handed_on, 1)]
    by_name = {row["capability"]: row for row in checks}
    requirements = [
        _requirement_row(f"R{n}", r, by_name) for n, r in enumerate(c.requirements, 1)
    ]
    runs = [r["run"]["timestamp_utc"] for r in (*checks, *handed_on) if r["run"]]
    doc: dict[str, Any] = {
        "schema": ROBOT_EVIDENCE_SCHEMA,
        "robot": dict(c.robot),
        "facts": [dict(f) for f in c.facts],
        "intended_use": c.intended_use,
        #: The newest run in it. The same project gives the same package at any time.
        "as_of_utc": max(runs, default=None),
        "requirements": requirements,
        "checks": checks,
        "handed_on": handed_on,
        "part": None
        if c.part is None
        else {
            "workspace_dir": c.part.workspace_dir,
            "contract": c.part.contract,
            "credibility_table": c.part.credibility_table,
        },
        "ledger_intact": c.ledger_intact,
        "formamech_version": c.version,
        "files": [dict(f) for f in c.files],
        "left_out": [dict(f) for f in c.left_out],
        "claim_level": CLAIM,
        "scope": SCOPE,
    }
    doc["open_points"] = _open_points(doc)
    doc["reading"] = _reading(doc)
    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    return doc


def file_row(
    project_path: str, sha256: str, size: int, *, kept_as: str = "", why: str = ""
) -> dict[str, Any]:
    """A file that a check read: where it is in the package, or why it is not in it."""
    row: dict[str, Any] = {"path": project_path, "sha256": sha256, "bytes": size}
    return row | ({"in_package": kept_as} if kept_as else {"why": why})


# ---- rows ---------------------------------------------------------------------------------------


def _check_row(key: str, c: Check) -> dict[str, Any]:
    result, entry = c.result or {}, c.entry
    log, basis = _basis(c.capability, result) if result else (None, None)
    return {
        "id": key,
        "capability": c.capability,
        "label": c.label,
        "asks": c.asks,
        "state": c.state.value,
        "answer": c.answer,
        "optional": c.optional,
        #: Whose log it was computed from: "real robot", "simulated" or "not known".
        "log_of": log,
        "basis": basis,
        "claim_level": result.get("claim_level"),
        "scope": _scope(result) or c.scope if entry else "",
        "asked_with": dict(entry["arguments"]) if entry else {},
        "details": _details(c.capability, result) if result else [],
        "remarks": [
            str(w) for k in ("reasons", "warnings") for w in result.get(k) or ()
        ],
        "not_checked": [
            _gap(g) for k in ("not_checked", "not_tested") for g in result.get(k) or ()
        ],
        "run": None if entry is None else _run(entry),
        "earlier_runs": [
            {
                "timestamp_utc": e.entry["timestamp_utc"],
                "entry_sha256": e.entry["entry_sha256"],
                "asked_with": dict(e.entry["arguments"]),
                "state": e.state.value,
                "answer": e.answer,
                "times": e.times,
            }
            for e in c.earlier
        ],
    }


def _scope(result: Mapping[str, Any]) -> str:
    # A pose without masses has no statics, and then nothing that needs a scope.
    statics = result.get("dynamics")
    of_statics = statics.get("scope") if isinstance(statics, Mapping) else None
    return str(result.get("scope") or of_statics or "")


def _run(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "entry_sha256": entry["entry_sha256"],
        "timestamp_utc": entry["timestamp_utc"],
        "receipt_sha256": entry.get("receipt_sha256"),
        "result_sha256": entry.get("result_sha256"),
        **{
            name: [
                {"path": f["path"], "sha256": f.get("sha256")}
                for f in entry.get(key) or ()
            ]
            for name, key in (("read", "used_files"), ("wrote", "generated_files"))
        },
    }


def _gap(gap: Mapping[str, Any] | str) -> dict[str, Any]:
    if isinstance(gap, str):
        return {"text": gap, "capability": None}
    what = str(gap["what"]).replace("_", " ")
    return {"text": f"{what}: {gap['why']}", "capability": gap.get("capability")}


def _requirement_row(
    key: str, r: Requirement, checks: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """A requirement is as good as the worst of the checks that answer it."""
    named = [checks[c] for c in r.shown_by if c in checks]
    states = [State(row["state"]) for row in named]
    unknown = [c for c in r.shown_by if c not in checks]
    if State.AGAINST in states:
        state = State.AGAINST
    elif not states or unknown or _SAYS_NOTHING & set(states):
        state = State.UNPROVEN
    elif State.ANSWERED in states:
        state = State.ANSWERED
    else:
        state = State.HOLDS
    return {
        "id": key,
        "text": r.text,
        "shown_by": [row["id"] for row in named],
        "capabilities": list(r.shown_by),
        "state": state.value,
    }


_REAL: Final = "real robot"
_SIMULATED: Final = "simulated"


def _basis(capability: str, r: Mapping[str, Any]) -> tuple[str | None, str]:
    """Whose log a result was computed from, if any, and the same in words.

    A log counts as the real robot's when it was given as one. A file cannot prove where it is from.
    """
    logs: list[bool] = []
    if capability == "robotics.run_band" and r.get("log"):
        logs = [bool(r["log"]["simulated"])]
    elif capability == "robotics.motor_heat" and r.get("run"):
        logs = [bool(r["run"]["simulated"])]
    elif capability == "robotics.part_life_used":
        logs = [e["log"]["source"] != "measured" for e in r["entries"]]
    elif capability == "robotics.contact_log_check":
        return "not known", (
            f"computed from the contact log {r['input_path']}; the project does not know "
            "whether it is of the real robot"
        )
    if not logs:
        return None, "computed"
    real = logs.count(False)
    if not real:
        return _SIMULATED, "computed from a simulated run"
    if real < len(logs):
        return _REAL, (
            f"computed from {real} of {len(logs)} logs given as the real robot's; the others "
            "are simulated runs"
        )
    return _REAL, "computed from a log given as the real robot's"


# ---- details: the numbers that somebody who assesses a robot reads first ------------------------


def _pct(share: float) -> str:
    return f"{100.0 * share:.3g}%"


def _table(title: str, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> Any:
    return {
        "title": title,
        "columns": list(columns),
        "rows": [["" if v is None else str(v) for v in row] for row in rows],
    }


def _details(capability: str, r: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Tables for the results whose one line leaves out what decides. Results of another version
    of FormaMech may lack a field; then the one line has to do."""
    make = {
        "robotics.working_limits": _of_limits,
        "robotics.run_band": _of_band,
        "robotics.part_life_used": _of_life,
    }.get(capability)
    if make is None:
        return []
    try:
        return make(r)
    except (KeyError, TypeError):
        return []


def _of_limits(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    def fastest(e: Mapping[str, Any]) -> str:
        if e.get("move_time_s") is not None:
            return f"{e['move_time_s']:.3g} s for the move"
        speed = e.get("speed_mm_s")
        return "not at all" if speed is None else f"{speed:.3g} mm/s"

    edge = [
        (f"{e['payload_kg']:.3g} kg", fastest(e), e["stopped_by"]["text"])
        for e in r["limits"]
    ]
    judged = [(c["what"].replace("_", " "), c["with"]) for c in r["checked"]]
    return [
        _table("Fastest with each payload", ("Payload", "Fastest", "Stopped by"), edge),
        _table("Limits that were judged", ("Limit", "Taken from"), judged),
    ]


def _of_band(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    cases = f"{100.0 * r['level']:g} of 100 robots"
    off = [
        ("Off its path", f"{r['tool']['most_off_mm']:.3g} mm"),
        ("Off its place at any moment", f"{r['tool']['most_off_in_time_mm']:.3g} mm"),
        ("Off its place at the end", f"{r['tool']['at_the_end_mm']:.3g} mm"),
    ]
    limits = [
        (
            what.replace("_", " "),
            _pct(c["most"]),
            f"{c['over']} of {c['robots']}",
            _pct(c["over_at_most"]),
        )
        for what, c in r["limits"].items()
    ]
    unknown = [(u["what"].replace("_", " "), u["how"]) for u in r["unknowns"]]
    return [
        _table("The tool, at most", ("What", cases), off),
        _table(
            "Limits",
            ("Limit", f"Used by {cases}", "Robots over it", "Share over it, at most"),
            limits,
        ),
        _table("What was taken as not known", ("What", "How far off"), unknown),
    ]


def _of_life(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    logs = [
        (
            e["log"]["file"],
            "the real robot" if e["log"]["source"] == "measured" else "simulated",
            f"{e['times']:g}",
            f"{e['peak_mpa']:.3g} MPa",
        )
        for e in r["entries"]
    ]
    return [
        _table("Logs that were counted", ("Log", "Of", "Times", "Highest stress"), logs)
    ]


# ---- what comes first ---------------------------------------------------------------------------


def _open_points(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What a reader has to know before anything else, the worst first."""
    points: list[dict[str, Any]] = []

    def add(about: str, text: str, capability: str | None = None) -> None:
        points.append({"about": about, "text": text, "capability": capability})

    if not doc["ledger_intact"]:
        add(
            "ledger",
            "The hash chain of the project's ledger is broken: an entry was changed or removed. "
            "No run in this package can be relied on until it is known which.",
            "governance.verify_session_ledger",
        )
    rows = [*doc["checks"], *doc["handed_on"]]
    for row in rows:
        if row["state"] == State.AGAINST:
            add(
                row["id"], f"{row['label']}: {row['answer'] or 'no'}", row["capability"]
            )
    contract = (doc["part"] or {}).get("contract")
    if contract is not None:
        for w in contract["requirements"]:
            if w["status"] != "MET":
                add(
                    "part",
                    f"Requirement {w['id']} of the part: {w['reason']}",
                    "certify.evaluate_contract_3d",
                )
    for r in doc["requirements"]:
        if r["state"] == State.AGAINST:
            add(r["id"], f"“{r['text']}”: a check says no, see {_against(r, doc)}")
        elif r["state"] == State.UNPROVEN:
            why = (
                "a check that it names is missing, out of date or without an answer"
                if r["capabilities"]
                else "it names no check"
            )
            add(r["id"], f"“{r['text']}” is not shown: {why}")
    if not doc["requirements"]:
        add(
            "requirements",
            "No requirements were given, so nothing here says what the robot has to meet",
        )
    for row in rows:
        if row["state"] in (State.OUT_OF_DATE, State.UNPROVEN):
            answer = row["answer"] or IN_WORDS[State(row["state"])]
            add(row["id"], f"{row['label']}: {answer}", row["capability"])
    for fact in doc["facts"]:
        if fact["open"]:
            add("robot", f"{fact['label']}: {fact['text']}", fact["capability"])
    asked_for = {c for r in doc["requirements"] for c in r["capabilities"]}
    for row in doc["checks"]:
        if row["state"] == State.NOT_MADE and (
            not row["optional"] or row["capability"] in asked_for
        ):
            add(row["id"], f"{row['label']} was not checked", row["capability"])
    for row in rows:
        against = [e for e in row["earlier_runs"] if e["state"] == State.AGAINST]
        if against and row["state"] != State.AGAINST:
            runs = _many(
                sum(e["times"] for e in against), "earlier run", "earlier runs"
            )
            add(
                row["id"],
                f"{row['label']}: {runs} on the same robot did not hold. The last one: "
                f"{against[0]['answer']}",
            )
    for row in rows:
        for gap in row["not_checked"]:
            add(
                row["id"],
                f"{row['label']} does not cover: {gap['text']}",
                gap["capability"],
            )
    return points


def _against(requirement: Mapping[str, Any], doc: Mapping[str, Any]) -> str:
    no = [r["id"] for r in doc["checks"] if r["state"] == State.AGAINST]
    return ", ".join(key for key in requirement["shown_by"] if key in no)


def _many(count: int, one: str, more: str) -> str:
    return f"{count} {one if count == 1 else more}"


def _reading(doc: Mapping[str, Any]) -> str:
    states = [State(row["state"]) for row in doc["checks"]]
    made = len(states) - states.count(State.NOT_MADE)
    if not made:
        return "No check of this robot was made yet."
    said = [
        f"{_many(made, 'check was', 'checks were')} made: "
        + ", ".join(
            f"{states.count(s)} {words}"
            for s, words in (
                (State.HOLDS, "hold" if states.count(State.HOLDS) != 1 else "holds"),
                (State.ANSWERED, IN_WORDS[State.ANSWERED]),
                (State.AGAINST, "with the answer no"),
                (State.UNPROVEN, IN_WORDS[State.UNPROVEN]),
                (State.OUT_OF_DATE, IN_WORDS[State.OUT_OF_DATE]),
            )
            if states.count(s)
        )
        + "."
    ]
    if doc["requirements"]:
        of = [State(r["state"]) for r in doc["requirements"]]
        left = of.count(State.AGAINST) + of.count(State.UNPROVEN)
        said.append(
            f"{left} of {_many(len(of), 'requirement', 'requirements')} "
            + (
                "has no check that speaks for it."
                if left == 1
                else "have no check that speaks for them."
            )
            if left
            else "Every requirement names a check that holds or gives a number to judge."
        )
    logs = {
        of: ", ".join(f"“{r['label']}”" for r in doc["checks"] if r["log_of"] == of)
        for of in (_REAL, "not known")
    }
    if logs[_REAL]:
        said.append(
            f"A log given as the real robot's is behind {logs[_REAL]}. Every other answer comes "
            "from models alone."
        )
    else:
        said.append("No log of the real robot is in it. The answers come from models.")
    if logs["not known"]:
        said.append(f"The contact log behind {logs['not known']} is of unknown origin.")
    return " ".join(said)


# ---- the package --------------------------------------------------------------------------------


def pack(files: Mapping[str, bytes]) -> bytes:
    """A ZIP with these files and their hashes, the same bytes for the same files.

    ``sha256sum -c SHA256SUMS`` in the unpacked folder checks all of them.
    """
    sums = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    )
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in (*sorted(files.items()), (SUMS, sums.encode("utf-8"))):
            info = zipfile.ZipInfo(name, _ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, data)
    return out.getvalue()


_STYLE: Final = """
:root { color-scheme: light; --ink:#16181d; --soft:#5a6070; --line:#d9dce3; --ok:#17663a; --no:#a31b1b; --open:#7a5200; }
body { margin:0; font:14px/1.5 Inter,system-ui,sans-serif; color:var(--ink); background:#fff; }
main { max-width:960px; margin:0 auto; padding:32px 24px; }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; } h3 { font-size:15px; margin:0 0 4px; }
p { margin:6px 0; } .soft, small { color:var(--soft); } ul, ol { margin:6px 0; padding-left:20px; }
table { width:100%; border-collapse:collapse; margin:8px 0; } caption { text-align:left; font-weight:600; padding:4px 0; }
th, td { text-align:left; vertical-align:top; padding:6px 10px 6px 0; border-top:1px solid var(--line); overflow-wrap:anywhere; }
th { font-weight:600; } code { font:12px/1.5 ui-monospace,Menlo,Consolas,monospace; overflow-wrap:anywhere; }
section.check { border:1px solid var(--line); border-radius:8px; padding:14px 16px; margin:12px 0; }
.state { font-weight:600; } .state, .key { white-space:nowrap; } .HOLDS, .MET, .SHOWN { color:var(--ok); }
.AGAINST, .VIOLATED { color:var(--no); } .UNPROVEN, .OUT_OF_DATE, .MISSING, .PARTLY { color:var(--open); }
@media print { main { max-width:none; padding:0; } section.check, tr { break-inside:avoid; } h2 { break-after:avoid; } }
"""


def _esc(value: object) -> str:
    return html.escape(str(value))


def _state(state: str, words: Mapping[State, str] = IN_WORDS) -> str:
    return f'<span class="state {_esc(state)}">{_esc(words[State(state)])}</span>'


def _rows(
    columns: Sequence[str], rows: Sequence[Sequence[str]], caption: str = ""
) -> str:
    """A table whose cells are HTML already."""
    head = "".join(f'<th scope="col">{_esc(c)}</th>' for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
    title = f"<caption>{_esc(caption)}</caption>" if caption else ""
    return f"<table>{title}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _list(items: Sequence[str]) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>" if items else ""


def _link(key: str) -> str:
    return f'<a href="#{_esc(key)}">{_esc(key)}</a>'


def _asked(arguments: Mapping[str, Any]) -> str:
    given = [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in arguments.items()]
    return ", ".join(given) or "its defaults"


def _paths(files: Sequence[Mapping[str, Any]]) -> str:
    return ", ".join(str(f["path"]) for f in files) or "no file"


def _check_html(row: Mapping[str, Any]) -> str:
    run = row["run"]
    parts = [
        f'<section class="check" id="{_esc(row["id"])}">',
        f"<h3>{_esc(row['id'])}. {_esc(row['label'])}</h3>",
        f"<p>{_esc(row['asks'])}</p>",
        f"<p>{_state(row['state'])}"
        + (f": {_esc(row['answer'])}" if row["answer"] else "")
        + "</p>",
    ]
    if row["basis"]:
        level = f" ({_esc(row['claim_level'])})" if row["claim_level"] else ""
        parts.append(f"<p>Basis: {_esc(row['basis'])}{level}.</p>")
    parts += [
        _rows(d["columns"], [[_esc(v) for v in r] for r in d["rows"]], d["title"])
        for d in row["details"]
        if d["rows"]
    ]
    if row["remarks"]:
        parts.append("<p>Remarks</p>" + _list([_esc(w) for w in row["remarks"]]))
    if row["not_checked"]:
        gaps = [_esc(g["text"]) for g in row["not_checked"]]
        parts.append("<p>Not looked at in this check</p>" + _list(gaps))
    if row["earlier_runs"]:
        parts.append(
            "<p>Earlier runs on the same robot</p>"
            + _list(
                [
                    f"{_esc(e['timestamp_utc'])}: {_state(e['state'])}, {_esc(e['answer'])} "
                    f"<small>(with {_esc(_asked(e['asked_with']))}"
                    + (f"; the same in {e['times']} runs" if e["times"] > 1 else "")
                    + ")</small>"
                    for e in row["earlier_runs"]
                ]
            )
        )
    if row["scope"]:
        parts.append(f'<p class="soft">What it covers: {_esc(row["scope"])}</p>')
    if run is not None:
        kept = run["result_sha256"]
        parts.append(
            f"<p><small>Run of {_esc(run['timestamp_utc'])}: "
            f"<code>{_esc(row['capability'])}</code> with {_esc(_asked(row['asked_with']))}. "
            f"It read {_esc(_paths(run['read']))}"
            + (f" and wrote {_esc(_paths(run['wrote']))}" if run["wrote"] else "")
            + f". Ledger entry <code>{_esc(run['entry_sha256'])}</code>, "
            + (
                f"result <code>{RESULTS}/{_esc(kept)}.json</code>"
                if kept
                else "result not kept"
            )
            + ".</small></p>"
        )
    return "\n".join((*parts, "</section>"))


def _part_html(part: Mapping[str, Any]) -> str:
    from piginot.certify.credibility_table import IN_WORDS as SAYS
    from piginot.certify.credibility_table import Status

    out = [f"<h2>The part on the robot</h2><p>From {_esc(part['workspace_dir'])}.</p>"]
    contract, table = part["contract"], part["credibility_table"]
    if contract is not None:
        rows = [
            [
                _esc(w["id"]),
                f'<span class="state {_esc(w["status"])}">{_esc(w["status"].lower())}</span>',
                _esc(w["reason"]),
            ]
            for w in contract["requirements"]
        ]
        out.append(_rows(("Requirement", "State", "Why"), rows, "Requirement contract"))
    if table is not None:
        out.append(f"<h3>Credibility factors, {_esc(table['standard'])}</h3>")
        out.append(f"<p>{_esc(table['reading'])}</p>")
        claims = table["claims"]
        out.append(
            "<ol>"
            + "".join(
                f"<li>{_esc(c['text'])} Result: "
                f"{_esc(str(c['result']).lower().replace('_', ' '))}.</li>"
                for c in claims
            )
            + "</ol>"
        )
        rows = [
            [
                f"{_esc(f['name'])}<br><small>{_esc(f['asks'])}</small>",
                *(
                    f'<span class="state {_esc(f["status"][c["id"]])}">'
                    f"{_esc(SAYS[Status(f['status'][c['id']])])}</span>"
                    for c in claims
                ),
                "<br>".join(_esc(e["text"]) for e in f["evidence"]),
            ]
            for f in table["factors"]
        ]
        heads = [f"Statement {i}" for i in range(1, len(claims) + 1)]
        out += [_rows(("Factor", *heads, "Evidence"), rows)]
        out.append(f'<p class="soft">{_esc(table["scope"])}</p>')
    return "\n".join(out)


def evidence_page(doc: Mapping[str, Any]) -> str:
    """The document as one page that needs no network, runs nothing and prints."""
    robot = doc["robot"]
    made = [r for r in doc["checks"] if r["state"] != State.NOT_MADE]
    missing = [r for r in doc["checks"] if r["state"] == State.NOT_MADE]
    points = [
        f"{_link(p['about']) + ': ' if p['about'][-1].isdigit() else ''}{_esc(p['text'])}"
        for p in doc["open_points"]
    ]
    facts = [[_esc(f["label"]), _esc(f["text"])] for f in doc["facts"]]
    facts.append(
        [
            "Robot file",
            f"{_esc(robot['file'])}<br><code>{_esc(robot['model_sha256'])}</code>",
        ]
    )
    answers = {
        r["id"]: f"{_link(r['id'])} {_esc(r['label'])}: "
        + _esc(r["answer"] or IN_WORDS[State(r["state"])])
        for r in doc["checks"]
    }
    requirements = [
        [
            f'<span class="key" id="{_esc(r["id"])}">{_esc(r["id"])}</span>',
            _esc(r["text"]),
            _state(r["state"], OF_REQUIREMENT),
            "<br>".join(answers[key] for key in r["shown_by"]) or "nothing yet",
        ]
        for r in doc["requirements"]
    ]
    files = [
        [
            _esc(f["path"]),
            _esc(f.get("in_package") or f"not in it: {f['why']}"),
            f"<code>{_esc(f['sha256'])}</code>",
        ]
        for f in (*doc["files"], *doc["left_out"])
    ]
    gaps = [f"{_esc(r['label'])}: {_esc(r['asks'])}" for r in missing]
    use = _esc(doc["intended_use"]) or "Not stated."
    body = [
        f"<h1>Evidence for {_esc(robot['name'])}</h1>",
        f'<p class="soft">State of the project at {_esc(doc["as_of_utc"] or "the start")}, '
        f"FormaMech {_esc(doc['formamech_version'])}. Receipt "
        f"<code>{_esc(doc['receipt_sha256'])}</code></p>",
        f"<p>{_esc(doc['reading'])}</p>",
        f"<p><strong>{_esc(doc['scope'])}</strong></p>",
        "<h2>Open points</h2>",
        _list(points) or "<p>None that the project knows of.</p>",
        "<h2>What the robot is for</h2>",
        f"<p>{use}</p>",
        _rows(("What", "State"), facts, "The robot that was checked"),
        "<h2>Requirements</h2>",
        _rows(("", "Requirement", "State", "Shown by"), requirements)
        if requirements
        else "<p>None were given.</p>",
        '<p class="soft">Which check answers a requirement is what the person who wrote it says. '
        "FormaMech does not know whether that check is enough for it: compare its answer with the "
        "requirement.</p>",
        "<h2>Checks</h2>",
        *(_check_html(r) for r in made),
        "<h2>Not checked</h2>",
        _list(gaps) or "<p>Every check that FormaMech has for this robot was made.</p>",
    ]
    if doc["part"] is not None and any(
        doc["part"][k] for k in ("contract", "credibility_table")
    ):
        body.append(_part_html(doc["part"]))
    if handed := [r for r in doc["handed_on"] if r["state"] != State.NOT_MADE]:
        body += ["<h2>Made for the robot</h2>", *(_check_html(r) for r in handed)]
    body += [
        "<h2>Files, and how to check this package</h2>",
        f"<p>Unpack it and run <code>sha256sum -c {SUMS}</code>. The entries of the project's "
        f"ledger that are behind this package are in <code>{LEDGER}</code>. Each names the "
        "SHA-256 of its result, of the files it read and of the entry before it, so a later "
        "change of any of them shows. The hash chain of the whole ledger was "
        f"{'intact' if doc['ledger_intact'] else '<strong>broken</strong>'} when this was "
        "made. Hashes do not show who made the runs. To repeat one, call the capability named "
        "with it, with the same arguments and files.</p>",
        _rows(("File", "In the package", "SHA-256"), files),
    ]
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Evidence for {_esc(robot['name'])}</title><style>{_STYLE}</style></head>"
        f"<body><main>\n{chr(10).join(body)}\n</main></body></html>\n"
    )


__all__ = (
    "DOCUMENT",
    "IN_WORDS",
    "OF_REQUIREMENT",
    "LEDGER",
    "PAGE",
    "RESULTS",
    "ROBOT_EVIDENCE_SCHEMA",
    "SCOPE",
    "SUMS",
    "Check",
    "Collected",
    "EarlierRun",
    "PartEvidence",
    "Requirement",
    "State",
    "build_evidence",
    "evidence_page",
    "file_row",
    "pack",
)
