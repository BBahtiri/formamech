"""Where each project file came from, as W3C PROV-O in JSON-LD.

Two ledgers record what happened in a project:

* the harness session ledger (``.formamech-agent/ledger.jsonl``): every
  capability call from the Workbench, an agent or the CLI, with the files it
  read and wrote and their SHA-256 (``used_files``, ``generated_files``);
* the serving and sign-off ledgers (:class:`~piginot.serving.audit_ledger.
  SignedAuditLedger`, ``audit-ledger.jsonl`` and ``hitl-audit-ledger.jsonl``):
  served predictions, refusals, FEM fallbacks and engineer sign-offs, each
  sign-off naming the SHA-256 of the file it approves.

:func:`build_lineage` reads both and returns

* ``jsonld``: a PROV-O graph. Each run is a ``prov:Activity``; each file
  version is a ``prov:Entity`` named by its content (``urn:sha256:...``) with
  ``prov:wasGeneratedBy``, ``prov:used``, ``prov:wasDerivedFrom`` and
  ``prov:wasRevisionOf``; clients and reviewers are ``prov:Agent``.
  A run whose capability does not declare what it reads carries
  ``fm:inputsDeclared: false``, so a trail that ends there is not taken for
  complete;
* ``files``: the same facts per file for people: its versions, which run made
  each one and from what, who signed it off, and whether the file on disk is
  still the version the ledger last recorded.

Entries written before file hashes were recorded name their files by path only;
they appear as ``unhashed`` and are never matched to a version by guess. Bytes a
run read before any run wrote them came from outside the recorded runs: a later
run that writes the same bytes again is not named as their origin. A version has
one origin, the first run that wrote it; later runs that arrived at the same bytes
are listed as ``writtenAgainBy``, so a reader can tell that a result made anew from
the files of today is the same one.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from piginot.harness.file_hashes import HashBudget

LINEAGE_SCHEMA: Final = "formamech.lineage-v1"

#: The FormaMech JSON-LD terms live under one domain, the passport's.
FORMAMECH_LD_DOMAIN: Final = "https://formamech.dev/schemas/"
LINEAGE_VOCAB: Final = f"{FORMAMECH_LD_DOMAIN}lineage/v1#"

LINEAGE_JSONLD_CONTEXT: Final[Mapping[str, Any]] = {
    "prov": "http://www.w3.org/ns/prov#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "fm": LINEAGE_VOCAB,
    "label": "rdfs:label",
    "atLocation": {"@id": "prov:atLocation", "@container": "@set"},
    "endedAtTime": {"@id": "prov:endedAtTime", "@type": "xsd:dateTime"},
    "used": {"@id": "prov:used", "@type": "@id", "@container": "@set"},
    "wasGeneratedBy": {"@id": "prov:wasGeneratedBy", "@type": "@id"},
    "wasDerivedFrom": {
        "@id": "prov:wasDerivedFrom",
        "@type": "@id",
        "@container": "@set",
    },
    "wasRevisionOf": {"@id": "prov:wasRevisionOf", "@type": "@id"},
    "wasAssociatedWith": {"@id": "prov:wasAssociatedWith", "@type": "@id"},
    "writtenAgainBy": {
        "@id": f"{LINEAGE_VOCAB}writtenAgainBy",
        "@type": "@id",
        "@container": "@set",
    },
}

#: Serving and sign-off ledgers looked for at the project root.
DEFAULT_AUDIT_LEDGERS: Final = ("audit-ledger.jsonl", "hitl-audit-ledger.jsonl")
#: Files listed in ``files`` at most (newest first).
MAX_LINEAGE_FILES: Final = 500

SCOPE: Final = (
    "Lineage records which run wrote which bytes and what it read. It shows that a "
    "file is the one a run, receipt or sign-off names, not that the file is right."
)


def _entity_id(sha: str) -> str:
    return f"urn:sha256:{sha}"


def _file_label(path: str, kind: Any) -> str:
    """A name for people: what the file is when its kind is known, else its name."""
    from piginot.harness.artifacts import KIND_INFO, ArtifactKind

    try:
        return KIND_INFO[ArtifactKind(str(kind))].label
    except (KeyError, ValueError):
        return Path(path).name


def _client_agent(client: Mapping[str, Any] | None) -> tuple[str, str]:
    if not client:
        return "urn:formamech:agent:unrecorded", "unrecorded client"
    kind = str(client.get("kind", "unknown"))
    name = str(client.get("name", "")).strip()
    ident = f"urn:formamech:agent:{kind}" + (f":{name}" if name else "")
    return ident, f"{kind} {name}".strip()


@dataclass
class _Version:
    sha256: str
    bytes: int
    path: str
    kind: str | None
    tree: bool
    made_by: dict[str, Any] | None = None
    inputs: list[dict[str, Any]] = field(default_factory=list)
    used_by: list[dict[str, Any]] = field(default_factory=list)
    signoffs: list[dict[str, Any]] = field(default_factory=list)
    first_seen: int = 0


@dataclass
class _File:
    path: str
    kind: str | None = None
    versions: list[_Version] = field(default_factory=list)
    unhashed_runs: list[dict[str, Any]] = field(default_factory=list)
    not_hashed: str | None = None
    last_seen: int = 0

    def version(self, sha: str) -> _Version | None:
        return next((v for v in self.versions if v.sha256 == sha), None)


def _run_ref(entry: Mapping[str, Any]) -> dict[str, Any]:
    _agent, label = _client_agent(entry.get("client"))
    return {
        "entry_sha256": entry.get("entry_sha256"),
        "index": entry.get("index"),
        "capability": entry.get("capability"),
        "timestamp_utc": entry.get("timestamp_utc"),
        "ok": bool(entry.get("ok")),
        "client": label,
        "receipt_sha256": entry.get("receipt_sha256"),
    }


def _read_audit_ledger(path: Path) -> dict[str, Any]:
    from piginot.serving.audit_ledger import SignedAuditLedger

    ledger = SignedAuditLedger(path)
    ok, errors = ledger.verify_chain()
    try:
        entries = ledger.read_entries()
    except (OSError, ValueError) as exc:
        return {"entries": [], "chain_intact": False, "errors": [*errors, str(exc)]}
    return {"entries": entries, "chain_intact": ok, "errors": list(errors)}


def _current_status(
    root: Path, f: _File, budget: HashBudget
) -> tuple[str, str | None, int | None]:
    """How the file on disk compares with the versions the ledger recorded."""
    from piginot.harness.file_hashes import hash_project_path

    try:
        now = hash_project_path(root, f.path, budget=budget)
    except OSError:
        return "unreadable", None, None
    if now is None:
        return "missing", None, None
    sha = now.get("sha256")
    if sha is None:
        return "not_hashed", None, int(now.get("bytes", 0))
    if not f.versions:
        return "unhashed", sha, int(now.get("bytes", 0))
    if f.versions[-1].sha256 == sha:
        return "current", sha, int(now.get("bytes", 0))
    if f.version(sha) is not None:
        return "older_version", sha, int(now.get("bytes", 0))
    return "changed_outside_a_run", sha, int(now.get("bytes", 0))


def build_lineage(
    workspace_root: Path | str,
    harness_entries: Sequence[Mapping[str, Any]],
    *,
    harness_chain: tuple[bool, Sequence[str]] | None = None,
    audit_ledgers: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Lineage of the project's files from both ledgers (see the module doc)."""
    from piginot.harness.file_hashes import MAX_HASHED_BYTES_PER_CALL, HashBudget

    root = Path(workspace_root).resolve()
    files: dict[str, _File] = {}
    graph: dict[str, dict[str, Any]] = {}
    seq = 0

    def file_of(path: str) -> _File:
        if path not in files:
            files[path] = _File(path=path)
        return files[path]

    def entity(row: Mapping[str, Any]) -> str | None:
        sha = row.get("sha256")
        path = str(row["path"])
        if not isinstance(sha, str):
            return None
        node = graph.setdefault(
            _entity_id(sha),
            {
                "@id": _entity_id(sha),
                "@type": "prov:Entity",
                "label": _file_label(path, row.get("kind")),
                "fm:sha256": sha,
                "fm:bytes": int(row.get("bytes", 0)),
                "atLocation": [],
            },
        )
        if path not in node["atLocation"]:
            node["atLocation"].append(path)
        if row.get("kind"):
            node["fm:kind"] = row["kind"]
            node["label"] = _file_label(path, row["kind"])
        if row.get("tree"):
            node["fm:tree"] = True
        return str(node["@id"])

    def version_of(row: Mapping[str, Any]) -> _Version | None:
        nonlocal seq
        sha = row.get("sha256")
        f = file_of(str(row["path"]))
        seq += 1
        f.last_seen = seq
        if row.get("kind") and f.kind is None:
            f.kind = str(row["kind"])
        if not isinstance(sha, str):
            f.not_hashed = str(row.get("not_hashed", "not hashed"))
            return None
        v = f.version(sha)
        if v is None:
            v = _Version(
                sha256=sha,
                bytes=int(row.get("bytes", 0)),
                path=f.path,
                kind=f.kind,
                tree=bool(row.get("tree")),
                first_seen=seq,
            )
            if f.versions:
                node = graph.get(_entity_id(sha))
                if node is not None and "wasRevisionOf" not in node:
                    node["wasRevisionOf"] = _entity_id(f.versions[-1].sha256)
            f.versions.append(v)
        return v

    ledgers: list[dict[str, Any]] = []
    harness_ok, harness_errors = harness_chain or (True, ())
    ledgers.append(
        {
            "kind": "harness",
            "path": ".formamech-agent/ledger.jsonl",
            "entries": len(harness_entries),
            "chain_intact": bool(harness_ok),
            "errors": list(harness_errors),
        }
    )
    runs = 0
    hashed_runs = 0
    #: Entities some run has read so far: whoever writes them later did not make them.
    already_read: set[str] = set()
    for entry in harness_entries:
        if entry.get("dry_run"):
            continue
        runs += 1
        run_id = f"urn:formamech:run:{entry.get('entry_sha256')}"
        agent_id, agent_label = _client_agent(entry.get("client"))
        graph.setdefault(
            agent_id, {"@id": agent_id, "@type": "prov:Agent", "label": agent_label}
        )
        act: dict[str, Any] = {
            "@id": run_id,
            "@type": ["prov:Activity", "fm:CapabilityRun"],
            "label": str(entry.get("capability")),
            "fm:capability": entry.get("capability"),
            "fm:ledgerIndex": entry.get("index"),
            "fm:ledgerEntrySha256": entry.get("entry_sha256"),
            "fm:ok": bool(entry.get("ok")),
            "endedAtTime": entry.get("timestamp_utc"),
            "wasAssociatedWith": agent_id,
            "used": [],
        }
        if entry.get("receipt_sha256"):
            act["fm:receiptSha256"] = entry["receipt_sha256"]
        if entry.get("error_code"):
            act["fm:errorCode"] = entry["error_code"]
        graph[run_id] = act
        ref = _run_ref(entry)
        used_rows = entry.get("used_files")
        gen_rows = entry.get("generated_files")
        if used_rows is None and gen_rows is None:
            # Written before file hashes: paths only, never matched by guess.
            act["fm:filesHashed"] = False
            for path in entry.get("artifact_paths") or ():
                f = file_of(str(path))
                seq += 1
                f.last_seen = seq
                f.unhashed_runs.append(ref)
            continue
        hashed_runs += 1
        if isinstance(entry.get("inputs_declared"), bool):
            act["fm:inputsDeclared"] = entry["inputs_declared"]
        inputs: list[dict[str, Any]] = []
        input_ids: list[str] = []
        for row in used_rows or ():
            eid = entity(row)
            v = version_of(row)
            if eid is not None:
                act["used"].append(eid)
                input_ids.append(eid)
                already_read.add(eid)
            if v is not None:
                v.used_by.append(ref)
                inputs.append({"path": v.path, "sha256": v.sha256, "kind": v.kind})
        for row in gen_rows or ():
            eid = entity(row)
            v = version_of(row)
            if (
                eid is not None
                and eid not in already_read
                and "wasGeneratedBy" not in graph[eid]
            ):
                graph[eid]["wasGeneratedBy"] = run_id
                if input_ids:
                    graph[eid]["wasDerivedFrom"] = list(input_ids)
            elif (
                eid is not None
                and eid not in input_ids
                and graph[eid].get("wasGeneratedBy", run_id) != run_id
            ):
                graph[eid].setdefault("writtenAgainBy", []).append(run_id)
            if v is not None and v.made_by is None and not v.used_by:
                v.made_by = ref
                v.inputs = [i for i in inputs if i["sha256"] != v.sha256]

    by_sha: dict[str, list[_Version]] = {}
    for f in files.values():
        for v in f.versions:
            by_sha.setdefault(v.sha256, []).append(v)

    audit_events = 0
    signoff_count = 0
    for rel in audit_ledgers if audit_ledgers is not None else DEFAULT_AUDIT_LEDGERS:
        path = (root / rel).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            ledgers.append(
                {
                    "kind": "audit",
                    "path": rel,
                    "entries": 0,
                    "chain_intact": False,
                    "errors": ["outside the project"],
                }
            )
            continue
        if not path.is_file():
            continue
        doc = _read_audit_ledger(path)
        ledgers.append(
            {
                "kind": "audit",
                "path": rel,
                "entries": len(doc["entries"]),
                "chain_intact": doc["chain_intact"],
                "errors": doc["errors"],
            }
        )
        for rec in doc["entries"]:
            audit_events += 1
            ev_id = f"urn:formamech:audit:{rec.get('entry_sha256')}"
            inputs_doc = (
                rec.get("inputs") if isinstance(rec.get("inputs"), dict) else {}
            )
            is_signoff = rec.get("mode") == "hitl-signoff"
            ev: dict[str, Any] = {
                "@id": ev_id,
                "@type": [
                    "prov:Activity",
                    "fm:Signoff" if is_signoff else "fm:ServingEvent",
                ],
                "label": f"{rec.get('event_kind')} {rec.get('bundle_name')}",
                "fm:eventKind": rec.get("event_kind"),
                "fm:subject": rec.get("bundle_name"),
                "fm:mode": rec.get("mode"),
                "fm:verdict": rec.get("verdict"),
                "fm:ledger": rel,
                "endedAtTime": rec.get("timestamp_utc"),
            }
            if rec.get("trust_receipt_sha256"):
                ev["fm:trustReceiptSha256"] = rec["trust_receipt_sha256"]
            graph[ev_id] = ev
            if not is_signoff:
                continue
            signoff_count += 1
            reviewer = str(inputs_doc.get("reviewer_id", "unknown"))
            role = str(inputs_doc.get("reviewer_role", ""))
            agent_id = f"urn:formamech:reviewer:{reviewer}"
            graph.setdefault(
                agent_id,
                {
                    "@id": agent_id,
                    "@type": ["prov:Agent", "prov:Person"],
                    "label": reviewer,
                    "fm:role": role,
                },
            )
            ev["wasAssociatedWith"] = agent_id
            sha = inputs_doc.get("artifact_sha256")
            if isinstance(sha, str) and sha:
                ent = graph.setdefault(
                    _entity_id(sha),
                    {
                        "@id": _entity_id(sha),
                        "@type": "prov:Entity",
                        "label": str(rec.get("bundle_name")),
                        "fm:sha256": sha,
                    },
                )
                ev["used"] = [ent["@id"]]
                for v in by_sha.get(sha, ()):
                    v.signoffs.append(
                        {
                            "verdict": rec.get("verdict"),
                            "reviewer_id": reviewer,
                            "reviewer_role": role,
                            "artifact_id": rec.get("bundle_name"),
                            "timestamp_utc": rec.get("timestamp_utc"),
                            "signature_sha256": rec.get("trust_receipt_sha256"),
                        }
                    )

    budget = HashBudget(MAX_HASHED_BYTES_PER_CALL)
    ordered = sorted(files.values(), key=lambda f: f.last_seen, reverse=True)
    file_rows: list[dict[str, Any]] = []
    for f in ordered[:MAX_LINEAGE_FILES]:
        status, disk_sha, disk_bytes = _current_status(root, f, budget)
        file_rows.append(
            {
                "path": f.path,
                "kind": f.kind,
                "status": status,
                "disk_sha256": disk_sha,
                "disk_bytes": disk_bytes,
                "not_hashed": f.not_hashed,
                "versions": [
                    {
                        "sha256": v.sha256,
                        "bytes": v.bytes,
                        "tree": v.tree,
                        "made_by": v.made_by,
                        "inputs": v.inputs,
                        "used_by": v.used_by[-20:],
                        "used_by_count": len(v.used_by),
                        "signoffs": v.signoffs,
                    }
                    for v in reversed(f.versions)
                ],
                "unhashed_runs": f.unhashed_runs[-20:],
            }
        )

    jsonld = {
        "@context": dict(LINEAGE_JSONLD_CONTEXT),
        "@id": f"urn:formamech:lineage:{root.name}",
        "@type": "fm:ProjectLineage",
        "fm:schema": LINEAGE_SCHEMA,
        "fm:scope": SCOPE,
        "@graph": sorted(graph.values(), key=lambda n: str(n["@id"])),
    }
    return {
        "schema": LINEAGE_SCHEMA,
        "summary": {
            "runs": runs,
            "runs_with_file_hashes": hashed_runs,
            "file_versions": sum(len(f.versions) for f in files.values()),
            "files": len(files),
            "files_listed": len(file_rows),
            "audit_events": audit_events,
            "signoffs": signoff_count,
            "changed_outside_a_run": sum(
                1 for r in file_rows if r["status"] == "changed_outside_a_run"
            ),
        },
        "ledgers": ledgers,
        "files": file_rows,
        "jsonld": jsonld,
        "scope": SCOPE,
    }


def lineage_jsonld_bytes(doc: Mapping[str, Any]) -> bytes:
    """The JSON-LD part of a :func:`build_lineage` document, as written to disk."""
    return (
        json.dumps(doc["jsonld"], indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


__all__ = (
    "DEFAULT_AUDIT_LEDGERS",
    "FORMAMECH_LD_DOMAIN",
    "LINEAGE_JSONLD_CONTEXT",
    "LINEAGE_SCHEMA",
    "LINEAGE_VOCAB",
    "MAX_LINEAGE_FILES",
    "build_lineage",
    "lineage_jsonld_bytes",
)
