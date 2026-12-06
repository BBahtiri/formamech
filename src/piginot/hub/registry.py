"""Static Git-indexed Federated FormaHub catalog & verification gate (W3.3, ADR-206)."""

from __future__ import annotations

import hashlib
import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from piginot.bundle import verify_fmb
from piginot.certify.passport import verify_credibility_passport_document
from piginot.contracts.canonical import canonical_json_bytes

FORMAHUB_INDEX_SCHEMA: Final = "formamech.formahub-index-v1"
FORMAHUB_VERIFY_SCHEMA: Final = "formamech.formahub-verify-v1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class FormaHubEntry:
    """One verifiable `.fmb` v2.0 release entry in ``formahub-index.json``."""

    entry_id: str
    title: str
    domain: str
    version: str
    artifact_kind: str
    license_spdx: str
    dataset_ids: tuple[str, ...]
    manifest_sha256: str
    archive_sha256: str
    oci_ref: str | None = None
    hf_url: str | None = None
    local_mirror_path: str | None = None
    webgpu_demo_id: str | None = None
    claim_level: str = "HOLDOUT_VERIFIED"
    experimental_tier: str = "UNVALIDATED"
    formabench_scores: Mapping[str, float] | None = None
    summary: str = ""

    def document(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "title": self.title,
            "domain": self.domain,
            "version": self.version,
            "artifact_kind": self.artifact_kind,
            "license_spdx": self.license_spdx,
            "dataset_ids": list(self.dataset_ids),
            "manifest_sha256": self.manifest_sha256,
            "archive_sha256": self.archive_sha256,
            "oci_ref": self.oci_ref,
            "hf_url": self.hf_url,
            "local_mirror_path": self.local_mirror_path,
            "webgpu_demo_id": self.webgpu_demo_id,
            "claim_level": self.claim_level,
            "experimental_tier": self.experimental_tier,
            "formabench_scores": {
                str(k): float(v)
                for k, v in sorted((self.formabench_scores or {}).items())
            },
            "summary": self.summary,
        }

    @classmethod
    def from_document(cls, raw: Mapping[str, Any]) -> FormaHubEntry:
        scores_raw = raw.get("formabench_scores")
        scores: dict[str, float] = {}
        if isinstance(scores_raw, Mapping):
            scores = {str(k): float(v) for k, v in scores_raw.items()}
        return cls(
            entry_id=str(raw["entry_id"]),
            title=str(raw["title"]),
            domain=str(raw["domain"]),
            version=str(raw["version"]),
            artifact_kind=str(raw["artifact_kind"]),
            license_spdx=str(raw.get("license_spdx", "MIT")),
            dataset_ids=tuple(str(d) for d in raw.get("dataset_ids", ())),
            manifest_sha256=str(raw["manifest_sha256"]),
            archive_sha256=str(raw["archive_sha256"]),
            oci_ref=None if raw.get("oci_ref") is None else str(raw["oci_ref"]),
            hf_url=None if raw.get("hf_url") is None else str(raw["hf_url"]),
            local_mirror_path=None
            if raw.get("local_mirror_path") is None
            else str(raw["local_mirror_path"]),
            webgpu_demo_id=None
            if raw.get("webgpu_demo_id") is None
            else str(raw["webgpu_demo_id"]),
            claim_level=str(raw.get("claim_level", "HOLDOUT_VERIFIED")),
            experimental_tier=str(raw.get("experimental_tier", "UNVALIDATED")),
            formabench_scores=scores,
            summary=str(raw.get("summary", "")),
        )


@dataclass(frozen=True, slots=True)
class FormaHubIndex:
    """RFC 8785 integrity-hashed static federated index of `.fmb` releases."""

    catalog_name: str
    updated_utc: str
    entries: tuple[FormaHubEntry, ...]
    index_sha256: str = ""

    def document(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "schema": FORMAHUB_INDEX_SCHEMA,
            "catalog_name": self.catalog_name,
            "updated_utc": self.updated_utc,
            "entries": [
                e.document() for e in sorted(self.entries, key=lambda x: x.entry_id)
            ],
        }
        body["index_sha256"] = _sha256_bytes(canonical_json_bytes(body))
        return body

    @classmethod
    def from_document(cls, raw: Mapping[str, Any]) -> FormaHubIndex:
        if raw.get("schema") != FORMAHUB_INDEX_SCHEMA:
            raise ValueError(
                f"Expected schema {FORMAHUB_INDEX_SCHEMA!r}, got {raw.get('schema')!r}"
            )
        entries_raw = raw.get("entries", ())
        entries = tuple(FormaHubEntry.from_document(item) for item in entries_raw)
        return cls(
            catalog_name=str(raw.get("catalog_name", "formahub")),
            updated_utc=str(raw.get("updated_utc", "")),
            entries=entries,
            index_sha256=str(raw.get("index_sha256", "")),
        )


@dataclass(frozen=True, slots=True)
class FormaHubVerificationReport:
    """Local cryptographic + Tier-A license audit of a pulled `.fmb` release."""

    entry_id: str
    passed: bool
    archive_sha256_match: bool
    manifest_sha256_match: bool
    passport_verified: bool
    tier_a_clean: bool
    errors: tuple[str, ...]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": FORMAHUB_VERIFY_SCHEMA,
            "entry_id": self.entry_id,
            "passed": self.passed,
            "archive_sha256_match": self.archive_sha256_match,
            "manifest_sha256_match": self.manifest_sha256_match,
            "passport_verified": self.passport_verified,
            "tier_a_clean": self.tier_a_clean,
            "errors": list(self.errors),
            "receipt_sha256": self.receipt_sha256,
        }


def check_datasets_tier_a_clean(
    dataset_ids: Sequence[str],
) -> tuple[bool, tuple[str, ...]]:
    """Enforce ADR-206 Tier-A commercial-clean dataset policy for published `.fmb` weights."""
    from piginot.benchmarks.external_data import DATASET_REGISTRY, LicenseTier

    issues: list[str] = []
    for ds_id in dataset_ids:
        spec = DATASET_REGISTRY.get(ds_id)
        if spec is None:
            issues.append(f"unknown_dataset:{ds_id}")
        elif spec.license_tier is not LicenseTier.TIER_A_COMMERCIAL_CLEAN:
            issues.append(f"non_tier_a_dataset:{ds_id}:{spec.license_tier.value}")
    return (len(issues) == 0, tuple(issues))


def load_hub_index(index_path: Path | str) -> FormaHubIndex:
    raw = json.loads(Path(index_path).read_text(encoding="utf-8"))
    return FormaHubIndex.from_document(raw)


def save_hub_index(index: FormaHubIndex, index_path: Path | str) -> Path:
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = index.document()
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def search_hub_index(
    index: FormaHubIndex,
    *,
    query: str | None = None,
    domain: str | None = None,
    artifact_kind: str | None = None,
) -> tuple[FormaHubEntry, ...]:
    """Filter federated catalog entries deterministically by keyword, domain, or artifact kind."""
    q = (query or "").strip().lower()
    dom = (domain or "").strip().lower()
    kind = (artifact_kind or "").strip().lower()
    hits: list[FormaHubEntry] = []
    for entry in sorted(index.entries, key=lambda e: e.entry_id):
        if dom and dom not in entry.domain.lower():
            continue
        if kind and kind != entry.artifact_kind.lower():
            continue
        if q:
            haystack = " ".join(
                (
                    entry.entry_id,
                    entry.title,
                    entry.domain,
                    entry.summary,
                    *entry.dataset_ids,
                )
            ).lower()
            if q not in haystack:
                continue
        hits.append(entry)
    return tuple(hits)


def verify_hub_entry_artifact(
    entry: FormaHubEntry,
    local_fmb_path: Path | str,
) -> FormaHubVerificationReport:
    """Cryptographically verify a local/pulled `.fmb` against its FormaHub index entry."""
    fmb_path = Path(local_fmb_path)
    errors: list[str] = []
    tier_ok, tier_issues = check_datasets_tier_a_clean(entry.dataset_ids)
    if not tier_ok:
        errors.extend(tier_issues)

    archive_match = False
    manifest_match = False
    passport_ok = True

    if not fmb_path.exists():
        errors.append(f"artifact_missing:{fmb_path}")
    else:
        actual_arch_sha = _sha256_bytes(fmb_path.read_bytes())
        archive_match = actual_arch_sha == entry.archive_sha256
        if not archive_match:
            errors.append(
                f"archive_sha256_mismatch:expected={entry.archive_sha256}:actual={actual_arch_sha}"
            )
        try:
            manifest, files = verify_fmb(fmb_path)
            manifest_match = manifest.manifest_sha256 == entry.manifest_sha256
            if not manifest_match:
                errors.append(
                    f"manifest_sha256_mismatch:expected={entry.manifest_sha256}:actual={manifest.manifest_sha256}"
                )
            passport_bytes = files.get("verification/credibility_passport.json")
            if passport_bytes is not None:
                p_doc = json.loads(passport_bytes.decode("utf-8"))
                p_ok, p_errs = verify_credibility_passport_document(p_doc)
                if not p_ok:
                    passport_ok = False
                    errors.extend(f"passport:{e}" for e in p_errs)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"fmb_verify_failed:{exc}")

    passed = (
        tier_ok
        and archive_match
        and manifest_match
        and passport_ok
        and len(errors) == 0
    )
    body: dict[str, Any] = {
        "schema": FORMAHUB_VERIFY_SCHEMA,
        "entry_id": entry.entry_id,
        "passed": passed,
        "archive_sha256_match": archive_match,
        "manifest_sha256_match": manifest_match,
        "passport_verified": passport_ok,
        "tier_a_clean": tier_ok,
        "errors": errors,
    }
    return FormaHubVerificationReport(
        entry_id=entry.entry_id,
        passed=passed,
        archive_sha256_match=archive_match,
        manifest_sha256_match=manifest_match,
        passport_verified=passport_ok,
        tier_a_clean=tier_ok,
        errors=tuple(errors),
        receipt_sha256=_sha256_bytes(canonical_json_bytes(body)),
    )


def publish_fmb_to_hub_index(
    fmb_path: Path | str,
    index_path: Path | str,
    *,
    entry_id: str,
    title: str,
    domain: str,
    dataset_ids: Sequence[str],
    oci_ref: str | None = None,
    hf_url: str | None = None,
    webgpu_demo_id: str | None = None,
    claim_level: str = "HOLDOUT_VERIFIED",
    experimental_tier: str = "UNVALIDATED",
    formabench_scores: Mapping[str, float] | None = None,
    summary: str = "",
    updated_utc: str = "2026-12-06T00:00:00Z",
) -> FormaHubEntry:
    """Verify a `.fmb` v2.0 archive & Tier-A datasets and publish into ``formahub-index.json``."""
    tier_ok, tier_issues = check_datasets_tier_a_clean(dataset_ids)
    if not tier_ok:
        raise ValueError(
            f"Refused publish for {entry_id!r}: non-Tier-A dataset policy violation {tier_issues}"
        )

    src = Path(fmb_path)
    manifest, files = verify_fmb(src)
    passport_bytes = files.get("verification/credibility_passport.json")
    if passport_bytes is not None:
        p_ok, p_errs = verify_credibility_passport_document(
            json.loads(passport_bytes.decode("utf-8"))
        )
        if not p_ok:
            raise ValueError(
                f"Refused publish for {entry_id!r}: invalid Credibility Passport {p_errs}"
            )

    arch_sha = _sha256_bytes(src.read_bytes())
    new_entry = FormaHubEntry(
        entry_id=entry_id,
        title=title,
        domain=domain,
        version=manifest.version,
        artifact_kind=manifest.artifact_kind.value,
        license_spdx="MIT",
        dataset_ids=tuple(dataset_ids),
        manifest_sha256=manifest.manifest_sha256,
        archive_sha256=arch_sha,
        oci_ref=oci_ref,
        hf_url=hf_url,
        local_mirror_path=str(src.resolve()),
        webgpu_demo_id=webgpu_demo_id,
        claim_level=claim_level,
        experimental_tier=experimental_tier,
        formabench_scores=dict(formabench_scores or {}),
        summary=summary,
    )

    idx_path = Path(index_path)
    if idx_path.exists():
        existing = load_hub_index(idx_path)
        entries = [e for e in existing.entries if e.entry_id != entry_id]
        catalog_name = existing.catalog_name
    else:
        entries = []
        catalog_name = "FormaHub Federated Physics-AI Catalog"
    entries.append(new_entry)

    updated_index = FormaHubIndex(
        catalog_name=catalog_name,
        updated_utc=updated_utc,
        entries=tuple(entries),
    )
    save_hub_index(updated_index, idx_path)
    return new_entry


def render_formahub_explorer_html(
    index: FormaHubIndex,
    *,
    webgpu_base_url: str = "http://127.0.0.1:4173/",
) -> str:
    """Render static Swiss-metrology Public FormaHub Explorer with 1-click WebGPU cards."""
    cards: list[str] = []
    for entry in sorted(index.entries, key=lambda e: e.entry_id):
        scores = entry.formabench_scores or {}
        score_rows = "".join(
            f"<div class='axis'><span>{html.escape(k)}</span>"
            f"<div class='bar'><div style='width:{min(max(v * 100.0, 0.0), 100.0):.1f}%'></div></div>"
            f"<span class='num'>{v:.2f}</span></div>"
            for k, v in sorted(scores.items())
        )
        demo_href = (
            f"{webgpu_base_url}?model={html.escape(entry.webgpu_demo_id)}"
            if entry.webgpu_demo_id
            else webgpu_base_url
        )
        ds_text = ", ".join(entry.dataset_ids)
        cards.append(
            f"""<article class="card">
  <div class="card-top">
    <div>
      <h2>{html.escape(entry.title)}</h2>
      <div class="meta">{html.escape(entry.domain)} · v{html.escape(entry.version)} · {html.escape(entry.artifact_kind)}</div>
    </div>
    <span class="verdict">{html.escape(entry.claim_level)}</span>
  </div>
  <p class="desc">{html.escape(entry.summary)}</p>
  <div class="axes">{score_rows}</div>
  <div class="meta">Tier-A Datasets: {html.escape(ds_text)} | Experimental Tier: {html.escape(entry.experimental_tier)}</div>
  <div class="cmd">formamech hub pull {html.escape(entry.entry_id)} --verify</div>
  <div class="actions">
    <a class="btn" href="{demo_href}" target="_blank" rel="noopener">Try Live in WebGPU</a>
    <span class="sha num">SHA-256: {html.escape(entry.manifest_sha256[:16])}...</span>
  </div>
</article>"""
        )

    doc = index.document()
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{html.escape(index.catalog_name)} — FormaMech 2.0</title>
<style>
  :root {{ --bg:#f3f1ec; --surface:#ffffff; --recessed:#e8e5de; --ink:#14171d; --muted:#565d6a; --line:#d4d0c7; --accent:#1648c7; --ok:#0f6d43; --ok-bg:#e5f4ec; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:"Inter",system-ui,sans-serif; font-size:14px; line-height:1.5; }}
  .shell {{ max-width:1180px; margin:0 auto; padding:28px 24px 56px; }}
  header {{ border-bottom:1px solid var(--line); padding-bottom:18px; margin-bottom:24px; }}
  h1 {{ margin:0 0 6px; font-family:"Space Grotesk","Inter",sans-serif; font-size:24px; letter-spacing:-0.02em; }}
  h2 {{ margin:0; font-family:"Space Grotesk","Inter",sans-serif; font-size:16px; letter-spacing:-0.01em; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:16px; }}
  .card {{ background:var(--surface); border:1px solid var(--line); border-radius:4px; padding:18px; display:flex; flex-direction:column; gap:10px; }}
  .card-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }}
  .meta {{ font-size:13px; color:var(--muted); }}
  .desc {{ margin:0; color:var(--ink); }}
  .verdict {{ background:var(--ok-bg); color:var(--ok); padding:2px 8px; border-radius:3px; font-size:12px; font-weight:600; white-space:nowrap; }}
  .axes {{ display:flex; flex-direction:column; gap:5px; padding:8px 0; border-top:1px solid var(--line); border-bottom:1px solid var(--line); }}
  .axis {{ display:grid; grid-template-columns:120px 1fr 40px; align-items:center; gap:8px; font-size:13px; }}
  .bar {{ height:6px; background:var(--recessed); border-radius:3px; overflow:hidden; }}
  .bar > div {{ height:100%; background:var(--accent); }}
  .num {{ font-variant-numeric:tabular-nums; text-align:right; }}
  .cmd {{ background:var(--recessed); padding:7px 10px; border-radius:3px; font-size:13px; color:var(--ink); overflow-x:auto; }}
  .actions {{ display:flex; justify-content:space-between; align-items:center; margin-top:auto; padding-top:4px; }}
  .btn {{ display:inline-block; background:var(--accent); color:#fff; text-decoration:none; padding:8px 14px; border-radius:4px; font-weight:600; font-size:13px; }}
  .sha {{ font-size:12px; color:var(--muted); }}
  footer {{ margin-top:24px; font-size:13px; color:var(--muted); font-variant-numeric:tabular-nums; }}
</style>
</head>
<body>
<div class="shell">
  <header>
    <h1>{html.escape(index.catalog_name)}</h1>
    <p class="meta">Zero-server federated .fmb v2.0 catalog · Verified RFC 8785 digests · Tier-A commercial-clean datasets · 6-axis FormaBench scores.</p>
  </header>
  <section class="grid">
    {"".join(cards)}
  </section>
  <footer>Index SHA-256: {html.escape(str(doc["index_sha256"]))} · Entries: {len(index.entries)} · Updated: {html.escape(index.updated_utc)}</footer>
</div>
</body>
</html>
"""


__all__ = (
    "FORMAHUB_INDEX_SCHEMA",
    "FORMAHUB_VERIFY_SCHEMA",
    "FormaHubEntry",
    "FormaHubIndex",
    "FormaHubVerificationReport",
    "check_datasets_tier_a_clean",
    "load_hub_index",
    "publish_fmb_to_hub_index",
    "render_formahub_explorer_html",
    "save_hub_index",
    "search_hub_index",
    "verify_hub_entry_artifact",
)
