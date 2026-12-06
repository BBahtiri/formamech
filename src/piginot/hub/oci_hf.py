"""Zero-server OCI / Hugging Face / local-mirror `.fmb` puller for FormaHub (W3.3)."""

from __future__ import annotations

import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from piginot.hub.registry import (
    FormaHubEntry,
    FormaHubIndex,
    FormaHubVerificationReport,
    verify_hub_entry_artifact,
)


@dataclass(frozen=True, slots=True)
class PullResult:
    """Verified pull result for a federated FormaHub `.fmb` entry."""

    entry: FormaHubEntry
    local_path: Path
    source_uri: str
    verification: FormaHubVerificationReport


def pull_hub_entry(
    index: FormaHubIndex,
    entry_id: str,
    cache_dir: Path | str,
    *,
    allow_network: bool = False,
) -> PullResult:
    """Resolve, fetch, and cryptographically verify a `.fmb` entry from ``index``.

    Prefers verified ``local_mirror_path`` when present; falls back to ``hf_url``
    when ``allow_network=True``. Always refuses tampered or mismatched digests
    before returning.
    """
    matches = [e for e in index.entries if e.entry_id == entry_id]
    if not matches:
        raise KeyError(f"FormaHub entry {entry_id!r} not found in catalog")
    entry = matches[0]

    dest_dir = Path(cache_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{entry.entry_id}_v{entry.version}.fmb"

    source_uri = ""
    if entry.local_mirror_path is not None and Path(entry.local_mirror_path).exists():
        src = Path(entry.local_mirror_path)
        shutil.copy2(src, dest_path)
        source_uri = f"file://{src.resolve().as_posix()}"
    elif allow_network and entry.hf_url:
        if not entry.hf_url.startswith("https://"):
            raise ValueError(f"Refusing non-HTTPS remote URL: {entry.hf_url!r}")
        with urllib.request.urlopen(entry.hf_url, timeout=30) as resp:  # noqa: S310
            dest_path.write_bytes(resp.read())
        source_uri = entry.hf_url
    else:
        raise FileNotFoundError(
            f"No accessible mirror for {entry_id!r} (local_mirror_path missing and allow_network={allow_network})"
        )

    report = verify_hub_entry_artifact(entry, dest_path)
    if not report.passed:
        dest_path.unlink(missing_ok=True)
        raise ValueError(
            f"FormaHub pull refused fail-closed for {entry_id!r}: {report.errors}"
        )

    return PullResult(
        entry=entry,
        local_path=dest_path,
        source_uri=source_uri,
        verification=report,
    )


__all__ = ("PullResult", "pull_hub_entry")
