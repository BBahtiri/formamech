"""Tests for W3.3 Federated FormaHub registry, OCI/HF pull, Tier-A hygiene, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piginot.bundle import FmbArtifactKind, write_fmb_archive
from piginot.cli import main as cli_main
from piginot.hub import (
    load_hub_index,
    publish_fmb_to_hub_index,
    pull_hub_entry,
    render_formahub_explorer_html,
    search_hub_index,
    verify_hub_entry_artifact,
)


def test_formahub_publish_search_pull_verify_and_refusals(tmp_path: Path) -> None:
    fmb_path = tmp_path / "lug_v2.0.0.fmb"
    write_fmb_archive(
        fmb_path,
        {"weights/operator.bin": b"formahub-demo-weights"},
        name="lug-demo",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T00:00:00Z",
    )
    index_path = tmp_path / "formahub-index.json"

    # 1. Refuses non-Tier-A (ShareAlike / Non-Commercial) dataset publication fail-closed!
    with pytest.raises(ValueError, match="non-Tier-A"):
        publish_fmb_to_hub_index(
            fmb_path,
            index_path,
            entry_id="bad-buckling-weights",
            title="Should Fail",
            domain="buckling",
            dataset_ids=("mechanical-mnist-buckling",),
        )

    # 2. Tier-A publication succeeds cleanly
    entry = publish_fmb_to_hub_index(
        fmb_path,
        index_path,
        entry_id="lug-3d-ti64",
        title="3D Ti-6Al-4V Mounting Lug Twin",
        domain="3d-structural-brackets",
        dataset_ids=("deepjeb", "nist-ambench"),
        webgpu_demo_id="mounting-lug-3d",
        formabench_scores={"accuracy": 0.96, "calibration": 0.98, "admissibility": 1.0},
        summary="Certified 3D nonlinear lug operator with NFCP bounds.",
    )
    assert entry.entry_id == "lug-3d-ti64"

    # 3. Search + Pull + Cryptographic Verify round-trip
    idx = load_hub_index(index_path)
    hits = search_hub_index(idx, query="mounting")
    assert len(hits) == 1 and hits[0].entry_id == "lug-3d-ti64"

    pulled = pull_hub_entry(idx, "lug-3d-ti64", tmp_path / "cache")
    assert pulled.verification.passed is True
    assert pulled.local_path.exists()

    # 4. 1-byte tamper in pulled artifact is rejected fail-closed
    tampered = tmp_path / "tampered.fmb"
    raw = bytearray(fmb_path.read_bytes())
    raw[-1] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    rep_bad = verify_hub_entry_artifact(entry, tampered)
    assert rep_bad.passed is False
    assert rep_bad.archive_sha256_match is False

    # 5. Explorer HTML contains 1-click WebGPU link and entry title
    html_out = render_formahub_explorer_html(idx)
    assert "Try Live in WebGPU" in html_out
    assert "3D Ti-6Al-4V Mounting Lug Twin" in html_out


def test_formahub_cli_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fmb_path = tmp_path / "sbr_v2.0.0.fmb"
    write_fmb_archive(
        fmb_path,
        {"weights/pann.bin": b"sbr-rubber-weights"},
        name="sbr-rubber",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.MATERIAL_PANN,
        created_utc="2026-12-06T00:00:00Z",
    )
    index_path = tmp_path / "hub_index.json"

    rc_pub = cli_main(
        [
            "hub",
            "publish",
            str(fmb_path),
            "--index",
            str(index_path),
            "--entry-id",
            "sbr-6hole",
            "--title",
            "6-Hole SBR Rubber Twin",
            "--domain",
            "elastomer",
            "--datasets",
            "cnrs-sbr-6hole-dic",
        ]
    )
    assert rc_pub == 0
    pub_doc = json.loads(capsys.readouterr().out)
    assert pub_doc["published"] is True

    rc_search = cli_main(
        ["hub", "search", "--index", str(index_path), "--query", "sbr"]
    )
    assert rc_search == 0
    search_doc = json.loads(capsys.readouterr().out)
    assert search_doc["count"] == 1

    rc_verify = cli_main(
        ["hub", "verify", "sbr-6hole", str(fmb_path), "--index", str(index_path)]
    )
    assert rc_verify == 0
    ver_doc = json.loads(capsys.readouterr().out)
    assert ver_doc["passed"] is True
