"""Study 7 — Frozen-Policy 3-Channel Active Digital Twin Benchmark & SUM4Re Study.

Supports two modes:

1. ``--mode synthetic`` (default): runs the fast built-in 3D steel beam
   3-channel active twin benchmark (zero downloads).
2. ``--mode sum4re``: downloads/loads the CC-BY-4.0 SUM4Re FOS steel beam
   workbook (Zenodo doi:10.5281/zenodo.22686007), calibrates the linear twin on
   each split's training test (``TEST1`` retrospective; ``TEST2`` and ``TEST3``
   clean frozen splits), and evaluates leave-one-channel-out active measurement
   planning on the held-out test sheets.

All outputs are numerical verification or retrospective evaluation analyses only
(ASME V&V 10 epistemic tier ``"UNVALIDATED"``).

Note on ``sensor_position_provenance``: ``CHANNEL_X_MM`` reuses Study 3's
``TEST1``-calibrated fiber x-coordinates (``study3_digital_twin_3d.py``), so
``test2`` and ``test3`` splits isolate ``between_test_scale`` and influence
calibration from ``TEST1`` while sharing those geometric channel coordinates.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from piginot.benchmarks.active_twin_benchmark import (  # noqa: E402
    ActiveTwinBenchmarkReport,
    ActiveTwinMoment,
    evaluate_active_twin_policies,
    run_builtin_active_twin_benchmark,
    verify_active_twin_benchmark_report,
)
from piginot.identify.contracts import (  # noqa: E402
    SensorObservation,
    SensorReading,
)
from piginot.identify.experiment_planner import (  # noqa: E402
    ExperimentPolicy,
    TwinDecisionRequirement,
)
from piginot.identify.response import (  # noqa: E402
    LinearPartModel,
    LoadColumn,
    von_mises_from_voigt,
)
from piginot.identify.sensor_twin import (  # noqa: E402
    Hypothesis,
    KnownLoadCase,
    calibrate,
    calibrated_settings,
    combined_response,
)
from piginot.identify.sensors import second_difference_sigma  # noqa: E402

CHANNELS: tuple[str, ...] = ("CH4", "CH5", "CH7", "CH8")
# Reused from Study 3's TEST1-calibrated fiber x-coordinates (study3_digital_twin_3d.py);
# test2/test3 splits therefore isolate between_test_scale / influence calibration from
# TEST1 while sharing these geometric channel coordinates.
CHANNEL_X_MM: tuple[float, ...] = (490.0, 1440.0, 2620.0, 3830.0)
SENSOR_POSITION_PROVENANCE: str = (
    "CHANNEL_X_MM = (490.0, 1440.0, 2620.0, 3830.0) reuses Study 3's "
    "TEST1-calibrated lower-flange fiber x-coordinates (study3_digital_twin_3d.py). "
    "Accordingly, test2 and test3 splits (retrospective=False) isolate "
    "between_test_scale and influence calibration from TEST1 while sharing those "
    "geometric channel coordinates."
)
CHANNEL_LENGTH_MM: float = 420.0
ALL_SPLITS: dict[str, tuple[tuple[str, ...], bool]] = {
    "test1": (("TEST2", "TEST3"), True),
    "test2": (("TEST1", "TEST3"), False),
    "test3": (("TEST1", "TEST2"), False),
}


def _moments_indices(
    loads_kn: np.ndarray[Any, Any], count: int
) -> np.ndarray[Any, Any]:
    """Select ``count`` loaded frames (> 3 kN total) evenly across one sheet."""
    loaded = np.nonzero(loads_kn.sum(axis=1) > 3.0)[0]
    if loaded.size == 0:
        return np.array([], dtype=np.int64)
    if count >= loaded.size:
        return np.asarray(loaded, dtype=np.int64)
    return np.asarray(
        loaded[np.linspace(0, len(loaded) - 1, count).round().astype(int)],
        dtype=np.int64,
    )


def _channel_sigmas(strain: np.ndarray[Any, Any]) -> list[float]:
    return [
        max(second_difference_sigma(list(strain[:, j])) or 0.0, 0.2) * 1.0e-6
        for j in range(4)
    ]


def _make_readings(
    strain_row: np.ndarray[Any, Any],
    sigmas: Sequence[float],
) -> list[SensorReading]:
    return [
        SensorReading(
            sensor_id=CHANNELS[j],
            kind="strain",
            position_mm=(CHANNEL_X_MM[j], 0.0, 0.0),
            direction=(1.0, 0.0, 0.0),
            value=float(strain_row[j]) * 1.0e-6,
            sigma=float(sigmas[j]),
            gage_length_mm=CHANNEL_LENGTH_MM,
        )
        for j in range(4)
    ]


def _build_hypotheses(
    models: Sequence[LinearPartModel],
    pads: Sequence[str],
    *,
    include_force: bool,
    max_faces: int = 2,
) -> tuple[Hypothesis, ...]:
    modes = ("pressure", "force") if include_force else ("pressure",)
    out: list[Hypothesis] = []
    for s_idx, model in enumerate(models):
        for size in range(1, min(max_faces, len(pads)) + 1):
            for subset in itertools.combinations(pads, size):
                for how in modes:
                    out.append(
                        Hypothesis(
                            hypothesis_id=f"H{len(out) + 1:02d}",
                            support_index=s_idx,
                            clamped_faces=model.clamped_faces,
                            load_faces=tuple(subset),
                            parametrization=how,
                        )
                    )
    return tuple(out)


def _aggregate_reports(
    reports: Sequence[ActiveTwinBenchmarkReport],
) -> dict[str, Any]:
    if not reports:
        return {}
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for rep in reports:
        for p in rep.policies:
            by_policy.setdefault(p.policy_name, []).append(p.document())
    agg: dict[str, Any] = {}
    for name, items in by_policy.items():
        n_tot = sum(int(i["moments"]) for i in items)
        wrong = sum(int(i["wrong_decisions"]) for i in items)
        fp = sum(int(i["false_passes"]) for i in items)
        ff = sum(int(i["false_fails"]) for i in items)
        unres = sum(int(i["unresolved"]) for i in items)
        ok_cnt = sum(int(i["resolved_correct"]) for i in items)
        cost_tot = sum(float(i["total_measurement_cost"]) for i in items)
        risk_sum = sum(float(i["mean_bayes_risk"]) * int(i["moments"]) for i in items)
        actions: dict[str, int] = {}
        for item in items:
            for act, cnt in item["action_counts"].items():
                actions[act] = actions.get(act, 0) + int(cnt)
        agg[name] = {
            "moments": n_tot,
            "wrong_decisions": wrong,
            "wrong_decision_rate": wrong / n_tot if n_tot else 0.0,
            "false_passes": fp,
            "false_pass_rate": fp / n_tot if n_tot else 0.0,
            "false_fails": ff,
            "false_fail_rate": ff / n_tot if n_tot else 0.0,
            "unresolved": unres,
            "unresolved_rate": unres / n_tot if n_tot else 0.0,
            "resolved_correct": ok_cnt,
            "resolved_correct_rate": ok_cnt / n_tot if n_tot else 0.0,
            "total_measurement_cost": cost_tot,
            "mean_measurement_cost": cost_tot / n_tot if n_tot else 0.0,
            "mean_bayes_risk": risk_sum / n_tot if n_tot else 0.0,
            "action_counts": actions,
        }
    return agg


def _run_synthetic(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    policy = ExperimentPolicy(
        mode="decision_voi",
        false_pass_cost=30.0,
        false_fail_cost=10.0,
        unresolved_cost=4.0,
        mc_outer_samples=64,
        stress_draws_per_hypothesis=256,
        seed=int(args.seed),
    )
    report = run_builtin_active_twin_benchmark(
        moments=int(args.moments),
        fourth_channel_cost=float(args.fourth_channel_cost),
        support_inspection_cost=float(args.support_inspection_cost),
        policy=policy,
        seed=int(args.seed),
    )
    doc = report.document()
    ok, errors = verify_active_twin_benchmark_report(doc)
    if not ok:
        raise RuntimeError(f"synthetic benchmark receipt invalid: {errors}")
    return {
        "mode": "synthetic",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "verified": ok,
        "report": doc,
    }


def _run_sum4re(args: argparse.Namespace) -> dict[str, Any]:
    import study3_digital_twin_3d as s3

    from piginot.cad.importing_3d import import_cad_3d
    from piginot.geometry.mesh3d import CellType3D

    t0 = time.perf_counter()
    if not s3.DATASET_XLSX.is_file():
        from fetch_open_source_3d_datasets import fetch_sum4re

        fetch_sum4re()
    dataset_sha = hashlib.sha256(s3.DATASET_XLSX.read_bytes()).hexdigest()
    data = s3.load_sum4re_excel(s3.DATASET_XLSX)

    work_dir = (
        Path(__file__).resolve().parents[2]
        / ".formamech-runs"
        / "study7_active_twin_sum4re"
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    step_path = work_dir / "beam.step"
    if not step_path.is_file():
        s3.build_sum4re_step(step_path)
    imported = import_cad_3d(
        step_path,
        mesh_size_mm=float(args.mesh_size_mm),
        element_type=CellType3D.TET10,
    )
    mesh = imported.mesh
    roles = s3.identify_beam_faces(mesh)
    foot = roles["left_base"]
    pin = roles["right_pin"][0]
    wings = roles["right_prop"]
    pads = (roles["c1_pad"][0], roles["c2_pad"][0], roles["c3_pad"][0])

    without_prop = (*foot, f"{pin}:yz")
    with_prop = (*foot, f"{pin}:yz", *(f"{w}:z" for w in wings))
    m_sin = LinearPartModel(mesh, s3.E_STEEL_MPA, s3.NU_STEEL, without_prop)
    m_con = LinearPartModel(mesh, s3.E_STEEL_MPA, s3.NU_STEEL, with_prop)
    models = (m_sin, m_con)
    pressure_cols = tuple(LoadColumn(p, "pressure") for p in pads)
    hypotheses = _build_hypotheses(models, pads, include_force=bool(args.include_force))

    sigmas_by_sheet = {name: _channel_sigmas(arr[:, 3:]) for name, arr in data.items()}

    split_names = list(ALL_SPLITS.keys()) if args.splits == "all" else [args.splits]
    holdouts = (
        list(CHANNELS) if args.holdout_channel == "all" else [args.holdout_channel]
    )

    allowable_mpa = float(args.allowable_von_mises_mpa)
    stress_limit_mpa = float(args.stress_limit_mpa)
    safety_factor_target = allowable_mpa / stress_limit_mpa
    requirement = TwinDecisionRequirement(
        allowable_von_mises_mpa=allowable_mpa,
        safety_factor_target=safety_factor_target,
    )
    policy = ExperimentPolicy(
        mode="decision_voi",
        false_pass_cost=30.0,
        false_fail_cost=10.0,
        unresolved_cost=4.0,
        mc_outer_samples=48,
        stress_draws_per_hypothesis=96,
        seed=int(args.seed),
    )

    split_results: dict[str, Any] = {}
    all_reports: list[ActiveTwinBenchmarkReport] = []

    for split_name in split_names:
        eval_tests, retrospective = ALL_SPLITS[split_name]
        train_tag = split_name.upper()
        cal_cases: list[KnownLoadCase] = []
        for prop_flag, prefix in ((False, "SIN PUNTALES"), (True, "CON PUNTALES")):
            sheet_name = f"{prefix} {train_tag}"
            arr = data[sheet_name]
            sigs = sigmas_by_sheet[sheet_name]
            model = m_con if prop_flag else m_sin
            for row in _moments_indices(arr[:, :3], int(args.calibration_frames)):
                readings = _make_readings(arr[int(row), 3:], sigs)
                amps = tuple(
                    max(float(f), 0.0) * 1000.0 / s3.PAD_AREA_MM2
                    for f in arr[int(row), :3]
                )
                cal_cases.append(
                    KnownLoadCase(
                        observation=SensorObservation(readings=tuple(readings)),
                        model=model,
                        columns=pressure_cols,
                        amplitudes=amps,
                        test=train_tag,
                    )
                )
        cal_doc = calibrate(cal_cases)
        settings = calibrated_settings(cal_doc, draws=64, seed=int(args.seed))

        per_channel: dict[str, Any] = {}
        split_reports: list[ActiveTwinBenchmarkReport] = []
        for holdout_ch in holdouts:
            ch_idx = CHANNELS.index(holdout_ch)
            moments: list[ActiveTwinMoment] = []
            for eval_test in eval_tests:
                for prop_flag, prefix in (
                    (False, "SIN PUNTALES"),
                    (True, "CON PUNTALES"),
                ):
                    sheet_name = f"{prefix} {eval_test}"
                    arr = data[sheet_name]
                    sigs = sigmas_by_sheet[sheet_name]
                    s_idx = 1 if prop_flag else 0
                    model = models[s_idx]
                    for row in _moments_indices(arr[:, :3], int(args.blind_frames)):
                        r_idx = int(row)
                        readings = _make_readings(arr[r_idx, 3:], sigs)
                        init_r = tuple(r for j, r in enumerate(readings) if j != ch_idx)
                        fourth_r = readings[ch_idx]
                        amps = [
                            max(float(f), 0.0) * 1000.0 / s3.PAD_AREA_MM2
                            for f in arr[r_idx, :3]
                        ]
                        u_true, s_true = combined_response(model, pressure_cols, amps)
                        peak_vm = float(np.max(von_mises_from_voigt(s_true)))
                        max_disp = (
                            float(np.max(np.linalg.norm(u_true.reshape(-1, 3), axis=1)))
                            * settings.response_scale
                        )
                        mid = f"{split_name}_{eval_test}_{'con' if prop_flag else 'sin'}_r{r_idx}"
                        moments.append(
                            ActiveTwinMoment(
                                moment_id=mid,
                                initial_obs=SensorObservation(
                                    readings=init_r,
                                    source={"sheet": sheet_name, "row": r_idx},
                                ),
                                fourth_channel_reading=fourth_r,
                                true_support_index=s_idx,
                                true_peak_von_mises_mpa=peak_vm,
                                true_max_displacement_mm=max_disp,
                                holdout_channel_id=holdout_ch,
                            )
                        )
            report = evaluate_active_twin_policies(
                models,
                hypotheses,
                moments,
                requirement=requirement,
                policy=policy,
                fourth_channel_cost=float(args.fourth_channel_cost),
                support_inspection_cost=float(args.support_inspection_cost),
                settings=settings,
                dataset_label="sum4re-fos-steel-beam",
                split_label=f"{split_name}_holdout_{holdout_ch}",
                retrospective=retrospective,
            )
            doc = report.document()
            ok, errors = verify_active_twin_benchmark_report(doc)
            if not ok:
                raise RuntimeError(
                    f"SUM4Re report invalid for {split_name}/{holdout_ch}: {errors}"
                )
            per_channel[holdout_ch] = doc
            split_reports.append(report)
            all_reports.append(report)

        split_results[split_name] = {
            "retrospective": retrospective,
            "calibration_response_scale": cal_doc["response_scale"],
            "calibration_model_error_fraction": cal_doc["model_error_fraction"],
            "aggregate": _aggregate_reports(split_reports),
            "by_holdout_channel": per_channel,
        }

    return {
        "mode": "sum4re",
        "dataset": "SUM4Re FOS steel beam, doi:10.5281/zenodo.22686007, CC-BY-4.0",
        "dataset_sha256": dataset_sha,
        "sensor_position_provenance": SENSOR_POSITION_PROVENANCE,
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "mesh_size_mm": float(args.mesh_size_mm),
        "include_force": bool(args.include_force),
        "aggregate": _aggregate_reports(all_reports),
        "splits": split_results,
    }


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if int(args.calibration_frames) <= 0:
        parser.error("--calibration-frames must be strictly positive")
    if int(args.blind_frames) <= 0:
        parser.error("--blind-frames must be strictly positive")
    stress_limit = float(args.stress_limit_mpa)
    allowable = float(args.allowable_von_mises_mpa)
    if not (math.isfinite(stress_limit) and stress_limit > 0.0):
        parser.error("--stress-limit-mpa must be finite and strictly positive")
    if not (math.isfinite(allowable) and allowable > 0.0):
        parser.error("--allowable-von-mises-mpa must be finite and strictly positive")
    if allowable < stress_limit:
        parser.error(
            "--allowable-von-mises-mpa must be >= --stress-limit-mpa so "
            "safety_factor_target >= 1.0"
        )


def _write_json_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("synthetic", "sum4re"), default="synthetic")
    parser.add_argument(
        "--holdout-channel",
        choices=("all", *CHANNELS),
        default="all",
    )
    parser.add_argument(
        "--splits",
        choices=("all", "test1", "test2", "test3"),
        default="all",
    )
    parser.add_argument(
        "--include-force",
        action="store_true",
        default=False,
        help="Include 3-component force hypotheses alongside pressure hypotheses.",
    )
    parser.add_argument("--stress-limit-mpa", type=float, default=275.0 / 1.5)
    parser.add_argument(
        "--allowable-von-mises-mpa",
        type=float,
        default=275.0,
        help=(
            "Material yield threshold (MPa) decoupled from --stress-limit-mpa; "
            "safety_factor_target = allowable_von_mises_mpa / stress_limit_mpa."
        ),
    )
    parser.add_argument("--fourth-channel-cost", type=float, default=1.0)
    parser.add_argument("--support-inspection-cost", type=float, default=1.0)
    parser.add_argument("--calibration-frames", type=int, default=60)
    parser.add_argument("--blind-frames", type=int, default=15)
    parser.add_argument("--mesh-size-mm", type=float, default=64.0)
    parser.add_argument("--moments", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _validate_args(args, parser)
    payload = _run_synthetic(args) if args.mode == "synthetic" else _run_sum4re(args)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        _write_json_atomic(args.output, text)
    if args.mode == "synthetic":
        summary = {
            "mode": payload["mode"],
            "elapsed_s": payload["elapsed_s"],
            "verified": payload["verified"],
            "moments": payload["report"]["moments"],
            "policy_sha256": payload["report"]["policy_sha256"],
            "policies": payload["report"]["policies"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    else:
        summary = {
            "mode": payload["mode"],
            "elapsed_s": payload["elapsed_s"],
            "dataset_sha256": payload["dataset_sha256"],
            "sensor_position_provenance": payload["sensor_position_provenance"],
            "aggregate": payload["aggregate"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
