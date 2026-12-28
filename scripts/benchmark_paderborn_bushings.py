"""Calibrate-and-hold-out check of the bushing twin on every Paderborn specimen and direction.

Runs the bushing workflow on the bundled table (a few seconds) and writes the results section of
``docs/elastomer-bushing.md`` from them: the errors per specimen and direction, the counts the
text quotes, and the comparison with plain interpolation of the calibration runs.

``python scripts/benchmark_paderborn_bushings.py`` prints the section, ``--write`` rewrites it in
the guide and ``--check`` exits 1 when the guide differs from the results (used by
``tests/elastomer/test_bushing_benchmark_doc.py``). ``--split`` prints the table of one split.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.datasets import paderborn_bushings as pb
from piginot.elastomer.flagship import FlagshipOptions, run_bushing_flagship

ROOT = Path(__file__).resolve().parents[1]
GUIDE = "docs/elastomer-bushing.md"
BEGIN = "<!-- benchmark:begin, written by scripts/benchmark_paderborn_bushings.py -->"
END = "<!-- benchmark:end -->"
BUSHINGS = ("bush1", "bush2", "bush3", "bush4")
INTERLEAVED = (
    ("amplitude-interleaved", "Three amplitudes"),
    ("frequency-interleaved", "Every third frequency"),
)
METHODS = (
    ("physics_only", "Physics part alone"),
    ("hybrid", "Twin (hybrid)"),
    ("interpolation", "Interpolation"),
)

# (bushing, specimen or direction, workflow result)
Runs = list[tuple[str, str, Mapping[str, Any]]]


def run_sets(doc: Mapping[str, Any], split: str) -> Runs:
    """One run per specimen and direction; per bushing and direction for the specimen split."""
    options = FlagshipOptions(split=split)
    out: Runs = []
    for bushing in BUSHINGS:
        names = pb.specimens(doc, bushing)
        if split == "specimen":
            points = pb.characteristic_points(doc, bushing, names)
            for direction in sorted({p.direction for p in points}):
                group = [p for p in points if p.direction == direction]
                result = run_bushing_flagship(group, options=options)
                out.append((bushing, direction, result))
        else:
            for specimen in names:
                points = pb.characteristic_points(doc, bushing, [specimen])
                result = run_bushing_flagship(points, options=options)
                out.append((bushing, specimen, result))
    return out


def set_table(runs: Runs) -> list[str]:
    lines = [
        "| Bushing | Specimen | Stiffness max (%) | Loss factor max (%) | Loss factor runs "
        "within 10 % | Physics only: stiffness max (%) | loss factor max (%) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for bushing, specimen, result in runs:
        h, p = result["held_out"]["hybrid"], result["held_out"]["physics_only"]
        lines.append(
            f"| {bushing} | {specimen} | {100 * h['stiffness_error_max_rel']:.1f} | "
            f"{100 * h['loss_factor_error_max_rel']:.1f} | "
            f"{100 * h['share_within_loss_factor_target']:.0f} % | "
            f"{100 * p['stiffness_error_max_rel']:.1f} | "
            f"{100 * p['loss_factor_error_max_rel']:.1f} |"
        )
    return lines


def _held(runs: Runs, method: str) -> list[Mapping[str, Any]]:
    return [result["held_out"][method] for _, _, result in runs]


def _missed_loss_frequencies(runs: Runs) -> list[float]:
    return [
        row["frequency_nominal_hz"]
        for _, _, result in runs
        for row in result["points"]
        if row["set"] == "held-out"
        and abs(row["predicted_loss_factor"] / row["measured_loss_factor"] - 1.0)
        > result["targets"]["loss_factor_rel"]
    ]


def loss_factor_finding(amplitude: Runs) -> str:
    n = len(amplitude)
    hybrid = _held(amplitude, "hybrid")
    sets = sum(h["meets_loss_factor_target_everywhere"] for h in hybrid)
    if sets == n:
        return (
            f"- **The loss factor meets 10 % on every held-out run of all {n} sets.**"
        )
    shares = [
        h["share_within_loss_factor_target"]
        for h in hybrid
        if not h["meets_loss_factor_target_everywhere"]
    ]
    missed = _missed_loss_frequencies(amplitude)
    worst = sorted(
        amplitude,
        key=lambda run: -run[2]["held_out"]["hybrid"]["loss_factor_error_max_rel"],
    )[:2]
    worst_max = worst[0][2]["held_out"]["hybrid"]["loss_factor_error_max_rel"]
    return (
        f"- **The loss factor meets 10 % on every held-out run in {sets} of the {n} sets**, "
        f"and on {100 * min(shares):.0f} to {100 * max(shares):.0f} % of the\n  runs in the "
        f"others. {sum(f >= 80.0 for f in missed)} of the {len(missed)} missed runs are at "
        "80 Hz or above, where the measured loss\n  factor of some specimens bends away from "
        f"its trend ({worst[0][0]} {worst[0][1]} and {worst[1][0]} {worst[1][1]}, up to "
        f"{100 * worst_max:.0f} %); the twin follows\n  the trend. Whether that is the rubber "
        "or the rig is not something this data can decide."
    )


def findings(amplitude: Runs, frequency: Runs, specimen: Runs) -> list[str]:
    n = len(amplitude)
    hybrid = _held(amplitude, "hybrid")
    k_sets = sum(h["meets_stiffness_target_everywhere"] for h in hybrid)
    k_max = max(h["stiffness_error_max_rel"] for h in hybrid)
    physics_misses = sum(
        not p["meets_stiffness_target_everywhere"]
        for p in _held(amplitude, "physics_only")
    )
    f_max = max(h["stiffness_error_max_rel"] for h in _held(frequency, "hybrid"))
    siblings = _held(specimen, "hybrid")
    s_k = [s["stiffness_error_max_rel"] for s in siblings]
    s_l = [s["loss_factor_error_max_rel"] for s in siblings]
    outside = sum(result["held_out"]["n_extrapolated"] for _, _, result in specimen)
    every = f"all {n}" if k_sets == n else f"{k_sets} of the {n}"
    return [
        f"- **Dynamic stiffness meets the 5 % target on every held-out run of {every} specimen "
        f"and direction\n  sets** (largest error {100 * k_max:.1f} %). A test keeps it that way.",
        loss_factor_finding(amplitude),
        "- The data correction improves on the physics part, which alone misses the stiffness "
        f"target in {physics_misses} of\n  the {n} sets.",
        "- The frequency-interleaved split gives the same picture (stiffness within "
        f"{100 * f_max:.1f} % everywhere).",
        "- **Specimen to specimen is outside the targets.** Calibrated on one specimen and "
        "checked on its\n  siblings, the stiffness error reaches "
        f"{100 * min(s_k):.0f} to {100 * max(s_k):.0f} % and the loss factor error "
        f"{100 * min(s_l):.0f} to {100 * max(s_l):.0f} %: two\n  nominally identical bushings "
        "differ by more than the targets. A twin is a twin of the part it was\n  calibrated "
        f"on. ({outside} sibling runs fall outside the calibrated range and get the physics "
        "part alone.)",
    ]


def baseline(interleaved: Mapping[str, Runs]) -> list[str]:
    lines = [
        "| Held out | Method | Runs meeting both targets | Mean stiffness error (%) | Mean "
        "loss factor error (%) |",
        "| --- | --- | --- | --- | --- |",
    ]
    ahead: list[str] = []
    for split, label in INTERLEAVED:
        runs = interleaved[split]
        total = sum(h["n"] for h in _held(runs, "hybrid"))
        within: dict[str, int] = {}
        for method, name in METHODS:
            metrics = _held(runs, method)
            answered = sum(m["n"] for m in metrics)
            within[method] = sum(m["n_within_both_targets"] for m in metrics)
            mean_k, mean_l = (
                sum(m[key] * m["n"] for m in metrics) / answered
                for key in (
                    "stiffness_error_mean_rel",
                    "loss_factor_error_mean_rel",
                )
            )
            lines.append(
                f"| {label} | {name} | {within[method]} of {total} | "
                f"{100 * mean_k:.2f} | {100 * mean_l:.2f} |"
            )
        if within["interpolation"] > within["hybrid"]:
            ahead.append(label.lower())
    if len(ahead) == len(INTERLEAVED):
        verdict = (
            "**Plain interpolation meets both targets on more held-out runs than the twin, on "
            "both splits.** If\nyou only need stiffness and loss factor between the settings "
            "of a full test grid, interpolate. The twin\nis what the workflow builds its "
            "hysteresis loops and solver material card on."
        )
    elif ahead:
        verdict = (
            "**Plain interpolation meets both targets on more held-out runs than the twin when "
            f"{ahead[0]} are held\nout, not on the other split.**"
        )
    else:
        verdict = (
            "**The twin meets both targets on at least as many held-out runs as plain "
            "interpolation, on both\nsplits.**"
        )
    return [*lines, "", verdict]


def results_section() -> str:
    doc = pb.load_bundled_characteristics()
    interleaved = {split: run_sets(doc, split) for split, _ in INTERLEAVED}
    amplitude = interleaved["amplitude-interleaved"]
    return "\n".join(
        [
            *set_table(amplitude),
            "",
            "What this shows:",
            "",
            *findings(
                amplitude,
                interleaved["frequency-interleaved"],
                run_sets(doc, "specimen"),
            ),
            "",
            "### Against plain interpolation",
            "",
            "The baseline draws a straight line between the two calibration runs next to each "
            "held-out run, along the\namplitude or frequency that was held out. It has no model "
            "and answers nothing outside the tested settings.",
            "",
            *baseline(interleaved),
        ]
    )


def rewrite(text: str, section: str) -> str:
    """``text`` with the generated block between the markers replaced by ``section``."""
    head, begin, rest = text.partition(BEGIN)
    _, end, tail = rest.partition(END)
    if not (begin and end):
        raise ValueError(f"{GUIDE} lacks the benchmark markers")
    return f"{head}{BEGIN}\n\n{section}\n\n{END}{tail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="rewrite the guide")
    mode.add_argument(
        "--check", action="store_true", help="exit 1 if the guide is stale"
    )
    mode.add_argument("--split", choices=[split for split, _ in INTERLEAVED])
    args = parser.parse_args(argv)
    if args.split:
        doc = pb.load_bundled_characteristics()
        print("\n".join(set_table(run_sets(doc, args.split))))
        return 0
    section = results_section()
    if not (args.write or args.check):
        print(section)
        return 0
    path = ROOT / GUIDE
    old = path.read_text(encoding="utf-8")
    new = rewrite(old, section)
    if args.check:
        if old != new:
            print(f"stale: {GUIDE}")
        return int(old != new)
    path.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
