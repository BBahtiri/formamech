"""Calibrate-and-hold-out check of the bushing twin on every Paderborn specimen and direction.

Prints one Markdown table row per specimen: the largest held-out errors of the twin (physics plus
bounded correction) and of the physics part alone, for the amplitude- and frequency-interleaved
splits. Runs on the bundled table in a few seconds; ``docs/elastomer-bushing.md`` quotes it.
"""

from __future__ import annotations

import argparse

from piginot.datasets import paderborn_bushings as pb
from piginot.elastomer.flagship import FlagshipOptions, run_bushing_flagship


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=("amplitude-interleaved", "frequency-interleaved"),
        default="amplitude-interleaved",
    )
    args = parser.parse_args()
    doc = pb.load_bundled_characteristics()
    print(
        "| Bushing | Specimen | Stiffness max (%) | Loss factor max (%) | Loss factor runs "
        "within 10 % | Physics only: stiffness max (%) | loss factor max (%) |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for bushing in ("bush1", "bush2", "bush3", "bush4"):
        for specimen in pb.specimens(doc, bushing):
            points = pb.characteristic_points(doc, bushing, [specimen])
            res = run_bushing_flagship(
                points, options=FlagshipOptions(split=args.split)
            )
            h, p = res["held_out"]["hybrid"], res["held_out"]["physics_only"]
            print(
                f"| {bushing} | {specimen} | {100 * h['stiffness_error_max_rel']:.1f} | "
                f"{100 * h['loss_factor_error_max_rel']:.1f} | "
                f"{100 * h['share_within_loss_factor_target']:.0f} % | "
                f"{100 * p['stiffness_error_max_rel']:.1f} | {100 * p['loss_factor_error_max_rel']:.1f} |"
            )


if __name__ == "__main__":
    main()
