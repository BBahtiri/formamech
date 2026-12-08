"""Run #2 Feature 2 on real data: amortized polyconvex operator vs the ETH EUCLID plate DIC.

Real data: ETH Zurich EUCLID noisy plane-strain plate-with-hole DIC
(EUCLID-code/EUCLID-hyperelasticity-NN, fetched from GitHub, never committed).
Note the dataset is FEM-simulated with added DIC noise, so claims are capped at
``UNVALIDATED`` (numerical agreement, not physical validation).

Usage: python experiments/run2/amortized_euclid.py --out .formamech-runs/run2 [--n 240]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import validate_euclid_dic_pann as V  # noqa: E402

from piginot.datasets.constitutive_synthetic import generate_synthetic_experiments  # noqa: E402
from piginot.materials.hyperelastic import embed  # noqa: E402
from piginot.operators.amortized_constitutive import (  # noqa: E402
    AmortizedConstitutiveConfig,
    element_deformation_gradients,
    observation_from_frames,
    save_amortized_operator,
)
from piginot.training.amortized_constitutive_engine import (  # noqa: E402
    AmortizedTrainConfig,
    train_amortized_operator,
)

STEPS = [10, 20, 30, 40, 50, 60, 70, 80]
CAL = [10, 20, 30, 40, 50, 60]
CASES = [
    ("low", "Isihara"),
    ("high", "Isihara"),
]  # ArrudaBoyce uses a different load protocol (max step 50); not evaluated


def load_case(noise: str, label: str):  # type: ignore[no-untyped-def]
    root = V.CACHE_DIR / "euclid_nn" / f"noise_{noise}" / label
    for st in STEPS:
        for fn in ("output_nodes.csv", "output_elements.csv", "output_reactions.csv"):
            V.ensure_download(
                f"{V.EUCLID_BASE}/noise={noise}/{label}/{st}/{fn}", root / str(st) / fn
            )
    loaded = {st: V._load_euclid_step(root, st) for st in STEPS}
    xy, cells_raw, _, u_clean, bcx, bcy, f_true, p_true, _ = loaded[80]
    disc, _ = V._build_euclid_discretization(
        xy, cells_raw, bcx, bcy, u_clean, f"euclid-{label}-{noise}"
    )
    return disc, loaded


def observation(disc, loaded):  # type: ignore[no-untyped-def]
    cells = np.asarray(disc.cells)
    frames = [
        element_deformation_gradients(loaded[s][2].reshape(-1), cells, disc.d_phys)
        for s in CAL
    ]
    reac = np.array([[loaded[s][8][1], loaded[s][8][3]] for s in CAL])
    return observation_from_frames([s / 80.0 for s in CAL], frames, reac)


def blind_stress_error(material, loaded) -> float:  # type: ignore[no-untyped-def]
    f_true, p_true = loaded[80][6], loaded[80][7]
    with torch.no_grad():
        f3 = embed(
            torch.from_numpy(f_true), torch.ones(len(f_true), dtype=torch.float64)
        )
        p = material.first_piola(f3)[..., :2, :2].numpy()
    return float(np.linalg.norm(p - p_true) / np.linalg.norm(p_true))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    disc, loaded = load_case("low", "Isihara")
    noise_std = float(np.std(loaded[80][2] - loaded[80][3]))
    cfg = AmortizedConstitutiveConfig()
    data_path = args.out / f"synthetic_{args.n}.npz"
    if data_path.is_file():
        from piginot.datasets.constitutive_synthetic import SyntheticConstitutiveSet

        data = SyntheticConstitutiveSet.load(data_path)
    else:
        data = generate_synthetic_experiments(
            disc,
            load_factors=[s / 80.0 for s in STEPS],
            n_samples=args.n,
            template=cfg.pann,
            dic_noise_std=noise_std,
            seed=0,
            n_workers=args.workers,
        )
        data.save(data_path)
    print(
        f"synthetic set: {data.n}/{args.n} converged in {data.wall_seconds:.0f}s",
        flush=True,
    )

    op, summ = train_amortized_operator(
        data, AmortizedTrainConfig(epochs=args.epochs, model=cfg)
    )
    save_amortized_operator(op, args.out / "operator.pt")
    print(
        f"trained in {summ.wall_seconds:.0f}s val rel stress {summ.val_rel_stress:.3f}",
        flush=True,
    )

    results = {
        "synthetic_n": data.n,
        "train": {
            "seconds": summ.wall_seconds,
            "val_rel_stress": summ.val_rel_stress,
            "history": [list(h) for h in summ.history],
        },
        "dic_noise_std": noise_std,
        "cases": [],
    }
    from piginot.materials.neural_polyconvex import PolyconvexNeuralMaterial

    template = PolyconvexNeuralMaterial(cfg.pann)
    for noise, label in CASES:
        d, ld = load_case(noise, label)
        obs = observation(d, ld)
        op.eval()
        t0 = time.perf_counter()
        for _ in range(20):
            mat = op.predict(obs)
        infer_ms = (time.perf_counter() - t0) / 20 * 1e3
        err = blind_stress_error(mat, ld)
        base = blind_stress_error(template, ld)
        row = {
            "case": f"{label} noise={noise}",
            "amortized_blind_stress_rel_pct": 100 * err,
            "untrained_template_rel_pct": 100 * base,
            "inference_ms": infer_ms,
        }
        print(json.dumps(row), flush=True)
        results["cases"].append(row)
    (args.out / "amortized_euclid_results.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()
