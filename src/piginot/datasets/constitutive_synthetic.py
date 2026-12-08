"""FEM-simulated experiments for training the amortized constitutive operator.

Each sample draws a random polyconvex neural material, solves the full-order
nonlinear FEM problem on a given structural discretization across a load-factor
protocol, and records what a lab would record: reaction forces and full-field
deformation (reduced to mesh-independent invariant features), optionally with
DIC-like displacement noise. The true material's first Piola stress on a random
subset of the simulated deformation gradients is stored as the training target.

FEM modules are imported lazily so ``import piginot.datasets`` stays light.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.materials.neural_polyconvex import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
)
from piginot.operators.amortized_constitutive import (
    element_deformation_gradients,
    frame_invariant_features,
    material_to_theta,
)

FloatArray = NDArray[np.float64]

_CTX: dict[str, Any] = {}


@dataclass(frozen=True, slots=True)
class SyntheticConstitutiveSet:
    """Arrays for ``n`` simulated experiments with ``L`` frames and ``S`` stress samples."""

    thetas: FloatArray  # (n, T) unconstrained parameters of the true material
    reactions: FloatArray  # (n, L, R)
    features_clean: FloatArray  # (n, L, 15)
    features_noisy: FloatArray  # (n, L, 15)
    f3: FloatArray  # (n, S, 3, 3)
    p3: FloatArray  # (n, S, 3, 3)
    load_factors: FloatArray  # (L,)
    reaction_bcs: tuple[str, ...]
    wall_seconds: float

    @property
    def n(self) -> int:
        return int(self.thetas.shape[0])

    def save(self, path: Path | str) -> None:
        np.savez_compressed(
            path,
            thetas=self.thetas,
            reactions=self.reactions,
            features_clean=self.features_clean,
            features_noisy=self.features_noisy,
            f3=self.f3,
            p3=self.p3,
            load_factors=self.load_factors,
            reaction_bcs=np.asarray(self.reaction_bcs),
            wall_seconds=np.float64(self.wall_seconds),
        )

    @classmethod
    def load(cls, path: Path | str) -> SyntheticConstitutiveSet:
        z = np.load(path, allow_pickle=False)
        return cls(
            thetas=z["thetas"],
            reactions=z["reactions"],
            features_clean=z["features_clean"],
            features_noisy=z["features_noisy"],
            f3=z["f3"],
            p3=z["p3"],
            load_factors=z["load_factors"],
            reaction_bcs=tuple(str(s) for s in z["reaction_bcs"]),
            wall_seconds=float(z["wall_seconds"]),
        )


def sample_prior_config(
    rng: np.random.Generator, template: PolyconvexNeuralConfig
) -> PolyconvexNeuralConfig:
    """Random PANN family member: shear and bulk scale, ICNN strength, ICNN weights."""
    shear = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
    return PolyconvexNeuralConfig(
        hidden_dims=template.hidden_dims,
        initial_shear_mpa=shear,
        initial_bulk_mpa=shear * float(rng.uniform(2.0, 8.0)),
        min_shear_mpa=template.min_shear_mpa,
        min_bulk_mpa=template.min_bulk_mpa,
        initial_icnn_scale=float(rng.uniform(0.02, 0.6)),
        invariant_basis=template.invariant_basis,
        seed=int(rng.integers(0, 2**31 - 1)),
    )


def _one_experiment(job: tuple[int, int]) -> dict[str, Any] | None:
    from piginot.validation.femu_hyperreduced import solve_fom_structural

    torch.set_num_threads(1)
    idx, seed = job
    ctx = _CTX
    rng = np.random.default_rng(seed)
    cfg = sample_prior_config(rng, ctx["template"])
    material = PolyconvexNeuralMaterial(cfg)
    disc = ctx["disc"]
    try:
        u_all, reac = solve_fom_structural(disc, material, ctx["load_factors"])
    except Exception:  # non-convergent random laws are simply not training data
        return None
    cells = np.asarray(disc.cells)
    noise_std = float(ctx["noise_std"])
    f_clean, f_noisy = [], []
    for u in u_all:
        uu = np.asarray(u, dtype=np.float64)
        f_clean.append(element_deformation_gradients(uu, cells, disc.d_phys))
        noisy = uu + rng.normal(0.0, noise_std, size=uu.shape)
        f_noisy.append(element_deformation_gradients(noisy, cells, disc.d_phys))
    reactions = np.array(
        [
            [float(np.asarray(r[name])[comp]) for name, comp in ctx["reaction_pick"]]
            for r in reac
        ]
    )
    n_el = f_clean[0].shape[0]
    pick_frames = rng.integers(0, len(f_clean), size=ctx["stress_samples"])
    pick_el = rng.integers(0, n_el, size=ctx["stress_samples"])
    f2 = np.stack([f_clean[a][b] for a, b in zip(pick_frames, pick_el, strict=True)])
    f3 = np.zeros((f2.shape[0], 3, 3))
    f3[:, :2, :2] = f2
    f3[:, 2, 2] = 1.0  # plane strain
    f3_t = torch.from_numpy(f3)
    p3 = material.first_piola(f3_t).numpy()
    return {
        "idx": idx,
        "theta": material_to_theta(material).numpy(),
        "reactions": reactions,
        "fc": np.stack([frame_invariant_features(f) for f in f_clean]),
        "fn": np.stack([frame_invariant_features(f) for f in f_noisy]),
        "f3": f3,
        "p3": p3,
    }


def _init_worker(ctx: dict[str, Any]) -> None:
    """Pool initializer: hand the shared context to workers under any start method."""
    _CTX.update(ctx)


def _pool_context() -> Any:
    """``fork`` where available (cheap), ``spawn`` elsewhere (Windows, macOS defaults)."""
    methods = mp.get_all_start_methods()
    return mp.get_context("fork" if "fork" in methods else "spawn")


def generate_synthetic_experiments(
    disc: Any,
    *,
    load_factors: Sequence[float],
    n_samples: int,
    template: PolyconvexNeuralConfig,
    reaction_pick: Sequence[tuple[str, int]] = (("right", 0), ("top", 1)),
    dic_noise_std: float = 0.0,
    stress_samples: int = 512,
    seed: int = 0,
    n_workers: int = 1,
) -> SyntheticConstitutiveSet:
    """Simulate ``n_samples`` experiments (non-convergent draws are dropped)."""
    t0 = time.perf_counter()
    _CTX.update(
        disc=disc,
        template=template,
        load_factors=[float(v) for v in load_factors],
        reaction_pick=tuple(reaction_pick),
        noise_std=dic_noise_std,
        stress_samples=stress_samples,
    )
    seeds = np.random.SeedSequence(seed).generate_state(n_samples)
    jobs = [(i, int(s)) for i, s in enumerate(seeds)]
    if n_workers > 1:
        with _pool_context().Pool(
            n_workers, initializer=_init_worker, initargs=(dict(_CTX),)
        ) as pool:
            results = pool.map(_one_experiment, jobs, chunksize=1)
    else:
        results = [_one_experiment(j) for j in jobs]
    ok = sorted((r for r in results if r is not None), key=lambda r: int(r["idx"]))
    if not ok:
        raise RuntimeError("no synthetic experiment converged")
    return SyntheticConstitutiveSet(
        thetas=np.stack([r["theta"] for r in ok]),
        reactions=np.stack([r["reactions"] for r in ok]),
        features_clean=np.stack([r["fc"] for r in ok]),
        features_noisy=np.stack([r["fn"] for r in ok]),
        f3=np.stack([r["f3"] for r in ok]),
        p3=np.stack([r["p3"] for r in ok]),
        load_factors=np.asarray(load_factors, dtype=np.float64),
        reaction_bcs=tuple(f"{n}:{c}" for n, c in reaction_pick),
        wall_seconds=time.perf_counter() - t0,
    )


__all__ = (
    "SyntheticConstitutiveSet",
    "generate_synthetic_experiments",
    "sample_prior_config",
)
