"""Training loop for :class:`~piginot.operators.amortized_constitutive.AmortizedPannOperator`.

The loss compares first Piola stress, not parameters: PANN parameters are not
identifiable (many parameter vectors give nearly the same law), but the stress
the law produces on the deformations of the experiment is what downstream FEM
needs. Targets come from the true simulated material, so the operator never
sees stress labels from a physical experiment.

Imports of ``piginot.fem`` are avoided at module import (package-isolation rule).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.operators.amortized_constitutive import (
    AmortizedConstitutiveConfig,
    AmortizedPannOperator,
    FieldObservation,
)


@dataclass(frozen=True, slots=True)
class AmortizedTrainConfig:
    epochs: int = 300
    batch_size: int = 16
    stress_batch: int = 192
    learning_rate: float = 2.0e-3
    weight_decay: float = 1.0e-5
    noise_mix: float = 0.5  # share of batches that use DIC-noisy features
    reaction_noise_rel: float = 0.01
    protocol_frames: int = 6  # first frames are observed; the rest are held out
    seed: int = 0
    model: AmortizedConstitutiveConfig = field(
        default_factory=AmortizedConstitutiveConfig
    )


@dataclass(frozen=True, slots=True)
class AmortizedTrainSummary:
    epochs: int
    train_rel_stress: float
    val_rel_stress: float
    wall_seconds: float
    history: tuple[tuple[int, float, float], ...]


def _rel_stress(
    op: AmortizedPannOperator, inputs: torch.Tensor, f3: torch.Tensor, p3: torch.Tensor
) -> torch.Tensor:
    theta = op.theta(inputs)
    losses = []
    for b in range(inputs.shape[0]):
        pred = op.stress(theta[b], f3[b])[:, :2, :2]
        tgt = p3[b][:, :2, :2]
        losses.append(torch.linalg.norm(pred - tgt) / torch.linalg.norm(tgt))
    return torch.stack(losses)


def _inputs(
    op: AmortizedPannOperator,
    data: object,
    idx: NDArray[np.int64],
    *,
    noisy: bool,
    rng: np.random.Generator,
    cfg: AmortizedTrainConfig,
) -> torch.Tensor:
    d = data  # SyntheticConstitutiveSet (duck-typed to avoid importing datasets here)
    feats = d.features_noisy if noisy else d.features_clean  # type: ignore[attr-defined]
    k = cfg.protocol_frames
    rows = []
    for i in idx:
        reac = d.reactions[i, :k].copy()  # type: ignore[attr-defined]
        if noisy:
            reac *= 1.0 + rng.normal(0.0, cfg.reaction_noise_rel, size=reac.shape)
        obs = FieldObservation(
            load_factors=d.load_factors[:k],  # type: ignore[attr-defined]
            frame_features=feats[i, :k],
            reactions=reac,
        )
        rows.append(op.frame_inputs(obs))
    return torch.stack(rows)


def train_amortized_operator(
    data: object,
    config: AmortizedTrainConfig | None = None,
    *,
    val_fraction: float = 0.15,
) -> tuple[AmortizedPannOperator, AmortizedTrainSummary]:
    cfg = AmortizedTrainConfig() if config is None else config
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    op = AmortizedPannOperator(cfg.model)
    n = data.n  # type: ignore[attr-defined]
    perm = rng.permutation(n)
    n_val = max(1, int(round(val_fraction * n)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    f3 = torch.from_numpy(data.f3)  # type: ignore[attr-defined]
    p3 = torch.from_numpy(data.p3)  # type: ignore[attr-defined]
    opt = torch.optim.AdamW(
        op.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    hist: list[tuple[int, float, float]] = []
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        op.train()
        order = rng.permutation(tr_idx)
        tot, cnt = 0.0, 0
        for s in range(0, len(order), cfg.batch_size):
            b = order[s : s + cfg.batch_size]
            noisy = bool(rng.random() < cfg.noise_mix)
            x = _inputs(op, data, b, noisy=noisy, rng=rng, cfg=cfg)
            sel = rng.integers(0, f3.shape[1], size=cfg.stress_batch)
            loss = _rel_stress(op, x, f3[b][:, sel], p3[b][:, sel]).mean()
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(op.parameters(), 5.0)
            opt.step()
            tot += float(loss) * len(b)
            cnt += len(b)
        sched.step()
        if epoch % 10 == 0 or epoch == cfg.epochs - 1:
            op.eval()
            with torch.no_grad():
                xv = _inputs(op, data, val_idx, noisy=True, rng=rng, cfg=cfg)
                v = float(
                    _rel_stress(
                        op,
                        xv,
                        f3[val_idx][:, : cfg.stress_batch],
                        p3[val_idx][:, : cfg.stress_batch],
                    ).mean()
                )
            hist.append((epoch, tot / max(cnt, 1), v))
    return op, AmortizedTrainSummary(
        epochs=cfg.epochs,
        train_rel_stress=hist[-1][1],
        val_rel_stress=hist[-1][2],
        wall_seconds=time.perf_counter() - t0,
        history=tuple(hist),
    )


__all__ = ("AmortizedTrainConfig", "AmortizedTrainSummary", "train_amortized_operator")
