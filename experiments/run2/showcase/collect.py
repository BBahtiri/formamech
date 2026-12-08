"""Collect measured data for the Run #2 showcase (features 1, 3, 4)."""
# ruff: noqa: E402, B007, B905, UP031

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

# ---- Feature 1: measured costs --------------------------------------------------
from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.verification.amortization import ReuseCosts, RevisionKind, reuse_decision

mesh = make_brick_tet4_mesh(40.0, 10.0, 10.0, nx=8, ny=2, nz=2)
mat = MaterialSpec(
    name="nh",
    model="compressible_neo_hookean",
    properties={
        "elastic_modulus": Quantity(5.0, Unit.MPA).to_canonical(),
        "poisson_ratio": Quantity(0.3, Unit.ONE).to_canonical(),
    },
)


def fem() -> None:
    TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="t",
            mesh=mesh,
            material=mat,
            dirichlet_bcs=(
                DirichletBC3D("c", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(TractionBC3D("t", ("x_max",), (0.0, 0.0, 1e-2)),),
            load_steps=2,
        )
    )


fem()
ts = []
for _ in range(5):
    t0 = time.perf_counter()
    fem()
    ts.append(time.perf_counter() - t0)
t_fem = float(np.median(ts))

torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Linear(8, 128),
    torch.nn.GELU(),
    torch.nn.Linear(128, 128),
    torch.nn.GELU(),
    torch.nn.Linear(128, 3 * 9),
)
xb = torch.randn(1, 8)
with torch.no_grad():
    t0 = time.perf_counter()
    for _ in range(2000):
        net(xb)
    t_inf = (time.perf_counter() - t0) / 2000
X, Y = torch.randn(512, 8), torch.randn(512, 27)


def train(epochs: int) -> float:
    m = torch.nn.Sequential(
        torch.nn.Linear(8, 128),
        torch.nn.GELU(),
        torch.nn.Linear(128, 128),
        torch.nn.GELU(),
        torch.nn.Linear(128, 27),
    )
    o = torch.optim.Adam(m.parameters(), 1e-3)
    t0 = time.perf_counter()
    for _ in range(epochs):
        o.zero_grad()
        torch.nn.functional.mse_loss(m(X), Y).backward()
        o.step()
    return time.perf_counter() - t0


t_retrain = train(3000)
t_lora = train(60)
costs = ReuseCosts(
    fem_seconds=t_fem,
    inference_seconds=t_inf,
    lora_adapt_seconds=t_lora,
    retrain_seconds=t_retrain,
    recalibration_cases=20,
    lora_rollback_probability=0.15,
)
qs = np.unique(np.round(np.logspace(0, 5, 120)).astype(int))
sweep = {}
for rev in RevisionKind:
    rows = []
    for q in qs:
        d = reuse_decision(costs, revision=rev, expected_queries=float(q))
        rows.append(d.option.value)
    sweep[rev.value] = rows
d_ex = reuse_decision(costs, revision=RevisionKind.NONE, expected_queries=1e4)
json.dump(
    {
        "costs": costs.document(),
        "queries": qs.tolist(),
        "sweep": sweep,
        "example": d_ex.document(),
    },
    open(OUT / "feature1.json", "w", encoding="utf-8"),
    indent=1,
    default=str,
)

# ---- Feature 3: closed-loop CBF -------------------------------------------------
from piginot.robotics.rollout_cbf_scenarios import simulate_closed_loop

f3 = {}
for name, x0, truth in [
    ("block_wall", (0.0, 0.0), 1.2),
    ("stick_slip_wall", (0.0, 0.0), 0.8),
]:
    f3[name] = {
        k: simulate_closed_loop(
            name, x0=x0, true_uncertainty=truth, filtered=(k == "filtered")
        )
        for k in ("filtered", "unfiltered")
    }
json.dump(
    f3,
    open(OUT / "feature3.json", "w", encoding="utf-8"),
    default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
)

# ---- Feature 4: Newton cantilever ----------------------------------------------
sys.path.insert(0, "plugins/formamech-newton/tests")
import test_object_step as t
from formamech_newton import NewtonObjectStep

m = t._mesh()
nodes = np.asarray(m.nodes, float)
tets = np.asarray(m.cells, np.int64)
clamp = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
tip = np.isclose(nodes[:, 0], t.L)
s = NewtonObjectStep(
    nodes, tets, youngs_mpa=t.E_MPA, poisson=t.NU, damping=5.0, fixed_nodes=clamp
)
f = torch.from_numpy(t._tip_nodal_forces(nodes, tets))[None]
x = torch.from_numpy(nodes)[None].clone()
hist = []
for i in range(1500):
    x = s(x, f, 1e-3)
    if i % 50 == 0:
        hist.append(float(np.mean(x[0, tip, 2].numpy() - nodes[tip, 2])))
np.savez(
    OUT / "feature4.npz",
    nodes=nodes,
    tets=tets,
    final=x[0].numpy(),
    hist=np.array(hist),
    beam=t._timoshenko_tip_dz(),
    fem_tet4=t._formamech_tip_dz(),
)
print("collected", t_fem, t_inf, t_lora, t_retrain)
