"""The Newton plugin is reachable from the core robotics bridge by name."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("newton")

from piginot.geometry.mesh3d import make_brick_tet4_mesh  # noqa: E402
from piginot.robotics.newton_warp_bridge import (  # noqa: E402
    resolve_object_step_backend,
    run_batched_newton_rollout,
)


def _body():  # type: ignore[no-untyped-def]
    mesh = make_brick_tet4_mesh(20.0, 10.0, 10.0, nx=4, ny=2, nz=2)
    nodes = np.asarray(mesh.nodes, dtype=np.float64) - np.array([10.0, 5.0, 5.0])
    return nodes, np.asarray(mesh.cells, dtype=np.int64)


def test_bridge_runs_with_newton_backend_by_name() -> None:
    nodes, tets = _body()
    steps, batch = 5, 2
    cmd = np.zeros((steps, batch, 3))
    cmd[:, :, 2] = np.linspace(14.0, 4.0, steps)[
        :, None
    ]  # tool descends onto the top face
    summary = run_batched_newton_rollout(
        nodes,
        cmd,
        dt_s=1.0 / 60.0,
        contact_radius_mm=9.0,
        object_step_fn="newton",
        object_backend_options={
            "tets": tets,
            "youngs_mpa": 2.0,
            "poisson": 0.3,
            "damping": 5.0,
        },
    )
    assert summary.batch_size == batch and summary.steps == steps - 1
    assert np.isfinite(summary.mean_object_divergence_mm)
    assert len(summary.document()["receipt_sha256"]) == 64


def test_unknown_backend_name_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="unknown robotics object backend"):
        resolve_object_step_backend("no-such-backend")
