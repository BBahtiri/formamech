"""FormaMech Showcase Demo Suite — reproducible CPU demonstrations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from examples.showcase_demos.demo_agent_to_certified_step import (
    run_agent_to_certified_step_demo,
)
from examples.showcase_demos.demo_epistemic_vv10_roi import (
    run_epistemic_vv10_roi_demo,
)
from examples.showcase_demos.demo_fail_closed_funnel import (
    run_fail_closed_funnel_demo,
)
from examples.showcase_demos.demo_zero_approx_snap_fem import (
    run_zero_approx_snap_demo,
)
from examples.showcase_demos.render_d3 import (
    d3_renderer_available,
    render_showcase_d3_visuals,
)
from examples.showcase_demos.render_sim3d import (
    render_sim3d_gifs,
    sim3d_webgl_available,
)
from examples.showcase_demos.sim3d_data import (
    SIM3D_NAMES,
    extract_boundary_surface_mesh,
    generate_all_sim3d_data,
)

DEMO_RUNNERS = {
    "fail-closed": run_fail_closed_funnel_demo,
    "agent-step": run_agent_to_certified_step_demo,
    "snap-fem": run_zero_approx_snap_demo,
    "vv10-roi": run_epistemic_vv10_roi_demo,
}


def run_showcase_demo(
    demo_name: str,
    output_dir: Path,
    *,
    render_gif: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Dispatch a single named showcase demo."""
    if demo_name not in DEMO_RUNNERS:
        raise ValueError(
            f"Unknown showcase demo {demo_name!r}; expected one of {sorted(DEMO_RUNNERS)}"
        )
    return DEMO_RUNNERS[demo_name](output_dir, render_gif=render_gif, seed=seed)


__all__ = [
    "DEMO_RUNNERS",
    "SIM3D_NAMES",
    "d3_renderer_available",
    "extract_boundary_surface_mesh",
    "generate_all_sim3d_data",
    "render_showcase_d3_visuals",
    "render_sim3d_gifs",
    "run_agent_to_certified_step_demo",
    "run_epistemic_vv10_roi_demo",
    "run_fail_closed_funnel_demo",
    "run_showcase_demo",
    "run_zero_approx_snap_demo",
    "sim3d_webgl_available",
]
