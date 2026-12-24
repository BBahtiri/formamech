"""An agent never gets an unsolved nonlinear solve handed over as a solution."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from piginot.cli import main
from piginot.contracts.convergence import (
    ConvergenceReport,
    SolveNotConvergedError,
    StopCause,
)
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.convergence import (
    NONLINEAR_SOLVE_OUTPUT,
    declares_nonlinear_solve,
    is_solved_run,
    unsolved_outcome,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.measurements import measure_costs
from piginot.workbench_api.runs import list_runs

FOLLOWER = "fem.solve_follower_pressure_3d"
FRACTURE = "multiphysics.solve_phase_field_fracture_3d"

# Solves with one linear system or an eigenvalue problem: nothing to iterate on.
LINEAR = {
    "fem.solve_linear_buckling_3d",
    "fem.solve_shell_plate_3d",
    "fem.solve_timoshenko_beam_3d",
    "multiphysics.solve_modal_3d",
    "multiphysics.solve_transient_dynamics_3d",
}
NONLINEAR = {
    "fem.solve_3d_solid",
    "fem.solve_follower_pressure_3d",
    "fem.solve_post_buckling_3d",
    "fem.solve_sdf_contact_3d",
    "fem.solve_snap_3d",
    "fem.solve_tendon_continuum_3d",
    "fem.solve_visco_hysteresis_3d",
    "multiphysics.solve_cyclic_self_heating_3d",
    "multiphysics.solve_electro_thermal_3d",
    "multiphysics.solve_fatigue_life_3d",
    "multiphysics.solve_phase_field_fracture_3d",
    "multiphysics.solve_stateful_j2_3d",
    "multiphysics.solve_thermo_mechanical_3d",
}
READS_THE_PART = {
    "fem.solve_3d_solid",
    "fem.solve_post_buckling_3d",
    "multiphysics.solve_cyclic_self_heating_3d",
    "multiphysics.solve_fatigue_life_3d",
    "multiphysics.solve_thermo_mechanical_3d",
}

# Of those, the ones that need a load. The sample part is pulled by a set displacement.
NEEDS_A_LOAD = {"fem.solve_post_buckling_3d", "multiphysics.solve_fatigue_life_3d"}


def _harness(root: Path, **budget: Any) -> FormaMechAgentHarness:
    # The memory limit counts the whole process, which in a full run still holds what
    # thousands of earlier tests left. It has its own tests: test_call_memory_limit.py.
    ample = {"max_fem_solves": 50, "max_call_rss_mb": 8192}
    return FormaMechAgentHarness(root, budget=HarnessBudget(**{**ample, **budget}))


def _load_the_pulled_face(harness: FormaMechAgentHarness, folder: str) -> None:
    """A brief that clamps the held face of the sample part and pushes on the pulled one."""
    state = Workbench3DWorkspace(harness.workspace_root / folder).load_state()
    assert state is not None
    face = {a["kind"]: a["face_tag"] for a in state["assignments"]}
    brief = {
        "workspace_dir": folder,
        "material": {"preset": "steel-s355"},
        "faces": [
            {"face_tag": face["fixed"], "role": "clamped"},
            {"face_tag": face["dirichlet"], "role": "loaded", "pressure_mpa": 1.0},
        ],
    }
    env = harness.invoke("cad.set_design_brief_3d", brief)
    assert env.ok, env.error_message


def test_every_solve_capability_is_known_to_iterate_or_not(tmp_path: Path) -> None:
    """A new solve has to be put in one of the two lists, and in the right one."""
    registry = _harness(tmp_path).registry
    solves = {n for n in registry.names() if ".solve_" in n}
    assert solves == LINEAR | NONLINEAR
    declared = {
        n for n in registry.names() if declares_nonlinear_solve(registry.get(n)[0])
    }
    assert declared == NONLINEAR


@pytest.mark.parametrize("capability", sorted(NONLINEAR))
def test_a_call_with_the_defaults_converges_and_says_so(
    tmp_path: Path, capability: str
) -> None:
    harness = _harness(tmp_path)
    if capability in READS_THE_PART:
        part = {"workspace_dir": "study_3d", "template": "box", "mesh_size_mm": 9.0}
        assert harness.invoke("cad.generate_sample_3d", part).ok
    if capability in NEEDS_A_LOAD:
        _load_the_pulled_face(harness, "study_3d")
    reads = {"workspace_dir": "study_3d"} if capability in READS_THE_PART else {}
    env = harness.invoke(capability, reads)
    assert env.ok, env.error_message
    assert env.error_code is None, env.error_message
    assert env.result is not None and env.result["converged"] is True
    assert env.result["convergence"]["converged"] is True
    assert "suggested_arguments" not in env.document()


def test_an_unsolved_result_names_the_argument_that_solves_it(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    env = harness.invoke(FOLLOWER, {"load_steps": 2})
    assert env.ok is True and env.result is not None
    assert env.result["converged"] is False
    assert env.error_code == env.result["convergence"]["error_code"]
    # Newton jumps about here: rounding decides whether it runs out of iterations or
    # breaks down first. Smaller steps are the way out of both.
    unsolved = env.error_code
    assert unsolved in ("NONLINEAR_MAX_ITER", "NONLINEAR_DIVERGED")
    assert "not a solution" in env.recovery_hint
    assert env.allowed_next_actions[0] == FOLLOWER
    doc = json.loads(json.dumps(env.document(), allow_nan=False))
    assert doc["suggested_arguments"] == {"load_steps": 4}

    again = harness.invoke(FOLLOWER, {"load_steps": 2, **doc["suggested_arguments"]})
    assert again.error_code is None and again.result is not None
    assert again.result["converged"] is True

    entries = harness.read_ledger()
    assert [(e["ok"], e["error_code"]) for e in entries] == [
        (True, unsolved),
        (True, None),
    ]
    assert harness.verify_ledger()[0]
    # The run stays in the list, marked; its time is not what a solve costs.
    runs = list_runs(harness.session_dir, entries)["runs"]
    assert [r["error_code"] for r in runs] == [None, unsolved]
    assert [is_solved_run(e) for e in entries] == [False, True]
    costs = measure_costs(entries, lambda _: "SOLVER_ORACLE")["fem_seconds"]
    assert costs is not None and costs["runs"] == 1


def test_a_stopped_fracture_solve_goes_on_to_the_same_result(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    whole = harness.invoke(FRACTURE, {"output_dir": "whole"}).result
    assert whole is not None and whole["converged"] is True

    args: dict[str, Any] = {"staggered_iters": 4, "output_dir": "parts"}
    env = harness.invoke(FRACTURE, args)
    assert env.error_code == "LOAD_PATH_INCOMPLETE" and env.result is not None
    assert "goes on from the last solved step" in env.recovery_hint
    assert len(env.result["curve"]["displacement_mm"]) == 2  # of 6 steps
    tries = 0
    while env.error_code is not None:
        tries += 1
        assert tries < 10
        assert env.suggested_arguments is not None and env.result is not None
        assert env.suggested_arguments["resume_from"] == env.result["resume_state"]
        args.update(env.suggested_arguments)
        env = harness.invoke(FRACTURE, args)
    parts = env.result
    assert parts is not None and parts["resumed_from_load_factor"] is not None
    assert parts["curve"] == whole["curve"]
    assert parts["convergence"]["increments"] == whole["convergence"]["increments"]
    # What the run read is on its ledger entry.
    used = harness.read_ledger()[-1]["used_files"]
    assert [row["path"] for row in used] == [args["resume_from"]]

    other = harness.invoke(FRACTURE, {**args, "length_scale_lc_mm": 1.5})
    assert not other.ok and "another part, load or material" in str(other.error_message)
    (tmp_path / "junk.npz").write_bytes(b"not a state")
    junk = harness.invoke(FRACTURE, {"resume_from": "junk.npz"})
    assert not junk.ok and "phase-field state file" in str(junk.error_message)


def test_a_first_step_that_fails_leaves_nothing_to_resume(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke(FRACTURE, {"staggered_iters": 1})
    assert env.error_code == "NONLINEAR_MAX_ITER" and env.result is not None
    assert env.result["resume_state"] is None and env.artifact_paths == ()
    assert env.suggested_arguments == {"staggered_iters": 2}


def _spec(**properties: Any) -> CapabilitySpec:
    return CapabilitySpec(
        name="fem.solve_test_3d",
        domain=CapabilityDomain.FEM,
        summary="s",
        description="d",
        input_schema={"type": "object", "properties": properties},
        output_schema=NONLINEAR_SOLVE_OUTPUT,
        cost_class=CostClass.SOLVER_ORACLE,
    )


def _result(cause: StopCause, *, reached: float = 0.0) -> dict[str, Any]:
    report = ConvergenceReport.from_flag("t", converged=False, reason="r", cause=cause)
    doc = report.document()
    if reached:
        doc.update(status="partial_load_path", error_code="LOAD_PATH_INCOMPLETE")
        doc["last_converged_load_factor"] = reached
    return {"converged": False, "convergence": doc}


def test_a_solve_without_a_report_is_not_passed_on(tmp_path: Path) -> None:
    registry = CapabilityRegistry()

    def silent(_ctx: Any, _args: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"converged": True, "peak_von_mises_mpa": 12.0}

    def depends(_ctx: Any, _args: Mapping[str, Any]) -> Mapping[str, Any]:
        raise SolveNotConvergedError(
            "the pad did not converge",
            ConvergenceReport.from_flag("t", converged=False, reason="r"),
        )

    registry.register(_spec(), silent)
    registry.register(
        CapabilitySpec(
            "fem.uses_a_solve", CapabilityDomain.FEM, "s", "d", {"type": "object"}
        ),
        depends,
    )
    harness = FormaMechAgentHarness(tmp_path, registry=registry)
    env = harness.invoke("fem.solve_test_3d", {})
    assert env.ok and env.error_code == "CONVERGENCE_NOT_REPORTED"
    assert harness.read_ledger()[-1]["error_code"] == "CONVERGENCE_NOT_REPORTED"

    refused = harness.invoke("fem.uses_a_solve", {})
    assert not refused.ok and refused.error_code == "NONLINEAR_DIVERGED"
    assert refused.error_message == "the pad did not converge"


def test_the_advice_fits_what_stopped_the_solve() -> None:
    steps = {"type": "integer", "maximum": 6, "default": 4}
    limit = {"type": "integer", "default": 10}
    spec = _spec(load_steps=steps, max_newton_iters=limit, nx={"type": "integer"})

    ran_out = unsolved_outcome(spec, {}, _result(StopCause.MAX_ITER))
    assert ran_out is not None
    assert ran_out.suggested_arguments == {"max_newton_iters": 20}

    broke = unsolved_outcome(spec, {}, _result(StopCause.DIVERGED))
    assert broke is not None and broke.suggested_arguments == {"load_steps": 6}

    # Already at the most steps the capability takes: something else has to change.
    spent = unsolved_outcome(spec, {"load_steps": 6}, _result(StopCause.DIVERGED))
    assert spent is not None and spent.suggested_arguments is None
    assert "Lower the load, or use a finer mesh" in spent.recovery_hint

    blocked = unsolved_outcome(spec, {}, _result(StopCause.LOAD_LIMITED, reached=0.4))
    assert blocked is not None and blocked.suggested_arguments is None
    assert "up to 40.0%" in blocked.recovery_hint
    assert "More iterations will not help" in blocked.recovery_hint

    refused = unsolved_outcome(spec, {}, _result(StopCause.REFUSED))
    assert (
        refused is not None and "correct what the reason names" in refused.recovery_hint
    )

    # A finer step would only take longer: what is named makes the call shorter.
    late = unsolved_outcome(
        _spec(
            load_steps={"type": "integer", "default": 5},
            contact_mesh_size_mm={"type": "number"},
        ),
        {},
        _result(StopCause.TIME_LIMIT, reached=0.4),
    )
    assert late is not None and late.suggested_arguments is None
    assert "Use a coarser mesh, raise contact_mesh_size_mm" in late.recovery_hint
    assert "fewer load_steps" in late.recovery_hint
    assert "--max-call-seconds" in late.recovery_hint

    path = unsolved_outcome(
        _spec(load_history={"type": "array"}), {}, _result(StopCause.DIVERGED)
    )
    assert path is not None and "between those of load_history" in path.recovery_hint


def test_a_mesh_over_the_limit_is_not_called_a_spent_budget(tmp_path: Path) -> None:
    env = _harness(tmp_path, max_dofs=100).invoke(
        FRACTURE, {"nx": 10, "ny": 4, "nz": 4}
    )
    assert not env.ok and env.error_code == "PROBLEM_TOO_LARGE"
    assert "coarser mesh" in env.recovery_hint


def test_the_command_line_does_not_exit_as_solved(tmp_path: Path) -> None:
    def run(args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        out = tmp_path / "out.json"
        code = main(
            ["agent", "invoke", FRACTURE, "--workspace", str(tmp_path / "ws")]
            + ["--args-json", json.dumps(args), "--output", str(out)]
        )
        return code, json.loads(out.read_text(encoding="utf-8"))

    code, doc = run({"load_steps": 1, "staggered_iters": 1})
    assert (code, doc["ok"], doc["error_code"]) == (3, True, "NONLINEAR_MAX_ITER")
    code, doc = run({"end_displacement_x_mm": 0.001})
    assert (code, doc["ok"], doc["error_code"]) == (0, True, None)
