"""Rigid-body kinematics and dynamics of imported robots, checked against first principles.

The analytic checks run everywhere. Where Pinocchio or MuJoCo happen to be installed (neither is a
FormaMech dependency) the same quantities are compared with them as an independent reference.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from piginot.robotics.rigid_body import (
    DynamicsUnavailableError,
    KinematicTree,
    semi_implicit_euler_step,
)
from piginot.robotics.robot_import import load_builtin_robot, parse_mjcf, parse_urdf
from tests.robotics.test_robot_import import ARM_MJCF, BRANCH_URDF

G = 9.80665

PENDULUM = b"""<robot name="pendulum">
  <link name="base"/>
  <link name="bob"><inertial><origin xyz="0.5 0 0"/><mass value="2"/>
    <inertia ixx="1e-9" iyy="1e-9" izz="1e-9" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="hinge" type="continuous"><parent link="base"/><child link="bob"/>
    <axis xyz="0 1 0"/></joint>
</robot>"""


def _rng_states(tree: KinematicTree, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    return tuple(rng.uniform(-1.0, 1.0, tree.n) for _ in range(3))


def test_a_point_mass_pendulum_has_the_textbook_torque_and_period() -> None:
    tree = KinematicTree(parse_urdf(PENDULUM))
    m, length = 2.0, 0.5
    for theta in (0.0, 0.4, -1.1):
        # Axis +y: positive angle swings the bob from +x towards -z, so gravity pulls it on.
        tau = tree.gravity_torques([theta])[0, 0].item()
        assert tau == pytest.approx(-m * G * length * math.cos(theta), rel=1e-9)
    assert tree.mass_matrix([0.3])[0, 0, 0].item() == pytest.approx(
        m * length**2, rel=1e-6
    )


def test_inverse_dynamics_matches_the_lagrangian_from_autograd() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    tree = KinematicTree(model)
    q0, qd0, qdd0 = _rng_states(tree)
    q = torch.tensor(q0, requires_grad=True)
    qd = torch.tensor(qd0, requires_grad=True)

    def lagrangian(q_: torch.Tensor, qd_: torch.Tensor) -> torch.Tensor:
        return (tree.kinetic_energy(q_, qd_) - tree.potential_energy(q_)).sum()

    # tau = d/dt dL/dqd - dL/dq = M qdd + (d2L/dqd dq) qd - dL/dq  (+ armature in M)
    lag = lagrangian(q, qd)
    dl_dq, dl_dqd = torch.autograd.grad(lag, (q, qd), create_graph=True)
    mixed = torch.stack(
        [torch.autograd.grad(dl_dqd[i], q, retain_graph=True)[0] for i in range(tree.n)]
    )
    m_mat = tree.mass_matrix(q0)[0]
    tau_lagrange = m_mat @ torch.tensor(qdd0) + mixed @ torch.tensor(qd0) - dl_dq
    tau_rnea = tree.inverse_dynamics(q0, qd0, qdd0)[0]
    assert torch.allclose(tau_rnea, tau_lagrange.detach(), atol=1e-10)


def test_the_mass_matrix_equals_the_sum_of_body_jacobian_energies() -> None:
    model = parse_urdf(BRANCH_URDF)
    tree = KinematicTree(model)
    q, _, _ = _rng_states(tree, 3)
    m_crba = tree.mass_matrix(q)[0].numpy()
    # Kinetic energy is 0.5 qd^T M qd for any qd: check it against M built column by column.
    for k in range(tree.n):
        e = np.zeros(tree.n)
        e[k] = 1.0
        ke = tree.kinetic_energy(q, e)[0].item()
        assert ke == pytest.approx(0.5 * m_crba[k, k], rel=1e-10)
    assert np.allclose(m_crba, m_crba.T)
    assert np.all(np.linalg.eigvalsh(m_crba) > 0.0)


def test_forward_dynamics_inverts_inverse_dynamics_with_damping() -> None:
    tree = KinematicTree(parse_mjcf(ARM_MJCF))
    q, qd, qdd = _rng_states(tree, 5)
    tau = tree.inverse_dynamics(q, qd, qdd)[0] + tree.damping * torch.tensor(qd)
    back = tree.forward_dynamics(q, qd, tau)[0].numpy()
    assert np.allclose(back, qdd, atol=1e-10)


def test_an_undamped_free_swing_keeps_its_energy() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    from dataclasses import replace

    undamped = replace(
        model, joints=tuple(replace(j, damping=0.0) for j in model.joints)
    )
    tree = KinematicTree(undamped)
    q = torch.tensor([[0.2, 0.6, -0.9, 0.3, 0.5, 0.1]], dtype=torch.float64)
    qd = torch.zeros_like(q)
    energy0 = (tree.kinetic_energy(q, qd) + tree.potential_energy(q)).item()
    zero = torch.zeros_like(q)
    for _ in range(400):
        q, qd = semi_implicit_euler_step(tree, q, qd, zero, 1.0e-3)
    energy = (tree.kinetic_energy(q, qd) + tree.potential_energy(q)).item()
    swing = abs(
        tree.potential_energy(q).item()
        - tree.potential_energy([[0.2, 0.6, -0.9, 0.3, 0.5, 0.1]]).item()
    )
    assert swing > 1.0  # it really moved
    assert abs(energy - energy0) < 0.01 * swing


def test_a_payload_at_the_tool_adds_exactly_its_weight_moment() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    tree = KinematicTree(model, payload_link="tool_tip")
    q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    extra = (
        tree.gravity_torques(q, payload_kg=3.0)
        - tree.gravity_torques(q, payload_kg=0.0)
    )[0]
    _, pos = tree.link_poses(q, ("tool_tip",))
    reach_x = pos[0, 0, 0].item()
    # Shoulder lift axis is -y: holding 3 kg at reach x needs +3 g x about it.
    assert extra[1].item() == pytest.approx(3.0 * G * reach_x, rel=1e-9)


def test_the_point_jacobian_matches_finite_differences() -> None:
    tree = KinematicTree(parse_urdf(BRANCH_URDF))
    q, _, _ = _rng_states(tree, 7)
    point = (0.01, 0.02, -0.03)
    _, jlin, _ = tree.point_jacobian(q, "finger_a", point)
    eps = 1e-6
    fd = np.zeros((3, tree.n))
    for k in range(tree.n):
        dq = np.zeros(tree.n)
        dq[k] = eps
        pp = tree.points_jacobian(q + dq, (("finger_a", point),))[0][0, 0].numpy()
        pm = tree.points_jacobian(q - dq, (("finger_a", point),))[0][0, 0].numpy()
        fd[:, k] = (pp - pm) / (2 * eps)
    assert np.allclose(jlin[0].numpy(), fd, atol=1e-8)


def test_link_motion_matches_finite_differences_of_the_link_pose() -> None:
    """omega, alpha and the specific force a - g of a link at an offset on its body."""
    tree = KinematicTree(load_builtin_robot("demo_arm_6dof"))
    a0, a1, a2 = _rng_states(tree, seed=4)

    def q_at(s: float) -> np.ndarray:
        return a0 + a1 * s + 0.5 * a2 * s * s + 0.3 * np.sin(3.0 * s)

    s0, h = 0.4, 1.0e-4
    qd = a1 + a2 * s0 + 0.9 * np.cos(3.0 * s0)
    qdd = a2 - 2.7 * np.sin(3.0 * s0)
    omega, alpha, spec = (
        v[0].numpy() for v in tree.link_motion(q_at(s0), qd, qdd, "tool_tip")
    )

    def pose(s: float) -> tuple[np.ndarray, np.ndarray]:
        r, p = tree.link_poses(q_at(s), ("tool_tip",))
        return r[0, 0].numpy(), p[0, 0].numpy()

    def omega_world(s: float) -> np.ndarray:
        (rp, _), (rm, _), (r, _) = pose(s + h), pose(s - h), pose(s)
        w = r.T @ ((rp - rm) / (2.0 * h))
        return r @ np.array([w[2, 1], w[0, 2], w[1, 0]])

    r0, p0 = pose(s0)
    acc = (pose(s0 + h)[1] - 2.0 * p0 + pose(s0 - h)[1]) / h**2
    assert spec == pytest.approx(r0.T @ (acc - np.array([0.0, 0.0, -G])), abs=1e-5)
    assert omega == pytest.approx(r0.T @ omega_world(s0), abs=1e-6)
    d_omega = (omega_world(s0 + h) - omega_world(s0 - h)) / (2.0 * h)
    assert alpha == pytest.approx(r0.T @ d_omega, abs=1e-4)
    # The fixed base feels gravity alone.
    w0, al0, sf0 = tree.link_motion(q_at(s0), qd, qdd, "base_link")
    assert float(w0.abs().max()) == 0.0 and float(al0.abs().max()) == 0.0
    assert sf0[0].numpy() == pytest.approx([0.0, 0.0, G])


def test_all_points_at_once_match_one_point_at_a_time() -> None:
    tree = KinematicTree(parse_urdf(BRANCH_URDF))
    q = np.stack(_rng_states(tree, 11))  # a batch of three configurations
    links = tuple(lk.name for lk in tree.model.links)  # includes the fixed base
    points = tuple((name, (0.01 * k, -0.02, 0.03)) for k, name in enumerate(links))
    pos, jac = tree.points_jacobian(q, points)
    assert pos.shape == (3, len(points), 3) and jac.shape == (3, len(points), 3, tree.n)
    for i, (name, local) in enumerate(points):
        p_one, j_one, _ = tree.point_jacobian(q, name, local)
        assert torch.allclose(pos[:, i], p_one, atol=1e-14)
        assert torch.allclose(jac[:, i], j_one, atol=1e-14)


def test_remembered_poses_follow_the_configuration_and_keep_gradients() -> None:
    tree = KinematicTree(load_builtin_robot("demo_arm_6dof"))
    q0, _, _ = _rng_states(tree, 5)
    q = torch.tensor(q0)
    first = tree.body_poses(q)[1].clone()
    q[0] += 0.3  # changed in place: the remembered poses must not be reused
    moved = tree.body_poses(q)[1]
    assert not torch.allclose(first, moved)
    fresh = KinematicTree(tree.model).body_poses(q)[1]
    assert torch.equal(moved, fresh)
    # Same values, but now with gradients: computed afresh, so autograd reaches q.
    q_grad = q.clone().requires_grad_(True)
    tree.potential_energy(q_grad).sum().backward()
    assert q_grad.grad is not None and float(q_grad.grad.abs().max()) > 0.0


def test_a_robot_without_link_masses_refuses_dynamics_with_the_links_named() -> None:
    data = (
        b'<robot name="r"><link name="a"/><link name="b"/>'
        b'<joint name="j" type="revolute"><parent link="a"/><child link="b"/>'
        b'<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>'
    )
    tree = KinematicTree(parse_urdf(data))
    with pytest.raises(DynamicsUnavailableError, match="b"):
        tree.forward_dynamics([0.0], [0.0], [0.0])


def test_light_damped_links_stay_stable_at_control_rate_steps() -> None:
    tree = KinematicTree(load_builtin_robot("demo_arm_6dof"))
    q = torch.zeros(1, 6, dtype=torch.float64)
    qd = torch.full((1, 6), 5.0, dtype=torch.float64)
    tau = torch.zeros_like(q)
    for _ in range(200):
        q, qd = semi_implicit_euler_step(tree, q, qd, tau, 0.01)
    assert torch.isfinite(q).all() and torch.isfinite(qd).all()


# ---------------------------------------------------------------------------------------------
# Independent references, only where they happen to be installed
# ---------------------------------------------------------------------------------------------

_DEMO_URDF = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "piginot"
    / "robotics"
    / "data"
    / "demo_arm_6dof.urdf"
)


@pytest.mark.parametrize("which", ["demo", "branch"])
def test_dynamics_and_jacobians_agree_with_pinocchio(
    which: str, tmp_path: Path
) -> None:
    pin = pytest.importorskip("pinocchio")
    if which == "demo":
        path, tool = _DEMO_URDF, "tool_tip"
    else:
        # Pinocchio stores a continuous joint as (cos, sin); compare with a revolute one.
        path = tmp_path / "branch.urdf"
        path.write_bytes(
            BRANCH_URDF.replace(b'type="continuous"', b'type="revolute"').replace(
                b'<axis xyz="0 0 1"/><mimic joint="ja"/>',
                b'<axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/>',
            )
        )
        tool = "finger_a"
    model = parse_urdf(path.read_bytes())
    tree = KinematicTree(model)
    pm = pin.buildModelFromUrdf(str(path))
    pd = pm.createData()
    pm.gravity.linear = np.array([0.0, 0.0, -G])
    assert pm.nq == tree.n
    fid = pm.getFrameId(tool)
    rng = np.random.default_rng(1)
    for _ in range(3):
        q, qd, qdd = (rng.uniform(-1, 1, tree.n) for _ in range(3))
        tau_ref = pin.rnea(pm, pd, q, qd, qdd)
        m_ref = pin.crba(pm, pd, q)
        m_ref = np.triu(m_ref) + np.triu(m_ref, 1).T
        pin.forwardKinematics(pm, pd, q)
        pin.updateFramePlacements(pm, pd)
        j_ref = pin.computeFrameJacobian(pm, pd, q, fid, pin.LOCAL_WORLD_ALIGNED)
        point, jlin, jang = tree.point_jacobian(q, tool)
        damping = (
            tree.damping.numpy() * 0.0
        )  # Pinocchio's RNEA has no joint damping either
        assert np.allclose(
            tree.inverse_dynamics(q, qd, qdd)[0].numpy() + damping, tau_ref, atol=1e-10
        )
        assert np.allclose(tree.mass_matrix(q)[0].numpy(), m_ref, atol=1e-10)
        assert np.allclose(point[0].numpy(), pd.oMf[fid].translation, atol=1e-12)
        assert np.allclose(jlin[0].numpy(), j_ref[:3], atol=1e-10)
        assert np.allclose(jang[0].numpy(), j_ref[3:], atol=1e-10)


def test_mass_matrix_and_bias_agree_with_mujoco() -> None:
    mujoco = pytest.importorskip("mujoco")
    mm = mujoco.MjModel.from_xml_string(ARM_MJCF.decode())
    mm.opt.gravity[:] = (0.0, 0.0, -G)  # MuJoCo defaults to 9.81
    d = mujoco.MjData(mm)
    tree = KinematicTree(parse_mjcf(ARM_MJCF))
    assert mm.nv == tree.n
    rng = np.random.default_rng(2)
    for _ in range(3):
        # Stay inside the joint limits: MuJoCo adds limit forces outside them.
        q = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.01, 0.09)])
        qd = rng.uniform(-1, 1, 3)
        d.qpos[:] = q
        d.qvel[:] = qd
        d.qacc[:] = 0.0
        mujoco.mj_inverse(mm, d)
        m_ref = np.zeros((3, 3))
        mujoco.mj_fullM(mm, d, m_ref)
        assert np.allclose(tree.mass_matrix(q)[0].numpy(), m_ref, atol=1e-10)
        # mj_inverse subtracts the passive (damping) force; add it back for the pure bias.
        bias_ref = d.qfrc_inverse + d.qfrc_passive
        bias = tree.bias_forces(q, qd)[0].numpy()
        assert np.allclose(bias, bias_ref, atol=1e-9)
