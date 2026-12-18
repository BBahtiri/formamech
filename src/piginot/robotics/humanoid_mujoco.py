"""The standing robot in MuJoCo: the same controller, MuJoCo's floor and integrator as the plant.

:class:`MujocoContactPlant` steps the free-base robot in MuJoCo instead of the native compliant
floor of :class:`~piginot.robotics.floating_base.NativeContactPlant`. The robot is the MJCF of
:func:`~piginot.robotics.robot_export.write_mjcf` (the file ``export.robot_model`` hands on) with
three changes:

* the six base coordinates of :func:`~piginot.robotics.floating_base.free_base_model` become six
  joints of the base body, in the same order (slides along x, y, z, then yaw, pitch, roll), so a
  state means the same in both simulators and the controller reads MuJoCo's state directly;
* a floor plane and one small sphere per contact point are added, and every other shape is made
  non-colliding, so MuJoCo touches the floor where the native plant does;
* the motor actuators are replaced by drives with the same gains as the native plant's, which
  MuJoCo's ``implicitfast`` integrator treats implicitly; the controller's torques go in as
  generalised forces.

MuJoCo resolves contact as a soft constraint with its own friction cone, not as a penalty spring,
so the two plants agreeing is evidence that the controller's result does not hinge on one contact
model. Neither says how the real robot stands.

MuJoCo (Apache-2.0) is an optional dependency: ``pip install 'formamech[sim-mujoco]'``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.robotics.floating_base import (
    FREE_BASE_JOINTS,
    ContactPoint,
    ContactState,
    GroundContact,
)
from piginot.robotics.rigid_body import DTYPE, KinematicTree, Tensor
from piginot.robotics.robot_model import RobotModel

FloatArray = NDArray[np.float64]

CONTACT_SPHERE_RADIUS_M: Final = 0.005
_FLOOR: Final = "formamech_floor"


def _f(v: float) -> str:
    return repr(float(v))


def stand_mjcf(
    fixed_model: RobotModel,
    points: Sequence[ContactPoint],
    ground: GroundContact,
    *,
    dt_s: float,
    drive_gains: Mapping[str, tuple[float, float]],
) -> bytes:
    """MJCF of the robot with a free base, a floor, contact spheres and implicit drives.

    ``fixed_model`` is the robot with its base pinned (as imported); ``drive_gains`` maps each of
    its moving joints to the drive's ``(kp, kd)``.
    """
    from piginot.robotics.robot_export import write_mjcf

    data, _, _ = write_mjcf(fixed_model)
    root = ET.fromstring(data)
    option = root.find("option")
    if option is None:  # pragma: no cover - write_mjcf always writes it
        option = ET.SubElement(root, "option")
    option.set("timestep", _f(dt_s))
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")
    world = root.find("worldbody")
    if world is None:  # pragma: no cover - write_mjcf always writes it
        raise ValueError("the MJCF has no worldbody")
    for geom in root.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    ET.SubElement(
        world,
        "geom",
        {
            "name": _FLOOR,
            "type": "plane",
            "size": "0 0 1",
            "contype": "0",
            "conaffinity": "1",
            "friction": f"{_f(ground.friction_mu)} 0.005 0.0001",
        },
    )
    bodies = {b.get("name"): b for b in root.iter("body")}
    base = bodies.get(fixed_model.base_link)
    if base is None:
        raise ValueError(
            f"the MJCF has no body for the base link {fixed_model.base_link!r}"
        )
    axes = ("1 0 0", "0 1 0", "0 0 1", "0 0 1", "0 1 0", "1 0 0")
    for k, name in enumerate(FREE_BASE_JOINTS):
        base_joint = ET.Element(
            "joint",
            {
                "name": name,
                "type": "slide" if k < 3 else "hinge",
                "axis": axes[k],
                "limited": "false",
                "pos": "0 0 0",
            },
        )
        base.insert(k, base_joint)
    for i, c in enumerate(points):
        body = bodies.get(c.link)
        if body is None:
            raise ValueError(f"the MJCF has no body for the contact link {c.link!r}")
        # The sphere's bottom is the contact point when the link is upright.
        centre = (c.point_m[0], c.point_m[1], c.point_m[2] + CONTACT_SPHERE_RADIUS_M)
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"formamech_contact_{i}",
                "type": "sphere",
                "size": _f(CONTACT_SPHERE_RADIUS_M),
                "pos": " ".join(_f(v) for v in centre),
                "contype": "1",
                "conaffinity": "0",
                "friction": f"{_f(ground.friction_mu)} 0.005 0.0001",
            },
        )
    for act in root.findall("actuator"):
        root.remove(act)
    act = ET.SubElement(root, "actuator")
    for joint in fixed_model.moving_joints:
        kp, kd = (float(v) for v in drive_gains[joint.name])
        # force = kp ctrl - kp q - kd qd, with ctrl the drive's target (a position when kp > 0,
        # a velocity scaled by kd / kp otherwise; see MujocoContactPlant.step).
        ET.SubElement(
            act,
            "general",
            {
                "name": f"{joint.name}_drive",
                "joint": joint.name,
                "gaintype": "fixed",
                "gainprm": "1",
                "biastype": "affine",
                "biasprm": f"0 {_f(-kp)} {_f(-kd)}",
                "ctrllimited": "false",
            },
        )
    return bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))


class MujocoContactPlant:
    """The free robot on MuJoCo's floor, with the same interface as the native plant."""

    name: Final = "mujoco"

    def __init__(
        self,
        fixed_model: RobotModel,
        tree: KinematicTree,
        points: Sequence[ContactPoint],
        ground: GroundContact,
        *,
        dt_s: float,
        drive_kp: Tensor,
        drive_kd: Tensor,
    ) -> None:
        """``drive_kp`` and ``drive_kd`` are the drive gains per coordinate of ``tree`` (zero on
        the base), the same the run passes to :meth:`step`."""
        import mujoco  # type: ignore[import-untyped,import-not-found,unused-ignore]  # no stubs

        self._mj = mujoco
        self.tree = tree
        self.points = tuple(points)
        self.ground = ground
        self._spec = tuple((c.link, c.point_m) for c in self.points)
        self._kp = drive_kp.detach().numpy().copy()
        self._kd = drive_kd.detach().numpy().copy()
        gains = {
            name: (float(self._kp[k]), float(self._kd[k]))
            for k, name in enumerate(tree.joint_names)
        }
        self.xml = stand_mjcf(fixed_model, points, ground, dt_s=dt_s, drive_gains=gains)
        self.model = mujoco.MjModel.from_xml_string(self.xml.decode("utf-8"))
        self.data = mujoco.MjData(self.model)
        self.version = str(mujoco.__version__)
        self.dt_s = float(dt_s)
        names = list(tree.joint_names)
        qadr: list[int] = []
        vadr: list[int] = []
        for name in names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"MuJoCo's model has no joint {name!r}")
            qadr.append(int(self.model.jnt_qposadr[jid]))
            vadr.append(int(self.model.jnt_dofadr[jid]))
        if self.model.nv != len(names):
            raise ValueError(
                f"MuJoCo's model moves {self.model.nv} coordinates; the run moves {len(names)}"
            )
        self._qadr = np.asarray(qadr)
        self._vadr = np.asarray(vadr)
        act_joint = [int(self.model.actuator_trnid[a, 0]) for a in range(self.model.nu)]
        self._act_coord = np.asarray(
            [
                names.index(
                    str(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j))
                )
                for j in act_joint
            ]
        )
        self._geom_point = {
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, f"formamech_contact_{i}"
            ): i
            for i in range(len(self.points))
        }
        self._floor = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, _FLOOR)
        self._started = False

    def contact_kinematics(
        self, q: Tensor, qd: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        pos, jac = self.tree.points_jacobian(q[None, :], self._spec)
        jac = jac[0]
        return pos[0], torch.einsum("pin,n->pi", jac, qd), jac

    def _forces(self) -> FloatArray:
        mj = self._mj
        out = np.zeros((len(self.points), 3))
        local = np.zeros(6)
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            g1, g2 = int(con.geom1), int(con.geom2)
            if self._floor not in (g1, g2):
                continue
            point = self._geom_point.get(g2 if g1 == self._floor else g1)
            if point is None:
                continue
            mj.mj_contactForce(self.model, self.data, c, local)
            frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
            world = frame.T @ local[:3]  # the force geom1 puts on geom2
            out[point] += world if g1 == self._floor else -world
        return out

    def step(
        self,
        q: Tensor,
        qd: Tensor,
        tau: Tensor,
        dt_s: float,
        *,
        external: Tensor | None = None,
        drive: tuple[Tensor, Tensor, Tensor] | None = None,
        drive_velocity: Tensor | None = None,
        dynamics: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, ContactState]:
        """One MuJoCo step; ``drive`` must carry the gains the plant was built with."""
        mj = self._mj
        if abs(dt_s - self.dt_s) > 1e-12:
            raise ValueError("the MuJoCo plant was built for another time step")
        d = self.data
        d.qpos[self._qadr] = q.detach().numpy()
        d.qvel[self._vadr] = qd.detach().numpy()
        gen = tau.detach().numpy().copy()
        if external is not None:
            gen = gen + external.detach().numpy()
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[self._vadr] = gen
        ctrl = np.zeros(self.model.nu)
        if drive is not None:
            kp, kd, q_ref = (v.detach().numpy() for v in drive)
            for a, k in enumerate(self._act_coord):
                if not (
                    np.isclose(kp[k], self._kp[k]) and np.isclose(kd[k], self._kd[k])
                ):
                    raise ValueError(
                        "the drive gains differ from those the MuJoCo plant was built with"
                    )
                target = kp[k] * q_ref[k]
                if drive_velocity is not None:
                    target += kd[k] * float(drive_velocity[k])
                ctrl[a] = target
        d.ctrl[:] = ctrl
        if dynamics is not None:
            pos, vel = dynamics[2], dynamics[3]
        else:
            pos, vel, _ = self.contact_kinematics(q, qd)
        mj.mj_step(self.model, self.data)
        forces = self._forces()
        q_next = torch.as_tensor(d.qpos[self._qadr].copy(), dtype=DTYPE)
        qd_next = torch.as_tensor(d.qvel[self._vadr].copy(), dtype=DTYPE)
        state = ContactState(
            forces_n=forces,
            positions_m=pos.detach().numpy().copy(),
            velocities_m_per_s=vel.detach().numpy().copy(),
        )
        return q_next, qd_next, state


def plant_info(plant: MujocoContactPlant) -> dict[str, Any]:
    """What a report says about the MuJoCo plant it used."""
    import hashlib

    return {
        "mujoco_version": plant.version,
        "integrator": "implicitfast",
        "cone": "elliptic",
        "contact_sphere_radius_mm": 1000.0 * CONTACT_SPHERE_RADIUS_M,
        "mjcf_sha256": hashlib.sha256(plant.xml).hexdigest(),
    }


__all__ = ("CONTACT_SPHERE_RADIUS_M", "MujocoContactPlant", "plant_info", "stand_mjcf")
