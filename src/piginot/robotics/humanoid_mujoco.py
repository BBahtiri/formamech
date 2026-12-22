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
from numpy.typing import NDArray

from piginot.robotics.floating_base import (
    FREE_BASE_JOINTS,
    ContactPlant,
    ContactPoint,
    ContactState,
    Drive,
    GroundContact,
)
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.tree_state import TreeState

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


class MujocoContactPlant(ContactPlant):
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
        drive_kp: FloatArray,
        drive_kd: FloatArray,
    ) -> None:
        """``drive_kp`` and ``drive_kd`` are the drive gains per coordinate of ``tree`` (zero on
        the base), the same the run passes to :meth:`step`."""
        import mujoco  # type: ignore[import-untyped,import-not-found,unused-ignore]  # no stubs

        super().__init__(tree, points, ground)
        self._mj = mujoco
        self._kp = drive_kp.copy()
        self._kd = drive_kd.copy()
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
        state: TreeState,
        tau: FloatArray,
        dt_s: float,
        *,
        external: FloatArray | None = None,
        drive: Drive | None = None,
        drive_velocity: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray, ContactState]:
        """One MuJoCo step; ``drive`` must carry the gains the plant was built with."""
        mj = self._mj
        if abs(dt_s - self.dt_s) > 1e-12:
            raise ValueError("the MuJoCo plant was built for another time step")
        d = self.data
        d.qpos[self._qadr] = state.q
        d.qvel[self._vadr] = state.qd
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[self._vadr] = tau if external is None else tau + external
        ctrl = np.zeros(self.model.nu)
        if drive is not None:
            kp, kd, q_ref = drive
            if not (np.allclose(kp, self._kp) and np.allclose(kd, self._kd)):
                raise ValueError(
                    "the drive gains differ from those the MuJoCo plant was built with"
                )
            target = kp * q_ref
            if drive_velocity is not None:
                target = target + kd * drive_velocity
            ctrl = target[self._act_coord]
        d.ctrl[:] = ctrl
        mj.mj_step(self.model, d)
        return (
            np.array(d.qpos[self._qadr], dtype=np.float64),
            np.array(d.qvel[self._vadr], dtype=np.float64),
            ContactState(self._forces(), state.points_m, state.points_velocity_m_s),
        )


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
