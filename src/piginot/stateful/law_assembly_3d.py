"""Internal forces and tangent of a mesh whose material remembers its past."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from piginot.fem.backend_3d import TorchFemBackend3D
from piginot.fem.tangent_assembly_3d import (
    MIN_DET_F,
    ElementSums,
    TangentPattern3D,
    deformation_gradient_3d,
)
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.stateful.constitutive import ConstitutiveModel, GuidedConstitutiveModel

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class LawAssembly:
    """A mesh in one trial state. Densities are integrated over the part (N mm)."""

    internal_force: FloatArray  # (3 N,)
    tangent: csr_matrix | None  # when it was asked for
    piola: FloatArray  # (E, Q, 3, 3)
    gradient: FloatArray  # (E, Q, 3, 3)
    state: Mapping[str, torch.Tensor]
    potential: float
    free_energy: float
    dissipation: float  # of the step
    min_det_f: float
    #: Rules of the material that this state breaks.
    broken_rules: tuple[str, ...]
    #: ``dP/dF`` ``(E, Q, 3, 3, 3, 3)`` of the laws that can be guided, for the next trial.
    #: It only has to tell about where that leads, so half the digits do.
    point_tangent: torch.Tensor | None = None

    def expected_stress(self, part: slice, gradient: torch.Tensor) -> torch.Tensor:
        """Kirchhoff stress at ``gradient`` ``(e, Q, 3, 3)``, from this state's tangent."""
        stress = torch.from_numpy(self.piola[part])
        if self.point_tangent is not None:
            step = (gradient - torch.from_numpy(self.gradient[part])).float()
            by_step = (
                self.point_tangent[part].flatten(-2)
                @ step.flatten(-2)[..., None, :, None]
            )
            stress = stress + by_step[..., 0]
        return stress @ gradient.transpose(-1, -2)

    @property
    def admissible(self) -> bool:
        return not self.broken_rules

    @property
    def stiffness(self) -> csr_matrix:
        if self.tangent is None:
            raise ValueError("this state was assembled without its tangent")
        return self.tangent


@dataclass(frozen=True, slots=True)
class LawOfElements:
    """The material law of the elements from ``first`` up to, but not with, ``end``."""

    law: ConstitutiveModel
    first: int
    end: int


class LawMesh3D:
    """A mesh with a material law, ready to be assembled again and again."""

    def __init__(
        self, mesh: CanonicalMesh3D, law: ConstitutiveModel | Sequence[LawOfElements]
    ) -> None:
        """``law``: one for all, or one for every run of elements of a mesh of parts."""
        self.mesh = mesh
        n_cells = len(mesh.cells)
        self.laws = (
            tuple(law)
            if isinstance(law, Sequence)
            else (LawOfElements(law, 0, n_cells),)
        )
        ends = [0, *(run.end for run in self.laws)]
        if [run.first for run in self.laws] != ends[:-1] or ends[-1] != n_cells:
            raise ValueError("every element needs exactly one law, in their order")
        self.cells, self.d_phys, self.w_vol, self.cell_volumes = (
            TorchFemBackend3D()._element_geometry(mesh)
        )
        self.pattern = TangentPattern3D.from_cells(self.cells, len(mesh.nodes))

    @property
    def model_id(self) -> str:
        return " + ".join(
            dict.fromkeys(run.law.state_schema.model_id for run in self.laws)
        )

    def initial_state(self) -> dict[str, torch.Tensor]:
        """What every law remembers at rest. Zero where another law holds."""
        n_cells, n_quad = self.w_vol.shape
        out: dict[str, torch.Tensor] = {}
        for run in self.laws:
            own = run.law.initial_state(
                (run.end - run.first, n_quad), dtype=torch.float64
            )
            for name, values in own.items():
                whole = out.setdefault(
                    name, torch.zeros((n_cells, *values.shape[1:]), dtype=values.dtype)
                )
                whole[run.first : run.end] = values
        return out

    def assemble(
        self,
        u_vec: FloatArray,
        old_gradient: FloatArray,
        old_state: Mapping[str, torch.Tensor],
        dt_s: float,
        *,
        temperature_k: FloatArray | None = None,
        tangent: bool = True,
        after: LawAssembly | None = None,
        left: FloatArray | None = None,
    ) -> LawAssembly:
        """The part at ``u_vec``, one step of ``dt_s`` after the old state.

        ``after``: the state that the iteration comes from. A law that can be guided then
        gives the tangent for the iteration, and not quite its own. ``left``: share of the
        section that damage leaves at each point, ``(E, Q)``. Forces and energies are those
        of what is left, and ``piola`` is the stress in it.
        """
        gradient = deformation_gradient_3d(u_vec, self.cells, self.d_phys)
        min_det = float(np.min(np.linalg.det(gradient)))
        n_dofs = self.pattern.n_dofs
        # Written so that a determinant that is not a number is turned away as well.
        if not min_det > MIN_DET_F or not np.all(np.isfinite(gradient)):
            return LawAssembly(
                internal_force=np.zeros(n_dofs, dtype=np.float64),
                tangent=csr_matrix((n_dofs, n_dofs), dtype=np.float64),
                piola=np.zeros_like(gradient),
                gradient=gradient,
                state=old_state,
                potential=math.inf,
                free_energy=math.inf,
                dissipation=0.0,
                min_det_f=min_det,
                broken_rules=("det_f_positive",),
            )
        sums = ElementSums(self.cells, self.d_phys, self.w_vol, self.pattern)
        piola = np.empty_like(gradient)
        new_state = {name: torch.zeros_like(old) for name, old in old_state.items()}
        potential = free_energy = dissipation = 0.0
        guided = tangent and any(
            isinstance(run.law, GuidedConstitutiveModel) for run in self.laws
        )
        point_tangent = (
            torch.zeros((*gradient.shape, 3, 3), dtype=torch.float32)
            if guided
            else None
        )
        broken: set[str] = set()
        with torch.no_grad():
            for run in self.laws:
                names = [v.name for v in run.law.state_schema.variables]
                for part in sums.slices(run.first, run.end):
                    f_old = torch.from_numpy(old_gradient[part])
                    f_new = torch.from_numpy(gradient[part])
                    old = {name: old_state[name][part] for name in names}
                    heat = (
                        None
                        if temperature_k is None
                        else torch.from_numpy(temperature_k[part])
                    )
                    if after is not None and isinstance(
                        run.law, GuidedConstitutiveModel
                    ):
                        update = run.law.guided_update(
                            f_old,
                            f_new,
                            old,
                            dt_s,
                            after.expected_stress(part, f_new),
                            temperature=heat,
                        )
                    else:
                        update = run.law.update(
                            f_old, f_new, old, dt_s, temperature=heat
                        )
                    if point_tangent is not None:
                        point_tangent[part] = update.algorithmic_tangent.float()
                    weights = torch.from_numpy(self.w_vol[part])
                    stress, stiffness = update.stress, update.algorithmic_tangent
                    if left is not None:
                        whole = torch.from_numpy(left[part])
                        weights = weights * whole
                        stress = stress * whole[..., None, None]
                        stiffness = stiffness * whole[..., None, None, None, None]
                    piola[part] = update.stress.numpy()
                    for name, new in update.state_new.items():
                        new_state[name][part] = new
                    potential += float(
                        torch.sum(update.incremental_potential * weights)
                    )
                    free_energy += float(torch.sum(update.free_energy * weights))
                    dissipation += float(torch.sum(update.dissipation * weights))
                    broken.update(
                        rule for rule, kept in update.guards.items() if not kept
                    )
                    sums.add(part, stress, stiffness if tangent else None)
        return LawAssembly(
            internal_force=sums.force(),
            tangent=sums.matrix() if tangent else None,
            piola=piola,
            gradient=gradient,
            state=new_state,
            potential=potential,
            free_energy=free_energy,
            dissipation=dissipation,
            min_det_f=min_det,
            broken_rules=tuple(sorted(broken)),
            point_tangent=point_tangent,
        )


__all__ = ("LawAssembly", "LawMesh3D", "LawOfElements")
