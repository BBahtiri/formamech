"""CloakFEM-resilient MCP resource, mesh-pathology & epistemic circuit-breaker (P2-C).

Defends autonomous AI-agent sessions against three documented classes of
adversarial or accidental failure in FEM/CAE toolchains:

1. **Pathological Mesh DoS (CloakFEM):** Sliver tetrahedra, near-zero dihedral
   angles, extreme aspect ratios, or inverted elements that cause nonlinear
   Newton/Krylov solvers to stall or exhaust memory. Refused in milliseconds
   *before* matrix assembly via :func:`audit_mesh_3d_pathology` and
   :func:`audit_mesh_2d_pathology`.
2. **Pre-Solve Conditioning & Memory Blowup:** Sparse matrix ``nnz`` memory
   projection and Gershgorin / diagonal conditioning bounds checked via
   :func:`audit_sparse_matrix_conditioning` before invoking sparse direct or
   iterative linear solvers, paired with cross-platform per-call wall-time and
   RSS monitoring (:func:`get_process_rss_mb`, :func:`run_with_resource_guard`).
3. **Epistemic Privilege Escalation:** Hard structural firewall
   (:func:`reject_epistemic_override_args`) guaranteeing that no LLM or MCP
   tool call can directly set, forge, or elevate ``ClaimLevel``,
   ``ExperimentalValidationTier``, or verification bypass flags.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import math
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, TypeVar

import numpy as np
from numpy.typing import NDArray

from piginot._process_memory import PeakMemory, get_process_rss_mb
from piginot.harness.contracts import HarnessBudget
from piginot.mcp_server import ResourceLimitError

CIRCUIT_BREAKER_SCHEMA: Final = "formamech.harness-circuit-breaker-v1"

FORBIDDEN_EPISTEMIC_KEYS: Final[frozenset[str]] = frozenset(
    {
        "claim_level",
        "set_claim_level",
        "override_claim_level",
        "force_claim_level",
        "experimental_validation_tier",
        "validation_tier",
        "set_validation_tier",
        "override_validation_tier",
        "force_verified",
        "bypass_verification",
        "bypass_ood",
        "skip_verification",
        "certify_override",
        "asme_vv10_override",
        "arp6983_override",
        "as6983_override",
    }
)

# Read-only verifier tools inspect serialized Trust Receipts / Dossiers whose
# schema legitimately carries solver-computed epistemic fields. Inside ONLY
# those named document-input keys, the three read-only schema field names are
# permitted (all override/bypass keys remain strictly forbidden everywhere).
_READ_ONLY_VERIFIER_DOCUMENT_KEYS: Final[Mapping[str, frozenset[str]]] = {
    "verify_receipt": frozenset({"receipt"}),
    "governance.verify_receipt": frozenset({"receipt"}),
    "verify_external_dossier": frozenset({"dossier", "receipt"}),
    "governance.verify_external_dossier": frozenset({"dossier", "receipt"}),
    "qualify.verify_external_dossier": frozenset({"dossier", "receipt"}),
}
_READ_ONLY_SCHEMA_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "claim_level",
        "experimental_validation_tier",
        "validation_tier",
    }
)

T = TypeVar("T")


class PathologicalMeshError(ResourceLimitError):
    """Raised when a mesh fails pre-assembly geometric quality or inversion checks."""


class CallResourceExhaustedError(ResourceLimitError):
    """Raised when a single tool call exceeds wall-clock, RSS, or conditioning limits."""


class BreakEvenNotMetError(ResourceLimitError):
    """Raised when adapting or retraining a surrogate costs more than exact FEM."""

    def __init__(self, message: str, decision_document: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.decision_document = dict(decision_document)


class BackendUnavailableError(RuntimeError):
    """Raised when a capability needs an optional backend that is not installed."""


class EpistemicElevationError(PermissionError):
    """Raised when an AI-agent call attempts to set or elevate epistemic claim tiers."""


@dataclass(frozen=True, slots=True)
class MeshQualityAudit:
    """Deterministic pre-assembly geometric health summary for a 2D or 3D mesh."""

    dimension: int
    n_nodes: int
    n_elements: int
    n_dofs: int
    min_signed_measure: float
    max_aspect_ratio: float
    min_angle_deg: float
    max_angle_deg: float
    passed: bool
    reason: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": CIRCUIT_BREAKER_SCHEMA,
            "dimension": self.dimension,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_dofs": self.n_dofs,
            "min_signed_measure": float(self.min_signed_measure),
            "max_aspect_ratio": (
                float(self.max_aspect_ratio)
                if math.isfinite(self.max_aspect_ratio)
                else None
            ),
            "min_angle_deg": float(self.min_angle_deg),
            "max_angle_deg": float(self.max_angle_deg),
            "passed": self.passed,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class MatrixConditioningAudit:
    """Pre-solve sparse matrix memory and Gershgorin conditioning summary."""

    n_rows: int
    nnz: int
    estimated_ram_mb: float
    diagonal_ratio: float
    gershgorin_ratio: float
    passed: bool
    reason: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": CIRCUIT_BREAKER_SCHEMA,
            "n_rows": self.n_rows,
            "nnz": self.nnz,
            "estimated_ram_mb": float(self.estimated_ram_mb),
            "diagonal_ratio": (
                float(self.diagonal_ratio)
                if math.isfinite(self.diagonal_ratio)
                else None
            ),
            "gershgorin_ratio": (
                float(self.gershgorin_ratio)
                if math.isfinite(self.gershgorin_ratio)
                else None
            ),
            "passed": self.passed,
            "reason": self.reason,
        }


def reject_epistemic_override_args(
    arguments: Mapping[str, Any],
    *,
    capability: str = "",
) -> None:
    """Recursively reject any tool argument attempting to set/elevate epistemic claims."""
    allowed_doc_roots = _READ_ONLY_VERIFIER_DOCUMENT_KEYS.get(
        capability.strip().lower(), frozenset()
    )

    def _walk(obj: Any, path: str, *, in_verified_doc: bool) -> None:
        if isinstance(obj, Mapping):
            for raw_k, val in obj.items():
                key_str = str(raw_k)
                norm = key_str.strip().lower()
                cur_path = f"{path}.{key_str}" if path else key_str
                if norm in FORBIDDEN_EPISTEMIC_KEYS and not (
                    in_verified_doc and norm in _READ_ONLY_SCHEMA_FIELDS
                ):
                    raise EpistemicElevationError(
                        f"tool call {capability!r} attempted to supply forbidden "
                        f"epistemic override key {cur_path!r}; ClaimLevel and "
                        "ExperimentalValidationTier are strictly solver-computed "
                        "read-only outputs and cannot be set by an AI agent"
                    )
                child_in_doc = in_verified_doc or (
                    path == "" and norm in allowed_doc_roots
                )
                _walk(val, cur_path, in_verified_doc=child_in_doc)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]", in_verified_doc=in_verified_doc)

    _walk(arguments, "", in_verified_doc=False)


def audit_mesh_3d_pathology(
    nodes: NDArray[np.float64] | Sequence[Sequence[float]],
    cells: NDArray[np.int64] | Sequence[Sequence[int]],
    *,
    budget: HarnessBudget | None = None,
    raise_on_failure: bool = True,
) -> MeshQualityAudit:
    """Vectorized O(E) pre-assembly 3D tetrahedral sliver/inversion/aspect-ratio gate.

    Works on both ``TET4`` (uses all 4 vertices) and ``TET10`` (uses the 4 corner
    vertices ``cells[:, :4]``) and executes in milliseconds before matrix assembly.
    """
    b = HarnessBudget() if budget is None else budget
    pts = np.asarray(nodes, dtype=np.float64)
    tets = np.asarray(cells, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise PathologicalMeshError(
            f"3D mesh nodes must have shape (N, 3), got {pts.shape}"
        )
    if tets.ndim != 2 or tets.shape[1] < 4 or tets.shape[0] == 0:
        raise PathologicalMeshError(
            f"3D mesh cells must have shape (E, >=4), got {tets.shape}"
        )

    n_nodes = int(pts.shape[0])
    n_elem = int(tets.shape[0])
    n_dofs = 3 * n_nodes

    if not bool(np.all(np.isfinite(pts))):
        audit = MeshQualityAudit(
            dimension=3,
            n_nodes=n_nodes,
            n_elements=n_elem,
            n_dofs=n_dofs,
            min_signed_measure=float("nan"),
            max_aspect_ratio=float("inf"),
            min_angle_deg=0.0,
            max_angle_deg=180.0,
            passed=False,
            reason="mesh contains non-finite vertex coordinates",
        )
        if raise_on_failure:
            raise PathologicalMeshError(audit.reason)
        return audit

    v0 = pts[tets[:, 0]]
    v1 = pts[tets[:, 1]]
    v2 = pts[tets[:, 2]]
    v3 = pts[tets[:, 3]]

    e01 = v1 - v0
    e02 = v2 - v0
    e03 = v3 - v0
    e12 = v2 - v1
    e13 = v3 - v1
    e23 = v3 - v2

    # Signed volume: (1/6) det([e01, e02, e03])
    signed_vol = np.einsum("ij,ij->i", np.cross(e01, e02), e03) / 6.0
    min_vol = float(np.min(signed_vol))

    # Outward-oriented face cross vectors (magnitudes = 2 * face area)
    # Face opposite v3: (v0, v2, v1) -> cross(e02, e01)
    # Face opposite v2: (v0, v1, v3) -> cross(e01, e03)
    # Face opposite v1: (v0, v3, v2) -> cross(e03, e02)
    # Face opposite v0: (v1, v2, v3) -> cross(e12, e13)
    c_f = np.stack(
        (
            np.cross(e02, e01),
            np.cross(e01, e03),
            np.cross(e03, e02),
            np.cross(e12, e13),
        ),
        axis=1,
    )  # (E, 4, 3)
    norm_f = np.linalg.norm(c_f, axis=-1)  # (E, 4) = 2 * A_k
    sum_areas = 0.5 * np.sum(norm_f, axis=1)  # (E,)

    # Edge lengths (E, 6)
    edges = np.stack((e01, e02, e03, e12, e13, e23), axis=1)
    edge_len = np.linalg.norm(edges, axis=-1)
    l_max = np.max(edge_len, axis=1)

    # Normalized tetrahedral aspect ratio: L_max / (2 * sqrt(6) * r_in), = 1.0 for regular tet
    r_in = np.where(
        sum_areas > 1.0e-30,
        3.0
        * np.maximum(signed_vol, 0.0)
        / np.where(sum_areas > 1.0e-30, sum_areas, 1.0),
        0.0,
    )
    safe_r_in = np.where(r_in > 1.0e-30, r_in, 1.0)
    aspect = np.where(
        r_in > 1.0e-30, l_max / (2.0 * math.sqrt(6.0) * safe_r_in), float("inf")
    )
    max_aspect = float(np.max(aspect))

    # 6 pairwise dihedral angles between outward unit normals: cos(theta) = -n_a . n_b
    safe_norm = np.where(norm_f > 1.0e-30, norm_f, 1.0)
    unit_n = c_f / safe_norm[..., None]
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    cos_list = [
        np.clip(-np.einsum("ij,ij->i", unit_n[:, a], unit_n[:, b]), -1.0, 1.0)
        for a, b in pairs
    ]
    dihedral_deg = np.degrees(np.arccos(np.stack(cos_list, axis=1)))
    min_dihedral = float(np.min(dihedral_deg))
    max_dihedral = float(np.max(dihedral_deg))

    reasons: list[str] = []
    if n_dofs > b.max_dofs:
        reasons.append(f"n_dofs={n_dofs} exceeds max_dofs={b.max_dofs}")
    if min_vol <= 0.0:
        reasons.append(f"inverted or zero-volume tetrahedron (min_vol={min_vol:.3e})")
    if not math.isfinite(max_aspect) or max_aspect > b.max_mesh_aspect_ratio:
        reasons.append(
            f"sliver aspect ratio {max_aspect:.2f} > max_mesh_aspect_ratio={b.max_mesh_aspect_ratio:.2f}"
        )
    if min_dihedral < b.min_dihedral_angle_deg:
        reasons.append(
            f"sliver dihedral angle {min_dihedral:.3f} deg < min_dihedral_angle_deg={b.min_dihedral_angle_deg:.3f} deg"
        )

    passed = len(reasons) == 0
    reason = "ok" if passed else "; ".join(reasons)
    audit = MeshQualityAudit(
        dimension=3,
        n_nodes=n_nodes,
        n_elements=n_elem,
        n_dofs=n_dofs,
        min_signed_measure=min_vol,
        max_aspect_ratio=max_aspect,
        min_angle_deg=min_dihedral,
        max_angle_deg=max_dihedral,
        passed=passed,
        reason=reason,
    )
    if not passed and raise_on_failure:
        raise PathologicalMeshError(
            f"pathological 3D mesh refused before assembly: {reason}"
        )
    return audit


def audit_mesh_2d_pathology(
    nodes: NDArray[np.float64] | Sequence[Sequence[float]],
    cells: NDArray[np.int64] | Sequence[Sequence[int]],
    *,
    budget: HarnessBudget | None = None,
    raise_on_failure: bool = True,
) -> MeshQualityAudit:
    """Vectorized O(E) pre-assembly 2D triangular mesh quality and inversion gate."""
    b = HarnessBudget() if budget is None else budget
    pts = np.asarray(nodes, dtype=np.float64)
    tris = np.asarray(cells, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise PathologicalMeshError(
            f"2D mesh nodes must have shape (N, 2), got {pts.shape}"
        )
    if tris.ndim != 2 or tris.shape[1] < 3 or tris.shape[0] == 0:
        raise PathologicalMeshError(
            f"2D mesh cells must have shape (E, >=3), got {tris.shape}"
        )

    n_nodes = int(pts.shape[0])
    n_elem = int(tris.shape[0])
    n_dofs = 2 * n_nodes

    v0 = pts[tris[:, 0]]
    v1 = pts[tris[:, 1]]
    v2 = pts[tris[:, 2]]
    e01 = v1 - v0
    e02 = v2 - v0
    e12 = v2 - v1

    signed_area = 0.5 * (e01[:, 0] * e02[:, 1] - e01[:, 1] * e02[:, 0])
    min_area = float(np.min(signed_area))

    a_len = np.linalg.norm(e12, axis=-1)
    b_len = np.linalg.norm(e02, axis=-1)
    c_len = np.linalg.norm(e01, axis=-1)
    perim = a_len + b_len + c_len
    l_max = np.maximum(np.maximum(a_len, b_len), c_len)
    r_in = np.where(
        perim > 1.0e-30,
        2.0 * np.maximum(signed_area, 0.0) / np.where(perim > 1.0e-30, perim, 1.0),
        0.0,
    )
    safe_r_in = np.where(r_in > 1.0e-30, r_in, 1.0)
    aspect = np.where(
        r_in > 1.0e-30, l_max / (2.0 * math.sqrt(3.0) * safe_r_in), float("inf")
    )
    max_aspect = float(np.max(aspect))

    def _angle(u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
        denom = np.maximum(
            np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1.0e-30
        )
        cos_a = np.clip(np.einsum("ij,ij->i", u, v) / denom, -1.0, 1.0)
        return np.asarray(np.degrees(np.arccos(cos_a)), dtype=np.float64)

    ang = np.stack((_angle(e01, e02), _angle(-e01, e12), _angle(-e02, -e12)), axis=1)
    min_ang = float(np.min(ang))
    max_ang = float(np.max(ang))

    reasons: list[str] = []
    if n_dofs > b.max_dofs:
        reasons.append(f"n_dofs={n_dofs} exceeds max_dofs={b.max_dofs}")
    if min_area <= 0.0:
        reasons.append(f"inverted or zero-area triangle (min_area={min_area:.3e})")
    if not math.isfinite(max_aspect) or max_aspect > b.max_mesh_aspect_ratio:
        reasons.append(
            f"sliver aspect ratio {max_aspect:.2f} > max_mesh_aspect_ratio={b.max_mesh_aspect_ratio:.2f}"
        )
    if min_ang < b.min_dihedral_angle_deg:
        reasons.append(
            f"sliver interior angle {min_ang:.3f} deg < min_dihedral_angle_deg={b.min_dihedral_angle_deg:.3f} deg"
        )

    passed = len(reasons) == 0
    reason = "ok" if passed else "; ".join(reasons)
    audit = MeshQualityAudit(
        dimension=2,
        n_nodes=n_nodes,
        n_elements=n_elem,
        n_dofs=n_dofs,
        min_signed_measure=min_area,
        max_aspect_ratio=max_aspect,
        min_angle_deg=min_ang,
        max_angle_deg=max_ang,
        passed=passed,
        reason=reason,
    )
    if not passed and raise_on_failure:
        raise PathologicalMeshError(
            f"pathological 2D mesh refused before assembly: {reason}"
        )
    return audit


def audit_sparse_matrix_conditioning(
    matrix: Any,
    *,
    budget: HarnessBudget | None = None,
    raise_on_failure: bool = True,
) -> MatrixConditioningAudit:
    """Pre-solve Gershgorin conditioning and projected sparse memory gate."""
    b = HarnessBudget() if budget is None else budget
    csr = matrix.tocsr() if hasattr(matrix, "tocsr") else matrix
    n_rows = int(csr.shape[0])
    nnz = int(csr.nnz)
    # Conservative CSR + factorization workspace estimate (~48 bytes per nnz)
    est_ram_mb = (nnz * 48.0 + n_rows * 64.0) / (1024.0 * 1024.0)

    diag = np.abs(np.asarray(csr.diagonal(), dtype=np.float64))
    row_abs_sum = np.asarray(np.abs(csr).sum(axis=1), dtype=np.float64).reshape(-1)
    off_diag = np.maximum(row_abs_sum - diag, 0.0)

    d_max = float(np.max(diag)) if diag.size > 0 else 0.0
    d_min = float(np.min(diag)) if diag.size > 0 else 0.0
    diag_ratio = float("inf") if d_min <= 0.0 else d_max / d_min

    g_upper = float(np.max(diag + off_diag)) if diag.size > 0 else 0.0
    g_lower_raw = float(np.min(diag - off_diag)) if diag.size > 0 else 0.0
    g_lower = g_lower_raw if g_lower_raw > 0.0 else d_min
    gersh_ratio = float("inf") if g_lower <= 0.0 else g_upper / g_lower

    reasons: list[str] = []
    if est_ram_mb > b.max_call_rss_mb:
        reasons.append(
            f"projected sparse matrix workspace {est_ram_mb:.1f} MiB > max_call_rss_mb={b.max_call_rss_mb:.1f} MiB"
        )
    if not math.isfinite(diag_ratio) or diag_ratio > b.max_estimated_condition_number:
        reasons.append(
            f"ill-conditioned tangent diagonal ratio {diag_ratio:.3e} > max_estimated_condition_number={b.max_estimated_condition_number:.3e}"
        )

    passed = len(reasons) == 0
    reason = "ok" if passed else "; ".join(reasons)
    audit = MatrixConditioningAudit(
        n_rows=n_rows,
        nnz=nnz,
        estimated_ram_mb=est_ram_mb,
        diagonal_ratio=diag_ratio,
        gershgorin_ratio=gersh_ratio,
        passed=passed,
        reason=reason,
    )
    if not passed and raise_on_failure:
        raise CallResourceExhaustedError(
            f"pre-solve conditioning gate refused matrix: {reason}"
        )
    return audit


_THREAD: Final = threading.local()  # ``call``: the guarded call this thread runs


class _GuardedCall:
    """The limits of one call, for the code of the call to ask while it runs."""

    def __init__(
        self, label: str, memory: PeakMemory, timeout_s: float, max_rss_mb: float
    ) -> None:
        self.label = label
        self.memory = memory
        self.started = time.perf_counter()
        self.timeout_s = timeout_s
        self.max_rss_mb = max_rss_mb
        self.saving = False
        self.cut_off = False  # the waiting thread has given up on the call
        self.went_over_while_saving = False

    def over(self) -> str | None:
        """Which limit the call is over, if any."""
        elapsed = time.perf_counter() - self.started
        if self.cut_off or elapsed > self.timeout_s:
            return (
                f"per-call wall-time ceiling ({elapsed:.2f}s > {self.timeout_s:.2f}s)"
            )
        peak = max(self.memory.peak_mb, get_process_rss_mb())
        if peak > self.max_rss_mb:
            return f"RSS ceiling ({peak:.1f} MiB > {self.max_rss_mb:.1f} MiB)"
        return None

    def run(self, fn: Callable[[], T]) -> T:
        outer = getattr(_THREAD, "call", None)
        _THREAD.call = self
        try:
            return fn()
        finally:
            _THREAD.call = outer


@contextlib.contextmanager
def writing_results() -> Iterator[None]:
    """Around the code of a capability that writes the files of its result.

    A call is also judged after its body ran, and what it wrote by then stays in
    the project, where it reads as a result. So the limits are asked here, before
    the first file: a call over them is refused with no result saved, and what
    saving itself takes does not refuse it afterwards. Outside a guarded call the
    files are just written.
    """
    call: _GuardedCall | None = getattr(_THREAD, "call", None)
    if call is None:
        yield
        return
    # Set before the limits are asked. When the time is up, the waiting thread sets
    # cut_off and then reads this: it waits for the files, or none will be written.
    call.saving = True
    try:
        over = call.over()
        if over is not None:
            raise CallResourceExhaustedError(
                f"{call.label!r} exceeded {over}; its result was not saved"
            )
        yield
        if call.over() is not None:
            call.went_over_while_saving = True
    finally:
        call.saving = False


def run_with_resource_guard(
    fn: Callable[[], T],
    *,
    timeout_s: float,
    max_rss_mb: float,
    label: str = "tool_call",
) -> T:
    """Execute ``fn`` with hard wall-clock timeout and RSS ceiling checks."""
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("timeout_s must be finite and strictly positive")
    if not math.isfinite(max_rss_mb) or max_rss_mb <= 0.0:
        raise ValueError("max_rss_mb must be finite and strictly positive")

    rss_before = get_process_rss_mb()
    if rss_before > max_rss_mb:
        raise CallResourceExhaustedError(
            f"{label!r} refused: process RSS {rss_before:.1f} MiB already exceeds "
            f"max_call_rss_mb={max_rss_mb:.1f} MiB"
        )

    t0 = time.perf_counter()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    with PeakMemory() as memory:
        call = _GuardedCall(label, memory, timeout_s, max_rss_mb)
        future = pool.submit(call.run, fn)
        try:
            result = future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            call.cut_off = True
            if not call.saving:
                elapsed = time.perf_counter() - t0
                raise CallResourceExhaustedError(
                    f"{label!r} exceeded per-call wall-time ceiling ({elapsed:.2f}s > {timeout_s:.2f}s)"
                ) from exc
            # Cutting the call off now would leave part of its result in the project.
            result = future.result()
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)

    if memory.peak_mb > max_rss_mb and not call.went_over_while_saving:
        raise CallResourceExhaustedError(
            f"{label!r} exceeded RSS ceiling ({memory.peak_mb:.1f} MiB > {max_rss_mb:.1f} MiB)"
        )
    return result


class AgentResourceCircuitBreaker:
    """Stateful pre-call and pre-assembly CloakFEM circuit-breaker bound to a budget."""

    def __init__(self, budget: HarnessBudget) -> None:
        self.budget = budget

    def check_arguments(self, capability: str, arguments: Mapping[str, Any]) -> None:
        """Enforce hard epistemic firewall and basic RSS hygiene before tool execution."""
        reject_epistemic_override_args(arguments, capability=capability)
        rss_now = get_process_rss_mb()
        if rss_now > self.budget.max_call_rss_mb:
            raise CallResourceExhaustedError(
                f"capability {capability!r} refused: process RSS {rss_now:.1f} MiB > "
                f"max_call_rss_mb={self.budget.max_call_rss_mb:.1f} MiB"
            )

    def check_break_even(
        self,
        capability: str,
        *,
        is_training_job: bool,
        gate: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Refuse a training/adaptation job when exact FEM answers the queries cheaper.

        ``gate`` = ``{"costs": {...ReuseCosts fields...}, "expected_queries": Q,
        "revision": "<RevisionKind>"}``. Returns the decision document, or
        ``None`` when no gate was supplied or the capability is not a training job.
        """
        if gate is None or not is_training_job:
            return None
        from piginot.verification.amortization import (
            ReuseCosts,
            ReuseOption,
            RevisionKind,
            reuse_decision,
        )

        if not isinstance(gate, Mapping):
            raise ValueError("reuse_gate must be an object")
        costs_doc = gate.get("costs")
        if not isinstance(costs_doc, Mapping):
            raise ValueError("reuse_gate.costs must be an object")
        decision = reuse_decision(
            ReuseCosts(**dict(costs_doc)),
            revision=RevisionKind(str(gate.get("revision", "parameter_shift"))),
            expected_queries=float(gate.get("expected_queries", 0.0)),
        )
        doc = decision.document()
        if decision.option is not ReuseOption.RETRAIN:
            raise BreakEvenNotMetError(
                f"{capability!r} refused by break-even gate: {decision.reason}", doc
            )
        return doc

    def check_mesh_3d(self, mesh: Any) -> MeshQualityAudit:
        """Audit a 3D mesh (``CanonicalMesh3D`` or object with ``nodes``/``cells``)."""
        return audit_mesh_3d_pathology(
            mesh.nodes,
            mesh.cells,
            budget=self.budget,
            raise_on_failure=True,
        )

    def check_mesh_2d(self, mesh: Any) -> MeshQualityAudit:
        """Audit a 2D mesh (``CanonicalMesh`` or object with ``nodes``/``cells``)."""
        return audit_mesh_2d_pathology(
            mesh.nodes,
            mesh.cells,
            budget=self.budget,
            raise_on_failure=True,
        )

    def check_matrix(self, matrix: Any) -> MatrixConditioningAudit:
        """Audit a sparse linear system before invoking a direct/iterative solve."""
        return audit_sparse_matrix_conditioning(
            matrix,
            budget=self.budget,
            raise_on_failure=True,
        )

    def execute_guarded(self, capability: str, fn: Callable[[], T]) -> T:
        """Run a capability body under per-call wall-time and RSS guards.

        Native in-process CAD bindings (e.g., opt-in ``gmsh.initialize()``) install
        Python signal handlers that require the main interpreter thread; those
        capabilities run inline with pre/post RSS and wall-time enforcement while
        all solver/ML/compute capabilities execute inside a timed worker guard.
        """
        if os.environ.get(
            "FORMAMECH_DISABLE_CALL_THREAD_GUARD"
        ) == "1" or capability.startswith("cad."):
            rss_before = get_process_rss_mb()
            if rss_before > self.budget.max_call_rss_mb:
                raise CallResourceExhaustedError(
                    f"{capability!r} refused: process RSS {rss_before:.1f} MiB > "
                    f"max_call_rss_mb={self.budget.max_call_rss_mb:.1f} MiB"
                )
            t0 = time.perf_counter()
            with PeakMemory() as memory:
                call = _GuardedCall(
                    capability,
                    memory,
                    self.budget.max_call_wall_time_s,
                    self.budget.max_call_rss_mb,
                )
                out = call.run(fn)
            if call.went_over_while_saving:
                return out
            elapsed = time.perf_counter() - t0
            if elapsed > self.budget.max_call_wall_time_s:
                raise CallResourceExhaustedError(
                    f"{capability!r} exceeded per-call wall-time ceiling "
                    f"({elapsed:.2f}s > {self.budget.max_call_wall_time_s:.2f}s)"
                )
            if memory.peak_mb > self.budget.max_call_rss_mb:
                raise CallResourceExhaustedError(
                    f"{capability!r} exceeded RSS ceiling "
                    f"({memory.peak_mb:.1f} MiB > {self.budget.max_call_rss_mb:.1f} MiB)"
                )
            return out
        return run_with_resource_guard(
            fn,
            timeout_s=self.budget.max_call_wall_time_s,
            max_rss_mb=self.budget.max_call_rss_mb,
            label=capability,
        )


__all__ = (
    "CIRCUIT_BREAKER_SCHEMA",
    "FORBIDDEN_EPISTEMIC_KEYS",
    "AgentResourceCircuitBreaker",
    "BackendUnavailableError",
    "CallResourceExhaustedError",
    "EpistemicElevationError",
    "MatrixConditioningAudit",
    "MeshQualityAudit",
    "PathologicalMeshError",
    "audit_mesh_2d_pathology",
    "audit_mesh_3d_pathology",
    "audit_sparse_matrix_conditioning",
    "get_process_rss_mb",
    "reject_epistemic_override_args",
    "run_with_resource_guard",
    "writing_results",
)
