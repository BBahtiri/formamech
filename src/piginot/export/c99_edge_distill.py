"""Put a project surrogate on a controller: a distilled, heap-free C99 head with measured latency.

The 3D surrogates FormaMech trains are attention operators over a meshed surface, which the C99
emitter (:mod:`piginot.export.c99_codegen`) cannot compile. A controller rarely needs the field;
it needs a few numbers (peak stress, largest displacement) for the design parameters it sees. So
this module distils those numbers into a small tanh MLP over the bundle's parameter box:

1. Training designs are a Halton sequence in the box; each is served by the surrogate (fast
   path, no FEM). Designs the surrogate refuses are dropped and counted.
2. The MLP is fitted in float64 by L-BFGS on standardised outputs, and the output scaling is
   folded into its last layer so the emitted C computes physical units directly.
3. A split-conformal margin is calibrated on separate, uniformly random designs: the score of a
   design is its largest standardised error over all outputs, so one quantile bounds every
   output at once. It is written into the C as the upper bound ``y_upper = y + q * scale``.
4. The OOD guard is a ball around the designs the surrogate served, in coordinates scaled by
   their spread; the surrogate's own detector works on the meshed geometry and cannot run in C,
   so the designs it refused that the ball still admits are counted. The safety filter is the
   emitter's second-order HOCBF on the first output against ``guard_limit``.
5. The C99 source is emitted, checked for heap use, compiled when ``gcc`` or ``clang`` is on the
   path, compared with the PyTorch head (a mismatch refuses the export and removes the C), and
   timed by a small benchmark compiled with it.

The margin covers the distillation error with respect to the surrogate, not the surrogate's own
error with respect to FEM: the bundle's claim level (from its qualification) is carried over and
never raised. The latency is measured on the machine that runs the export, not on a target.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from piginot.bounds.conformal import split_conformal_bound
from piginot.contracts.canonical import canonical_json_bytes
from piginot.export.c99_codegen import (
    C99CodegenResult,
    C99NetworkSpec,
    emit_c99_edge_runtime,
    extract_c99_spec_from_sequential,
    verify_c99_parity,
)
from piginot.export.efmi_export import EfmiTargetProfile, export_efmi_container

FloatArray = NDArray[np.float64]

EDGE_EXPORT_SCHEMA: Final = "formamech.c99-edge-export-v1"
EDGE_OUTPUTS: Final[Mapping[str, str]] = {
    "peak_von_mises_mpa": "MPa",
    "max_displacement_mm": "mm",
    "compliance_n_mm": "N mm",
    "volume_mm3": "mm3",
}
SCOPE: Final = (
    "A compact network distilled from the surrogate over its parameter box. Its upper bound "
    "covers the distillation error with respect to the surrogate for designs drawn uniformly "
    "from the box that the surrogate serves, at the stated coverage; designs the surrogate "
    "refuses and the C guard still admits are counted in the result; the surrogate's own error with respect to FEM is "
    "what its qualification reports, and the claim level is the surrogate's. Latency was "
    "measured on the machine that ran the export, not on your controller. Numerical "
    "verification, not experimental validation."
)
_PRIMES: Final = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def halton_box(
    n: int, lower: FloatArray, upper: FloatArray, *, skip: int = 1
) -> FloatArray:
    """``n`` Halton points in the box ``[lower, upper]`` (deterministic, skipping the origin)."""
    dims = int(lower.size)
    if dims > len(_PRIMES):
        raise ValueError(f"at most {len(_PRIMES)} parameters are supported")
    out = np.empty((n, dims), dtype=np.float64)
    for j in range(dims):
        base = _PRIMES[j]
        for i in range(n):
            k, f, r = i + skip, 1.0, 0.0
            while k > 0:
                f /= base
                r += f * (k % base)
                k //= base
            out[i, j] = r
    return lower + out * (upper - lower)


@dataclass(frozen=True, slots=True)
class DistilledHead:
    """The fitted MLP, its C99 specification and how well it reproduces the surrogate."""

    model: nn.Sequential
    spec: C99NetworkSpec
    output_scale: FloatArray
    train_rmse_rel: float
    margin_quantile: float
    coverage: float
    calibration_count: int
    calibration_max_error: tuple[float, ...]


def fit_distilled_head(
    x_train: FloatArray,
    y_train: FloatArray,
    x_cal: FloatArray,
    y_cal: FloatArray,
    *,
    center: FloatArray,
    scale: FloatArray,
    ood_radius: float,
    input_names: Sequence[str],
    output_names: Sequence[str],
    hidden: int = 16,
    coverage: float = 0.95,
    guard_limit: float | None = None,
    model_name: str = "formamech_edge",
    bundle_manifest_sha256: str = "",
    seed: int = 0,
) -> DistilledHead:
    """Fit a two-hidden-layer tanh MLP to ``y(x)`` and calibrate its simultaneous margin.

    Inputs are normalised as ``(x - center) / scale``; the C runtime's OOD guard admits the ball
    of radius ``ood_radius`` in those coordinates.
    """
    if not 0.5 <= coverage < 1.0:
        raise ValueError("coverage must lie in [0.5, 1)")
    half = scale
    if np.any(half <= 0.0):
        raise ValueError("every input needs a positive scale")
    y_mean = y_train.mean(axis=0)
    y_scale = y_train.std(axis=0)
    y_scale = np.where(
        y_scale > 1.0e-12 * np.maximum(np.abs(y_mean), 1.0), y_scale, 1.0
    )
    xn = torch.tensor((x_train - center) / half, dtype=torch.float64)
    yn = torch.tensor((y_train - y_mean) / y_scale, dtype=torch.float64)

    torch.manual_seed(seed)
    dims, outs = x_train.shape[1], y_train.shape[1]
    net = nn.Sequential(
        nn.Linear(dims, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, outs),
    ).double()
    opt = torch.optim.LBFGS(
        net.parameters(), lr=1.0, max_iter=400, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.mean((net(xn) - yn) ** 2) + 1.0e-7 * sum(
            torch.sum(p**2) for p in net.parameters()
        )
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    for _ in range(4):
        opt.step(closure)  # type: ignore[no-untyped-call]  # torch LBFGS.step is unannotated
    with torch.no_grad():
        train_rmse = float(torch.sqrt(torch.mean((net(xn) - yn) ** 2)))
        last = net[4]
        assert isinstance(last, nn.Linear)
        scale_t = torch.tensor(y_scale, dtype=torch.float64)
        last.weight.mul_(scale_t[:, None])
        last.bias.mul_(scale_t).add_(torch.tensor(y_mean, dtype=torch.float64))
        pred_cal = net(
            torch.tensor((x_cal - center) / half, dtype=torch.float64)
        ).numpy()
    if not math.isfinite(train_rmse):
        raise ValueError("the distilled network did not converge to finite values")
    errors = np.abs(pred_cal - y_cal)
    scores = np.max(errors / y_scale, axis=1)
    bound = split_conformal_bound(scores.tolist(), 1.0 - coverage)
    spec = extract_c99_spec_from_sequential(
        net,
        model_name=model_name,
        input_names=input_names,
        output_names=output_names,
        input_mean=center,
        input_std=half,
        nfcp_quantile=float(bound.bound),
        nfcp_scale=y_scale,
        ood_center=np.zeros(dims, dtype=np.float64),
        ood_radius=float(ood_radius),
        hocbf_limit=guard_limit,
        bundle_manifest_sha256=bundle_manifest_sha256,
    )
    return DistilledHead(
        model=net,
        spec=spec,
        output_scale=y_scale,
        train_rmse_rel=train_rmse,
        margin_quantile=float(bound.bound),
        coverage=float(coverage),
        calibration_count=int(scores.size),
        calibration_max_error=tuple(float(v) for v in errors.max(axis=0)),
    )


def _c_array(rows: FloatArray) -> str:
    return ",\n".join(
        "    {" + ", ".join(f"{float(v):.17g}" for v in row) + "}" for row in rows
    )


def _bench_source(prefix: str, inputs: FloatArray, batches: int, repeats: int) -> str:
    n, dims = inputs.shape
    up = prefix.upper()
    return f"""/* FormaMech latency benchmark for {prefix} (MIT). Not part of the runtime. */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 199309L
#endif
#include <stdio.h>
#include "{prefix}.h"
#if defined(_WIN32)
#include <windows.h>
static double now_us(void) {{
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1.0e6 / (double)f.QuadPart;
}}
#else
#include <time.h>
static double now_us(void) {{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1.0e6 + (double)t.tv_nsec * 1.0e-3;
}}
#endif

#define N_INPUTS {n}
#define BATCHES {batches}
#define REPEATS {repeats}
static const {prefix}_real_t inputs[N_INPUTS][{up}_IN_DIM] = {{
{_c_array(inputs)}
}};

int main(void) {{
    {prefix}_real_t y[{up}_OUT_DIM], y_up[{up}_OUT_DIM], ood = 0;
    {prefix}_real_t qdot[{up}_IN_DIM], u_nom[{up}_IN_DIM], u_safe[{up}_IN_DIM], h = 0;
    volatile double sink = 0.0;
    int state = 0, b, r, i;
    for (i = 0; i < {dims}; ++i) {{
        qdot[i] = ({prefix}_real_t)0.1;
        u_nom[i] = ({prefix}_real_t)1.0;
    }}
    for (r = 0; r < REPEATS; ++r) {{
        {prefix}_eval(inputs[r % N_INPUTS], y, y_up, &ood);
        sink += (double)y[0];
    }}
    for (b = 0; b < BATCHES; ++b) {{
        double t0 = now_us();
        for (r = 0; r < REPEATS; ++r) {{
            {prefix}_eval(inputs[r % N_INPUTS], y, y_up, &ood);
            sink += (double)y_up[0];
        }}
        printf("eval %.6f\\n", (now_us() - t0) / REPEATS);
    }}
    for (b = 0; b < BATCHES; ++b) {{
        double t0 = now_us();
        for (r = 0; r < REPEATS; ++r) {{
            {prefix}_hocbf_filter(inputs[r % N_INPUTS], qdot, u_nom, u_safe, &h, &state);
            sink += (double)u_safe[0];
        }}
        printf("filter %.6f\\n", (now_us() - t0) / REPEATS);
    }}
    printf("sink %g\\n", sink);
    return 0;
}}
"""


def measure_c99_latency(
    codegen: C99CodegenResult,
    inputs: FloatArray,
    *,
    batches: int = 200,
    repeats: int = 500,
    timeout_s: float = 60.0,
    compiler: str | None = None,
) -> dict[str, Any]:
    """Compile a benchmark with the emitted runtime and time ``eval`` and the safety filter.

    Each batch calls the function ``repeats`` times over the given inputs; the reported numbers
    are the median and 99th percentile over batches of the mean time per call, in microseconds.
    Without a C compiler nothing is measured and the reason is returned.
    """
    bench_path = codegen.source_path.parent / "bench.c"
    bench_path.write_text(
        _bench_source(codegen.model_prefix, inputs, batches, repeats), encoding="utf-8"
    )
    cc = compiler or shutil.which("gcc") or shutil.which("clang")
    machine = {
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "python": sys.version.split()[0],
    }
    if cc is None:
        return {
            "measured": False,
            "reason": "no C compiler (gcc or clang) on this machine; compile bench.c on yours",
            "machine": machine,
            "bench_source": bench_path.name,
        }
    exe = bench_path.with_suffix(".exe" if sys.platform == "win32" else "")
    flags = ["-std=c99", "-O2", "-Wall", "-Wextra"]
    build = subprocess.run(
        [cc, *flags, str(bench_path), str(codegen.source_path), "-lm", "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_s,
        cwd=str(bench_path.parent),
    )
    if build.returncode != 0:
        # Timing is extra evidence, not the export: say why it is missing instead of failing.
        return {
            "measured": False,
            "reason": f"the benchmark did not compile with {Path(cc).name}: "
            + build.stderr.strip()[-500:],
            "machine": machine,
            "bench_source": bench_path.name,
        }
    try:
        run = subprocess.run(
            [str(exe)], capture_output=True, text=True, check=False, timeout=timeout_s
        )
    finally:
        version = subprocess.run(
            [cc, "--version"], capture_output=True, text=True, check=False, timeout=30
        )
        exe.unlink(missing_ok=True)
    if run.returncode != 0:
        return {
            "measured": False,
            "reason": f"the benchmark exited with {run.returncode}: {run.stderr.strip()[-500:]}",
            "machine": machine,
            "bench_source": bench_path.name,
        }
    samples: dict[str, list[float]] = {"eval": [], "filter": []}
    for line in run.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in samples:
            samples[parts[0]].append(float(parts[1]))
    if not samples["eval"] or not samples["filter"]:
        return {
            "measured": False,
            "reason": "the benchmark printed no timings",
            "machine": machine,
            "bench_source": bench_path.name,
        }

    def _stats(values: list[float]) -> dict[str, float]:
        ordered = sorted(values)
        p99 = ordered[min(len(ordered) - 1, math.ceil(0.99 * len(ordered)) - 1)]
        return {
            "median_us": statistics.median(ordered),
            "p99_us": p99,
            "min_us": ordered[0],
        }

    first_line = (version.stdout or version.stderr).strip().splitlines()
    return {
        "measured": True,
        "eval": _stats(samples["eval"]),
        "eval_and_filter": _stats(samples["filter"]),
        "batches": batches,
        "calls_per_batch": repeats,
        "compiler": Path(cc).stem,
        "compiler_version": first_line[0] if first_line else "",
        "flags": flags,
        "machine": machine,
        "bench_source": bench_path.name,
    }


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip()).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"fm_{cleaned}"
    return cleaned[:40]


class C99ParityError(RuntimeError):
    """The compiled C did not reproduce the distilled network, so nothing was exported."""

    def __init__(self, parity: Mapping[str, Any]) -> None:
        self.parity = dict(parity)
        super().__init__(
            "the compiled C does not match the distilled network (largest difference "
            f"{parity.get('max_abs_error')}, tolerance {parity.get('tolerance')}, compiler "
            f"{parity.get('native_compiler_used') or 'none'}); the C files were removed"
        )


def _warnings(manifest: Mapping[str, Any]) -> list[str]:
    """What a user must know before putting this export on a controller."""
    out: list[str] = []
    guard = manifest["guard"]
    admitted = int(guard["refused_admitted_by_guard"])
    if admitted:
        out.append(
            f"{admitted} of {guard['surrogate_refused']} designs the surrogate refused lie inside "
            "the C guard, so the C answers there where the surrogate would not; keep the "
            "controller's inputs to designs the surrogate serves"
        )
    if not guard["active"]:
        out.append(
            "no guard limit was set, so the safety filter only holds outside the guard region"
        )
    latency = manifest["latency"]
    if latency is None or not latency.get("measured", False):
        why = "not requested" if latency is None else latency.get("reason", "unknown")
        out.append(f"latency was not measured: {why}")
    if manifest["claim_level"] == "NOT_VERIFIED":
        out.append(
            "the surrogate is not qualified, so its numbers are not verified against FEM"
        )
    return out


def distill_surrogate_to_c99(
    predict: Callable[[Mapping[str, float]], Mapping[str, float | str | None]],
    *,
    parameters: Sequence[tuple[str, float, float]],
    outputs: Sequence[str],
    parameter_units: Mapping[str, str] | None = None,
    output_dir: Path | str,
    name: str = "formamech_edge",
    samples: int = 160,
    calibration: int = 60,
    hidden: int = 16,
    coverage: float = 0.95,
    guard_limit: float | None = None,
    precision: str = "double",
    efmi: bool = True,
    profile: EfmiTargetProfile | None = None,
    bundle_manifest_sha256: str = "",
    claim_level: str = "NOT_VERIFIED",
    measure_latency: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Distil ``predict`` over the parameter box into C99 (and eFMI) and report what it is worth.

    ``predict`` returns each output for one design, or ``None`` when the surrogate refuses it;
    a refusal may name its reason under ``"refusal_reason"``, and the reasons are counted. The
    first output is the one the safety filter keeps below ``guard_limit``.
    """
    if not outputs:
        raise ValueError("name at least one output")
    unknown = [o for o in outputs if o not in EDGE_OUTPUTS]
    if unknown:
        raise ValueError(
            f"unknown outputs {unknown}; choose from {sorted(EDGE_OUTPUTS)}"
        )
    if len(set(outputs)) != len(outputs):
        raise ValueError("outputs must be distinct")
    if not 16 <= samples <= 2048:
        raise ValueError("samples must be between 16 and 2048")
    if not 20 <= calibration <= 1024:
        raise ValueError("calibration must be between 20 and 1024 designs")
    if not 4 <= hidden <= 64:
        raise ValueError("hidden must be between 4 and 64")
    if guard_limit is not None and not math.isfinite(guard_limit):
        raise ValueError("guard_limit must be finite")
    names = [p[0] for p in parameters]
    lower = np.array([p[1] for p in parameters], dtype=np.float64)
    upper = np.array([p[2] for p in parameters], dtype=np.float64)

    refused_rows: list[FloatArray] = []
    refusal_reasons: dict[str, int] = {}

    def table(xs: FloatArray) -> tuple[FloatArray, FloatArray, int]:
        keep_x: list[FloatArray] = []
        keep_y: list[list[float]] = []
        refused = 0
        for row in xs:
            got = predict({n: float(v) for n, v in zip(names, row, strict=True)})
            vals = [got.get(o) for o in outputs]
            nums = [
                float(v)
                for v in vals
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            ]
            if len(nums) != len(outputs):
                refused += 1
                refused_rows.append(row)
                why = got.get("refusal_reason")
                key = (
                    str(why).split(":", 1)[0].strip()
                    if isinstance(why, str) and why
                    else "no value returned"
                )
                refusal_reasons[key] = refusal_reasons.get(key, 0) + 1
                continue
            keep_x.append(row)
            keep_y.append(nums)
        if not keep_x:
            return np.empty((0, lower.size)), np.empty((0, len(outputs))), refused
        return np.asarray(keep_x), np.asarray(keep_y, dtype=np.float64), refused

    x_train, y_train, refused_train = table(halton_box(samples, lower, upper))
    rng = np.random.default_rng(seed)
    x_cal, y_cal, refused_cal = table(
        lower + rng.random((calibration, lower.size)) * (upper - lower)
    )
    if x_train.shape[0] < max(16, 4 * lower.size):
        raise ValueError(
            f"the surrogate served only {x_train.shape[0]} of {samples} training designs; "
            "too few to distil (check its envelope and refusals)"
        )
    if x_cal.shape[0] < 20:
        raise ValueError(
            f"the surrogate served only {x_cal.shape[0]} of {calibration} calibration designs; "
            "at least 20 are needed for a margin"
        )
    prefix = _safe_name(name)
    # The guard is fitted to the designs the surrogate served: a ball, in coordinates scaled by
    # their spread, around their centre, just large enough to hold every one of them.
    served = np.vstack([x_train, x_cal])
    center = served.mean(axis=0)
    scale = np.maximum(served.std(axis=0), 1.0e-6 * np.maximum(upper - lower, 1.0e-12))
    radius = float(np.max(np.linalg.norm((served - center) / scale, axis=1))) * (
        1.0 + 1.0e-9
    )
    refused_arr = (
        np.asarray(refused_rows) if refused_rows else np.empty((0, lower.size))
    )
    admitted_refused = (
        int(np.sum(np.linalg.norm((refused_arr - center) / scale, axis=1) <= radius))
        if refused_arr.size
        else 0
    )
    head = fit_distilled_head(
        x_train,
        y_train,
        x_cal,
        y_cal,
        center=center,
        scale=scale,
        ood_radius=radius,
        input_names=names,
        output_names=list(outputs),
        hidden=hidden,
        coverage=coverage,
        guard_limit=guard_limit,
        model_name=prefix,
        bundle_manifest_sha256=bundle_manifest_sha256,
        seed=seed,
    )
    out = Path(output_dir)
    c99_dir = out / "c99"
    codegen = emit_c99_edge_runtime(
        head.spec, c99_dir, model_prefix=prefix, precision=precision
    )
    if not codegen.zero_heap_verified:
        raise RuntimeError("the emitted C99 source failed the heap audit")
    model = head.model

    def torch_fn(x: torch.Tensor) -> torch.Tensor:
        center = torch.tensor(head.spec.input_mean, dtype=torch.float64)
        half = torch.tensor(head.spec.input_std, dtype=torch.float64)
        y: torch.Tensor = model((x - center) / half)
        return y

    parity = verify_c99_parity(
        head.spec,
        codegen,
        x_cal[:32],
        torch_fn,
        tolerance=1.0e-8 if precision == "double" else 1.0e-3,
    )
    if not parity.passed:
        # A C file that does not compute what was calibrated must not be handed on.
        shutil.rmtree(c99_dir, ignore_errors=True)
        raise C99ParityError(parity.document())
    latency = (
        measure_c99_latency(codegen, x_cal[:32])
        if measure_latency
        else {"measured": False, "reason": "not requested"}
    )
    efmi_doc: dict[str, Any] | None = None
    files: list[dict[str, str]] = []
    for path in (
        codegen.header_path,
        codegen.source_path,
        codegen.manifest_path,
        c99_dir / "bench.c",
    ):
        if path.is_file():
            files.append(
                {
                    "path": path.relative_to(out).as_posix(),
                    "sha256": _sha(path.read_bytes()),
                }
            )
    if efmi:
        res = export_efmi_container(
            head.spec,
            out / "efmi",
            profile=profile,
            precision=precision,
            reference_inputs=x_cal[:12],
        )
        efmi_doc = {
            "target_mcu": res.target_mcu,
            "static_ram_bytes": res.static_ram_bytes,
            "estimated_exec_us": res.estimated_exec_us,
            "within_ram_budget": res.within_ram_budget,
            "within_timing_budget": res.within_timing_budget,
            "estimate_note": "FLOP count divided by the profile's clock rate and FLOPs per cycle; "
            "an estimate for the target, not a measurement",
        }
        for path in sorted((out / "efmi").rglob("*")):
            if path.is_file():
                files.append(
                    {
                        "path": path.relative_to(out).as_posix(),
                        "sha256": _sha(path.read_bytes()),
                    }
                )

    units = [EDGE_OUTPUTS[o] for o in outputs]
    manifest: dict[str, Any] = {
        "schema": EDGE_EXPORT_SCHEMA,
        "name": prefix,
        "inputs": [
            {
                "name": n,
                "lower": float(lo),
                "upper": float(hi),
                "unit": (parameter_units or {}).get(n, ""),
            }
            for n, lo, hi in zip(names, lower, upper, strict=True)
        ],
        "outputs": [
            {"name": o, "unit": u} for o, u in zip(outputs, units, strict=True)
        ],
        "precision": precision,
        "distillation": {
            "training_designs": int(x_train.shape[0]),
            "training_refused": refused_train,
            "calibration_designs": head.calibration_count,
            "calibration_refused": refused_cal,
            "hidden": hidden,
            "train_rmse_standardised": head.train_rmse_rel,
            "coverage": head.coverage,
            "margin": [
                {"output": o, "unit": u, "value": float(head.margin_quantile * s)}
                for o, u, s in zip(outputs, units, head.output_scale, strict=True)
            ],
            "calibration_max_error": [
                {"output": o, "unit": u, "value": v}
                for o, u, v in zip(
                    outputs, units, head.calibration_max_error, strict=True
                )
            ],
        },
        "guard": {
            "output": outputs[0],
            "limit": guard_limit,
            "active": guard_limit is not None,
            "ood_radius_normalised": float(head.spec.ood_radius),
            "ood_note": "the guard admits a ball around the designs the surrogate served (inputs "
            "scaled by their spread); the surrogate's own detector works on the meshed geometry "
            "and cannot run in C",
            "surrogate_refused": len(refused_rows),
            "refusal_reasons": dict(sorted(refusal_reasons.items())),
            "refused_admitted_by_guard": admitted_refused,
        },
        "runtime": {
            "zero_heap_verified": codegen.zero_heap_verified,
            "static_ram_bytes": codegen.static_ram_bytes,
            "parameter_count": head.spec.parameter_count(),
            "flops_per_step": codegen.flops_per_step,
            "source_sha256": codegen.source_sha256,
            "receipt_sha256": codegen.receipt_sha256,
        },
        "parity": parity.document(),
        "latency": latency,
        "efmi": efmi_doc,
        "files": files,
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "claim_level": claim_level,
        "scope": SCOPE,
    }
    manifest["warnings"] = _warnings(manifest)
    manifest["manifest_sha256"] = _sha(
        canonical_json_bytes({k: v for k, v in manifest.items() if k != "latency"})
    )
    (out / f"{prefix}.edge.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = (
    "EDGE_EXPORT_SCHEMA",
    "EDGE_OUTPUTS",
    "C99ParityError",
    "DistilledHead",
    "distill_surrogate_to_c99",
    "fit_distilled_head",
    "halton_box",
    "measure_c99_latency",
)
