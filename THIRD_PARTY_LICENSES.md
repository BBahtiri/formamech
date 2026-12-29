# Third-Party Licenses & Legal Isolation Boundaries

FormaMech's core library, verification kernel, neural operators, nonlinear FEM solvers,
and runtime extras are licensed under the **MIT License** ([LICENSE](LICENSE)).

To guarantee commercial-safe enterprise distribution, FormaMech enforces a strict
three-tier dependency boundary audited automatically in CI
([.github/workflows/license-audit.yml](.github/workflows/license-audit.yml)).

---

## 1. Core & Permissive MIT-Compatible Extras (Default, `[verify-lite]`, `[all-mit]`, `[trust-sign]`, `[gpu-fem]`)

Every dependency installed by default or via permissive extras uses MIT, BSD, Apache-2.0,
or PSF-compatible licenses. Zero GPL or AGPL packages are permitted in these extras.

| Package | License (SPDX) | Extra Group(s) | Notes |
| :--- | :--- | :--- | :--- |
| `rfc8785` | Apache-2.0 | base (core) | Canonical JSON (RFC 8785) hashing; Apache-2.0 notice preserved |
| `numpy` | BSD-3-Clause | `verify-lite`, `fem`, `cad`, `runtime`, `verify`, `all-mit` | Core array numerics |
| `scipy` | BSD-3-Clause | `fem`, `verify`, `all-mit` | Sparse solvers & spatial structures |
| `scikit-fem` (`>=12.0.2,<13`) | BSD-3-Clause | `fem`, `verify`, `all-mit` | Exact CPU FEM reference oracle |
| `sympy` | BSD-3-Clause | `fem`, `verify`, `all-mit` | Symbolic energy formula verification |
| `torch` | BSD-3-Clause | `physics`, `ml`, `fem`, `runtime`, `gpu-fem`, `all-mit` | Neural operators & GPU FEM assembly |
| `safetensors` | Apache-2.0 | `ml`, `runtime`, `verify`, `all-mit` | Zero-pickle weight serialization |
| `meshio` | MIT | `geometry`, `cad`, `all-mit` | Deterministic `.msh` / VTU / XDMF I/O |
| `ezdxf` | MIT | `cad`, `all-mit` | Pure-MIT 2D DXF reader |
| `matplotlib` | PSF-based (Matplotlib) | `plot`, `all-mit` | Visualization |
| `mcp` | MIT | `mcp`, `all-mit` | Model Context Protocol (2024-11-05) |
| `onnx` / `onnxruntime` | Apache-2.0 / MIT | `export`, `all-mit` | Edge surrogate export |
| `mujoco` (with `glfw` MIT, `PyOpenGL` BSD-3-Clause) | Apache-2.0 | `sim-mujoco` | Replays robot runs in MuJoCo as an independent check of the dynamics |
| `numba` (with `llvmlite` BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) | BSD-2-Clause | `realtime` | Compiles the inner loops of the humanoid control step |
| `pyamg` | MIT | `scale`, `all-mit` | Algebraic multigrid preconditioner |
| `threadpoolctl` | BSD-3-Clause | `verify`, `all-mit` | Deterministic BLAS/OpenMP thread control |
| `model-signing` | Apache-2.0 | `trust-sign` | OpenSSF Sigstore DSSE model provenance |
| `torch-sla` | Apache-2.0 | `gpu-fem` | Optional GPU sparse linear algebra & `O(1)` adjoints (Apache-2.0 NOTICE preserved; never bundles proprietary NVIDIA cuDSS EULA binaries) |

---

## 2. External Subprocess Boundary (Zero In-Process Copyleft)

| External Tool | License (SPDX) | Isolation Mechanism |
| :--- | :--- | :--- |
| **Gmsh CLI (`gmsh`)** | `GPL-2.0-or-later` | Invoked exclusively as an external user-installed executable via `SubprocessGmshMesher` (`subprocess.run(..., shell=False)`), exchanging workspace-sandboxed `.step`/`.geo`/`.msh` files read by MIT `meshio`. Not installed by `pip install formamech` or `pip install formamech[cad]`. |

---

## 3. Explicit Opt-In Copyleft / External Plugin Extras (Never Installed by Default)

| Extra / Plugin | Dependency & License (SPDX) | Scope & Migration Status |
| :--- | :--- | :--- |
| `formamech[cad-occ]` | `build123d` (`Apache-2.0`) + `cadquery-ocp` (`LGPL-2.1-only` with OCCT exception) | Primary GPL-free B-Rep STEP inspection & solid synthesis kernel behind `CadKernelProtocol` (`Build123dOcpKernel`, ADR-201). Audited in CI for zero GPL/AGPL transitive wheels (`license-audit.yml`). |
| `formamech[cad-skin]` | `pytetwild` (`MPL-2.0`, bundles fTetWild and dynamically linked GMP, `LGPL-3.0-or-later`) | Opt-in mesher for STL files and STEP faces without a solid (`piginot.cad.skin_3d`). Used unmodified, in a process of its own; never installed by default or by `[all-mit]`. |
| `formamech[cad-gpl]` | `gmsh` (`GPL-2.0-or-later`) | Explicit opt-in legacy fallback for in-process `gmsh.model.occ` workflows (`GmshOccOptInKernel`). Never installed by default or by `[all-mit]` / `[cad-occ]`. |
| `plugins/formamech-dolfinx` | `dolfinx` (`LGPL-3.0-or-later`) | Strictly isolated out-of-core optional reference oracle plugin; never imported by core `formamech` or `piginot`. |
| User-installed NVIDIA `cuDSS` (optional) | Proprietary NVIDIA EULA | Never declared, vendored, or bundled in FormaMech wheels; dynamically detected at runtime only if explicitly installed by the end user. |

---

## 4. Algorithm Provenance (Ideas From Papers)

`piginot.operators.surface_operator_3d` (`Surface3DEnergyOperator`) adopts published
architectural ideas: physics-slice attention and a locally adaptive slice temperature
(Transolver, Transolver++), linear-attention neural operators (LinearNO), anchor-token
subsampling (AB-UPT, arXiv:2502.09692) and low-rank query compression (LRQ-Solver). It
imports only `torch`, and no other module in `src` imports `noether` or PhysicsNeMo.

**Code-similarity check (16 Dec 2026).** The current module and its first version
(commit `a071f5e`, 21 Nov 2026) were compared with the public reference code below by
8-token sequence overlap, shared code lines, shared comments and shared identifiers.

| Reference repository | Licence |
| :--- | :--- |
| `thuml/Transolver` | MIT |
| `thuml/Transolver_plus` | MIT |
| `Emmi-AI/noether` (AB-UPT, Transolver, Transolver++ modules) | Emmi AI Non-Production License |
| `NVIDIA/physicsnemo` (Transolver, experimental AB-UPT) | Apache-2.0 |
| `HiPRL/LinearNO` | no licence file |
| `LilaKen/LRQ-Solver` | no licence file |

- No shared code lines and no shared comments were found.
- The largest overlap with any reference file is 1.4 % of the module's 8-token
  sequences (3.0 % for the first version), and the shared sequences are generic PyTorch
  idioms such as `super().__init__()` and type annotations. Reference files of the
  Transolver repositories themselves overlap by at most 0.4 %. For scale, PhysicsNeMo's
  Transolver, which adapts the original, shares 15 % with `thuml/Transolver`.
- The only distinctive shared identifier is `slice_weights`, the paper's own term.
- The formulation differs from every reference: one slice projection shared by all
  heads instead of per-head projections, measure-weighted and masked pooling that can
  be accumulated chunk by chunk, an adaptive temperature `softplus(Linear(x)) + 0.25`
  without Gumbel noise (Transolver++ uses `Linear(x)` plus a learnable bias with Gumbel
  softmax), explicit attention for double backward, and deterministic anchor
  subsampling instead of AB-UPT's anchor-attention branches.

This supports that the module was written independently from the papers. It cannot
rule out code that was rewritten line by line from a reference, or sources other than
the six listed.

The shipped `bundles/foundation/struct3d-base-v1` checkpoint declares FormaMech's own
architecture (`formamech-surface-3d-slice-energy-v1`) and label-free energy training in
its manifest, so it is not a third-party checkpoint. A model from another framework
enters FormaMech only through `piginot.qualify.external` (predictions in, dossier out)
and keeps its own licence.

---

## 5. Bundled Third-Party Data

| Data | Licence (SPDX) | Where | Notes |
| :--- | :--- | :--- | :--- |
| Paderborn rubber-metal bushing tests (Schütte and Wohlleben, 2025, [doi:10.5281/zenodo.14851317](https://doi.org/10.5281/zenodo.14851317)) | `CC-BY-4.0` | `src/piginot/datasets/data/paderborn_bushings_characteristics.json` | Derived first-harmonic table and phase-averaged loops, not the raw signals. Attribution and the list of changes in `PADERBORN_BUSHINGS_NOTICE.md` next to it; shown again in every bushing result and in the Workbench. |

## 6. Data Downloaded by the End-to-End Tests (Never Bundled)

`scripts/e2e/data.py` downloads these on demand into a gitignored cache, checks each file against
its SHA-256, and records source and licence in every result file. No raw file is committed or
shipped. The list with authors and links is in [docs/end-to-end-tests.md](docs/end-to-end-tests.md).

| Data | Licence (SPDX) |
| :--- | :--- |
| SO-101 robot arm and printed parts (TheRobotStudio), recorded SO-101 motions (SAGE) | `Apache-2.0` |
| UR5 description (ROS-Industrial, from `example-robot-data`) | `BSD-3-Clause` |
| UR5 recordings, Unitree G1 recordings and model, 6061-T6 fatigue tests, notched steel specimens, aluminium lugs, SUM4Re steel beam, CARPIUC notched mortar beams | `CC-BY-4.0` |

