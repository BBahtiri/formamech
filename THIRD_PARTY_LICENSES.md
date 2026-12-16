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
| `formamech[cad-gpl]` | `gmsh` (`GPL-2.0-or-later`) | Explicit opt-in legacy fallback for in-process `gmsh.model.occ` workflows (`GmshOccOptInKernel`). Never installed by default or by `[all-mit]` / `[cad-occ]`. |
| `plugins/formamech-dolfinx` | `dolfinx` (`LGPL-3.0-or-later`) | Strictly isolated out-of-core optional reference oracle plugin; never imported by core `formamech` or `piginot`. |
| User-installed NVIDIA `cuDSS` (optional) | Proprietary NVIDIA EULA | Never declared, vendored, or bundled in FormaMech wheels; dynamically detected at runtime only if explicitly installed by the end user. |

---

## 4. Algorithm Provenance (Ideas From Papers, No Third-Party Code or Weights)

Some FormaMech operators adopt published architectural ideas. They are implemented in
FormaMech from the papers, import only `torch`, and ship no code, configuration or
weights from the original authors' repositories.

| FormaMech module | Ideas adopted (paper) | Not used |
| :--- | :--- | :--- |
| `piginot.operators.surface_operator_3d` (`Surface3DEnergyOperator`) | Physics-slice attention and locally adaptive slice temperature (Transolver / Transolver++), linear-attention neural operators (LinearNO), anchor-token subsampling (AB-UPT, arXiv:2502.09692), low-rank query compression (LRQ-Solver) | Emmi AI's `noether` framework (non-production licence) and its Hugging Face weights (CC-BY-NC-4.0 by default); NVIDIA PhysicsNeMo code; the Transolver reference repository |

Weights in `bundles/` are trained by FormaMech on the data named in each bundle
manifest. A model imported from another framework enters FormaMech only through
`piginot.qualify.external` (predictions in, dossier out) and keeps its own licence.
