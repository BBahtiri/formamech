# Install FormaMech

FormaMech needs Python 3.11, 3.12 or 3.13. Use a fresh virtual environment:

```bash
# Linux and macOS
python -m venv .venv
source .venv/bin/activate
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Source checkout or PyPI

The two are not the same. These docs describe `main`.

| | Source checkout | PyPI |
| :--- | :--- | :--- |
| What you get | `main`, with everything these docs describe | the latest release, which has fewer capabilities |
| Shipped models, examples and benchmarks | yes | no, the wheel holds the code only |
| Browser Workbench | `workbench` extra | releases up to 0.4.0 have no `workbench` extra; they have the classic `ui` extra |

The [changelog](https://github.com/BBahtiri/formamech/blob/main/CHANGELOG.md) lists what came after the latest
release under *Unreleased*. `formamech --version` shows what you have.

### From source

```bash
git clone https://github.com/BBahtiri/formamech.git
cd formamech
python -m pip install -e ".[runtime]"                      # predict with the shipped models
python -m pip install -e ".[verify]"                       # add FEM, training and certification
python -m pip install -e ".[verify,cad-gpl,workbench]"     # add 3D meshing and the browser Workbench
```

Then `formamech ui` opens the Workbench. See [Workbench](workbench.md).

### From PyPI

```bash
pip install "formamech[all-mit]"      # FEM, training, verification, plots, MCP and export
pip install "formamech[all-mit,ui]"   # the same with the classic 2D interface (formamech ui)
```

## Extras

| Extra | Adds | Licence of what it pulls in |
| :--- | :--- | :--- |
| (none) | contracts, trust receipts, Credibility Passports, `formamech-verify` | permissive |
| `verify-lite` | receipt, certificate and `.fmb` checks with NumPy, without PyTorch | permissive |
| `runtime` | prediction with a model bundle: NumPy, PyTorch, safetensors | permissive |
| `verify` | FEM solves, training and certification | permissive |
| `all-mit` | `verify` plus mesh and DXF files, plots, MCP, ONNX export | permissive |
| `workbench` | the browser Workbench; install it together with `verify` or `all-mit` (source only until the next release) | permissive |
| `ui` | the classic Streamlit interface for 2D studies, `formamech ui --legacy` on `main` | permissive |
| `cad-gpl` | the Gmsh mesher for STEP and DXF import and 3D meshing | GPL-2.0-or-later |
| `cad-occ` | the OpenCASCADE B-Rep kernel (build123d) | Apache-2.0 and LGPL |
| `cad-skin` | volume meshes for STL files and other skin-only parts (source only until the next release) | MPL-2.0 |
| `gpu-fem` | sparse solves on a CUDA GPU, see [GPU FEM](gpu-fem-backend.md) | Apache-2.0 |
| `trust-sign` | Sigstore signing of bundles | Apache-2.0 |
| `sim-mujoco` | checking a robot in MuJoCo (source only until the next release) | permissive |
| `realtime` | a compiled control step for the humanoid example (source only until the next release) | permissive |

`pip install "formamech[...]"` takes several at once, separated by commas. The default install contains no GPL
code; [third-party licences](https://github.com/BBahtiri/formamech/blob/main/THIRD_PARTY_LICENSES.md) has the details.

## 3D meshing needs `cad-gpl`

The sample block, STEP upload, `formamech cad import` and 3D meshing in the Workbench and the agent harness need
the `gmsh` Python package, which the `cad-gpl` extra installs. `cad-occ` is not a mesher. A `gmsh` program on your
`PATH` is used only by the Python class `SubprocessGmshMesher`, not by those commands.

On Linux, Gmsh may need the OpenGL utility library: `sudo apt install libglu1-mesa`.

## Check the installation

```bash
formamech --version
formamech doctor --check-mesher
```

If you have the older `piginot` distribution installed, start with a new virtual environment.
