# GPU Differentiable Sparse FEM Backend (`torch-sla-3d`)

FormaMech's `TorchGpuFemBackend3D` (`piginot.fem.gpu_assembly_3d`, registered as
entry point `torch-sla-3d`) moves 3D `TET4`/`TET10` finite-strain hyperelastic
assembly, sparse linear solves, and `O(1)`-graph implicit adjoints directly onto
PyTorch CUDA/ROCm/CPU tensors in strict `float64`.

## Architecture

1. **Device-Resident Pure-MIT Assembly (`TorchGpuGeometry3D` + `assemble_3d_hyperelastic_torch`):**
   Precomputes isoparametric shape gradients, quadrature weights, and coalesced CSR
   scatter indices once on device, assembling internal forces and global tangent
   stiffness matrices via batched `torch.einsum` + `index_add_` with zero NumPy or
   SciPy host-device round-trips.
2. **Optional Apache-2.0 `torch-sla` Sparse Acceleration:**
   Install `pip install formamech[gpu-fem]` to unlock GPU sparse solves via
   `torch-sla`. When optional compiled CUDA extensions (`cuDSS`, `AmgX`) are
   absent or ABI-mismatched, FormaMech emits actionable diagnostics via
   `diagnose_torch_sla()` and falls back cleanly to pure-PyTorch `float64`
   block-Jacobi PCG/BiCGSTAB (`rtol <= 1e-10`) and exact CPU direct solves.
3. **Matrix-Free Tangent Matvec (`apply_tangent_matrix_free_3d`):**
   Evaluates `K_T @ v` directly at element quadrature points without materializing
   global CSR storage—preparing the Phase 3 `TET10 → TET4` p-multigrid scaling
   path for `>500k` DOF meshes on 24 GB VRAM.
4. **Multiplicative Thermal & Swelling Kinematics Seam (`F = F_m · F_th · F_ch`):**
   `assemble_3d_hyperelastic_torch` natively accepts isotropic thermal and
   electrochemical swelling stretches with exact reference-volume tangent pullback.

## Licensing & EULA Notice

- FormaMech's assembly and pure-PyTorch Krylov solver are **100% pure-MIT**.
- `torch-sla` is **Apache-2.0** (recorded in `THIRD_PARTY_LICENSES.md`).
- Optional NVIDIA `cuDSS` carries a **proprietary NVIDIA End-User License
  Agreement** and is **never bundled or declared** as a FormaMech dependency;
  FormaMech only auto-detects it if explicitly installed by the end user.

## Exact-Parity Mandate

`float32` iterative solves are strictly disallowed for Tier-2 exact fallback.
`TorchGpuFemBackend3D` enforces `float64` assembly and verifies `<= 1e-12`
cross-backend parity against `ScikitFemBackend3D`.

## Which GPU runtime is in use

`piginot.fem.torch_sparse_solver.describe_torch_accelerator()` reports whether the installed PyTorch drives
NVIDIA CUDA, AMD ROCm or no device (`backend`), what the build is (`torch_build`: `cuda`, `rocm` or `cpu`), the
device name and the CUDA or HIP version. `formamech doctor` and the Workbench Preflight page show it, so a ROCm
wheel with a missing driver reads as "an AMD ROCm build, no device found" rather than as "no GPU".

Portability status: the continuous-integration runs cover CPU only (Ubuntu and Windows), so the CUDA and ROCm paths
are not exercised by CI. ROCm is reported but not verified. One known gap: the GPU fingerprint stored with replay
receipts (`device_name`, `cuda_version`, `cublas_workspace`) is part of the profile hash, so it was not changed, and
on a ROCm device its `cuda_version` reads `unknown`.
