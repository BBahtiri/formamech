import type { Doctor } from "../api/types";

/** One plain sentence on which compute device this server uses, for the Preflight page. */
export function describeAccelerator(doctor: Pick<Doctor, "cuda_available" | "accelerator">): string {
  const a = doctor.accelerator;
  if (a) {
    const name = a.device_name ? ` (${a.device_name})` : "";
    if (a.backend === "cuda") return ` GPU detected: NVIDIA CUDA${name}.`;
    if (a.backend === "rocm") return ` GPU detected: AMD ROCm${name}.`;
    if (a.torch_build === "cpu") return " No GPU: this PyTorch build is CPU only, so CPU paths are used.";
    const kind = a.torch_build === "rocm" ? "AMD ROCm" : "NVIDIA CUDA";
    return ` No GPU found (this PyTorch is a ${kind} build): CPU paths are used. If this machine has a GPU, check its driver.`;
  }
  if (doctor.cuda_available === null) return "";
  return doctor.cuda_available ? " GPU detected." : " No GPU: CPU paths are used.";
}
