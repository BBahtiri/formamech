import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import type { UmatExportResult, UmatParity } from "../api/types";
import { UmatResultView, umatConventionText, umatParityTone } from "../components/UmatExport";

const SCOPE =
  "Material-point agreement between the generated Fortran and the PyTorch material. Not a run inside Abaqus or CalculiX and not an experimental validation.";

const result = (parity: UmatParity): UmatExportResult => ({
  name: "rubber",
  model_name: "pann-0123456789abcdef",
  material_content_hash: "ab".repeat(32),
  invariant_basis: "isochoric_polyconvex",
  hidden_dims: [16, 16],
  source_sha256: "cd".repeat(32),
  output_dir: "exports/umat",
  files: ["exports/umat/umat_rubber.f90", "exports/umat/rubber_material.inp", "exports/umat/rubber_umat_report.json"],
  conventions: {},
  parity,
  scope: SCOPE,
});

const verified: UmatParity = {
  status: "verified",
  n_points: 24,
  max_relative_stress_error: 1.2e-15,
  max_relative_tangent_error: 2.1e-10,
  max_relative_tangent_asymmetry: 3e-16,
  cutback_at_inadmissible_deformation: true,
  compiler: "GNU Fortran 13.3.0",
  scope: SCOPE,
};

describe("UMAT export result", () => {
  it("only a compiled and compared file earns the ok tone", () => {
    expect(umatParityTone("verified")).toBe("ok");
    expect(umatParityTone("failed")).toBe("refused");
    expect(umatParityTone("not_run")).toBe("unverified");
  });

  it("shows the agreement, the compiler and the files for a verified export", () => {
    render(
      <MemoryRouter>
        <UmatResultView result={result(verified)} />
      </MemoryRouter>,
    );
    expect(screen.getByText("matches FormaMech")).toBeInTheDocument();
    expect(screen.getByText("1.20e-15")).toBeInTheDocument();
    expect(screen.getByText("2.10e-10")).toBeInTheDocument();
    expect(screen.getByText("GNU Fortran 13.3.0")).toBeInTheDocument();
    expect(screen.getByText("exports/umat/umat_rubber.f90")).toBeInTheDocument();
    expect(screen.getByText(/Not a run inside Abaqus or CalculiX/)).toBeInTheDocument();
  });

  it("shows the rotation invariance and the CalculiX convention for the calculix target", () => {
    render(
      <MemoryRouter>
        <UmatResultView
          result={{
            ...result({ ...verified, target: "calculix", max_relative_objectivity_error: 4.4e-16 }),
            target: "calculix",
          }}
        />
      </MemoryRouter>,
    );
    expect(screen.getByText("UMAT for rubber (CalculiX)")).toBeInTheDocument();
    expect(screen.getByText("Rotation invariance")).toBeInTheDocument();
    expect(screen.getByText("4.40e-16")).toBeInTheDocument();
    expect(screen.getByText(/corotational frame/)).toBeInTheDocument();
    expect(screen.getByText(/ABAQUSNL_<name>/)).toBeInTheDocument();
  });

  it("does not show the rotation invariance for the Abaqus target and warns about CalculiX", () => {
    render(
      <MemoryRouter>
        <UmatResultView result={{ ...result(verified), target: "abaqus" }} />
      </MemoryRouter>,
    );
    expect(screen.queryByText("Rotation invariance")).not.toBeInTheDocument();
    expect(screen.getByText(/CalculiX needs the CalculiX target/)).toBeInTheDocument();
    expect(umatConventionText(undefined)).toBe(umatConventionText("abaqus"));
  });

  it("says plainly that an unchecked file was not compiled", () => {
    render(
      <MemoryRouter>
        <UmatResultView
          result={result({ status: "not_run", reason: "no Fortran compiler was found on PATH", scope: SCOPE })}
        />
      </MemoryRouter>,
    );
    expect(screen.getByText("not checked")).toBeInTheDocument();
    expect(screen.getByText(/was written but not compiled/)).toBeInTheDocument();
    expect(screen.queryByText("Stress agreement")).not.toBeInTheDocument();
  });

  it("marks a failed check as failed", () => {
    render(
      <MemoryRouter>
        <UmatResultView result={result({ ...verified, status: "failed", max_relative_stress_error: 0.4 })} />
      </MemoryRouter>,
    );
    expect(screen.getByText("check failed")).toBeInTheDocument();
  });
});
