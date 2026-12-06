import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { App } from "../App";
import {
  canonicalJsonString,
  simulateOneByteTamper,
  verifyFmbBundleClient,
} from "../core/fmbVerifier";
import { parseFmbArchiveBuffer } from "../core/fmbZipReader";
import { evaluateSceneField } from "../core/ortWebEngine";
import { createBuiltInShowcaseBundle } from "../data/builtInShowcases";

afterEach(() => {
  cleanup();
});

describe("FormaMech WebGPU Studio Core & Verification", () => {
  it("serializes RFC 8785 canonical JSON deterministically with sorted keys", () => {
    const raw = { z: 1, a: -0, nested: { b: true, a: "ok" } };
    expect(canonicalJsonString(raw)).toBe('{"a":0,"nested":{"a":"ok","b":true},"z":1}');
  });

  it("verifies sealed built-in .fmb bundles and catches 1-byte tampering via SubtleCrypto", async () => {
    const clean = await createBuiltInShowcaseBundle("sum4re-crane-beam");
    const okReport = await verifyFmbBundleClient(clean);
    expect(okReport.verified).toBe(true);
    expect(okReport.manifestDigestOk).toBe(true);
    expect(okReport.passportDigestOk).toBe(true);
    expect(okReport.allFilesOk).toBe(true);
    expect(okReport.errors).toEqual([]);

    const tampered = simulateOneByteTamper(clean);
    const badReport = await verifyFmbBundleClient(tampered);
    expect(badReport.verified).toBe(false);
    expect(badReport.allFilesOk).toBe(false);
    expect(badReport.errors.some((e) => e.includes("runtimes/webgpu_scene.json"))).toBe(
      true,
    );
  });

  it("evaluates NFCP simultaneous bands and encloses real SUM4Re FOS sensors", async () => {
    const bundle = await createBuiltInShowcaseBundle("sum4re-crane-beam");
    const state = evaluateSceneField(
      bundle.scene,
      bundle.scene.parameter_axes.map((ax) => ax.default_value),
      "webgpu",
    );
    expect(state.peakNfcpUpperMpa).toBeGreaterThan(state.peakVonMisesMpa);
    expect(state.structuralPassCertified).toBe(true);
    expect(state.sensorEvaluations.length).toBe(3);
    expect(state.sensorEvaluations.every((s) => s.insideCertifiedBand)).toBe(true);
  });

  it("renders standalone WebGPU Studio UI and toggles live 1-byte tamper audit", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId("passport-status-badge").textContent).toBe("Verified");
    });

    const tamperBtn = screen.getByRole("button", { name: /Simulate 1-byte tamper/i });
    fireEvent.click(tamperBtn);

    await waitFor(() => {
      expect(screen.getByTestId("passport-status-badge").textContent).toBe("Tampered");
    });

    const restoreBtn = screen.getByRole("button", { name: /Restore verified bundle/i });
    fireEvent.click(restoreBtn);

    await waitFor(() => {
      expect(screen.getByTestId("passport-status-badge").textContent).toBe("Verified");
    });
  });

  it("parses and cryptographically verifies Python-exported .fmb v2.0 archives byte-for-byte", async () => {
    const showcaseDir = resolve(
      process.cwd(),
      "../../.formamech-runs/phase1_showcase/showcases",
    );
    const archives = [
      "mounting_lug_3d.fmb",
      "sum4re_crane_beam.fmb",
      "sbr_6hole_dic.fmb",
    ];
    const existing = archives
      .map((name) => ({ name, full: resolve(showcaseDir, name) }))
      .filter((item) => existsSync(item.full));

    if (existing.length === 0) {
      return;
    }

    for (const item of existing) {
      const raw = readFileSync(item.full);
      const parsed = await parseFmbArchiveBuffer(
        new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength),
        item.name,
      );
      const report = await verifyFmbBundleClient(parsed);
      expect(report.verified).toBe(true);
      expect(report.manifestDigestOk).toBe(true);
      expect(report.passportDigestOk).toBe(true);
      expect(report.allFilesOk).toBe(true);
      expect(report.epistemicOrthogonalityOk).toBe(true);

      const tamperedReport = await verifyFmbBundleClient(
        simulateOneByteTamper(parsed),
      );
      expect(tamperedReport.verified).toBe(false);
    }
  });
});
