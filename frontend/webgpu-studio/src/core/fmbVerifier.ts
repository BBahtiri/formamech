import type {
  ClientVerificationReport,
  FileAuditEntry,
  LoadedFmbBundle,
} from "./types";

const ALLOWED_CLAIM_LEVELS = new Set([
  "NOT_VERIFIED",
  "STRUCTURALLY_VERIFIED",
  "PHYSICS_VERIFIED",
  "HOLDOUT_VERIFIED",
]);

/**
 * RFC 8785 (JCS) deterministic canonical JSON serializer matching Python rfc8785.
 */
export function canonicalJsonString(value: unknown): string {
  if (value === null) return "null";
  const t = typeof value;
  if (t === "boolean") return value ? "true" : "false";
  if (t === "number") {
    if (!Number.isFinite(value as number)) {
      throw new Error("RFC 8785 forbids non-finite numbers");
    }
    return Object.is(value, -0) ? "0" : JSON.stringify(value);
  }
  if (t === "string") return JSON.stringify(value);
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalJsonString(item)).join(",")}]`;
  }
  if (t === "object") {
    const record = value as Record<string, unknown>;
    const keys = Object.keys(record).sort();
    const parts: string[] = [];
    for (const k of keys) {
      if (record[k] === undefined) continue;
      parts.push(`${JSON.stringify(k)}:${canonicalJsonString(record[k])}`);
    }
    return `{${parts.join(",")}}`;
  }
  throw new Error(`Unsupported value type in RFC 8785 canonical JSON: ${t}`);
}

export function canonicalJsonBytes(value: unknown): Uint8Array {
  return new TextEncoder().encode(canonicalJsonString(value));
}

export async function sha256Hex(data: Uint8Array): Promise<string> {
  const copy = new Uint8Array(data.byteLength);
  copy.set(data);
  const digest = await globalThis.crypto.subtle.digest("SHA-256", copy);
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i += 1) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

/**
 * Fully offline client-side SubtleCrypto verification of a FormaMech .fmb v2.0 bundle:
 * 1. Recomputes SHA-256 of every archived file against fmb.manifest.json.
 * 2. Recomputes RFC 8785 manifest_sha256.
 * 3. Recomputes RFC 8785 passport_sha256.
 * 4. Checks ASME V&V 10 numerical-vs-experimental epistemic orthogonality.
 */
export async function verifyFmbBundleClient(
  bundle: LoadedFmbBundle,
): Promise<ClientVerificationReport> {
  const errors: string[] = [];
  const fileAudits: FileAuditEntry[] = [];

  // 1. Verify manifest digest
  const manifestBody: Record<string, unknown> = { ...bundle.manifest };
  delete manifestBody.manifest_sha256;
  const computedManifestSha = await sha256Hex(canonicalJsonBytes(manifestBody));
  const expectedManifestSha = String(bundle.manifest.manifest_sha256 ?? "");
  const manifestDigestOk =
    expectedManifestSha.length === 64 && computedManifestSha === expectedManifestSha;
  if (!manifestDigestOk) {
    errors.push(
      `Manifest SHA-256 mismatch: expected ${expectedManifestSha.slice(0, 12)}..., got ${computedManifestSha.slice(0, 12)}...`,
    );
  }

  // 2. Verify every listed file in fmb.manifest.json
  let allFilesOk = true;
  const manifestFiles = bundle.manifest.files ?? {};
  for (const [relpath, entry] of Object.entries(manifestFiles).sort()) {
    const raw = bundle.rawFiles[relpath];
    if (!raw) {
      allFilesOk = false;
      errors.push(`Missing listed file: ${relpath}`);
      fileAudits.push({
        relpath,
        expectedSha256: entry.sha256,
        actualSha256: "<missing>",
        bytes: 0,
        ok: false,
      });
      continue;
    }
    const actual = await sha256Hex(raw);
    const ok = actual === entry.sha256 && raw.byteLength === entry.bytes;
    if (!ok) {
      allFilesOk = false;
      errors.push(
        `File digest/size mismatch for ${relpath}: expected ${entry.sha256.slice(0, 12)}..., got ${actual.slice(0, 12)}...`,
      );
    }
    fileAudits.push({
      relpath,
      expectedSha256: entry.sha256,
      actualSha256: actual,
      bytes: raw.byteLength,
      ok,
    });
  }

  // Detect unlisted extra files
  for (const rel of Object.keys(bundle.rawFiles).sort()) {
    if (rel === "fmb.manifest.json") continue;
    if (!(rel in manifestFiles)) {
      allFilesOk = false;
      errors.push(`Unlisted file detected in archive: ${rel}`);
    }
  }

  // 3. Verify Credibility Passport digest & ASME V&V 10 epistemic orthogonality
  let passportDigestOk = true;
  let epistemicOrthogonalityOk = true;
  let expectedPassportSha: string | null = null;
  let computedPassportSha: string | null = null;

  if (bundle.passport) {
    expectedPassportSha = String(bundle.passport.passport_sha256 ?? "");
    const ppBody: Record<string, unknown> = { ...bundle.passport };
    delete ppBody.passport_sha256;
    computedPassportSha = await sha256Hex(canonicalJsonBytes(ppBody));
    passportDigestOk =
      expectedPassportSha.length === 64 &&
      computedPassportSha === expectedPassportSha;
    if (!passportDigestOk) {
      errors.push(
        `Credibility Passport SHA-256 mismatch: expected ${expectedPassportSha.slice(0, 12)}..., got ${computedPassportSha.slice(0, 12)}...`,
      );
    }

    const ep = bundle.passport.epistemic_posture;
    if (!ep || !ALLOWED_CLAIM_LEVELS.has(ep.numerical_claim_level)) {
      epistemicOrthogonalityOk = false;
      errors.push(
        `Illegal numerical_claim_level: ${ep?.numerical_claim_level ?? "<missing>"}`,
      );
    }
    if (ep?.numerical_equals_experimental === true) {
      epistemicOrthogonalityOk = false;
      errors.push(
        "ASME V&V 10 violation: numerical_equals_experimental cannot be true",
      );
    }
    if (ep?.experimental_validation_tier === "HOLDOUT_EXPERIMENTALLY_VALIDATED") {
      const vv10 = bundle.passport.experimental_vv10;
      if (!vv10 || !vv10.passed || vv10.is_synthetic_only || vv10.blind_holdout_count < 1) {
        epistemicOrthogonalityOk = false;
        errors.push(
          "Overclaim detected: HOLDOUT_EXPERIMENTALLY_VALIDATED without passed blind physical coupon evidence",
        );
      }
    }
  }

  return {
    verified:
      manifestDigestOk &&
      allFilesOk &&
      passportDigestOk &&
      epistemicOrthogonalityOk &&
      errors.length === 0,
    manifestDigestOk,
    passportDigestOk,
    epistemicOrthogonalityOk,
    allFilesOk,
    expectedManifestSha256: expectedManifestSha,
    computedManifestSha256: computedManifestSha,
    expectedPassportSha256: expectedPassportSha,
    computedPassportSha256: computedPassportSha,
    errors,
    fileAudits,
  };
}

/**
 * Return a shallow copy of the bundle with 1 byte flipped in runtimes/webgpu_scene.json
 * to prove client-side SubtleCrypto tamper detection live in the UI.
 */
export function simulateOneByteTamper(bundle: LoadedFmbBundle): LoadedFmbBundle {
  const targetKey = "runtimes/webgpu_scene.json";
  const original = bundle.rawFiles[targetKey];
  if (!original || original.byteLength === 0) {
    return bundle;
  }
  const tampered = original.slice();
  const idx = Math.floor(tampered.byteLength / 2);
  tampered[idx] = tampered[idx] ^ 0x01;
  return {
    ...bundle,
    sourceLabel: `${bundle.sourceLabel} [1-BYTE TAMPERED]`,
    rawFiles: {
      ...bundle.rawFiles,
      [targetKey]: tampered,
    },
  };
}
