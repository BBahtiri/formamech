import type {
  CredibilityPassportDoc,
  FmbManifestV2,
  LoadedFmbBundle,
  WebGpuParityDoc,
  WebGpuSceneDoc,
} from "./types";

const EOCD_SIGNATURE = 0x06054b50;
const CD_SIGNATURE = 0x02014b50;
const LFH_SIGNATURE = 0x04034b50;

function assertSafeEntryPath(entryPath: string): void {
  if (
    !entryPath ||
    entryPath.includes("\\") ||
    entryPath.startsWith("/") ||
    entryPath.split("/").some((part) => part === "" || part === "." || part === "..")
  ) {
    throw new Error(`Unsafe archive path rejected (zip-slip protection): ${entryPath}`);
  }
}

async function inflateRawBytes(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("deflate-raw");
    const writer = ds.writable.getWriter();
    const copy = new Uint8Array(compressed.byteLength);
    copy.set(compressed);
    void writer.write(copy);
    void writer.close();
    const reader = ds.readable.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        total += value.byteLength;
      }
    }
    const out = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out;
  }
  throw new Error("Browser does not support DecompressionStream('deflate-raw')");
}

/**
 * Pure zero-dependency ZIP reader supporting STORED (0) and DEFLATE (8) entries
 * with client-side zip-slip validation.
 */
export async function readZipEntries(
  buffer: ArrayBuffer | Uint8Array,
): Promise<Record<string, Uint8Array>> {
  const bytes =
    buffer instanceof Uint8Array
      ? buffer
      : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  // Locate End of Central Directory (EOCD) scanning backwards
  const minOffset = Math.max(0, bytes.byteLength - 65557);
  let eocdOffset = -1;
  for (let pos = bytes.byteLength - 22; pos >= minOffset; pos -= 1) {
    if (view.getUint32(pos, true) === EOCD_SIGNATURE) {
      eocdOffset = pos;
      break;
    }
  }
  if (eocdOffset < 0) {
    throw new Error("Invalid .fmb archive: ZIP EOCD record not found");
  }

  const totalEntries = view.getUint16(eocdOffset + 10, true);
  const cdOffset = view.getUint32(eocdOffset + 16, true);
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const files: Record<string, Uint8Array> = {};

  let cursor = cdOffset;
  for (let i = 0; i < totalEntries; i += 1) {
    if (view.getUint32(cursor, true) !== CD_SIGNATURE) {
      throw new Error("Invalid .fmb archive: corrupt central directory header");
    }
    const compressionMethod = view.getUint16(cursor + 10, true);
    const compressedSize = view.getUint32(cursor + 20, true);
    const nameLength = view.getUint16(cursor + 28, true);
    const extraLength = view.getUint16(cursor + 30, true);
    const commentLength = view.getUint16(cursor + 32, true);
    const localHeaderOffset = view.getUint32(cursor + 42, true);

    const nameBytes = bytes.subarray(cursor + 46, cursor + 46 + nameLength);
    const entryName = decoder.decode(nameBytes);
    cursor += 46 + nameLength + extraLength + commentLength;

    if (entryName.endsWith("/")) {
      continue;
    }
    assertSafeEntryPath(entryName);

    if (view.getUint32(localHeaderOffset, true) !== LFH_SIGNATURE) {
      throw new Error(`Invalid .fmb archive: bad local file header for ${entryName}`);
    }
    const lfhNameLen = view.getUint16(localHeaderOffset + 26, true);
    const lfhExtraLen = view.getUint16(localHeaderOffset + 28, true);
    const dataStart = localHeaderOffset + 30 + lfhNameLen + lfhExtraLen;
    const rawSlice = bytes.subarray(dataStart, dataStart + compressedSize);

    if (compressionMethod === 0) {
      files[entryName] = rawSlice.slice();
    } else if (compressionMethod === 8) {
      files[entryName] = await inflateRawBytes(rawSlice);
    } else {
      throw new Error(
        `Unsupported ZIP compression method ${compressionMethod} for ${entryName}`,
      );
    }
  }
  return files;
}

export async function parseFmbArchiveBuffer(
  buffer: ArrayBuffer | Uint8Array,
  sourceLabel: string,
): Promise<LoadedFmbBundle> {
  const rawFiles = await readZipEntries(buffer);
  const decoder = new TextDecoder("utf-8", { fatal: true });

  const manifestRaw = rawFiles["fmb.manifest.json"];
  if (!manifestRaw) {
    throw new Error("Archive is missing required fmb.manifest.json");
  }
  const manifest = JSON.parse(decoder.decode(manifestRaw)) as FmbManifestV2;

  const sceneRaw = rawFiles["runtimes/webgpu_scene.json"];
  if (!sceneRaw) {
    throw new Error(
      "Archive does not contain runtimes/webgpu_scene.json (export with target='webgpu')",
    );
  }
  const scene = JSON.parse(decoder.decode(sceneRaw)) as WebGpuSceneDoc;

  const passportRaw = rawFiles["passport.jsonld"];
  const passport = passportRaw
    ? (JSON.parse(decoder.decode(passportRaw)) as CredibilityPassportDoc)
    : null;

  const parityRaw = rawFiles["runtimes/webgpu_parity.json"];
  const parity = parityRaw
    ? (JSON.parse(decoder.decode(parityRaw)) as WebGpuParityDoc)
    : null;

  const onnxBytes = rawFiles["runtimes/inference.onnx"] ?? null;

  return {
    sourceLabel,
    rawFiles,
    manifest,
    passport,
    scene,
    parity,
    onnxBytes,
  };
}
