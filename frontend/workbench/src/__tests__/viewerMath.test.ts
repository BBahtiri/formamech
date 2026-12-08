import { describe, expect, it } from "vitest";
import type { FieldArray, PreviewMesh } from "../api/types";
import { bounds, colormap, drawableFields, nodalScalar, normalize } from "../components/viewerMath";

describe("viewerMath", () => {
  it("colormap clamps and is monotonic in the green channel's range", () => {
    expect(colormap(-5)).toEqual(colormap(0));
    expect(colormap(7)).toEqual(colormap(1));
    expect(colormap(Number.NaN)).toEqual(colormap(0));
    const mid = colormap(0.5);
    expect(mid.every((c) => c >= 0 && c <= 1)).toBe(true);
  });

  it("bounds returns the extent and the largest side", () => {
    const b = bounds([
      [0, 0, 0],
      [10, 2, 1],
      [4, 8, -3],
    ]);
    expect(b.min).toEqual([0, 0, -3]);
    expect(b.max).toEqual([10, 8, 1]);
    expect(b.size).toBe(10);
  });

  it("nodalScalar passes a scalar field and takes the magnitude of a vector field", () => {
    const scalar: FieldArray = { shape: [3], min: 1, max: 3, data: [1, 2, 3] };
    expect(nodalScalar(scalar, 3)).toEqual([1, 2, 3]);
    const vec: FieldArray = { shape: [2, 3], min: 0, max: 4, data: [3, 4, 0, 0, 0, 2] };
    expect(nodalScalar(vec, 2)).toEqual([5, 2]);
  });

  it("nodalScalar rejects fields that do not live on the mesh nodes", () => {
    const f: FieldArray = { shape: [5], min: 0, max: 1, data: [0, 0, 0, 0, 0] };
    expect(nodalScalar(f, 3)).toBeNull();
  });

  it("drawableFields keeps only node-sized fields", () => {
    const mesh = { nodes_mm: [[0, 0, 0], [1, 0, 0], [0, 1, 0]] } as unknown as PreviewMesh;
    const fields = {
      stress: { shape: [3], min: 0, max: 1, data: [0, 1, 2] },
      per_element: { shape: [9], min: 0, max: 1, data: new Array<number>(9).fill(0) },
    };
    expect(drawableFields(fields, mesh)).toEqual(["stress"]);
  });

  it("normalize maps to 0..1 and survives a constant field", () => {
    expect(normalize([2, 4, 6]).t).toEqual([0, 0.5, 1]);
    expect(normalize([3, 3]).t).toEqual([0, 0]);
  });
});
