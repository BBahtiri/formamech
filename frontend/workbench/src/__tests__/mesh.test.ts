import { describe, expect, it } from "vitest";
import type { FieldArray, FieldSet } from "../api/types";
import { designMeshes, nodalFromElements, rows, tetSurface } from "../lib/mesh";

const arr = (shape: number[], data: number[]): FieldArray => ({
  shape,
  min: Math.min(...data),
  max: Math.max(...data),
  data,
});

describe("mesh helpers", () => {
  it("rows rebuilds a 2D array and rejects the wrong width", () => {
    expect(rows(arr([2, 3], [1, 2, 3, 4, 5, 6]), 3)).toEqual([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(rows(arr([2, 3], [1, 2, 3, 4, 5, 6]), 4)).toBeNull();
    expect(rows(undefined, 3)).toBeNull();
  });

  it("a single tetrahedron has four surface faces", () => {
    expect(tetSurface([[0, 1, 2, 3]])).toHaveLength(4);
  });

  it("two tetrahedra sharing a face lose that face", () => {
    // (0,1,2) is shared; each tet has 3 other faces.
    const surf = tetSurface([
      [0, 1, 2, 3],
      [0, 1, 2, 4],
    ]);
    expect(surf).toHaveLength(6);
    const shared = surf.some((f) => [...f].sort().join() === "0,1,2");
    expect(shared).toBe(false);
  });

  it("removed elements expose the faces they were hiding", () => {
    const cells = [
      [0, 1, 2, 3],
      [0, 1, 2, 4],
    ];
    expect(tetSurface(cells, [true, false])).toHaveLength(4);
    expect(tetSurface(cells, [false, false])).toHaveLength(0);
  });

  it("nodalFromElements averages over kept elements only", () => {
    const cells = [
      [0, 1, 2, 3],
      [0, 1, 2, 4],
    ];
    expect(nodalFromElements(5, cells, [1, 3])).toEqual([2, 2, 2, 1, 3]);
    expect(nodalFromElements(5, cells, [1, 3], [true, false])).toEqual([1, 1, 1, 1, 0]);
  });
});

describe("designMeshes", () => {
  const cells = arr([2, 4], [0, 1, 2, 3, 0, 1, 2, 4]);
  const nodes = arr([5, 3], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]);

  it("recognises a topology result and applies the solid mask", () => {
    const set: FieldSet = {
      path: "t.npz",
      fields: {
        nodes,
        cells,
        element_densities: arr([2], [0.9, 0.2]),
        solid_element_mask: arr([2], [1, 0]),
        compliance_history: arr([3], [9, 5, 4]),
      },
    };
    const d = designMeshes(set);
    expect(d?.kind).toBe("topology");
    expect(d?.views).toHaveLength(1);
    expect(d?.views[0]?.mesh.triangles).toHaveLength(4);
    expect(d?.history).toEqual([9, 5, 4]);
  });

  it("recognises a shape result with an initial and an optimized view", () => {
    const set: FieldSet = {
      path: "f.npz",
      fields: {
        initial_nodes: nodes,
        optimized_nodes: nodes,
        cells,
        surface_triangles: arr([1, 3], [0, 1, 2]),
      },
    };
    const d = designMeshes(set);
    expect(d?.kind).toBe("shape");
    expect(d?.views.map((v) => v.id)).toEqual(["initial", "optimized"]);
  });

  it("returns null for something that is neither", () => {
    expect(designMeshes({ path: "x.npz", fields: { cells } })).toBeNull();
  });
});
