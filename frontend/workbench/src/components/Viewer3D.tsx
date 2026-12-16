import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { FieldSet, PreviewMesh } from "../api/types";
import { useAppliedMode } from "../lib/mode";
import { fieldTitle } from "../lib/schemaLabels";
import { bounds, colormap, drawableFields, maxAbs, nodalScalar, normalize } from "./viewerMath";

function surfaceColour(): THREE.Color {
  return new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue("--surface-1").trim() || "#0f1011");
}

interface Props {
  mesh: PreviewMesh;
  fieldSet?: FieldSet | null;
  height?: number;
  /** Shown when there is no field to draw. */
  emptyHint?: string;
}

/** Surface mesh with an optional nodal field and exaggerated displacement. */
export default function Viewer3D({
  mesh,
  fieldSet,
  height = 460,
  emptyHint = "Geometry only. Run an analysis to see fields.",
}: Props) {
  const host = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const mode = useAppliedMode();
  const names = useMemo(
    () => (fieldSet ? drawableFields(fieldSet.fields, mesh) : []),
    [fieldSet, mesh],
  );
  const [fieldName, setFieldName] = useState<string>("");
  const [wire, setWire] = useState(false);
  const [deform, setDeform] = useState(0);
  const active = fieldName && names.includes(fieldName) ? fieldName : (names.find((n) => /von_mises/i.test(n)) ?? names[0] ?? "");
  const displacement = fieldSet?.fields["nodal_displacement"];

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const width = el.clientWidth || 640;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(surfaceColour());
    rendererRef.current = renderer;
    el.appendChild(renderer.domElement);

    const b = bounds(mesh.nodes_mm);
    const centre = b.min.map((m, k) => (m + (b.max[k] as number)) / 2);
    const nodes = mesh.nodes_mm.length;
    const positions = new Float32Array(nodes * 3);
    const dispArr =
      displacement && displacement.shape[0] === nodes && displacement.shape[1] === 3
        ? displacement.data
        : null;
    const maxDisp = dispArr ? maxAbs(dispArr, 1e-12) : 1;
    const scale = dispArr && deform > 0 ? (deform / 100) * (b.size * 0.25) / maxDisp : 0;
    for (let i = 0; i < nodes; i++) {
      for (let k = 0; k < 3; k++) {
        const base = (mesh.nodes_mm[i]?.[k] ?? 0) - (centre[k] as number);
        positions[i * 3 + k] = base + (dispArr ? (dispArr[i * 3 + k] ?? 0) * scale : 0);
      }
    }
    const index = new Uint32Array(mesh.triangles.length * 3);
    mesh.triangles.forEach((t, i) => {
      index[i * 3] = t[0] ?? 0;
      index[i * 3 + 1] = t[1] ?? 0;
      index[i * 3 + 2] = t[2] ?? 0;
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    geometry.computeVertexNormals();

    const colors = new Float32Array(nodes * 3);
    const scalars = active && fieldSet ? nodalScalar(fieldSet.fields[active]!, nodes) : null;
    if (scalars) {
      const { t } = normalize(scalars);
      t.forEach((v, i) => colors.set(colormap(v), i * 3));
    } else {
      for (let i = 0; i < nodes; i++) colors.set([0.55, 0.57, 0.65], i * 3);
    }
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.6,
      metalness: 0.05,
      side: THREE.DoubleSide,
      wireframe: wire,
    });
    const object = new THREE.Mesh(geometry, material);

    const scene = new THREE.Scene();
    scene.add(object);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x303040, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(1, 1.5, 2);
    scene.add(key);

    const camera = new THREE.PerspectiveCamera(40, width / height, b.size / 100, b.size * 50);
    camera.position.set(b.size * 1.4, b.size * 1.1, b.size * 1.8);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    let frame = 0;
    const loop = () => {
      controls.update();
      renderer.render(scene, camera);
      frame = requestAnimationFrame(loop);
    };
    loop();
    const onResize = () => {
      const w = el.clientWidth || width;
      renderer.setSize(w, height);
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
    };
    window.addEventListener("resize", onResize);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", onResize);
      controls.dispose();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      rendererRef.current = null;
      renderer.domElement.remove();
    };
  }, [mesh, fieldSet, active, wire, deform, displacement, height]);

  // The background follows the light/dark switch without rebuilding the scene or resetting the camera.
  useEffect(() => {
    rendererRef.current?.setClearColor(surfaceColour());
  }, [mode]);

  const unit = active ? fieldTitle(active).unit : null;
  const range = useMemo(() => {
    const f = active && fieldSet ? fieldSet.fields[active] : undefined;
    if (!f) return null;
    const s = nodalScalar(f, mesh.nodes_mm.length);
    return s ? normalize(s) : null;
  }, [active, fieldSet, mesh]);

  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row spread">
        <div className="row">
          {names.length > 0 ? (
            <select
              aria-label="Field"
              style={{ width: "auto" }}
              value={active}
              onChange={(e) => setFieldName(e.target.value)}
            >
              {names.map((n) => (
                <option key={n} value={n}>
                  {fieldTitle(n).label}
                  {fieldTitle(n).unit ? ` (${fieldTitle(n).unit})` : ""}
                </option>
              ))}
            </select>
          ) : (
            <span className="muted">{emptyHint}</span>
          )}
          <label className="row muted" style={{ gap: 6 }}>
            <input type="checkbox" checked={wire} onChange={(e) => setWire(e.target.checked)} /> Wireframe
          </label>
          {displacement ? (
            <label className="row muted" style={{ gap: 6 }}>
              Deformation
              <input
                type="range"
                min={0}
                max={100}
                value={deform}
                onChange={(e) => setDeform(Number(e.target.value))}
                style={{ width: 120, minHeight: 0, padding: 0 }}
              />
            </label>
          ) : null}
        </div>
        {range ? (
          <div className="row mono muted" style={{ gap: 8 }} role="group" aria-label={`Colour scale for ${fieldTitle(active).label}`}>
            <span>{range.min.toPrecision(3)}</span>
            <span
              style={{
                width: 120,
                height: 8,
                borderRadius: 4,
                background: `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1]
                  .map((t) => {
                    const [r, g, b] = colormap(t);
                    return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
                  })
                  .join(",")})`,
              }}
            />
            <span>{range.max.toPrecision(3)}</span>
            {unit ? <span>{unit}</span> : null}
          </div>
        ) : null}
      </div>
      <div
        ref={host}
        data-testid="viewer-3d"
        style={{ height, borderRadius: 12, overflow: "hidden", border: "1px solid var(--hairline)" }}
      />
    </div>
  );
}
