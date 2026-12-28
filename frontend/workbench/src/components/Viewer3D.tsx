import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { FieldSet, InnerSurface, PreviewMesh } from "../api/types";
import { useAppliedMode } from "../lib/mode";
import { formatNumber } from "../lib/run";
import { fieldTitle } from "../lib/schemaLabels";
import { bounds, colormap, drawableFields, maxAbs, nodalScalar, normalize } from "./viewerMath";

function tokenColour(name: string, otherwise: string): THREE.Color {
  return new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim() || otherwise);
}
const surfaceColour = () => tokenColour("--surface-1", "#0f1011");

/** Triangles of points moved by a displacement, about a centre. */
function surface(points: number[][], triangles: number[][], centre: number[], moved: (node: number, axis: number) => number): THREE.BufferGeometry {
  const positions = new Float32Array(points.length * 3);
  points.forEach((p, i) => {
    for (let k = 0; k < 3; k++) positions[i * 3 + k] = (p[k] ?? 0) - (centre[k] as number) + moved(i, k);
  });
  const index = new Uint32Array(triangles.length * 3);
  triangles.forEach((t, i) => {
    for (let k = 0; k < 3; k++) index[i * 3 + k] = t[k] ?? 0;
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  geometry.computeVertexNormals();
  return geometry;
}

interface Props {
  mesh: PreviewMesh;
  fieldSet?: FieldSet | null;
  height?: number;
  /** Shown when there is no field to draw. */
  emptyHint?: string;
  /** Open with the displacement as large as it really is, for parts that move a lot. */
  trueScale?: boolean;
  /** Field to open with. Default: the von Mises stress. */
  opensWith?: string;
  /** Surface around the crack inside the part. The part is see-through while it shows. */
  crack?: InnerSurface;
  /** Places to number, the first one 1. They show through the part. */
  marks?: number[][] | undefined;
}

/** A number in a ring that always faces the camera. */
function numbered(n: number, size: number): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 96;
  const pen = canvas.getContext("2d");
  if (pen) {
    pen.beginPath();
    pen.arc(48, 48, 42, 0, 2 * Math.PI);
    pen.fillStyle = `#${surfaceColour().getHexString()}`;
    pen.fill();
    pen.lineWidth = 7;
    pen.strokeStyle = pen.fillStyle = `#${tokenColour("--danger", "#f2585d").getHexString()}`;
    pen.stroke();
    pen.font = "600 52px Inter, sans-serif";
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    pen.fillText(String(n), 48, 51);
  }
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false }));
  sprite.scale.setScalar(size);
  sprite.renderOrder = 100 - n;
  return sprite;
}

/** How much of the part is left to see when one looks through it. */
const SEE_THROUGH = 0.3;
/** A displacement drawn at the end of the slider: a quarter of the part, or its true size if larger. */
const LARGEST_DRAWN = 0.25;

/** Surface mesh with an optional nodal field and its displacement, exaggerated or at true scale. */
export default function Viewer3D({
  mesh,
  fieldSet,
  height = 460,
  emptyHint = "Geometry only. Run an analysis to see fields.",
  trueScale: opensTrue = false,
  opensWith,
  crack,
  marks,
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
  const [showCrack, setShowCrack] = useState(true);
  const [deform, setDeform] = useState(0);
  const [trueScale, setTrueScale] = useState(opensTrue);
  // Where the camera stood, kept when the same part is drawn again with another field or shape.
  const view = useRef<{ mesh: PreviewMesh; position: THREE.Vector3; target: THREE.Vector3 } | null>(null);
  const first = opensWith && names.includes(opensWith) ? opensWith : (names.find((n) => /von_mises/i.test(n)) ?? names[0] ?? "");
  const active = fieldName && names.includes(fieldName) ? fieldName : first;
  const displacement = fieldSet?.fields["nodal_displacement"];
  const largest = useMemo(() => {
    if (!displacement) return 1;
    return Math.max(1, (LARGEST_DRAWN * bounds(mesh.nodes_mm).size) / maxAbs(displacement.data, 1e-12));
  }, [displacement, mesh]);
  const factor = trueScale ? 1 : (deform / 100) * largest;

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
    const dispArr =
      displacement && displacement.shape[0] === nodes && displacement.shape[1] === 3
        ? displacement.data
        : null;
    const geometry = surface(mesh.nodes_mm, mesh.triangles, centre, (i, k) => (dispArr?.[i * 3 + k] ?? 0) * factor);

    const colors = new Float32Array(nodes * 3);
    const scalars = active && fieldSet ? nodalScalar(fieldSet.fields[active]!, nodes) : null;
    if (scalars) {
      const { t } = normalize(scalars);
      t.forEach((v, i) => colors.set(colormap(v), i * 3));
    } else {
      for (let i = 0; i < nodes; i++) colors.set([0.55, 0.57, 0.65], i * 3);
    }
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const inside = crack && showCrack ? crack : null;
    const look = { roughness: 0.6, metalness: 0.05, side: THREE.DoubleSide };
    const material = new THREE.MeshStandardMaterial({
      ...look,
      vertexColors: true,
      wireframe: wire,
      ...(inside ? { transparent: true, opacity: SEE_THROUGH, depthWrite: false } : {}),
    });

    const scene = new THREE.Scene();
    scene.add(new THREE.Mesh(geometry, material));
    const crackMaterial = new THREE.MeshStandardMaterial({ ...look, color: tokenColour("--danger", "#f2585d") });
    const crackGeometry = inside
      ? surface(inside.nodes_mm, inside.triangles, centre, (i, k) => (inside.displacement_mm?.[i]?.[k] ?? 0) * factor)
      : null;
    if (crackGeometry) scene.add(new THREE.Mesh(crackGeometry, crackMaterial));
    const sprites = (marks ?? []).map((at, i) => {
      const sprite = numbered(i + 1, 0.07 * b.size);
      sprite.position.set(...(centre.map((c, k) => (at[k] ?? 0) - c) as [number, number, number]));
      return sprite;
    });
    if (sprites.length) scene.add(...sprites);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x303040, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(1, 1.5, 2);
    scene.add(key);

    const camera = new THREE.PerspectiveCamera(40, width / height, b.size / 100, b.size * 50);
    camera.position.set(b.size, b.size * 0.8, b.size * 1.3);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    if (view.current?.mesh === mesh) {
      camera.position.copy(view.current.position);
      controls.target.copy(view.current.target);
    }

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
      view.current = { mesh, position: camera.position.clone(), target: controls.target.clone() };
      controls.dispose();
      geometry.dispose();
      material.dispose();
      crackGeometry?.dispose();
      crackMaterial.dispose();
      sprites.forEach((s) => {
        s.material.map?.dispose();
        s.material.dispose();
      });
      renderer.dispose();
      // The browser allows only some 16 WebGL contexts and drops the oldest one, which may
      // belong to another picture on the page. So this one is handed back now.
      renderer.forceContextLoss();
      rendererRef.current = null;
      renderer.domElement.remove();
    };
  }, [mesh, fieldSet, active, wire, factor, displacement, height, crack, showCrack, marks]);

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
          {crack ? (
            <label className="row muted" style={{ gap: 6 }}>
              <input type="checkbox" checked={showCrack} onChange={(e) => setShowCrack(e.target.checked)} />
              <span aria-hidden style={{ width: 10, height: 10, borderRadius: 2, background: "var(--danger)" }} /> Crack inside
            </label>
          ) : null}
          {displacement ? (
            <>
              <label className="row muted" style={{ gap: 6 }}>
                Deformation
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={trueScale ? 100 / largest : deform}
                  onChange={(e) => {
                    setTrueScale(false);
                    setDeform(Number(e.target.value));
                  }}
                  style={{ width: 120, minHeight: 0, padding: 0 }}
                />
                <span className="mono">×{formatNumber(factor)}</span>
              </label>
              <label className="row muted" style={{ gap: 6 }}>
                <input type="checkbox" checked={trueScale} onChange={(e) => setTrueScale(e.target.checked)} /> True scale
              </label>
            </>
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
