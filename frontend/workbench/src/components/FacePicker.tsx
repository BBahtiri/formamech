import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { PreviewMesh } from "../api/types";
import { FACE_COLOR, triangleToFace, type FacePaint, type LoadArrow, type Rgb } from "../lib/faceRoles";
import { bounds } from "./viewerMath";

interface Props {
  mesh: PreviewMesh;
  /** Role of every face by tag, or what happens to it. Faces not listed are free. */
  roles: Record<string, FacePaint>;
  selected: string | null;
  /** Called with the face under the pointer when it is clicked, or null for a click on empty space. */
  onPick: (tag: string | null) => void;
  arrows?: LoadArrow[];
  height?: number;
}

const mix = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const WHITE: Rgb = [1, 1, 1];

/**
 * The part with every face coloured by its role (free, clamped, loaded). Click a face to select it; the page
 * then assigns a role. Triangles are not shared between faces, so each face keeps its own flat colour.
 */
export default function FacePicker({ mesh, roles, selected, onPick, arrows = [], height = 420 }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const tags = useMemo(() => mesh.face_groups.map((g) => g.face_tag), [mesh]);
  const triFace = useMemo(() => triangleToFace(mesh.face_groups, mesh.triangles.length), [mesh]);

  // Live state the render loop and the handlers read without rebuilding the scene.
  const live = useRef({ roles, selected, hover: null as string | null, onPick });
  live.current.roles = roles;
  live.current.selected = selected;
  live.current.onPick = onPick;
  const recolor = useRef<() => void>(() => undefined);
  const setArrows = useRef<(a: LoadArrow[]) => void>(() => undefined);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const width = el.clientWidth || 640;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue("--surface-1").trim() || "#0f1011"));
    el.appendChild(renderer.domElement);

    const b = bounds(mesh.nodes_mm);
    const centre = b.min.map((m, k) => (m + (b.max[k] as number)) / 2);
    const tris = mesh.triangles.length;
    const positions = new Float32Array(tris * 9);
    mesh.triangles.forEach((t, i) => {
      for (let v = 0; v < 3; v++) {
        const p = mesh.nodes_mm[t[v] ?? 0] ?? [0, 0, 0];
        for (let k = 0; k < 3; k++) positions[i * 9 + v * 3 + k] = (p[k] ?? 0) - (centre[k] as number);
      }
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.computeVertexNormals();
    const colors = new Float32Array(tris * 9);
    const colorAttr = new THREE.BufferAttribute(colors, 3);
    geometry.setAttribute("color", colorAttr);

    const paint = () => {
      const { roles: r, selected: sel, hover } = live.current;
      for (let i = 0; i < tris; i++) {
        const fi = triFace[i] ?? -1;
        const tag = fi >= 0 ? tags[fi] : undefined;
        let c: Rgb = FACE_COLOR[(tag && r[tag]) || "free"];
        if (tag && tag === hover) c = mix(c, WHITE, 0.2);
        if (tag && tag === sel) c = mix(c, WHITE, 0.45);
        for (let v = 0; v < 3; v++) colors.set(c, i * 9 + v * 3);
      }
      colorAttr.needsUpdate = true;
    };
    paint();
    recolor.current = paint;

    const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.65, metalness: 0.05, side: THREE.DoubleSide });
    const object = new THREE.Mesh(geometry, material);
    const edgeGeometry = new THREE.EdgesGeometry(geometry, 25);
    const edgeMaterial = new THREE.LineBasicMaterial({ color: 0x15171a });
    const edges = new THREE.LineSegments(edgeGeometry, edgeMaterial);

    const scene = new THREE.Scene();
    scene.add(object, edges);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x303040, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(1, 1.5, 2);
    scene.add(key);

    const arrowGroup = new THREE.Group();
    scene.add(arrowGroup);
    const drawArrows = (list: LoadArrow[]) => {
      for (const child of [...arrowGroup.children]) {
        arrowGroup.remove(child);
        if (child instanceof THREE.ArrowHelper) {
          child.line.geometry.dispose();
          child.cone.geometry.dispose();
        }
      }
      for (const a of list) {
        const dir = new THREE.Vector3(a.dir[0], a.dir[1], a.dir[2]).normalize();
        const len = b.size * 0.35 * a.weight;
        const tip = new THREE.Vector3((a.at[0] ?? 0) - (centre[0] as number), (a.at[1] ?? 0) - (centre[1] as number), (a.at[2] ?? 0) - (centre[2] as number));
        // The tip lands on the face; the tail is behind it along the load.
        const origin = tip.clone().addScaledVector(dir, -len);
        arrowGroup.add(new THREE.ArrowHelper(dir, origin, len, 0xffd166, len * 0.3, len * 0.18));
      }
    };
    drawArrows(arrows);
    setArrows.current = drawArrows;

    const camera = new THREE.PerspectiveCamera(40, width / height, b.size / 100, b.size * 50);
    camera.position.set(b.size * 1.4, b.size * 1.1, b.size * 1.8);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const faceAt = (ev: PointerEvent | MouseEvent): string | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      ndc.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -(((ev.clientY - rect.top) / rect.height) * 2 - 1));
      raycaster.setFromCamera(ndc, camera);
      const hit = raycaster.intersectObject(object, false)[0];
      if (!hit || hit.faceIndex === undefined || hit.faceIndex === null) return null;
      const fi = triFace[hit.faceIndex] ?? -1;
      return fi >= 0 ? (tags[fi] ?? null) : null;
    };
    let down: { x: number; y: number } | null = null;
    const onDown = (ev: PointerEvent) => {
      down = { x: ev.clientX, y: ev.clientY };
    };
    // A drag turns the part; only a click that barely moved picks a face.
    const onUp = (ev: PointerEvent) => {
      if (!down) return;
      const moved = Math.hypot(ev.clientX - down.x, ev.clientY - down.y);
      down = null;
      if (moved > 4) return;
      live.current.onPick(faceAt(ev));
    };
    const onMove = (ev: PointerEvent) => {
      if (down) return;
      const tag = faceAt(ev);
      if (tag !== live.current.hover) {
        live.current.hover = tag;
        renderer.domElement.style.cursor = tag ? "pointer" : "grab";
        paint();
      }
    };
    const onLeave = () => {
      if (live.current.hover !== null) {
        live.current.hover = null;
        paint();
      }
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);
    renderer.domElement.addEventListener("pointermove", onMove);
    renderer.domElement.addEventListener("pointerleave", onLeave);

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
      renderer.domElement.removeEventListener("pointerdown", onDown);
      renderer.domElement.removeEventListener("pointerup", onUp);
      renderer.domElement.removeEventListener("pointermove", onMove);
      renderer.domElement.removeEventListener("pointerleave", onLeave);
      recolor.current = () => undefined;
      setArrows.current = () => undefined;
      controls.dispose();
      geometry.dispose();
      edgeGeometry.dispose();
      material.dispose();
      edgeMaterial.dispose();
      drawArrows([]);
      renderer.dispose();
      renderer.domElement.remove();
    };
    // The scene is rebuilt only when the part or the size changes; roles, selection and arrows update in place.
  }, [mesh, height, tags, triFace]);

  useEffect(() => recolor.current(), [roles, selected]);
  useEffect(() => setArrows.current(arrows), [arrows]);

  return (
    <div
      ref={host}
      data-testid="face-picker"
      role="img"
      aria-label="The part. Click a face to select it."
      style={{ height, borderRadius: 12, overflow: "hidden", border: "1px solid var(--hairline)" }}
    />
  );
}
