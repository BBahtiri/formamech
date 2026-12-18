import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { useAppliedMode } from "../lib/mode";
import type { RobotDrawing, RobotVisual, RobotVisualShape } from "../lib/robotics";

/** What a link is in the current task: picked in the list, a grip contact, or a link whose joint is held. */
export type LinkRole = "selected" | "contact" | "locked";

export interface RobotViewer3DProps {
  drawing: RobotDrawing;
  /** The robot's shapes; without it (or for links it has no shape for) the joint segments are drawn. */
  visual: RobotVisual | null;
  roles?: Record<string, LinkRole>;
  /** Points to mark in world mm, such as grip contacts. */
  markers?: number[][];
  sphere?: { center_mm: number[]; radius_mm: number } | null;
  /** Called with the link under the pointer when it is clicked, or null for a click on empty space. */
  onPick?: (link: string | null) => void;
  height?: number;
  label: string;
}

const token = (name: string, fallback: string): THREE.Color =>
  new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback);

function roleColours(): Record<LinkRole | "none", THREE.Color> {
  return {
    none: token("--ink-subtle", "#8a8f98"),
    selected: token("--ink", "#f7f8f8"),
    contact: token("--accent", "#7170ff"),
    locked: token("--warning", "#f2c94c"),
  };
}

/** A three.js geometry for one shape, in the link frame (mm). */
function shapeGeometry(shape: RobotVisualShape): THREE.BufferGeometry | null {
  if (shape.kind === "mesh") {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(shape.vertices_mm, 3));
    g.setIndex(shape.triangles);
    g.computeVertexNormals();
    return g;
  }
  const s = shape.size_mm;
  let g: THREE.BufferGeometry;
  if (shape.kind === "sphere") g = new THREE.SphereGeometry(s[0] ?? 1, 24, 16);
  else if (shape.kind === "box") g = new THREE.BoxGeometry(s[0] ?? 1, s[1] ?? 1, s[2] ?? 1);
  else if (shape.kind === "ellipsoid") {
    g = new THREE.SphereGeometry(1, 24, 16);
    g.scale(s[0] ?? 1, s[1] ?? 1, s[2] ?? 1);
  } else {
    // URDF and MJCF cylinders and capsules run along the local z axis; three.js builds them along y.
    g =
      shape.kind === "cylinder"
        ? new THREE.CylinderGeometry(s[0] ?? 1, s[0] ?? 1, s[1] ?? 1, 24)
        : new THREE.CapsuleGeometry(s[0] ?? 1, s[1] ?? 1, 6, 16);
    g.rotateX(Math.PI / 2);
  }
  const r = shape.rotation;
  const m = new THREE.Matrix4().set(
    r[0] ?? 1, r[1] ?? 0, r[2] ?? 0, shape.position_mm[0] ?? 0,
    r[3] ?? 0, r[4] ?? 1, r[5] ?? 0, shape.position_mm[1] ?? 0,
    r[6] ?? 0, r[7] ?? 0, r[8] ?? 1, shape.position_mm[2] ?? 0,
    0, 0, 0, 1,
  );
  g.applyMatrix4(m);
  return g;
}

/** World matrix of a link from a drawing: position in mm and row-major rotation. */
function linkMatrix(drawing: RobotDrawing, link: string, out: THREE.Matrix4): boolean {
  const p = drawing.links[link];
  const r = drawing.link_rotations?.[link];
  if (!p || !r) return false;
  out.set(
    r[0] ?? 1, r[1] ?? 0, r[2] ?? 0, p[0] ?? 0,
    r[3] ?? 0, r[4] ?? 1, r[5] ?? 0, p[1] ?? 0,
    r[6] ?? 0, r[7] ?? 0, r[8] ?? 1, p[2] ?? 0,
    0, 0, 0, 1,
  );
  return true;
}

/**
 * The robot in 3D: each link's shapes (meshes thinned at import) moved to the drawing's pose, the
 * joint segments on top, optional markers and an object sphere. Click a link to pick it. The scene is
 * built once per robot; a new pose, new roles or new markers update it in place.
 */
export default function RobotViewer3D({
  drawing,
  visual,
  roles = {},
  markers = [],
  sphere = null,
  onPick,
  height = 420,
  label,
}: RobotViewer3DProps) {
  const host = useRef<HTMLDivElement>(null);
  // Colours come from the theme tokens, so the scene is rebuilt when dark or light mode changes.
  const mode = useAppliedMode();
  const live = useRef({ drawing, roles, markers, sphere, onPick, hover: null as string | null });
  live.current.drawing = drawing;
  live.current.roles = roles;
  live.current.markers = markers;
  live.current.sphere = sphere;
  live.current.onPick = onPick;
  const refresh = useRef<() => void>(() => undefined);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const width = el.clientWidth || 640;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(token("--surface-1", "#0f1011"));
    el.appendChild(renderer.domElement);

    const colours = roleColours();
    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x303040, 1.5));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.3);
    keyLight.position.set(1, -1.5, 2);
    scene.add(keyLight);

    // One group per link, holding its shapes in the link frame; one material per link so roles recolour it.
    const disposables: { dispose: () => void }[] = [];
    const groups = new Map<string, { group: THREE.Group; material: THREE.MeshStandardMaterial }>();
    const pickable: THREE.Mesh[] = [];
    for (const link of Object.keys(drawing.links)) {
      const shapes = visual?.links[link] ?? [];
      if (!shapes.length) continue;
      const material = new THREE.MeshStandardMaterial({ color: colours.none, roughness: 0.7, metalness: 0.05 });
      disposables.push(material);
      const group = new THREE.Group();
      group.matrixAutoUpdate = false;
      for (const shape of shapes) {
        const g = shapeGeometry(shape);
        if (!g) continue;
        disposables.push(g);
        const mesh = new THREE.Mesh(g, material);
        mesh.userData.link = link;
        group.add(mesh);
        pickable.push(mesh);
      }
      scene.add(group);
      groups.set(link, { group, material });
    }

    const segGeometry = new THREE.BufferGeometry();
    const segMaterial = new THREE.LineBasicMaterial({ color: token("--ink-muted", "#d0d6e0") });
    const segments = new THREE.LineSegments(segGeometry, segMaterial);
    scene.add(segments);
    disposables.push(segGeometry, segMaterial);

    const markerGroup = new THREE.Group();
    scene.add(markerGroup);
    const markerMaterial = new THREE.MeshBasicMaterial({ color: colours.contact });
    const sphereMaterial = new THREE.MeshStandardMaterial({ color: token("--chart-2", "#4cb782"), transparent: true, opacity: 0.35 });
    disposables.push(markerMaterial, sphereMaterial);

    // Size the camera on the home pose: every link origin, so a robot without shapes is framed too.
    const box = new THREE.Box3();
    for (const p of Object.values(drawing.links)) box.expandByPoint(new THREE.Vector3(p[0] ?? 0, p[1] ?? 0, p[2] ?? 0));
    for (const { group } of groups.values()) {
      const m = new THREE.Matrix4();
      const link = group.children[0]?.userData.link as string | undefined;
      if (link && linkMatrix(drawing, link, m)) {
        group.matrix.copy(m);
        group.updateMatrixWorld(true);
        box.expandByObject(group);
      }
    }
    const size = Math.max(box.getSize(new THREE.Vector3()).length(), 100);
    const centre = box.getCenter(new THREE.Vector3());
    const camera = new THREE.PerspectiveCamera(40, width / height, size / 200, size * 50);
    camera.up.set(0, 0, 1);
    camera.position.set(centre.x + size * 0.85, centre.y - size * 1.1, centre.z + size * 0.4);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(centre);
    controls.enableDamping = true;

    const update = () => {
      const { drawing: d, roles: r, markers: mk, sphere: sp, hover } = live.current;
      const m = new THREE.Matrix4();
      for (const [link, { group, material }] of groups) {
        group.visible = linkMatrix(d, link, m);
        if (group.visible) group.matrix.copy(m);
        const role = r[link];
        const c = role ? colours[role] : colours.none;
        material.color.copy(c);
        material.emissive.copy(c);
        material.emissiveIntensity = link === hover ? 0.25 : 0;
      }
      const pts: number[] = [];
      for (const s of d.segments) pts.push(...s.a_mm, ...s.b_mm);
      segGeometry.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      segGeometry.computeBoundingSphere();
      for (const child of [...markerGroup.children]) {
        markerGroup.remove(child);
        if (child instanceof THREE.Mesh) child.geometry.dispose();
      }
      for (const p of mk) {
        const dot = new THREE.Mesh(new THREE.SphereGeometry(size / 120, 12, 8), markerMaterial);
        dot.position.set(p[0] ?? 0, p[1] ?? 0, p[2] ?? 0);
        markerGroup.add(dot);
      }
      if (sp) {
        const ball = new THREE.Mesh(new THREE.SphereGeometry(sp.radius_mm, 32, 20), sphereMaterial);
        ball.position.set(sp.center_mm[0] ?? 0, sp.center_mm[1] ?? 0, sp.center_mm[2] ?? 0);
        markerGroup.add(ball);
      }
    };
    update();
    refresh.current = update;

    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const linkAt = (ev: PointerEvent): string | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      ndc.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -(((ev.clientY - rect.top) / rect.height) * 2 - 1));
      raycaster.setFromCamera(ndc, camera);
      const hit = raycaster.intersectObjects(pickable, false).find((h) => h.object.parent?.visible);
      return (hit?.object.userData.link as string | undefined) ?? null;
    };
    let down: { x: number; y: number } | null = null;
    const onDown = (ev: PointerEvent) => {
      down = { x: ev.clientX, y: ev.clientY };
    };
    // A drag turns the view; only a click that barely moved picks a link.
    const onUp = (ev: PointerEvent) => {
      if (!down) return;
      const moved = Math.hypot(ev.clientX - down.x, ev.clientY - down.y);
      down = null;
      if (moved <= 4) live.current.onPick?.(linkAt(ev));
    };
    const onMove = (ev: PointerEvent) => {
      if (down || !live.current.onPick) return;
      const link = linkAt(ev);
      if (link !== live.current.hover) {
        live.current.hover = link;
        renderer.domElement.style.cursor = link ? "pointer" : "grab";
        update();
      }
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);
    renderer.domElement.addEventListener("pointermove", onMove);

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
      refresh.current = () => undefined;
      for (const child of markerGroup.children) if (child instanceof THREE.Mesh) child.geometry.dispose();
      for (const d of disposables) d.dispose();
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
    // Rebuilt only for a new robot (its shapes), a new height or a new mode; poses, roles and markers
    // update in place from `live`, so the drawing is read here only to frame the camera on the first pose.
  }, [visual, height, mode]);

  useEffect(() => refresh.current(), [drawing, roles, markers, sphere]);

  return (
    <div
      ref={host}
      data-testid="robot-viewer-3d"
      role="img"
      aria-label={label}
      style={{ height, borderRadius: 12, overflow: "hidden", border: "1px solid var(--hairline)" }}
    />
  );
}
