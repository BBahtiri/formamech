import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { arrayMinMax, sampleOverlayColor } from "../core/colormap";
import type {
  EvaluatedFieldState,
  GpuBackendKind,
  OverlayMode,
  ProbeReading,
  WebGpuSceneDoc,
} from "../core/types";

export interface WebGpuViewportProps {
  scene: WebGpuSceneDoc;
  fieldState: EvaluatedFieldState;
  overlayMode: OverlayMode;
  deformScale: number;
  showWireframe: boolean;
  showSensors: boolean;
  onBackendResolved?: (backend: GpuBackendKind) => void;
  onProbe?: (probe: ProbeReading | null) => void;
}

interface OrbitState {
  theta: number;
  phi: number;
  radius: number;
  target: THREE.Vector3;
  dragging: boolean;
  lastX: number;
  lastY: number;
}

function activeValuesForMode(
  fieldState: EvaluatedFieldState,
  mode: OverlayMode,
): Float32Array {
  switch (mode) {
    case "von_mises":
      return fieldState.vonMisesMpa;
    case "nfcp_upper":
      return fieldState.nfcpUpperMpa;
    case "nfcp_width":
      return fieldState.nfcpHalfWidthMpa;
    case "displacement":
      return fieldState.dispMagMm;
  }
}

export function WebGpuViewport({
  scene,
  fieldState,
  overlayMode,
  deformScale,
  showWireframe,
  showSensors,
  onBackendResolved,
  onProbe,
}: WebGpuViewportProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [fallbackNotice, setFallbackNotice] = useState<string | null>(null);

  const meshRef = useRef<THREE.Mesh | null>(null);
  const ghostRef = useRef<THREE.LineSegments | null>(null);
  const sensorGroupRef = useRef<THREE.Group | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const orbitRef = useRef<OrbitState>({
    theta: 0.68,
    phi: 1.04,
    radius: 65,
    target: new THREE.Vector3(0, 0, 0),
    dragging: false,
    lastX: 0,
    lastY: 0,
  });

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let cancelled = false;
    let rafId = 0;
    let activeRenderer: {
      domElement: HTMLCanvasElement;
      setSize: (w: number, h: number) => void;
      setPixelRatio: (r: number) => void;
      render: (s: THREE.Scene, c: THREE.Camera) => void;
      dispose: () => void;
    } | null = null;

    const threeScene = new THREE.Scene();
    threeScene.background = new THREE.Color("#151921");

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 300);
    const camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 2000);
    cameraRef.current = camera;

    // Calibrated 3-point metrology studio lighting
    const hemi = new THREE.HemisphereLight(0xf8fafc, 0x242c3b, 1.25);
    threeScene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xfffcf5, 1.25);
    keyLight.position.set(70, 95, 85);
    threeScene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xcbd5e1, 0.55);
    fillLight.position.set(-60, 25, 40);
    threeScene.add(fillLight);
    const rimLight = new THREE.DirectionalLight(0x60a5fa, 0.5);
    rimLight.position.set(-40, -35, -75);
    threeScene.add(rimLight);

    const n = scene.nodes_mm.length;
    const basePos = new Float32Array(n * 3);
    const box = new THREE.Box3();
    for (let i = 0; i < n; i += 1) {
      const [x, y, z] = scene.nodes_mm[i];
      basePos[3 * i] = x;
      basePos[3 * i + 1] = y;
      basePos[3 * i + 2] = z;
      box.expandByPoint(new THREE.Vector3(x, y, z));
    }
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const diag = Math.max(size.length(), 10);

    orbitRef.current.target.copy(center);
    orbitRef.current.radius =
      scene.scene_id === "sbr-6hole-dic" ? diag * 1.48 : diag * 1.32;
    orbitRef.current.theta = scene.scene_id === "sbr-6hole-dic" ? 0.52 : 0.68;
    orbitRef.current.phi = scene.scene_id === "sbr-6hole-dic" ? 0.98 : 1.04;

    const indices: number[] = [];
    for (const [a, b, c] of scene.triangles) {
      indices.push(a, b, c);
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(basePos.slice(), 3));
    geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    geom.setIndex(indices);
    geom.computeVertexNormals();

    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.36,
      metalness: 0.16,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geom, mat);
    threeScene.add(mesh);
    meshRef.current = mesh;

    // Undeformed reference wireframe outline
    const ghostGeom = new THREE.BufferGeometry();
    ghostGeom.setAttribute("position", new THREE.BufferAttribute(basePos, 3));
    ghostGeom.setIndex(indices);
    const edges = new THREE.EdgesGeometry(ghostGeom, 16);
    const ghostLines = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({
        color: 0xdbe2ee,
        transparent: true,
        opacity: 0.34,
      }),
    );
    threeScene.add(ghostLines);
    ghostRef.current = ghostLines;

    // Calibrated reference datum grid
    const grid = new THREE.GridHelper(diag * 1.75, 18, 0x3b4659, 0x232a36);
    grid.position.set(center.x, box.min.y - diag * 0.11, center.z);
    threeScene.add(grid);

    // Physical sensor marker pins with crisp outer collar
    const sensorGroup = new THREE.Group();
    const pinGeom = new THREE.SphereGeometry(Math.max(diag * 0.021, 0.55), 20, 20);
    for (const s of scene.sensor_overlays) {
      const pinMat = new THREE.MeshStandardMaterial({
        color: 0x10b981,
        emissive: 0x059669,
        emissiveIntensity: 0.65,
        roughness: 0.2,
      });
      const sphere = new THREE.Mesh(pinGeom, pinMat);
      sphere.position.set(s.position_mm[0], s.position_mm[1], s.position_mm[2]);
      sphere.userData = { sensorId: s.sensor_id };
      sensorGroup.add(sphere);
    }
    threeScene.add(sensorGroup);
    sensorGroupRef.current = sensorGroup;

    const updateCamera = () => {
      const o = orbitRef.current;
      const sinPhi = Math.sin(o.phi);
      camera.position.set(
        o.target.x + o.radius * sinPhi * Math.cos(o.theta),
        o.target.y + o.radius * Math.cos(o.phi),
        o.target.z + o.radius * sinPhi * Math.sin(o.theta),
      );
      camera.lookAt(o.target);
    };
    updateCamera();

    const initRenderer = async () => {
      const navGpu = (navigator as unknown as { gpu?: unknown }).gpu;
      if (navGpu) {
        try {
          const webgpuMod = (await import("three/webgpu")) as unknown as {
            WebGPURenderer?: new (opts: { antialias: boolean }) => {
              init: () => Promise<void>;
              domElement: HTMLCanvasElement;
              setSize: (w: number, h: number) => void;
              setPixelRatio: (r: number) => void;
              render: (s: THREE.Scene, c: THREE.Camera) => void;
              dispose: () => void;
            };
          };
          if (webgpuMod.WebGPURenderer) {
            const r = new webgpuMod.WebGPURenderer({ antialias: true });
            await r.init();
            if (!cancelled) {
              activeRenderer = r;
              onBackendResolved?.("webgpu");
            } else {
              r.dispose();
              return;
            }
          }
        } catch {
          activeRenderer = null;
        }
      }

      if (!activeRenderer) {
        try {
          const glRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
          activeRenderer = glRenderer;
          onBackendResolved?.("webgl2");
        } catch {
          setFallbackNotice(
            "Headless environment without WebGL context. Local field telemetry and SubtleCrypto verification remain active.",
          );
          onBackendResolved?.("cpu-wasm");
          return;
        }
      }

      if (cancelled || !activeRenderer || !mountRef.current) return;
      activeRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      activeRenderer.setSize(width, height);
      mountRef.current.innerHTML = "";
      mountRef.current.appendChild(activeRenderer.domElement);

      const renderLoop = () => {
        if (cancelled || !activeRenderer) return;
        updateCamera();
        activeRenderer.render(threeScene, camera);
        rafId = requestAnimationFrame(renderLoop);
      };
      renderLoop();
    };

    void initRenderer();

    const onResize = () => {
      if (!activeRenderer || !containerRef.current) return;
      const w = Math.max(containerRef.current.clientWidth, 240);
      const h = Math.max(containerRef.current.clientHeight, 220);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      activeRenderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      geom.dispose();
      mat.dispose();
      ghostGeom.dispose();
      edges.dispose();
      pinGeom.dispose();
      activeRenderer?.dispose();
      meshRef.current = null;
      ghostRef.current = null;
      sensorGroupRef.current = null;
    };
  }, [scene]);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const geom = mesh.geometry;
    const posAttr = geom.getAttribute("position") as THREE.BufferAttribute;
    const colAttr = geom.getAttribute("color") as THREE.BufferAttribute;
    const values = activeValuesForMode(fieldState, overlayMode);
    const [lo, hi] = arrayMinMax(values);
    const invSpan = 1 / Math.max(hi - lo, 1e-9);

    for (let i = 0; i < scene.nodes_mm.length; i += 1) {
      const [x, y, z] = scene.nodes_mm[i];
      const ux = fieldState.displacementsMm[3 * i] * deformScale;
      const uy = fieldState.displacementsMm[3 * i + 1] * deformScale;
      const uz = fieldState.displacementsMm[3 * i + 2] * deformScale;
      posAttr.setXYZ(i, x + ux, y + uy, z + uz);

      const t = (values[i] - lo) * invSpan;
      const [r, g, b] = sampleOverlayColor(overlayMode, t);
      colAttr.setXYZ(i, r, g, b);
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    geom.computeVertexNormals();

    if (ghostRef.current) {
      ghostRef.current.visible = showWireframe;
    }
    if (sensorGroupRef.current) {
      sensorGroupRef.current.visible = showSensors;
      sensorGroupRef.current.children.forEach((child, idx) => {
        const evalItem = fieldState.sensorEvaluations[idx];
        if (!evalItem) return;
        const m = (child as THREE.Mesh).material as THREE.MeshStandardMaterial;
        m.color.setHex(evalItem.insideCertifiedBand ? 0x10b981 : 0xf59e0b);
        m.emissive.setHex(evalItem.insideCertifiedBand ? 0x059669 : 0xb45309);
      });
    }
  }, [scene, fieldState, overlayMode, deformScale, showWireframe, showSensors]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    orbitRef.current.dragging = true;
    orbitRef.current.lastX = e.clientX;
    orbitRef.current.lastY = e.clientY;
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!orbitRef.current.dragging) return;
    const dx = e.clientX - orbitRef.current.lastX;
    const dy = e.clientY - orbitRef.current.lastY;
    orbitRef.current.lastX = e.clientX;
    orbitRef.current.lastY = e.clientY;
    orbitRef.current.theta -= dx * 0.008;
    orbitRef.current.phi = Math.min(
      Math.PI - 0.12,
      Math.max(0.12, orbitRef.current.phi - dy * 0.008),
    );
  };

  const handlePointerUp = () => {
    orbitRef.current.dragging = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    orbitRef.current.radius = Math.max(
      8,
      Math.min(600, orbitRef.current.radius * (1 + e.deltaY * 0.001)),
    );
  };

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!onProbe || !meshRef.current || !cameraRef.current || !containerRef.current) {
      return;
    }
    const rect = containerRef.current.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1,
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, cameraRef.current);
    const hits = raycaster.intersectObject(meshRef.current, false);
    if (hits.length === 0 || !hits[0].face) {
      onProbe(null);
      return;
    }
    const nodeIndex = hits[0].face.a;
    onProbe({
      nodeIndex,
      positionMm: scene.nodes_mm[nodeIndex],
      vonMisesMpa: fieldState.vonMisesMpa[nodeIndex],
      nfcpLowerMpa: fieldState.nfcpLowerMpa[nodeIndex],
      nfcpUpperMpa: fieldState.nfcpUpperMpa[nodeIndex],
      dispMagMm: fieldState.dispMagMm[nodeIndex],
    });
  };

  return (
    <div
      className="fm-viewport-canvas"
      ref={containerRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerLeave={handlePointerUp}
      onWheel={handleWheel}
      onClick={handleClick}
      role="region"
      aria-label="FormaMech 3D WebGPU viewport"
    >
      <div className="fm-canvas-mount" ref={mountRef} />
      <div className="fm-viewport-hint">
        Drag to orbit, scroll to zoom, click surface to probe
      </div>
      {fallbackNotice && <div className="fm-canvas-fallback">{fallbackNotice}</div>}
    </div>
  );
}
