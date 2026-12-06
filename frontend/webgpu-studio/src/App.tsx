import { useEffect, useMemo, useRef, useState } from "react";
import { PassportDrawer } from "./components/PassportDrawer";
import { WebGpuViewport } from "./components/WebGpuViewport";
import {
  arrayMinMax,
  overlayGradientCss,
  overlayMetadata,
} from "./core/colormap";
import {
  simulateOneByteTamper,
  verifyFmbBundleClient,
} from "./core/fmbVerifier";
import { parseFmbArchiveBuffer } from "./core/fmbZipReader";
import { detectGpuBackend, evaluateSceneField } from "./core/ortWebEngine";
import type {
  ClientVerificationReport,
  GpuBackendKind,
  LoadedFmbBundle,
  OverlayMode,
  ProbeReading,
} from "./core/types";
import {
  BUILT_IN_SHOWCASES,
  createBuiltInShowcaseBundle,
} from "./data/builtInShowcases";

const OVERLAY_OPTIONS: readonly { mode: OverlayMode; shortLabel: string }[] = [
  { mode: "von_mises", shortLabel: "Von Mises" },
  { mode: "nfcp_upper", shortLabel: "NFCP 95% upper" },
  { mode: "nfcp_width", shortLabel: "Band half-width" },
  { mode: "displacement", shortLabel: "Displacement" },
];

export function App() {
  const [activeShowcaseId, setActiveShowcaseId] = useState<string>(
    BUILT_IN_SHOWCASES[0].id,
  );
  const [cleanBundle, setCleanBundle] = useState<LoadedFmbBundle | null>(null);
  const [activeBundle, setActiveBundle] = useState<LoadedFmbBundle | null>(null);
  const [tampered, setTampered] = useState<boolean>(false);
  const [verification, setVerification] =
    useState<ClientVerificationReport | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState<boolean>(false);

  const [gpuBackend, setGpuBackend] = useState<GpuBackendKind>("webgl2");
  const [paramValues, setParamValues] = useState<number[]>([]);
  const [overlayMode, setOverlayMode] = useState<OverlayMode>("nfcp_upper");
  const [deformScale, setDeformScale] = useState<number>(3.0);
  const [showWireframe, setShowWireframe] = useState<boolean>(true);
  const [showSensors, setShowSensors] = useState<boolean>(true);
  const [probe, setProbe] = useState<ProbeReading | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    void detectGpuBackend().then((b) => setGpuBackend(b));
  }, []);

  useEffect(() => {
    let cancelled = false;
    const loadShowcase = async () => {
      setLoadError(null);
      setTampered(false);
      setProbe(null);
      const meta = BUILT_IN_SHOWCASES.find((s) => s.id === activeShowcaseId);
      let loaded: LoadedFmbBundle | null = null;
      if (meta?.archiveUrl && typeof fetch === "function") {
        try {
          const resp = await fetch(meta.archiveUrl);
          if (resp.ok) {
            const buf = await resp.arrayBuffer();
            if (buf.byteLength > 64) {
              loaded = await parseFmbArchiveBuffer(buf, meta.archiveUrl);
            }
          }
        } catch {
          loaded = null;
        }
      }
      if (!loaded) {
        loaded = await createBuiltInShowcaseBundle(activeShowcaseId);
      }
      if (cancelled) return;
      setCleanBundle(loaded);
      setActiveBundle(loaded);
      setParamValues(loaded.scene.parameter_axes.map((ax) => ax.default_value));
      setDeformScale(loaded.scene.scene_id === "sbr-6hole-dic" ? 1.0 : 3.0);
    };
    void loadShowcase();
    return () => {
      cancelled = true;
    };
  }, [activeShowcaseId]);

  useEffect(() => {
    if (!activeBundle) return;
    let cancelled = false;
    void verifyFmbBundleClient(activeBundle).then((report) => {
      if (!cancelled) setVerification(report);
    });
    return () => {
      cancelled = true;
    };
  }, [activeBundle]);

  const fieldState = useMemo(() => {
    if (!activeBundle) return null;
    return evaluateSceneField(activeBundle.scene, paramValues, gpuBackend);
  }, [activeBundle, paramValues, gpuBackend]);

  const handleOpenFile = async (file: File) => {
    setLoadError(null);
    try {
      const buf = await file.arrayBuffer();
      const loaded = await parseFmbArchiveBuffer(buf, file.name);
      setTampered(false);
      setProbe(null);
      setCleanBundle(loaded);
      setActiveBundle(loaded);
      setParamValues(loaded.scene.parameter_axes.map((ax) => ax.default_value));
      setDeformScale(loaded.scene.scene_id === "sbr-6hole-dic" ? 1.0 : 3.0);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSimulateTamper = () => {
    if (!cleanBundle) return;
    setTampered(true);
    setActiveBundle(simulateOneByteTamper(cleanBundle));
  };

  const handleRestoreBundle = () => {
    if (!cleanBundle) return;
    setTampered(false);
    setActiveBundle(cleanBundle);
  };

  const legendRange = useMemo<[number, number]>(() => {
    if (!fieldState) return [0, 1];
    switch (overlayMode) {
      case "von_mises":
        return arrayMinMax(fieldState.vonMisesMpa);
      case "nfcp_upper":
        return arrayMinMax(fieldState.nfcpUpperMpa);
      case "nfcp_width":
        return arrayMinMax(fieldState.nfcpHalfWidthMpa);
      case "displacement":
        return arrayMinMax(fieldState.dispMagMm);
    }
  }, [fieldState, overlayMode]);

  const activeMeta = overlayMetadata(overlayMode);
  const backendLabel =
    gpuBackend === "webgpu"
      ? "WebGPU"
      : gpuBackend === "webgl2"
        ? "WebGL2"
        : "CPU/WASM";

  return (
    <div
      className={`fm-studio-shell ${isDraggingFile ? "fm-drag-active" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDraggingFile(true);
      }}
      onDragLeave={() => setIsDraggingFile(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDraggingFile(false);
        const file = e.dataTransfer.files?.[0];
        if (file) void handleOpenFile(file);
      }}
    >
      <header className="fm-topbar">
        <div className="fm-topbar-left">
          <div className="fm-wordmark">
            <span className="fm-wordmark-mark" aria-hidden="true">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <rect
                  x="2"
                  y="2"
                  width="20"
                  height="20"
                  rx="2"
                  stroke="#14171d"
                  strokeWidth="1.75"
                />
                <path
                  d="M7 17V7H17"
                  stroke="#1648c7"
                  strokeWidth="2"
                  strokeLinecap="square"
                />
                <path
                  d="M7 12H14"
                  stroke="#14171d"
                  strokeWidth="1.75"
                  strokeLinecap="square"
                />
                <circle cx="16.5" cy="16.5" r="2" fill="#1648c7" />
              </svg>
            </span>
            <span>FormaMech</span>
          </div>

          <nav
            className="fm-showcase-tabs"
            role="tablist"
            aria-label="Open-data verification benchmarks"
          >
            {BUILT_IN_SHOWCASES.map((s) => {
              const selected = activeBundle?.scene.scene_id === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  className="fm-tab"
                  onClick={() => setActiveShowcaseId(s.id)}
                >
                  {s.label}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="fm-topbar-right">
          <div className="fm-topbar-meta fm-num">
            <span>Renderer: {backendLabel}</span>
            <span className="fm-meta-sep" aria-hidden="true">
              /
            </span>
            <span
              className={`fm-verify-inline ${
                verification?.verified ? "ok" : "bad"
              }`}
            >
              {verification
                ? verification.verified
                  ? "SHA-256 verified"
                  : "Tamper detected"
                : "Checking digest"}
            </span>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".fmb,.zip"
            style={{ display: "none" }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleOpenFile(file);
            }}
          />
          <button
            type="button"
            className="fm-btn-primary"
            onClick={() => fileInputRef.current?.click()}
          >
            Open .fmb bundle
          </button>
        </div>
      </header>

      {loadError && (
        <div className="fm-banner-error" role="alert">
          Unable to open archive: {loadError}
        </div>
      )}

      <main className="fm-workspace-grid">
        <aside className="fm-controls-rail" aria-label="Physics controls">
          {activeBundle && (
            <section className="fm-section">
              <h2>Load and material controls</h2>
              {activeBundle.scene.parameter_axes.map((ax, idx) => {
                const val = paramValues[idx] ?? ax.default_value;
                return (
                  <label key={ax.name} className="fm-slider-group">
                    <div className="fm-slider-header">
                      <span>{ax.label}</span>
                      <strong>
                        {val.toFixed(2)} {ax.unit}
                      </strong>
                    </div>
                    <input
                      aria-label={ax.label}
                      className="fm-range"
                      type="range"
                      min={ax.min_value}
                      max={ax.max_value}
                      step={ax.step}
                      value={val}
                      onChange={(e) => {
                        const next = [...paramValues];
                        next[idx] = Number(e.target.value);
                        setParamValues(next);
                      }}
                    />
                  </label>
                );
              })}

              <label className="fm-slider-group">
                <div className="fm-slider-header">
                  <span>Deformation scale</span>
                  <strong>{deformScale.toFixed(1)}x</strong>
                </div>
                <input
                  aria-label="Deformation scale"
                  className="fm-range"
                  type="range"
                  min={0}
                  max={10}
                  step={0.5}
                  value={deformScale}
                  onChange={(e) => setDeformScale(Number(e.target.value))}
                />
              </label>
            </section>
          )}

          <section className="fm-section">
            <h2>Certified field overlay</h2>
            <div
              className="fm-segmented"
              role="radiogroup"
              aria-label="Field overlay mode"
            >
              {OVERLAY_OPTIONS.map((opt) => (
                <label
                  key={opt.mode}
                  className={`fm-seg-option ${
                    overlayMode === opt.mode ? "active" : ""
                  }`}
                >
                  <input
                    type="radio"
                    name="overlay-mode"
                    value={opt.mode}
                    checked={overlayMode === opt.mode}
                    onChange={() => setOverlayMode(opt.mode)}
                  />
                  <span>{opt.shortLabel}</span>
                </label>
              ))}
            </div>

            <div className="fm-switches">
              <label className="fm-switch-row">
                <span>Undeformed wireframe</span>
                <input
                  type="checkbox"
                  checked={showWireframe}
                  onChange={(e) => setShowWireframe(e.target.checked)}
                />
              </label>
              <label className="fm-switch-row">
                <span>Physical sensor pins</span>
                <input
                  type="checkbox"
                  checked={showSensors}
                  onChange={(e) => setShowSensors(e.target.checked)}
                />
              </label>
            </div>
          </section>

          {activeBundle && fieldState && (
            <section className="fm-section">
              <h2>Structural safety margin</h2>
              <div
                className={`fm-verdict-banner ${
                  fieldState.structuralPassCertified ? "" : "fail"
                }`}
              >
                {fieldState.structuralPassCertified
                  ? "Safe within 95% NFCP upper envelope"
                  : "Exceeds allowable stress bound"}
              </div>

              <dl className="fm-metric-list">
                <div className="fm-metric-item">
                  <dt>Nominal peak</dt>
                  <dd>{fieldState.peakVonMisesMpa.toFixed(1)} MPa</dd>
                </div>
                <div className="fm-metric-item">
                  <dt>NFCP 95% upper</dt>
                  <dd>{fieldState.peakNfcpUpperMpa.toFixed(1)} MPa</dd>
                </div>
                <div className="fm-metric-item">
                  <dt>Certified FoS</dt>
                  <dd
                    className={
                      fieldState.structuralPassCertified ? "pass" : "fail"
                    }
                  >
                    {fieldState.safetyFactorCertified.toFixed(2)}x
                  </dd>
                </div>
                <div className="fm-metric-item">
                  <dt>Allowable limit</dt>
                  <dd>
                    {activeBundle.scene.allowable_von_mises_mpa.toFixed(0)} MPa
                  </dd>
                </div>
              </dl>

              <p className="fm-latency-note">
                Local inference completed in {fieldState.latencyMs.toFixed(2)} ms
              </p>
            </section>
          )}
        </aside>

        <section className="fm-stage-column">
          {activeBundle && fieldState && (
            <>
              <div className="fm-stage-header">
                <div className="fm-stage-title-row">
                  <h1>{activeBundle.scene.title}</h1>
                  <div className="fm-stage-source">
                    {activeBundle.scene.dataset_citation}
                  </div>
                </div>
                <p className="fm-stage-subtitle">
                  {activeBundle.scene.subtitle}
                </p>
              </div>

              <div className="fm-stage-chamber">
                <WebGpuViewport
                  scene={activeBundle.scene}
                  fieldState={fieldState}
                  overlayMode={overlayMode}
                  deformScale={deformScale}
                  showWireframe={showWireframe}
                  showSensors={showSensors}
                  onBackendResolved={setGpuBackend}
                  onProbe={setProbe}
                />

                <div className="fm-legend-strip">
                  <div className="fm-legend-info">
                    <span className="fm-legend-label">{activeMeta.label}</span>
                    <span className="fm-legend-desc">
                      {activeMeta.description}
                    </span>
                  </div>
                  <div className="fm-legend-scale">
                    <span>{legendRange[0].toFixed(1)}</span>
                    <div
                      className="fm-legend-bar"
                      style={{ background: overlayGradientCss(overlayMode) }}
                    />
                    <span>
                      {legendRange[1].toFixed(1)} {activeMeta.unit}
                    </span>
                  </div>
                </div>

                {probe && (
                  <div className="fm-probe-strip">
                    <span>Node #{probe.nodeIndex}</span>
                    <span>
                      Coords: ({probe.positionMm.map((v) => v.toFixed(1)).join(", ")} mm)
                    </span>
                    <span>Nominal: {probe.vonMisesMpa.toFixed(2)} MPa</span>
                    <span>
                      NFCP 95% tube: [{probe.nfcpLowerMpa.toFixed(2)},{" "}
                      {probe.nfcpUpperMpa.toFixed(2)}] MPa
                    </span>
                  </div>
                )}
              </div>

              {fieldState.sensorEvaluations.length > 0 && (
                <section className="fm-sensor-section">
                  <h2>Physical sensor grounding</h2>
                  <div className="fm-table-wrap">
                    <table className="fm-sensor-table fm-num">
                      <thead>
                        <tr>
                          <th>Sensor</th>
                          <th>Location</th>
                          <th>Measured</th>
                          <th>Predicted</th>
                          <th>NFCP 95% tube</th>
                          <th>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {fieldState.sensorEvaluations.map((ev) => (
                          <tr key={ev.sensor.sensor_id}>
                            <td>{ev.sensor.sensor_id}</td>
                            <td>{ev.sensor.label}</td>
                            <td>
                              {ev.sensor.measured_value.toFixed(2)}{" "}
                              {ev.sensor.unit}
                            </td>
                            <td>{ev.predictedNominal.toFixed(2)} MPa</td>
                            <td>
                              [{ev.certifiedLower.toFixed(2)},{" "}
                              {ev.certifiedUpper.toFixed(2)}] MPa
                            </td>
                            <td>
                              <span
                                className={`fm-table-status ${
                                  ev.insideCertifiedBand ? "pass" : "warn"
                                }`}
                              >
                                {ev.insideCertifiedBand
                                  ? "Enclosed"
                                  : "Outside band"}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </>
          )}
        </section>

        {activeBundle && (
          <PassportDrawer
            bundle={activeBundle}
            verification={verification}
            tampered={tampered}
            onSimulateTamper={handleSimulateTamper}
            onRestoreBundle={handleRestoreBundle}
          />
        )}
      </main>
    </div>
  );
}
