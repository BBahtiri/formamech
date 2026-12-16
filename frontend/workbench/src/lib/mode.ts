import { useCallback, useEffect, useState, useSyncExternalStore } from "react";

export type Mode = "dark" | "light";
const KEY = "formamech-workbench-mode";

/** Dark is the default; the choice persists. The theme itself is `data-theme`. */
export function useMode(): [Mode, () => void] {
  const [mode, setMode] = useState<Mode>(() =>
    localStorage.getItem(KEY) === "light" ? "light" : "dark",
  );
  useEffect(() => {
    document.documentElement.dataset.mode = mode;
    localStorage.setItem(KEY, mode);
  }, [mode]);
  const toggle = useCallback(() => setMode((m) => (m === "dark" ? "light" : "dark")), []);
  return [mode, toggle];
}

function subscribeMode(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-mode"] });
  return () => observer.disconnect();
}

/** The mode currently applied to the page, for components (canvas, WebGL) that cannot read CSS variables live. */
export function useAppliedMode(): Mode {
  return useSyncExternalStore(subscribeMode, () =>
    document.documentElement.dataset.mode === "light" ? "light" : "dark",
  );
}
