import { useCallback, useEffect, useState } from "react";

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
