import { useEffect } from "react";
import { useLocation } from "react-router-dom";

/** How long the sections above may still be loading and pushing the target down. */
const SETTLE_MS = 3000;

/**
 * Brings the section with this id into view when the address names it (`#audit-trail`). Sections above it load on
 * their own and push it down, so it is kept in view until they settle or the person scrolls, clicks or types.
 */
export function useHashScroll(id: string, ready: boolean): void {
  const { hash, key } = useLocation();
  useEffect(() => {
    const el = document.getElementById(id);
    if (!ready || hash !== `#${id}` || !el) return;
    const show = () => el.scrollIntoView({ block: "start" });
    show();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(show);
    const stop = () => observer.disconnect();
    if (el.parentElement) observer.observe(el.parentElement);
    const timer = window.setTimeout(stop, SETTLE_MS);
    const events = ["wheel", "touchstart", "pointerdown", "keydown"] as const;
    for (const e of events) window.addEventListener(e, stop, { once: true, passive: true });
    return () => {
      stop();
      window.clearTimeout(timer);
      for (const e of events) window.removeEventListener(e, stop);
    };
  }, [id, ready, hash, key]);
}
