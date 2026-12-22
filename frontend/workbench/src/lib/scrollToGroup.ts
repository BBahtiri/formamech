/** Scroll to a group of steps, and stay on it while the forms above it load, until the reader takes over. */
export function scrollToGroup(id: string): (() => void) | undefined {
  const heading = id ? document.getElementById(id) : null;
  if (!heading) return undefined;
  const go = () => heading.scrollIntoView?.({ block: "start" });
  go();
  if (typeof ResizeObserver === "undefined") return undefined;
  const watch = new ResizeObserver(go);
  watch.observe(heading.parentElement ?? heading);
  const until = new AbortController();
  const stop = () => {
    watch.disconnect();
    until.abort();
    clearTimeout(timer);
  };
  const timer = setTimeout(stop, 5000);
  for (const event of ["wheel", "touchstart", "pointerdown", "keydown"]) {
    window.addEventListener(event, stop, { passive: true, signal: until.signal });
  }
  return stop;
}
