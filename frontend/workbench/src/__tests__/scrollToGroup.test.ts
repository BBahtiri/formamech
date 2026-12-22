import { afterEach, expect, it, vi } from "vitest";
import { scrollToGroup } from "../lib/scrollToGroup";

let grow: () => void = () => {};
const disconnect = vi.fn();

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
  document.body.innerHTML = "";
  disconnect.mockClear();
});

function heading() {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(run: () => void) {
        grow = run;
      }
      observe() {}
      disconnect = disconnect;
    },
  );
  document.body.innerHTML = '<div><h3 id="motor-heat">Motor heat</h3></div>';
  const el = document.getElementById("motor-heat") as HTMLElement;
  el.scrollIntoView = vi.fn();
  return el;
}

it("stays on the linked steps while the page above them loads", () => {
  vi.useFakeTimers();
  const el = heading();
  scrollToGroup("motor-heat");
  grow();
  expect(el.scrollIntoView).toHaveBeenCalledTimes(2);
  vi.advanceTimersByTime(5000);
  expect(disconnect).toHaveBeenCalledOnce();
});

it("lets go as soon as the reader scrolls", () => {
  heading();
  const stop = scrollToGroup("motor-heat");
  window.dispatchEvent(new Event("wheel"));
  expect(disconnect).toHaveBeenCalledOnce();
  stop?.();
});

it("does nothing for a page without that group", () => {
  heading();
  expect(scrollToGroup("")).toBeUndefined();
  expect(scrollToGroup("no-such-steps")).toBeUndefined();
});
