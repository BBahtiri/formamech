import { useEffect, useRef } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Button, Kbd, StatusBadge } from "../kit";
import { useMode } from "../lib/mode";
import { useCapabilities, useJobCompletionSync, useJobs, useOutsideRunSync, usePages, useProject } from "../lib/queries";
import { pageStates } from "../lib/projectState";
import { Palette, openPalette } from "./Palette";

/** Browser tab title for a route, so history and tab lists say where you are. */
export function routeTitle(pathname: string, pages: { id: string; title: string }[]): string {
  const page = /^\/p\/([^/]+)/.exec(pathname)?.[1];
  const known = page ? pages.find((p) => p.id === page)?.title : undefined;
  let part = "Home";
  if (known) part = known;
  else if (pathname.startsWith("/c/")) part = decodeURIComponent(pathname.slice(3));
  else if (pathname.startsWith("/jobs")) part = "Jobs";
  else if (pathname === "/all") part = "All capabilities";
  else if (pathname === "/preflight") part = "Preflight";
  return `${part} · FormaMech`;
}

const GROUP_ORDER = ["Build", "Learn", "Design", "Trust", "Robotics", "Workflows", "Deliver", "Help"];

export function Shell() {
  const [mode, toggleMode] = useMode();
  useJobCompletionSync();
  useOutsideRunSync();
  const pageList = usePages().data;
  const pages = pageList ?? [];
  const caps = useCapabilities().data ?? [];
  const project = useProject().data;
  const jobs = useJobs().data ?? [];
  const { pathname } = useLocation();
  const main = useRef<HTMLElement>(null);
  const first = useRef(true);
  useEffect(() => {
    document.title = routeTitle(pathname, pageList ?? []);
  }, [pathname, pageList]);
  useEffect(() => {
    // After a navigation, move focus to the content so keyboard and screen-reader users start there.
    if (first.current) first.current = false;
    else main.current?.focus({ preventScroll: true });
  }, [pathname]);
  const active = jobs.filter((j) => j.state === "RUNNING" || j.state === "PENDING");
  // The rail counts what this project holds on each page (parts, results, bundles), not how many
  // capabilities a page has: that is what tells an engineer where the work stands.
  const states = pageStates(project);

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <nav className="rail" aria-label="Workbench">
        <div className="rail-brand">
          <span className="rail-mark" aria-hidden />
          FormaMech
        </div>
        <NavLink to="/" end className={({ isActive }) => `rail-link ${isActive ? "active" : ""}`}>
          Home
        </NavLink>
        {GROUP_ORDER.map((group) => {
          const items = pages.filter((p) => p.group === group);
          if (items.length === 0) return null;
          return (
            <div className="rail-group" key={group}>
              <span className="eyebrow">{group}</span>
              {items.map((p) => {
                const state = states.get(p.id);
                return (
                  <NavLink
                    key={p.id}
                    to={`/p/${p.id}`}
                    className={({ isActive }) => `rail-link ${isActive ? "active" : ""}`}
                  >
                    {p.title}
                    {state ? (
                      <span className="rail-count" title={`${state.count} ${state.noun}`}>
                        <span aria-hidden>{state.count}</span>
                        <span className="sr-only">
                          , {state.count} {state.noun}
                        </span>
                      </span>
                    ) : null}
                  </NavLink>
                );
              })}
            </div>
          );
        })}
        <div className="rail-foot">
          <NavLink to="/jobs" className={({ isActive }) => `rail-link ${isActive ? "active" : ""}`}>
            Jobs
            {active.length > 0 ? <StatusBadge tone="running">{active.length}</StatusBadge> : null}
          </NavLink>
          <NavLink to="/all" className={({ isActive }) => `rail-link ${isActive ? "active" : ""}`}>
            All capabilities
            <span className="rail-count">{caps.length}</span>
          </NavLink>
          <NavLink to="/preflight" className={({ isActive }) => `rail-link ${isActive ? "active" : ""}`}>
            Preflight
          </NavLink>
        </div>
      </nav>
      <div className="main">
        <header className="topbar">
          <div className="topbar-left">
            <strong>{project?.name ?? "…"}</strong>
            <span className="muted mono">{project?.root}</span>
          </div>
          <div className="topbar-right">
            {active.length > 0 ? (
              <NavLink to="/jobs" aria-label="Running jobs">
                <StatusBadge tone="running">{active.length} running</StatusBadge>
              </NavLink>
            ) : null}
            {project && project.stale_results.length > 0 ? (
              <NavLink to="/p/analysis" aria-label="Results are older than the geometry">
                <StatusBadge tone="fallback">{project.stale_results.length} stale result{project.stale_results.length === 1 ? "" : "s"}</StatusBadge>
              </NavLink>
            ) : null}
            {project?.next_action ? (
              <NavLink to={`/p/${project.next_action.page}`} className="muted">
                Next: {project.next_action.title}
              </NavLink>
            ) : null}
            <Button variant="tertiary" className="search-button" onClick={openPalette} aria-keyshortcuts="Control+K">
              Search <Kbd>Ctrl</Kbd> <Kbd>K</Kbd>
            </Button>
            <Button variant="tertiary" onClick={toggleMode} aria-label="Toggle light and dark mode">
              {mode === "dark" ? "Light" : "Dark"}
            </Button>
          </div>
        </header>
        <main className="content" id="main" tabIndex={-1} ref={main}>
          <Outlet />
        </main>
      </div>
      <Palette />
    </div>
  );
}
