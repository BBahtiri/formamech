import { NavLink, Outlet } from "react-router-dom";
import { Button, Kbd, StatusBadge } from "../kit";
import { useMode } from "../lib/mode";
import { useCapabilities, useJobCompletionSync, useJobs, usePages, useProject } from "../lib/queries";
import { Palette } from "./Palette";

const GROUP_ORDER = ["Build", "Learn", "Design", "Trust", "Robotics", "Deliver", "Help"];

export function Shell() {
  const [mode, toggleMode] = useMode();
  useJobCompletionSync();
  const pages = usePages().data ?? [];
  const caps = useCapabilities().data ?? [];
  const project = useProject().data;
  const jobs = useJobs().data ?? [];
  const active = jobs.filter((j) => j.state === "RUNNING" || j.state === "PENDING");
  const counts = new Map<string, number>();
  for (const c of caps) if (c.page) counts.set(c.page, (counts.get(c.page) ?? 0) + 1);

  return (
    <div className="app">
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
              {items.map((p) => (
                <NavLink
                  key={p.id}
                  to={`/p/${p.id}`}
                  className={({ isActive }) => `rail-link ${isActive ? "active" : ""}`}
                >
                  {p.title}
                  <span className="rail-count">{counts.get(p.id) ?? 0}</span>
                </NavLink>
              ))}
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
            <span className="muted">
              Search <Kbd>Ctrl</Kbd> <Kbd>K</Kbd>
            </span>
            <Button variant="tertiary" onClick={toggleMode} aria-label="Toggle light and dark mode">
              {mode === "dark" ? "Light" : "Dark"}
            </Button>
          </div>
        </header>
        <main className="content">
          <Outlet />
        </main>
      </div>
      <Palette />
    </div>
  );
}
