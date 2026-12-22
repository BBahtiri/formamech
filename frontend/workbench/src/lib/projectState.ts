import type { Project } from "../api/types";

export interface PageState {
  count: number;
  /** What the count is, in words, for screen readers and tooltips. */
  noun: string;
}

/** What the project holds on each page: parts, results, bundles. Pages with nothing to count are absent. */
export function pageStates(project: Project | undefined): Map<string, PageState> {
  const out = new Map<string, PageState>();
  if (!project) return out;
  const add = (page: string, count: number, one: string, many: string) => {
    if (count > 0) out.set(page, { count, noun: count === 1 ? one : many });
  };
  add("geometry", project.geometry.length, "part file", "part files");
  add("analysis", project.results.length, "result", "results");
  add("surrogate", project.bundles.length, "surrogate bundle", "surrogate bundles");
  add("design", project.rankings?.length ?? 0, "ranking", "rankings");
  add("certify", project.part_checks?.length ?? 0, "part check", "part checks");
  add("robotics", project.robots?.length ?? 0, "robot", "robots");
  return out;
}
