import { capabilityLabel } from "./labels";

/** Steps of the Design page that change the part of a workspace. */
const CHANGES_THE_PART = ["design.reshape_part_3d", "design.lighten_part_3d"];

export interface DesignLink {
  to: string;
  label: string;
}

/** The Design page with a goal chosen, for the part of a workspace. */
export const designHref = (goal: string, workspace?: string): string =>
  `/p/design?${new URLSearchParams({ goal, ...(workspace ? { part: workspace } : {}) }).toString()}`;

/** Links to those of some next steps that change the part. */
export const designLinks = (capabilities: readonly string[], workspace?: string): DesignLink[] =>
  capabilities
    .filter((c) => CHANGES_THE_PART.includes(c))
    .map((c) => ({ to: designHref(c, workspace), label: capabilityLabel(c) }));
