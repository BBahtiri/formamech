import { useQueries } from "@tanstack/react-query";
import { useMemo } from "react";
import { api } from "../api/client";
import type { ParametricBundle } from "../api/types";
import { useProject, useSession } from "./queries";

export const PARAMETRIC_SCHEMA = "formamech.parametric-3d-bundle-v1";

const manifestPath = (dir: string) => (dir === "." ? "bundle.json" : `${dir}/bundle.json`);

export interface ParametricEntry {
  dir: string;
  manifest: ParametricBundle;
}

/** The parametric 3D surrogates in this project, and the one the session is using. */
export function useParametricBundles(): {
  bundles: ParametricEntry[];
  loading: boolean;
  active: string | null;
  preferred: string;
} {
  const dirs = useProject().data?.bundles ?? [];
  const active = useSession().data?.snapshot.metadata.active_parametric_bundle_3d ?? null;
  const manifests = useQueries({
    queries: dirs.map((dir) => ({
      queryKey: ["bundle-manifest", dir],
      queryFn: () => api.artifactJson<ParametricBundle>(manifestPath(dir)),
      retry: false,
    })),
  });
  const bundles = useMemo(
    () =>
      dirs
        .map((dir, i) => ({ dir, manifest: manifests[i]?.data }))
        .filter((b): b is ParametricEntry => b.manifest?.schema === PARAMETRIC_SCHEMA),
    [dirs, manifests],
  );
  const preferred =
    (bundles.find((b) => active && (b.dir === active || active.startsWith(`${b.dir}/`))) ?? bundles[0])?.dir ?? "";
  return { bundles, loading: dirs.length > 0 && manifests.some((m) => m.isLoading), active, preferred };
}
