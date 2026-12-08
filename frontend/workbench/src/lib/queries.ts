import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";

export const usePages = () => useQuery({ queryKey: ["pages"], queryFn: api.pages, staleTime: Infinity });
export const useCapabilities = () =>
  useQuery({ queryKey: ["capabilities"], queryFn: api.capabilities, staleTime: 60_000 });
export const useCapability = (name: string) =>
  useQuery({ queryKey: ["capability", name], queryFn: () => api.capability(name) });
export const useProject = () => useQuery({ queryKey: ["project"], queryFn: api.project });
export const useJobs = () =>
  useQuery({
    queryKey: ["jobs"],
    queryFn: api.jobs,
    refetchInterval: (q) =>
      q.state.data?.some((j) => j.state === "RUNNING" || j.state === "PENDING") ? 1500 : 10_000,
  });
export const useDoctor = () => useQuery({ queryKey: ["doctor"], queryFn: api.doctor });
