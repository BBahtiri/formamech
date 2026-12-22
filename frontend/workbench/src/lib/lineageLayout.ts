import { Graph, layout } from "@dagrejs/dagre";
import type { GraphNode, Trace, TraceEdge } from "./lineage";

export const NODE_WIDTH = 220;
const NODE_HEIGHT = 68;
const BADGE_HEIGHT = 28;
const MARGIN = 8;

export interface PlacedNode {
  node: GraphNode;
  x: number;
  y: number;
  height: number;
}

export interface PlacedEdge {
  edge: TraceEdge;
  points: { x: number; y: number }[];
  /** Middle of the label. */
  label: { x: number; y: number };
}

export interface Placement {
  width: number;
  height: number;
  nodes: PlacedNode[];
  edges: PlacedEdge[];
}

/** Layered layout with the newest step on top; every arrow points down, from a result to what it rests on. */
export function placeTrace(trace: Trace, hasBadge: (n: GraphNode) => boolean): Placement {
  const g = new Graph();
  g.setGraph({ rankdir: "TB", nodesep: 16, ranksep: 24, edgesep: 12, marginx: MARGIN, marginy: MARGIN });
  g.setDefaultEdgeLabel(() => ({}));
  const height = (n: GraphNode) => NODE_HEIGHT + (hasBadge(n) ? BADGE_HEIGHT : 0);
  for (const n of trace.nodes) g.setNode(n.id, { width: NODE_WIDTH, height: height(n) });
  for (const e of trace.edges) g.setEdge(e.from, e.to, { width: e.label.length * 7 + 8, height: 16, labelpos: "c" });
  layout(g);
  const nodes = trace.nodes.map((node) => {
    const p = g.node(node.id) as { x: number; y: number };
    const h = height(node);
    return { node, x: p.x - NODE_WIDTH / 2, y: p.y - h / 2, height: h };
  });
  // Reading order for the keyboard and for screen readers: top to bottom, then left to right.
  nodes.sort((a, b) => a.y - b.y || a.x - b.x);
  const edges = trace.edges.map((edge) => {
    const p = g.edge(edge.from, edge.to) as { points: { x: number; y: number }[]; x: number; y: number };
    return { edge, points: p.points, label: { x: p.x, y: p.y } };
  });
  const size = g.graph() as { width?: number; height?: number };
  return { width: size.width ?? 0, height: size.height ?? 0, nodes, edges };
}

/** A smooth line through dagre's bend points, starting on the first and ending on the last. */
export function edgePath(points: readonly { x: number; y: number }[]): string {
  const [first, second] = points;
  if (!first || !second) return "";
  let d = `M${first.x},${first.y}`;
  if (points.length === 2) return `${d} L${second.x},${second.y}`;
  for (let i = 1; i < points.length - 1; i++) {
    const p = points[i] as { x: number; y: number };
    const next = points[i + 1] as { x: number; y: number };
    const end = i === points.length - 2 ? next : { x: (p.x + next.x) / 2, y: (p.y + next.y) / 2 };
    d += ` Q${p.x},${p.y} ${end.x},${end.y}`;
  }
  return d;
}
