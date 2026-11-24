import React, { useMemo, useState } from "react";
import { GraphEdge, GraphNode } from "./api";

const MODULE_COLORS: Record<string, string> = {
  agents: "#a78bfa",
  skills: "#10b981",
  knowledges: "#38bdf8",
  memories: "#f59e0b",
};

export function moduleColor(moduleId: string): string {
  return MODULE_COLORS[moduleId.toLowerCase()] || "#f43f5e";
}

interface Props {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedId: string | null;
  filterModule: string | null;
  onSelect: (node: GraphNode) => void;
}

export const GraphCanvas: React.FC<Props> = ({
  nodes,
  edges,
  selectedId,
  filterModule,
  onSelect,
}) => {
  const [zoom, setZoom] = useState(1);
  const [hovered, setHovered] = useState<GraphNode | null>(null);

  const visibleNodes = useMemo(
    () => (filterModule ? nodes.filter((n) => n.module === filterModule) : nodes),
    [nodes, filterModule]
  );

  const positions = useMemo(() => {
    const map = new Map<string, { x: number; y: number }>();
    const cx = 380;
    const cy = 225;
    const count = Math.max(visibleNodes.length, 1);

    // Place highest-PageRank hubs closer to center, peripheral notes on outer orbit
    const sorted = [...visibleNodes].sort(
      (a, b) => (b.hub_score || 0) - (a.hub_score || 0) || a.module.localeCompare(b.module)
    );
    sorted.forEach((n, idx) => {
      if (count === 1) {
        map.set(n.id, { x: cx, y: cy });
        return;
      }
      const angle = (2 * Math.PI * idx) / count - Math.PI / 2;
      const isHub = idx < Math.max(1, Math.floor(count / 4)) && (n.hub_score || 0) >= 60;
      const radius = isHub ? 72 : 135 + (idx % 2) * 38;
      map.set(n.id, {
        x: cx + Math.cos(angle) * radius,
        y: cy + Math.sin(angle) * radius,
      });
    });
    return map;
  }, [visibleNodes]);

  const visibleIds = useMemo(() => new Set(visibleNodes.map((n) => n.id)), [visibleNodes]);
  const visibleEdges = useMemo(
    () => edges.filter((e) => visibleIds.has(e.from) && visibleIds.has(e.to)),
    [edges, visibleIds]
  );

  const activeFocusId = hovered?.id || selectedId;

  return (
    <div className="graph-wrap">
      <div className="graph-toolbar">
        <span className="graph-hint">
          {hovered
            ? `${hovered.title} · Hub Score ${hovered.hub_score ?? 0} · ${hovered.incoming_links.length + hovered.outgoing_links.length} links`
            : "Click any node to inspect · Larger nodes = higher PageRank hub authority"}
        </span>
        <div className="zoom-controls">
          <button onClick={() => setZoom((z) => Math.max(0.6, +(z - 0.15).toFixed(2)))}>−</button>
          <span>{Math.round(zoom * 100)}%</span>
          <button onClick={() => setZoom((z) => Math.min(1.8, +(z + 0.15).toFixed(2)))}>+</button>
          <button onClick={() => setZoom(1)}>Reset</button>
        </div>
      </div>

      <svg viewBox="0 0 760 450" className="graph-svg">
        <defs>
          <radialGradient id="canvasGlow" cx="50%" cy="50%" r="55%">
            <stop offset="0%" stopColor="#1e293b" stopOpacity="0.45" />
            <stop offset="100%" stopColor="#090b10" stopOpacity="0.0" />
          </radialGradient>
          <filter id="nodeGlow">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
        <rect width="760" height="450" fill="url(#canvasGlow)" rx="12" />

        <g transform={`translate(380, 225) scale(${zoom}) translate(-380, -225)`}>
          {visibleEdges.map((e, i) => {
            const a = positions.get(e.from);
            const b = positions.get(e.to);
            if (!a || !b) return null;
            const highlighted = activeFocusId === e.from || activeFocusId === e.to;
            return (
              <line
                key={i}
                x1={a.x}
                y1={a.y}
                x2={b.x}
                y2={b.y}
                stroke={highlighted ? "#38bdf8" : "#334155"}
                strokeOpacity={activeFocusId ? (highlighted ? 0.95 : 0.18) : 0.5}
                strokeWidth={highlighted ? 2.2 : 1.1}
                strokeDasharray={e.kind === "typed" ? "4 3" : undefined}
              />
            );
          })}

          {visibleNodes.map((n) => {
            const pos = positions.get(n.id);
            if (!pos) return null;
            const isSelected = selectedId === n.id;
            const isSuperseded = n.status === "superseded";
            const hubBoost = Math.round(((n.hub_score || 0) / 100) * 6);
            const r = 7 + hubBoost;
            const color = isSuperseded ? "#64748b" : moduleColor(n.module);
            return (
              <g
                key={n.id}
                className="graph-node"
                transform={`translate(${pos.x}, ${pos.y})`}
                onClick={() => onSelect(n)}
                onMouseEnter={() => setHovered(n)}
                onMouseLeave={() => setHovered(null)}
                opacity={isSuperseded ? 0.55 : 1}
              >
                {(isSelected || (n.hub_score || 0) >= 85) && (
                  <circle
                    r={r + 6}
                    fill="none"
                    stroke={color}
                    strokeWidth={isSelected ? 2 : 1}
                    strokeOpacity={isSelected ? 0.85 : 0.35}
                  />
                )}
                <circle
                  r={r}
                  fill={color}
                  stroke="#090b10"
                  strokeWidth={2}
                  filter={isSelected ? "url(#nodeGlow)" : undefined}
                />
                <text y={r + 14} textAnchor="middle" className="node-label">
                  {n.title.length > 22 ? `${n.title.slice(0, 21)}…` : n.title}
                </text>
              </g>
            );
          })}
        </g>
      </svg>
    </div>
  );
};
