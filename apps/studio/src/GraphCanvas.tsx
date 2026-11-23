import React, { useMemo } from "react";
import { GraphEdge, GraphNode } from "./api";

const MODULE_COLORS: Record<string, string> = {
  agents: "#a78bfa",
  skills: "#34d399",
  knowledges: "#38bdf8",
  memories: "#fbbf24",
};

export function moduleColor(moduleId: string): string {
  return MODULE_COLORS[moduleId.toLowerCase()] || "#fb7185";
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
  const visibleNodes = useMemo(
    () => (filterModule ? nodes.filter((n) => n.module === filterModule) : nodes),
    [nodes, filterModule]
  );

  const positions = useMemo(() => {
    const map = new Map<string, { x: number; y: number }>();
    const cx = 360;
    const cy = 220;
    const count = Math.max(visibleNodes.length, 1);

    // Deterministic clustered circular layout by module
    const sorted = [...visibleNodes].sort((a, b) => a.module.localeCompare(b.module));
    sorted.forEach((n, idx) => {
      const angle = (2 * Math.PI * idx) / count - Math.PI / 2;
      const radius = count === 1 ? 0 : 120 + (idx % 2) * 48;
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

  return (
    <div className="graph-wrap">
      <svg viewBox="0 0 720 440" className="graph-svg">
        <defs>
          <radialGradient id="bgGlow" cx="50%" cy="50%" r="55%">
            <stop offset="0%" stopColor="#1e293b" stopOpacity="0.65" />
            <stop offset="100%" stopColor="#0b1020" stopOpacity="0.1" />
          </radialGradient>
        </defs>
        <rect width="720" height="440" fill="url(#bgGlow)" rx="14" />

        {visibleEdges.map((e, i) => {
          const a = positions.get(e.from);
          const b = positions.get(e.to);
          if (!a || !b) return null;
          const highlighted = selectedId === e.from || selectedId === e.to;
          return (
            <line
              key={i}
              x1={a.x}
              y1={a.y}
              x2={b.x}
              y2={b.y}
              stroke={highlighted ? "#38bdf8" : "#475569"}
              strokeOpacity={highlighted ? 0.95 : 0.45}
              strokeWidth={highlighted ? 2.2 : 1.2}
              strokeDasharray={e.kind === "typed" ? "5 3" : undefined}
            />
          );
        })}

        {visibleNodes.map((n) => {
          const pos = positions.get(n.id);
          if (!pos) return null;
          const isSelected = selectedId === n.id;
          const r = 8 + Math.min(n.incoming_links.length + n.outgoing_links.length, 6) * 2;
          const color = moduleColor(n.module);
          return (
            <g
              key={n.id}
              className="graph-node"
              transform={`translate(${pos.x}, ${pos.y})`}
              onClick={() => onSelect(n)}
            >
              {isSelected && (
                <circle r={r + 7} fill="none" stroke={color} strokeWidth={2} strokeOpacity={0.7} />
              )}
              <circle r={r} fill={color} stroke="#0f172a" strokeWidth={2} />
              <text y={r + 15} textAnchor="middle" className="node-label">
                {n.title.length > 22 ? `${n.title.slice(0, 21)}…` : n.title}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};
