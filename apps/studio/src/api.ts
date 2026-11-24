export interface ModuleDef {
  id: string;
  name: string;
  folder: string;
  description: string;
  default_memory_type: string;
  enabled: boolean;
  keywords: string[];
}

export interface LlmConfig {
  provider: string;
  endpoint: string;
  model: string;
  api_key_env: string;
}

export interface HarnessStatus {
  id: string;
  name: string;
  installed: boolean;
  connected: boolean;
  config_path: string;
  transport: string;
  note: string;
}

export interface VaultSummary {
  name: string;
  path: string;
  scope: string;
  active: boolean;
}

export interface AiPermissionRule {
  ai_name: string;
  can_read: boolean;
  can_write: boolean;
  allowed_modules: string[];
}

export interface GuideData {
  vault_name: string;
  vault_path: string;
  scope: string;
  autonomy: string;
  auto_link: boolean;
  secret_guard: boolean;
  llm?: LlmConfig;
  ai_permissions?: AiPermissionRule[];
  modules: ModuleDef[];
  total_notes: number;
  total_handoffs: number;
}

export interface GraphNode {
  id: string;
  title: string;
  rel_path: string;
  module: string;
  status: string;
  hub_score: number;
  tags: string[];
  outgoing_links: string[];
  incoming_links: string[];
}

export interface GraphEdge {
  from: string;
  to: string;
  predicate: string;
  kind: string;
}

export interface VaultHealth {
  total_notes: number;
  total_links: number;
  orphan_notes: string[];
  broken_links: [string, string][];
  duplicate_titles: string[];
}

export interface GraphResponse {
  graph: { nodes: GraphNode[]; edges: GraphEdge[] };
  health: VaultHealth;
  mermaid: string;
}

export interface NoteDetail {
  rel_path: string;
  frontmatter: {
    id: string;
    title: string;
    module: string;
    memory_type: string;
    status: string;
    tags: string[];
    made_by?: string;
    source?: string;
    updated_at: string;
  };
  body: string;
}

export interface SnapshotRecord {
  id: string;
  timestamp: string;
  actor: string;
  action: string;
  rel_path: string;
}

export interface HandoffMessage {
  id: string;
  from_ai: string;
  to_ai: string;
  subject: string;
  goal: string;
  current_state: string;
  next_steps: string[];
  status: string;
  created_at: string;
  rel_path: string;
}

const API_BASE =
  import.meta.env.VITE_API_BASE ||
  (typeof window !== "undefined" &&
  (window.location.port === "3456" || window.location.port === "5173")
    ? ""
    : "http://127.0.0.1:3456");

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data as T;
}

export const api = {
  vaults: () => request<VaultSummary[]>("/api/vaults"),
  createVault: (payload: { name: string; scope: string; autonomy: string; folder_path?: string }) =>
    request<{ created: boolean; name: string; path: string }>("/api/vaults/create", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  switchVault: (path: string) =>
    request<{ switched: boolean; path: string }>("/api/vaults/switch", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  scanHarnesses: () => request<HarnessStatus[]>("/api/harnesses/scan"),
  installHarness: (harness_id: string) =>
    request<{ message: string; config_path: string }>("/api/harnesses/install", {
      method: "POST",
      body: JSON.stringify({ harness_id }),
    }),
  guide: () => request<GuideData>("/api/guide"),
  graph: () => request<GraphResponse>("/api/graph"),
  note: (path: string) => request<NoteDetail>(`/api/note?path=${encodeURIComponent(path)}`),
  search: (q: string, module?: string) =>
    request<{ hits: Array<{ title: string; rel_path: string; module: string; score: number; excerpt: string }> }>(
      `/api/search?q=${encodeURIComponent(q)}${module ? `&module=${encodeURIComponent(module)}` : ""}`
    ),
  createNote: (payload: { title: string; body: string; module?: string; tags: string[]; actor: string }) =>
    request<{ rel_path: string; chosen_module: string; auto_linked_notes: string[] }>("/api/note", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadRaw: (filename: string, content: string, base64_content?: string) =>
    request<{ rel_path: string; chosen_module: string; auto_linked_notes: string[] }>("/api/upload-raw", {
      method: "POST",
      body: JSON.stringify({ filename, content, base64_content }),
    }),
  clipUrl: (url: string) =>
    request<{ title: string; rel_path: string; chosen_module: string; auto_linked_notes: string[] }>(
      "/api/clip-url",
      { method: "POST", body: JSON.stringify({ url }) }
    ),
  ingestRaw: () => request<{ processed: number }>("/api/ingest-raw", { method: "POST", body: "{}" }),
  snapshots: () => request<SnapshotRecord[]>("/api/snapshots"),
  undo: (snapshot_id?: string) =>
    request<{ undone: SnapshotRecord }>("/api/undo", {
      method: "POST",
      body: JSON.stringify({ snapshot_id }),
    }),
  handoffs: () => request<HandoffMessage[]>("/api/handoffs"),
  sendHandoff: (payload: {
    from_ai: string;
    to_ai: string;
    subject: string;
    goal: string;
    current_state: string;
    next_steps: string[];
    confirm: boolean;
  }) => request<HandoffMessage>("/api/handoffs", { method: "POST", body: JSON.stringify(payload) }),
  addModule: (payload: {
    id: string;
    name: string;
    folder: string;
    description: string;
    keywords: string[];
  }) => request<ModuleDef>("/api/modules", { method: "POST", body: JSON.stringify(payload) }),
  updateSettings: (payload: {
    autonomy?: string;
    auto_link?: boolean;
    secret_guard?: boolean;
    llm?: LlmConfig;
    ai_permissions?: AiPermissionRule[];
  }) => request("/api/settings", { method: "POST", body: JSON.stringify(payload) }),
  healBrain: () =>
    request<{ notes_updated: number; total_new_links: number; remaining_orphans: number }>(
      "/api/gardener/heal",
      { method: "POST", body: "{}" }
    ),
  importChats: (raw_json: string, max_conversations = 50) =>
    request<{ detected_format: string; imported_count: number; skipped_count: number }>(
      "/api/import-chats",
      { method: "POST", body: JSON.stringify({ raw_json, max_conversations }) }
    ),
  exportRules: (format: "claude" | "cursor" | "gemini" | "agents") =>
    request<{ format: string; filename: string; notes_included: number; content: string }>(
      `/api/export-rules?format=${format}`
    ),
  supersedeNote: (payload: {
    old_rel_path: string;
    new_title: string;
    new_body: string;
    actor: string;
  }) =>
    request<{ old_rel_path: string; new_rel_path: string; message: string }>("/api/supersede", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
