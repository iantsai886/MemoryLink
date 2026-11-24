import React, { useEffect, useState } from "react";
import {
  AiPermissionRule,
  api,
  GraphNode,
  GraphResponse,
  GuideData,
  HandoffMessage,
  HarnessStatus,
  NoteDetail,
  SnapshotRecord,
  VaultSummary,
} from "./api";
import { GraphCanvas, moduleColor } from "./GraphCanvas";

type Tab = "brain" | "add" | "connect" | "handoffs" | "undo" | "settings" | "help";

export default function App() {
  const [tab, setTab] = useState<Tab>("brain");
  const [vaults, setVaults] = useState<VaultSummary[]>([]);
  const [harnesses, setHarnesses] = useState<HarnessStatus[]>([]);
  const [showNewVault, setShowNewVault] = useState(false);
  const [newVaultName, setNewVaultName] = useState("");
  const [newVaultScope, setNewVaultScope] = useState("personal");
  const [newVaultFolder, setNewVaultFolder] = useState("");
  const [guide, setGuide] = useState<GuideData | null>(null);
  const [graphData, setGraphData] = useState<GraphResponse | null>(null);
  const [snapshots, setSnapshots] = useState<SnapshotRecord[]>([]);
  const [handoffs, setHandoffs] = useState<HandoffMessage[]>([]);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [noteDetail, setNoteDetail] = useState<NoteDetail | null>(null);
  const [filterModule, setFilterModule] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchHits, setSearchHits] = useState<
    Array<{ title: string; rel_path: string; module: string; score: number; excerpt: string }>
  >([]);
  const [toast, setToast] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  // Quick Note form
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [moduleHint, setModuleHint] = useState("");
  const [tags, setTags] = useState("");

  // Handoff form
  const [hFrom, setHFrom] = useState("Gemini");
  const [hTo, setHTo] = useState("Claude");
  const [hSubject, setHSubject] = useState("");
  const [hGoal, setHGoal] = useState("");
  const [hState, setHState] = useState("");

  // Custom Module form
  const [mName, setMName] = useState("");
  const [mDesc, setMDesc] = useState("");
  const [mKeywords, setMKeywords] = useState("");

  // Settings form
  const [autonomy, setAutonomy] = useState("autopilot");
  const [autoLink, setAutoLink] = useState(true);
  const [secretGuard, setSecretGuard] = useState(true);
  const [llmProvider, setLlmProvider] = useState("none");
  const [llmEndpoint, setLlmEndpoint] = useState("http://localhost:11434/v1/chat/completions");
  const [llmModel, setLlmModel] = useState("llama3.2");
  const [aiPermissions, setAiPermissions] = useState<AiPermissionRule[]>([]);

  const notify = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 4000);
  };

  const refreshAll = async () => {
    try {
      setError(null);
      const [vs, hs, g, gr, sn, ho] = await Promise.all([
        api.vaults(),
        api.scanHarnesses(),
        api.guide(),
        api.graph(),
        api.snapshots(),
        api.handoffs(),
      ]);
      setVaults(vs);
      setHarnesses(hs);
      setGuide(g);
      setGraphData(gr);
      setSnapshots(sn);
      setHandoffs(ho);
      setAutonomy(g.autonomy);
      setAutoLink(g.auto_link);
      setSecretGuard(g.secret_guard);
      if (g.llm) {
        setLlmProvider(g.llm.provider);
        setLlmEndpoint(g.llm.endpoint);
        setLlmModel(g.llm.model);
      }
      if (g.ai_permissions) {
        setAiPermissions(g.ai_permissions);
      }
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    refreshAll();
  }, []);

  const handleCreateVault = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const res = await api.createVault({
        name: newVaultName.trim(),
        scope: newVaultScope,
        autonomy: "autopilot",
        folder_path: newVaultFolder.trim() || undefined,
      });
      setShowNewVault(false);
      setNewVaultName("");
      setNewVaultFolder("");
      setSelectedNode(null);
      setNoteDetail(null);
      notify(`Created & switched to '${res.name}'!`);
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleSwitchVault = async (path: string) => {
    try {
      await api.switchVault(path);
      setSelectedNode(null);
      setNoteDetail(null);
      await refreshAll();
      notify("Switched active vault!");
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleInstallHarness = async (id: string) => {
    try {
      const res = await api.installHarness(id);
      notify(res.message);
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleInstallAllDetected = async () => {
    const targets = harnesses.filter((h) => h.installed && !h.connected);
    if (targets.length === 0) {
      notify("All detected AI harnesses are already connected!");
      return;
    }
    for (const h of targets) {
      await api.installHarness(h.id);
    }
    notify(`Connected ${targets.length} detected AI harness(es)!`);
    await refreshAll();
  };

  const handleSelectNode = async (node: GraphNode) => {
    setSelectedNode(node);
    try {
      const detail = await api.note(node.rel_path);
      setNoteDetail(detail);
    } catch (e) {
      notify(`Could not open note: ${(e as Error).message}`);
    }
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) {
      setSearchHits([]);
      return;
    }
    const res = await api.search(searchQuery, filterModule || undefined);
    setSearchHits(res.hits);
  };

  const handleCreateNote = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const res = await api.createNote({
        title,
        body,
        module: moduleHint || undefined,
        tags: tags
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean),
        actor: "You",
      });
      notify(
        `Saved in ${res.chosen_module} (${res.rel_path}) — auto-linked ${res.auto_linked_notes.length} note(s)!`
      );
      setTitle("");
      setBody("");
      setTags("");
      await refreshAll();
    } catch (err) {
      notify(`Blocked: ${(err as Error).message}`);
    }
  };

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    let count = 0;
    for (const file of Array.from(files)) {
      const text = await file.text();
      await api.uploadRaw(file.name, text);
      count++;
    }
    notify(`Auto-organized & linked ${count} dropped file(s)!`);
    await refreshAll();
  };

  const handleHealBrain = async () => {
    try {
      const res = await api.healBrain();
      notify(
        `Brain Gardener healed ${res.notes_updated} note(s) and added ${res.total_new_links} Obsidian [[link(s)]]!`
      );
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleImportChatFile = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    try {
      const text = await files[0].text();
      const res = await api.importChats(text, 50);
      notify(
        `Imported ${res.imported_count} conversation(s) from ${res.detected_format} (skipped ${res.skipped_count})!`
      );
      await refreshAll();
    } catch (err) {
      notify(`Import failed: ${(err as Error).message}`);
    }
  };

  const toggleAiPerm = (aiName: string, field: "can_read" | "can_write") => {
    setAiPermissions((prev) =>
      prev.map((r) => (r.ai_name === aiName ? { ...r, [field]: !r[field] } : r))
    );
  };

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await api.updateSettings({
        autonomy,
        auto_link: autoLink,
        secret_guard: secretGuard,
        llm: {
          provider: llmProvider,
          endpoint: llmEndpoint,
          model: llmModel,
          api_key_env: "OPENAI_API_KEY",
        },
        ai_permissions: aiPermissions,
      });
      notify("Settings & AI Firewall saved!");
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleUndo = async (snapshotId?: string) => {
    try {
      const res = await api.undo(snapshotId);
      notify(`Restored: undid ${res.undone.action} on ${res.undone.rel_path}`);
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleSendHandoff = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const msg = await api.sendHandoff({
        from_ai: hFrom,
        to_ai: hTo,
        subject: hSubject,
        goal: hGoal,
        current_state: hState,
        next_steps: [],
        confirm: true,
      });
      notify(`Sent to ${msg.to_ai}!`);
      setHSubject("");
      setHGoal("");
      setHState("");
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleAddModule = async (e: React.FormEvent) => {
    e.preventDefault();
    const id = mName.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-");
    try {
      await api.addModule({
        id,
        name: mName.trim(),
        folder: `05_Modules/${mName.trim()}`,
        description: mDesc.trim(),
        keywords: mKeywords
          .split(",")
          .map((k) => k.trim())
          .filter(Boolean),
      });
      notify(`Created folder & module '${mName}'!`);
      setMName("");
      setMDesc("");
      setMKeywords("");
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const mcpSnippet = JSON.stringify(
    {
      mcpServers: {
        memorylink: {
          command: "MemoryLink.exe",
          args: ["mcp", "--vault", guide?.vault_path || "./demo-vault"],
        },
      },
    },
    null,
    2
  );

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <h1>MemoryLink</h1>
            <span>Second Brain Hub</span>
          </div>
        </div>

        <div className="vault-box">
          <label className="vault-label">Active Vault</label>
          <select
            value={guide?.vault_path || ""}
            onChange={(e) => handleSwitchVault(e.target.value)}
          >
            {vaults.map((v) => (
              <option key={v.path} value={v.path}>
                {v.name} ({v.scope})
              </option>
            ))}
          </select>
          <button
            className="btn-primary"
            style={{ width: "100%", marginTop: 6 }}
            onClick={() => setShowNewVault(true)}
          >
            + New Vault
          </button>
        </div>

        <nav className="nav">
          <button className={tab === "brain" ? "active" : ""} onClick={() => setTab("brain")}>
            🧠 My Brain
          </button>
          <button className={tab === "add" ? "active" : ""} onClick={() => setTab("add")}>
            ✨ Add Note / Drop File
          </button>
          <button className={tab === "connect" ? "active" : ""} onClick={() => setTab("connect")}>
            🔌 Connect Your AIs
          </button>
          <button className={tab === "handoffs" ? "active" : ""} onClick={() => setTab("handoffs")}>
            🤝 AI Handoffs ({handoffs.length})
          </button>
          <button className={tab === "undo" ? "active" : ""} onClick={() => setTab("undo")}>
            ↩️ History & Undo ({snapshots.length})
          </button>
          <button className={tab === "settings" ? "active" : ""} onClick={() => setTab("settings")}>
            ⚙️ Settings
          </button>
          <button className={tab === "help" ? "active" : ""} onClick={() => setTab("help")}>
            ❓ Help & Manual
          </button>
        </nav>

        {guide && (
          <div className="sidebar-stats">
            <div>
              <span>Notes</span>
              <strong>{guide.total_notes}</strong>
            </div>
            <div>
              <span>Links</span>
              <strong>{graphData?.health.total_links ?? 0}</strong>
            </div>
            <div>
              <span>Mode</span>
              <strong>{guide.autonomy}</strong>
            </div>
            <div>
              <span>Watcher</span>
              <strong>Live</strong>
            </div>
          </div>
        )}
      </aside>

      <main className="main">
        {showNewVault && (
          <div className="modal-backdrop" onClick={() => setShowNewVault(false)}>
            <div className="card modal-card" onClick={(e) => e.stopPropagation()}>
              <h2>Create Your Own Second Brain Vault</h2>
              <p className="muted">
                Give your vault any name you like (e.g. <strong>Ian Personal</strong>,{" "}
                <strong>Company Brain</strong>, or <strong>Client Project</strong>).
              </p>
              <form onSubmit={handleCreateVault} className="form">
                <input
                  required
                  autoFocus
                  placeholder="Vault Name (e.g. My Personal Brain)"
                  value={newVaultName}
                  onChange={(e) => setNewVaultName(e.target.value)}
                />
                <select value={newVaultScope} onChange={(e) => setNewVaultScope(e.target.value)}>
                  <option value="personal">Scope: Personal</option>
                  <option value="organisation">Scope: Organisation / Company</option>
                  <option value="client">Scope: Client</option>
                </select>
                <input
                  placeholder="Optional custom folder path (leave blank to create next to MemoryLink)"
                  value={newVaultFolder}
                  onChange={(e) => setNewVaultFolder(e.target.value)}
                />
                <div className="row">
                  <button type="button" onClick={() => setShowNewVault(false)}>
                    Cancel
                  </button>
                  <button type="submit" className="btn-primary">
                    Create & Open Vault
                  </button>
                </div>
              </form>
            </div>
          </div>
        )}
        {toast && <div className="toast">{toast}</div>}
        {error && (
          <div className="error-banner">
            Connection error: {error}. Please launch <strong>MemoryLink.exe</strong>.
          </div>
        )}

        {tab === "brain" && (
          <div className="panel-grid">
            <section className="card">
              <div className="card-header">
                <h2>Visual Second Brain</h2>
                <form onSubmit={handleSearch} className="search-bar">
                  <input
                    placeholder="Search anything..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                  />
                  <button type="submit">Search</button>
                </form>
              </div>

              <div className="chip-row">
                <button
                  className={`chip ${filterModule === null ? "chip-active" : ""}`}
                  onClick={() => setFilterModule(null)}
                >
                  All
                </button>
                {guide?.modules.map((m) => (
                  <button
                    key={m.id}
                    className={`chip ${filterModule === m.id ? "chip-active" : ""}`}
                    style={{ borderColor: moduleColor(m.id) }}
                    onClick={() => setFilterModule(m.id === filterModule ? null : m.id)}
                  >
                    <span className="dot" style={{ background: moduleColor(m.id) }} />
                    {m.name}
                  </button>
                ))}
              </div>

              {graphData && (
                <GraphCanvas
                  nodes={graphData.graph.nodes}
                  edges={graphData.graph.edges}
                  selectedId={selectedNode?.id || null}
                  filterModule={filterModule}
                  onSelect={handleSelectNode}
                />
              )}

              {searchHits.length > 0 && (
                <div className="hits">
                  <h3>Search Results</h3>
                  {searchHits.map((h) => (
                    <div
                      key={h.rel_path}
                      className="hit-item"
                      onClick={async () => {
                        const detail = await api.note(h.rel_path);
                        setNoteDetail(detail);
                      }}
                    >
                      <div className="hit-top">
                        <strong>{h.title}</strong>
                        <span className="badge">{h.module}</span>
                      </div>
                      <p>{h.excerpt}</p>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="card inspector">
              <h2>Note Reader</h2>
              {noteDetail ? (
                <>
                  <div className="meta-row">
                    <span
                      className="badge"
                      style={{ background: moduleColor(noteDetail.frontmatter.module) }}
                    >
                      {noteDetail.frontmatter.module}
                    </span>
                    <span className="muted">{noteDetail.rel_path}</span>
                  </div>
                  <h3>{noteDetail.frontmatter.title}</h3>
                  {noteDetail.frontmatter.made_by && (
                    <p className="muted">Created by: {noteDetail.frontmatter.made_by}</p>
                  )}
                  <pre className="note-body">{noteDetail.body}</pre>
                </>
              ) : (
                <p className="muted">
                  Click any colored circle in your Brain map to read the note and see its Obsidian links.
                </p>
              )}

              {graphData && (
                <div className="health-box">
                  <div className="card-header" style={{ marginBottom: 6 }}>
                    <h3 style={{ margin: 0 }}>🌱 Brain Gardener</h3>
                    <button className="btn-primary btn-sm" onClick={handleHealBrain}>
                      Auto-Heal & Link
                    </button>
                  </div>
                  <p className="muted" style={{ margin: 0 }}>
                    Unlinked notes: <strong>{graphData.health.orphan_notes.length}</strong> · Broken links:{" "}
                    <strong>{graphData.health.broken_links.length}</strong>
                  </p>
                </div>
              )}
            </section>
          </div>
        )}

        {tab === "add" && (
          <div className="two-col">
            <section className="card">
              <h2>Quick Note (Auto-Organized)</h2>
              <p className="muted">
                Just write your thought. MemoryLink automatically chooses the right folder and adds Obsidian{" "}
                <code>[[links]]</code>.
              </p>
              <form onSubmit={handleCreateNote} className="form">
                <input
                  required
                  placeholder="Title (e.g. Meeting with Alex)"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                />
                <select value={moduleHint} onChange={(e) => setModuleHint(e.target.value)}>
                  <option value="">✨ Let MemoryLink Auto-Organize</option>
                  {guide?.modules.map((m) => (
                    <option key={m.id} value={m.id}>
                      Folder: {m.name}
                    </option>
                  ))}
                </select>
                <input
                  placeholder="Tags (optional, comma-separated)"
                  value={tags}
                  onChange={(e) => setTags(e.target.value)}
                />
                <textarea
                  required
                  rows={7}
                  placeholder="Write anything... Mention existing note titles and MemoryLink will link them automatically!"
                  value={body}
                  onChange={(e) => setBody(e.target.value)}
                />
                <button type="submit" className="btn-primary">
                  Save & Auto-Link
                </button>
              </form>
            </section>

            <section className="card">
              <h2>Drop Files Here (WIKI RAW)</h2>
              <p className="muted">
                Drag and drop any <code>.md</code> or <code>.txt</code> files below. MemoryLink files them
                automatically into the right module and connects them to your Brain.
              </p>
              <label
                className={`dropzone ${dragActive ? "dropzone-active" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  handleFiles(e.dataTransfer.files);
                }}
              >
                <input
                  type="file"
                  multiple
                  accept=".md,.txt"
                  style={{ display: "none" }}
                  onChange={(e) => handleFiles(e.target.files)}
                />
                <strong>Drop .md or .txt files here</strong>
                <span className="muted">or click to browse your computer</span>
              </label>

              <h2 style={{ marginTop: 22 }}>📥 Import ChatGPT / Claude History</h2>
              <p className="muted">
                Upload your <code>conversations.json</code> export from ChatGPT or Claude to turn past AI chats
                into an interlinked Second Brain in seconds.
              </p>
              <label className="dropzone" style={{ padding: "24px 16px" }}>
                <input
                  type="file"
                  accept=".json"
                  style={{ display: "none" }}
                  onChange={(e) => handleImportChatFile(e.target.files)}
                />
                <strong>Select conversations.json (ChatGPT or Claude)</strong>
                <span className="muted">Auto-classifies, links [[concepts]], and blocks secrets</span>
              </label>
            </section>
          </div>
        )}

        {tab === "connect" && (
          <div className="two-col">
            <section className="card">
              <div className="card-header">
                <h2>Auto-Detected AI Harnesses</h2>
                <button className="btn-primary" onClick={handleInstallAllDetected}>
                  Connect All Detected
                </button>
              </div>
              <p className="muted">
                MemoryLink automatically scans your PC for installed AIs. Click <strong>Connect</strong> to
                install MCP safely (existing configs are backed up automatically):
              </p>
              <div className="list" style={{ marginBottom: 16 }}>
                {harnesses.map((h) => (
                  <div key={h.id} className="list-row">
                    <div>
                      <strong>{h.name}</strong>{" "}
                      <span
                        className="badge"
                        style={{
                          background: h.connected
                            ? "#34d399"
                            : h.installed
                            ? "#38bdf8"
                            : "#334155",
                          color: h.connected || h.installed ? "#0b1020" : "#94a3b8",
                        }}
                      >
                        {h.connected ? "Connected" : h.installed ? "Detected" : "Not Found"}
                      </span>
                      <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                        {h.config_path}
                      </div>
                    </div>
                    <button
                      className={h.connected ? "btn-sm" : "btn-primary btn-sm"}
                      onClick={() => {
                        if (h.transport === "http-mcp") {
                          navigator.clipboard.writeText("http://127.0.0.1:3456/mcp");
                          notify("Copied ChatGPT HTTP MCP URL: http://127.0.0.1:3456/mcp");
                        } else {
                          handleInstallHarness(h.id);
                        }
                      }}
                    >
                      {h.transport === "http-mcp"
                        ? "Copy MCP URL"
                        : h.connected
                        ? "Reconnect"
                        : "1-Click Connect"}
                    </button>
                  </div>
                ))}
              </div>

              <h3>Simple Triggers Inside Any AI</h3>
              <div className="list" style={{ marginBottom: 14 }}>
                <div className="list-row">
                  <div>
                    <strong>Say: "Link In"</strong>
                    <div className="muted">Loads your Second Brain context & pending AI handoffs.</div>
                  </div>
                </div>
                <div className="list-row">
                  <div>
                    <strong>Say: "Link Out"</strong>
                    <div className="muted">Saves session + extracts skills/knowledge + Obsidian [[links]] in 1 shot.</div>
                  </div>
                </div>
                <div className="list-row">
                  <div>
                    <strong>Say: "Link This" · "Link to Claude" · "Unlink Last"</strong>
                    <div className="muted">Quick save, pass task to another AI, or 1-click undo.</div>
                  </div>
                </div>
              </div>

              <details>
                <summary className="muted" style={{ cursor: "pointer", marginBottom: 8 }}>
                  Manual MCP Config JSON (for other AI tools)
                </summary>
                <pre className="code-block">{mcpSnippet}</pre>
                <button
                  className="btn-sm"
                  onClick={() => {
                    navigator.clipboard.writeText(mcpSnippet);
                    notify("Copied MCP config!");
                  }}
                >
                  Copy JSON
                </button>
              </details>
            </section>

            <section className="card">
              <h2>Add a Custom Folder / Module</h2>
              <p className="muted">Expand your Second Brain with your own categories (Projects, CRM, Journal...)</p>
              <form onSubmit={handleAddModule} className="form">
                <input
                  required
                  placeholder="Module Name (e.g. Projects)"
                  value={mName}
                  onChange={(e) => setMName(e.target.value)}
                />
                <input
                  required
                  placeholder="What goes inside this module?"
                  value={mDesc}
                  onChange={(e) => setMDesc(e.target.value)}
                />
                <input
                  placeholder="Auto-sort keywords (e.g. milestone, deadline, launch)"
                  value={mKeywords}
                  onChange={(e) => setMKeywords(e.target.value)}
                />
                <button type="submit" className="btn-primary">
                  Add Module
                </button>
              </form>
            </section>
          </div>
        )}

        {tab === "handoffs" && (
          <div className="two-col">
            <section className="card">
              <h2>Pass Work Between AIs</h2>
              <form onSubmit={handleSendHandoff} className="form">
                <div className="row">
                  <input value={hFrom} onChange={(e) => setHFrom(e.target.value)} placeholder="From AI" />
                  <input value={hTo} onChange={(e) => setHTo(e.target.value)} placeholder="To AI" />
                </div>
                <input
                  required
                  value={hSubject}
                  onChange={(e) => setHSubject(e.target.value)}
                  placeholder="Task title"
                />
                <input
                  required
                  value={hGoal}
                  onChange={(e) => setHGoal(e.target.value)}
                  placeholder="Goal"
                />
                <textarea
                  required
                  rows={4}
                  value={hState}
                  onChange={(e) => setHState(e.target.value)}
                  placeholder="What's done and what's next..."
                />
                <button type="submit" className="btn-primary">
                  Send Handoff
                </button>
              </form>
            </section>

            <section className="card">
              <h2>Recent Handoffs</h2>
              <div className="list">
                {handoffs.length === 0 && <p className="muted">No handoffs yet.</p>}
                {handoffs.map((h) => (
                  <div key={h.id} className="list-row">
                    <div>
                      <strong>{h.subject}</strong>
                      <div className="muted">
                        {h.from_ai} → {h.to_ai} · {h.goal}
                      </div>
                    </div>
                    <span className="badge">{h.status}</span>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}

        {tab === "undo" && (
          <section className="card">
            <div className="card-header">
              <h2>Recent Activity & 1-Click Undo</h2>
              <button className="btn-danger" onClick={() => handleUndo()}>
                Undo Last Change
              </button>
            </div>
            <div className="list">
              {snapshots.length === 0 && <p className="muted">No recent changes yet.</p>}
              {snapshots.map((s) => (
                <div key={s.id} className="list-row">
                  <div>
                    <strong>{s.actor}</strong> · <span className="badge">{s.action}</span>
                    <div className="muted">
                      {s.rel_path} · {new Date(s.timestamp).toLocaleString()}
                    </div>
                  </div>
                  <button className="btn-sm" onClick={() => handleUndo(s.id)}>
                    Undo
                  </button>
                </div>
              ))}
            </div>
          </section>
        )}

        {tab === "settings" && (
          <section className="card" style={{ maxWidth: 680 }}>
            <h2>MemoryLink Settings</h2>
            <p className="muted">No config files to edit — change how MemoryLink works right here.</p>
            <form onSubmit={handleSaveSettings} className="form">
              <label className="field-label">
                Automation Mode
                <select value={autonomy} onChange={(e) => setAutonomy(e.target.value)}>
                  <option value="autopilot">Autopilot (Auto-save & link with 1-click Undo)</option>
                  <option value="inbox">Inbox (Save drafts to _Inbox/ for review)</option>
                  <option value="strict">Strict (Ask permission before every write)</option>
                </select>
              </label>

              <label className="toggle-row">
                <input type="checkbox" checked={autoLink} onChange={(e) => setAutoLink(e.target.checked)} />
                <span>Automatically create Obsidian [[wikilinks]] between related notes</span>
              </label>

              <label className="toggle-row">
                <input
                  type="checkbox"
                  checked={secretGuard}
                  onChange={(e) => setSecretGuard(e.target.checked)}
                />
                <span>SecretGuard (Block API keys & passwords from being saved)</span>
              </label>

              <label className="field-label">
                AI Smart Summary Provider (Optional)
                <select value={llmProvider} onChange={(e) => setLlmProvider(e.target.value)}>
                  <option value="none">Offline / Local Only (Fast, Zero API Key)</option>
                  <option value="ollama">Local Ollama (Free, Private)</option>
                  <option value="openai">OpenAI Compatible API</option>
                </select>
              </label>

              {llmProvider !== "none" && (
                <div className="row">
                  <input
                    value={llmEndpoint}
                    onChange={(e) => setLlmEndpoint(e.target.value)}
                    placeholder="API Endpoint URL"
                  />
                  <input
                    value={llmModel}
                    onChange={(e) => setLlmModel(e.target.value)}
                    placeholder="Model name (e.g. llama3.2, gpt-4o-mini)"
                  />
                </div>
              )}

              <div className="health-box">
                <h3>🛡️ Per-AI Permission Firewall</h3>
                <p className="muted">Control which AI harnesses can read or write to this vault:</p>
                <div className="list">
                  {aiPermissions.map((rule) => (
                    <div key={rule.ai_name} className="list-row">
                      <strong>{rule.ai_name}</strong>
                      <div style={{ display: "flex", gap: 16 }}>
                        <label className="toggle-row" style={{ fontSize: 13 }}>
                          <input
                            type="checkbox"
                            checked={rule.can_read}
                            onChange={() => toggleAiPerm(rule.ai_name, "can_read")}
                          />
                          <span>Read</span>
                        </label>
                        <label className="toggle-row" style={{ fontSize: 13 }}>
                          <input
                            type="checkbox"
                            checked={rule.can_write}
                            onChange={() => toggleAiPerm(rule.ai_name, "can_write")}
                          />
                          <span>Write</span>
                        </label>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <button type="submit" className="btn-primary">
                Save Settings & Firewall
              </button>
            </form>
          </section>
        )}

        {tab === "help" && (
          <div className="two-col">
            <section className="card">
              <h2>📖 Quick User Manual (3 Simple Steps)</h2>
              <div className="list">
                <div className="list-row" style={{ flexDirection: "column", alignItems: "flex-start" }}>
                  <strong>Step 1 — Connect Your AI Harness (Once)</strong>
                  <p className="muted" style={{ margin: "4px 0 0" }}>
                    Go to <strong>🔌 Connect Your AIs</strong>, click <strong>Copy MCP Config</strong>, and
                    paste it into Claude, Antigravity, Cursor, ChatGPT, or Hermes. MemoryLink automatically
                    teaches the AI your trigger phrases on connect.
                  </p>
                </div>
                <div className="list-row" style={{ flexDirection: "column", alignItems: "flex-start" }}>
                  <strong>Step 2 — Say "Link In" to Start & "Link Out" When Done</strong>
                  <p className="muted" style={{ margin: "4px 0 0" }}>
                    You never need to type notes manually! Say <strong>"Link In"</strong> (or{" "}
                    <code>/link-in</code>) to load your context, and <strong>"Link Out"</strong> (or{" "}
                    <code>/link-out</code>) when you finish—MemoryLink automatically saves the session,
                    extracts reusable skills & knowledge, and links them with Obsidian{" "}
                    <code>[[wikilinks]]</code>.
                  </p>
                </div>
                <div className="list-row" style={{ flexDirection: "column", alignItems: "flex-start" }}>
                  <strong>Step 3 — View Your Growing Brain Anytime</strong>
                  <p className="muted" style={{ margin: "4px 0 0" }}>
                    Open <strong>🧠 My Brain</strong> here (or open your vault folder in <strong>Obsidian</strong>)
                    to explore your connected notes—or drop raw files into <code>00_Wiki_Raw/</code>.
                  </p>
                </div>
              </div>

              <h2 style={{ marginTop: 20 }}>⚡ Trigger Cheat Sheet (Say Inside Any AI)</h2>
              <div className="list">
                <div className="list-row">
                  <strong>"Link In"</strong>
                  <span className="muted">Load context & pending handoffs</span>
                </div>
                <div className="list-row">
                  <strong>"Link Out"</strong>
                  <span className="muted">Save session + learnings + Obsidian [[links]]</span>
                </div>
                <div className="list-row">
                  <strong>"Link This"</strong>
                  <span className="muted">Quickly save & auto-link one fact or idea</span>
                </div>
                <div className="list-row">
                  <strong>"Link to Claude / Gemini / Codex"</strong>
                  <span className="muted">Hand off your current task to another AI</span>
                </div>
                <div className="list-row">
                  <strong>"Unlink Last"</strong>
                  <span className="muted">1-click undo of the last MemoryLink save</span>
                </div>
              </div>
            </section>

            <section className="card">
              <h2>🗂️ What Each Folder Does</h2>
              <div className="list">
                <div className="list-row">
                  <div>
                    <strong>00_Wiki_Raw/</strong>
                    <div className="muted">Drop raw files here — MemoryLink auto-watches & organizes them live.</div>
                  </div>
                </div>
                <div className="list-row">
                  <div>
                    <strong>01_Agents/</strong>
                    <div className="muted">AI personas, roles, and system instructions.</div>
                  </div>
                </div>
                <div className="list-row">
                  <div>
                    <strong>02_Skills/</strong>
                    <div className="muted">Reusable workflows, SOPs, checklists, and playbooks.</div>
                  </div>
                </div>
                <div className="list-row">
                  <div>
                    <strong>03_Knowledges/</strong>
                    <div className="muted">Evergreen wiki notes, concepts, architecture, and decisions.</div>
                  </div>
                </div>
                <div className="list-row">
                  <div>
                    <strong>04_Memories/</strong>
                    <div className="muted">Session logs, preferences, and Cross-AI Handoffs.</div>
                  </div>
                </div>
                <div className="list-row">
                  <div>
                    <strong>🛡️ Safety & 1-Click Undo</strong>
                    <div className="muted">
                      SecretGuard blocks API keys/passwords automatically. Made a mistake? Go to{" "}
                      <strong>↩️ History & Undo</strong> to restore any file in 1 click.
                    </div>
                  </div>
                </div>
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
