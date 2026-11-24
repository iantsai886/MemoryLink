import React, { useEffect, useMemo, useState } from "react";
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
import {
  IconGraph,
  IconHandoff,
  IconHelp,
  IconPlug,
  IconSearch,
  IconSettings,
  IconShield,
  IconSpark,
  IconUndo,
} from "./Icons";

type Tab = "brain" | "connect" | "add" | "handoffs" | "undo" | "settings" | "help";

export default function App() {
  const [tab, setTab] = useState<Tab>("brain");
  const [vaults, setVaults] = useState<VaultSummary[]>([]);
  const [harnesses, setHarnesses] = useState<HarnessStatus[]>([]);
  const [guide, setGuide] = useState<GuideData | null>(null);
  const [graphData, setGraphData] = useState<GraphResponse | null>(null);
  const [snapshots, setSnapshots] = useState<SnapshotRecord[]>([]);
  const [handoffs, setHandoffs] = useState<HandoffMessage[]>([]);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [noteDetail, setNoteDetail] = useState<NoteDetail | null>(null);
  const [filterModule, setFilterModule] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  // Modals: New Vault, Command Palette (Ctrl+K), Supersede Decision
  const [showNewVault, setShowNewVault] = useState(false);
  const [newVaultName, setNewVaultName] = useState("");
  const [newVaultScope, setNewVaultScope] = useState("personal");
  const [newVaultFolder, setNewVaultFolder] = useState("");

  const [cmdOpen, setCmdOpen] = useState(false);
  const [cmdQuery, setCmdQuery] = useState("");

  const [supersedeOpen, setSupersedeOpen] = useState(false);
  const [supTitle, setSupTitle] = useState("");
  const [supBody, setSupBody] = useState("");

  // Export AI Rules preview
  const [exportFormat, setExportFormat] = useState<"claude" | "cursor" | "gemini" | "agents">("claude");
  const [exportedText, setExportedText] = useState<string | null>(null);
  const [exportedFilename, setExportedFilename] = useState("CLAUDE.md");

  // Quick Note form
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [moduleHint, setModuleHint] = useState("");
  const [tags, setTags] = useState("");
  const [clipUrlInput, setClipUrlInput] = useState("");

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
    setTimeout(() => setToast(null), 3800);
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

  // Global Ctrl+K / Cmd+K Command Palette shortcut
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((o) => !o);
        setCmdQuery("");
      } else if (e.key === "Escape") {
        setCmdOpen(false);
        setShowNewVault(false);
        setSupersedeOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const openNoteByTitle = async (targetTitle: string) => {
    const match = graphData?.graph.nodes.find(
      (n) => n.title.toLowerCase() === targetTitle.trim().toLowerCase()
    );
    if (!match) {
      notify(`Note '[[${targetTitle}]]' does not exist yet.`);
      return;
    }
    setTab("brain");
    await handleSelectNode(match);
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
      notify(`Created & opened vault '${res.name}'`);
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
      notify("Switched active vault");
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
    const targets = harnesses.filter(
      (h) => h.installed && !h.connected && h.transport !== "http-mcp"
    );
    if (targets.length === 0) {
      notify("All detected local AI harnesses are already connected!");
      return;
    }
    for (const h of targets) {
      await api.installHarness(h.id);
    }
    notify(`Connected ${targets.length} AI harness(es)!`);
    await refreshAll();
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
      notify(`Saved to ${res.chosen_module} — auto-linked ${res.auto_linked_notes.length} note(s)`);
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
    try {
      for (const file of Array.from(files)) {
        const ext = file.name.split(".").pop()?.toLowerCase() || "";
        const isBinary = ["pdf", "docx", "pptx", "xlsx"].includes(ext);
        if (isBinary) {
          const b64 = await new Promise<string>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => {
              const res = String(reader.result || "");
              resolve(res.includes(",") ? res.split(",")[1] : res);
            };
            reader.onerror = () => reject(new Error("Failed to read file"));
            reader.readAsDataURL(file);
          });
          await api.uploadRaw(file.name, "", b64);
        } else {
          const text = await file.text();
          await api.uploadRaw(file.name, text);
        }
        count++;
      }
      notify(`Extracted, organized & linked ${count} file(s)!`);
      await refreshAll();
    } catch (err) {
      notify(`Upload failed: ${(err as Error).message}`);
    }
  };

  const handleClipUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!clipUrlInput.trim()) return;
    try {
      const res = await api.clipUrl(clipUrlInput.trim());
      notify(`Clipped '${res.title}' -> ${res.chosen_module} (${res.auto_linked_notes.length} links)!`);
      setClipUrlInput("");
      await refreshAll();
    } catch (err) {
      notify(`Clip failed: ${(err as Error).message}`);
    }
  };

  const handleImportChatFile = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    try {
      const text = await files[0].text();
      const res = await api.importChats(text, 50);
      notify(`Imported ${res.imported_count} chats from ${res.detected_format}`);
      await refreshAll();
    } catch (err) {
      notify(`Import failed: ${(err as Error).message}`);
    }
  };

  const handleHealBrain = async () => {
    try {
      const res = await api.healBrain();
      notify(`Brain Gardener healed ${res.notes_updated} note(s) and added ${res.total_new_links} [[links]]`);
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleExportRules = async (fmt: "claude" | "cursor" | "gemini" | "agents") => {
    setExportFormat(fmt);
    try {
      const res = await api.exportRules(fmt);
      setExportedText(res.content);
      setExportedFilename(res.filename);
      await navigator.clipboard.writeText(res.content);
      notify(`Generated & copied ${res.filename} (${res.notes_included} top hub notes)!`);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleSupersede = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!noteDetail) return;
    try {
      const res = await api.supersedeNote({
        old_rel_path: noteDetail.rel_path,
        new_title: supTitle.trim(),
        new_body: supBody.trim(),
        actor: "MemoryLink Studio",
      });
      setSupersedeOpen(false);
      setSupTitle("");
      setSupBody("");
      notify(res.message);
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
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
      notify("Settings & AI Firewall saved");
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleUndo = async (snapshotId?: string) => {
    try {
      const res = await api.undo(snapshotId);
      notify(`Undid ${res.undone.action} on ${res.undone.rel_path}`);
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
      notify(`Handoff sent to ${msg.to_ai}`);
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
      notify(`Created module '${mName}'`);
      setMName("");
      setMDesc("");
      setMKeywords("");
      await refreshAll();
    } catch (err) {
      notify((err as Error).message);
    }
  };

  // Render Markdown body with interactive clickable [[Wikilinks]]
  const renderInteractiveBody = (text: string) => {
    const parts = text.split(/(\[\[[^\[\]]+\]\])/g);
    return parts.map((part, idx) => {
      const m = part.match(/^\[\[([^\[\]]+)\]\]$/);
      if (m) {
        const inner = m[1];
        const target = inner.split("|")[0].split("#")[0].trim();
        const label = inner.includes("|") ? inner.split("|")[1] : target;
        return (
          <button key={idx} className="wikilink-pill" onClick={() => openNoteByTitle(target)}>
            [[{label}]]
          </button>
        );
      }
      return <React.Fragment key={idx}>{part}</React.Fragment>;
    });
  };

  const connectedAiCount = harnesses.filter((h) => h.connected).length;
  const topHub = useMemo(() => {
    if (!graphData?.graph.nodes.length) return null;
    return [...graphData.graph.nodes].sort((a, b) => (b.hub_score || 0) - (a.hub_score || 0))[0];
  }, [graphData]);

  const cmdMatches = useMemo(() => {
    const q = cmdQuery.trim().toLowerCase();
    const nodes = graphData?.graph.nodes || [];
    if (!q) return nodes.slice(0, 8);
    return nodes
      .filter(
        (n) =>
          n.title.toLowerCase().includes(q) ||
          n.module.toLowerCase().includes(q) ||
          n.tags.some((t) => t.toLowerCase().includes(q))
      )
      .slice(0, 10);
  }, [cmdQuery, graphData]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">M</div>
          <div>
            <h1>MemoryLink</h1>
            <span>Universal AI Second Brain</span>
          </div>
        </div>

        <div className="vault-card">
          <div className="vault-card-top">
            <span className="eyebrow">ACTIVE VAULT</span>
            <button className="link-btn" onClick={() => setShowNewVault(true)}>
              + New
            </button>
          </div>
          <select
            className="vault-select"
            value={guide?.vault_path || ""}
            onChange={(e) => handleSwitchVault(e.target.value)}
          >
            {vaults.map((v) => (
              <option key={v.path} value={v.path}>
                {v.name} ({v.scope})
              </option>
            ))}
          </select>
        </div>

        <nav className="nav">
          <button className={tab === "brain" ? "active" : ""} onClick={() => setTab("brain")}>
            <IconGraph /> Knowledge Graph
          </button>
          <button className={tab === "connect" ? "active" : ""} onClick={() => setTab("connect")}>
            <IconPlug /> AI Harnesses
            <span className="nav-pill">{connectedAiCount}</span>
          </button>
          <button className={tab === "add" ? "active" : ""} onClick={() => setTab("add")}>
            <IconSpark /> Capture & Import
          </button>
          <button className={tab === "handoffs" ? "active" : ""} onClick={() => setTab("handoffs")}>
            <IconHandoff /> Handoffs
            {handoffs.length > 0 && <span className="nav-pill">{handoffs.length}</span>}
          </button>
          <button className={tab === "undo" ? "active" : ""} onClick={() => setTab("undo")}>
            <IconUndo /> Activity & Undo
          </button>
          <button className={tab === "settings" ? "active" : ""} onClick={() => setTab("settings")}>
            <IconSettings /> Settings & Firewall
          </button>
          <button className={tab === "help" ? "active" : ""} onClick={() => setTab("help")}>
            <IconHelp /> Help & Guide
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="status-row">
            <span className="status-dot" />
            <span>Engine Online · Watcher Live</span>
          </div>
          <div className="status-sub">
            <IconShield size={13} />
            <span>
              {guide?.autonomy || "autopilot"} · SecretGuard {guide?.secret_guard ? "ON" : "OFF"}
            </span>
          </div>
        </div>
      </aside>

      <div className="workspace">
        <header className="topbar">
          <div className="topbar-left">
            <span className="crumb-vault">{guide?.vault_name || "MemoryLink"}</span>
            <span className="crumb-sep">/</span>
            <span className="crumb-tab">
              {tab === "brain" && "Knowledge Graph"}
              {tab === "connect" && "AI Harnesses & Rules Export"}
              {tab === "add" && "Capture & Chat Importer"}
              {tab === "handoffs" && "Cross-AI Handoffs"}
              {tab === "undo" && "Activity & Time-Travel Undo"}
              {tab === "settings" && "Settings & Permission Firewall"}
              {tab === "help" && "Help & Trigger Cheat Sheet"}
            </span>
          </div>

          <div className="topbar-right">
            <button className="cmd-trigger" onClick={() => setCmdOpen(true)}>
              <IconSearch size={14} />
              <span>Search brain or jump...</span>
              <kbd>Ctrl K</kbd>
            </button>
            <button className="btn-secondary" onClick={handleHealBrain}>
              Auto-Heal Graph
            </button>
          </div>
        </header>

        <main className="main">
          {toast && <div className="toast">{toast}</div>}
          {error && <div className="error-banner">Engine disconnected: {error}</div>}

          {tab === "brain" && (
            <>
              <div className="kpi-grid">
                <div className="kpi-card">
                  <span className="eyebrow">TOTAL NOTES</span>
                  <strong>{guide?.total_notes ?? 0}</strong>
                  <span className="kpi-sub">Obsidian-native Markdown</span>
                </div>
                <div className="kpi-card">
                  <span className="eyebrow">GRAPH CONNECTIONS</span>
                  <strong>{graphData?.health.total_links ?? 0}</strong>
                  <span className="kpi-sub">
                    {graphData?.health.orphan_notes.length ?? 0} unlinked orphan(s)
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="eyebrow">TOP HUB CONCEPT</span>
                  <strong className="kpi-truncate">{topHub ? topHub.title : "—"}</strong>
                  <span className="kpi-sub">
                    {topHub ? `PageRank Score ${topHub.hub_score}` : "Add notes to build hubs"}
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="eyebrow">CONNECTED AIS</span>
                  <strong>{connectedAiCount}</strong>
                  <span className="kpi-sub">Say "MemoryLink In / Out"</span>
                </div>
              </div>

              <div className="panel-grid">
                <section className="card">
                  <div className="card-header">
                    <h2>Interactive Knowledge Graph</h2>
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
                          onClick={() => setFilterModule(m.id === filterModule ? null : m.id)}
                        >
                          <span className="dot" style={{ background: moduleColor(m.id) }} />
                          {m.name}
                        </button>
                      ))}
                    </div>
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
                </section>

                <section className="card inspector">
                  <div className="card-header">
                    <h2>Note Inspector</h2>
                    {noteDetail && (
                      <button
                        className="btn-ghost"
                        onClick={() => {
                          setSupTitle(`${noteDetail.frontmatter.title} (Updated)`);
                          setSupBody("");
                          setSupersedeOpen(true);
                        }}
                      >
                        Supersede
                      </button>
                    )}
                  </div>

                  {noteDetail ? (
                    <>
                      <div className="meta-row">
                        <span
                          className="module-tag"
                          style={{
                            color: moduleColor(noteDetail.frontmatter.module),
                            borderColor: `${moduleColor(noteDetail.frontmatter.module)}44`,
                          }}
                        >
                          {noteDetail.frontmatter.module}
                        </span>
                        {noteDetail.frontmatter.status === "superseded" && (
                          <span className="status-superseded">Superseded</span>
                        )}
                        <span className="muted">{noteDetail.rel_path}</span>
                      </div>
                      <h3 className="note-title">{noteDetail.frontmatter.title}</h3>
                      {noteDetail.frontmatter.made_by && (
                        <p className="muted" style={{ marginTop: 0 }}>
                          Author: {noteDetail.frontmatter.made_by}
                        </p>
                      )}
                      <div className="note-body">{renderInteractiveBody(noteDetail.body)}</div>
                    </>
                  ) : (
                    <div className="empty-state">
                      <p>Select any node in the graph or press <kbd>Ctrl K</kbd> to inspect a note.</p>
                      <p className="muted">
                        Clickable <code>[[wikilinks]]</code> inside notes let you jump across your Second Brain
                        like Obsidian.
                      </p>
                    </div>
                  )}
                </section>
              </div>
            </>
          )}

          {tab === "connect" && (
            <div className="two-col">
              <section className="card">
                <div className="card-header">
                  <h2>Detected AI Harnesses</h2>
                  <button className="btn-primary" onClick={handleInstallAllDetected}>
                    Connect All Detected
                  </button>
                </div>
                <p className="muted">
                  Auto-detects installed AI apps on Windows, macOS, and Linux. Existing configs are backed up
                  safely before connecting.
                </p>
                <div className="list">
                  {harnesses.map((h) => (
                    <div key={h.id} className="list-row">
                      <div>
                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <strong>{h.name}</strong>
                          <span
                            className={`pill ${
                              h.connected ? "pill-green" : h.installed ? "pill-blue" : "pill-muted"
                            }`}
                          >
                            {h.connected ? "Connected" : h.installed ? "Detected" : "Not Found"}
                          </span>
                        </div>
                        <div className="muted mono-xs">{h.config_path}</div>
                      </div>
                      <button
                        className={h.connected ? "btn-secondary btn-sm" : "btn-primary btn-sm"}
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
                          ? "Copy URL"
                          : h.connected
                          ? "Reconnect"
                          : "Connect"}
                      </button>
                    </div>
                  ))}
                </div>
              </section>

              <div className="stack">
                <section className="card">
                  <h2>1-Click Export AI Rules</h2>
                  <p className="muted">
                    Compile your top PageRank hub notes, agents, and skills into a portable rules file for any
                    coding repo:
                  </p>
                  <div className="chip-row" style={{ marginBottom: 12 }}>
                    <button
                      className={exportFormat === "claude" ? "btn-primary btn-sm" : "btn-secondary btn-sm"}
                      onClick={() => handleExportRules("claude")}
                    >
                      CLAUDE.md
                    </button>
                    <button
                      className={exportFormat === "cursor" ? "btn-primary btn-sm" : "btn-secondary btn-sm"}
                      onClick={() => handleExportRules("cursor")}
                    >
                      .cursorrules
                    </button>
                    <button
                      className={exportFormat === "gemini" ? "btn-primary btn-sm" : "btn-secondary btn-sm"}
                      onClick={() => handleExportRules("gemini")}
                    >
                      GEMINI.md
                    </button>
                    <button
                      className={exportFormat === "agents" ? "btn-primary btn-sm" : "btn-secondary btn-sm"}
                      onClick={() => handleExportRules("agents")}
                    >
                      AGENTS.md
                    </button>
                  </div>
                  {exportedText && (
                    <>
                      <div className="muted" style={{ marginBottom: 6 }}>
                        Copied <strong>{exportedFilename}</strong> to clipboard:
                      </div>
                      <pre className="code-block">{exportedText}</pre>
                    </>
                  )}
                </section>

                <section className="card">
                  <h2>Add Custom Module</h2>
                  <form onSubmit={handleAddModule} className="form">
                    <input
                      required
                      placeholder="Module Name (e.g. Projects, CRM, Research)"
                      value={mName}
                      onChange={(e) => setMName(e.target.value)}
                    />
                    <input
                      required
                      placeholder="Description"
                      value={mDesc}
                      onChange={(e) => setMDesc(e.target.value)}
                    />
                    <input
                      placeholder="Auto-classify keywords (comma-separated)"
                      value={mKeywords}
                      onChange={(e) => setMKeywords(e.target.value)}
                    />
                    <button type="submit" className="btn-secondary">
                      Create Module
                    </button>
                  </form>
                </section>
              </div>
            </div>
          )}

          {tab === "add" && (
            <div className="two-col">
              <section className="card">
                <h2>Quick Capture (Auto-Organized)</h2>
                <p className="muted">
                  Notes are automatically routed to the right module and linked with Obsidian{" "}
                  <code>[[wikilinks]]</code>.
                </p>
                <form onSubmit={handleCreateNote} className="form">
                  <input
                    required
                    placeholder="Title"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                  />
                  <select value={moduleHint} onChange={(e) => setModuleHint(e.target.value)}>
                    <option value="">Auto-Classify Module</option>
                    {guide?.modules.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} ({m.folder})
                      </option>
                    ))}
                  </select>
                  <input
                    placeholder="Tags (comma-separated)"
                    value={tags}
                    onChange={(e) => setTags(e.target.value)}
                  />
                  <textarea
                    required
                    rows={7}
                    placeholder="Write Markdown content..."
                    value={body}
                    onChange={(e) => setBody(e.target.value)}
                  />
                  <button type="submit" className="btn-primary">
                    Save & Auto-Link
                  </button>
                </form>
              </section>

              <div className="stack">
                <section className="card">
                  <h2>Import ChatGPT / Claude History</h2>
                  <p className="muted">
                    Upload your <code>conversations.json</code> export to convert past AI chats into an
                    interlinked Second Brain.
                  </p>
                  <label className="dropzone">
                    <input
                      type="file"
                      accept=".json"
                      style={{ display: "none" }}
                      onChange={(e) => handleImportChatFile(e.target.files)}
                    />
                    <strong>Select conversations.json</strong>
                    <span className="muted">Supports ChatGPT & Claude exports</span>
                  </label>
                </section>

                <section className="card">
                  <h2>Drop Any File into WIKI RAW</h2>
                  <p className="muted">
                    Supports <strong>PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), CSV, HTML, JSON, MD, TXT</strong>.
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
                      accept=".pdf,.docx,.pptx,.xlsx,.csv,.tsv,.html,.htm,.json,.md,.txt"
                      style={{ display: "none" }}
                      onChange={(e) => handleFiles(e.target.files)}
                    />
                    <strong>Drop PDF, Office, CSV, HTML, or MD files here</strong>
                    <span className="muted">Pure-Rust local extraction · Auto-classified & linked live</span>
                  </label>
                </section>

                <section className="card">
                  <h2>Web Article Clipper</h2>
                  <p className="muted">Paste any URL to extract clean Markdown and Obsidian-link it into your brain:</p>
                  <form onSubmit={handleClipUrl} className="row" style={{ gridTemplateColumns: "1fr auto" }}>
                    <input
                      required
                      type="url"
                      placeholder="https://example.com/article"
                      value={clipUrlInput}
                      onChange={(e) => setClipUrlInput(e.target.value)}
                    />
                    <button type="submit" className="btn-primary">
                      Clip URL
                    </button>
                  </form>
                </section>
              </div>
            </div>
          )}

          {tab === "handoffs" && (
            <div className="two-col">
              <section className="card">
                <h2>Send Cross-AI Handoff</h2>
                <form onSubmit={handleSendHandoff} className="form">
                  <div className="row">
                    <input value={hFrom} onChange={(e) => setHFrom(e.target.value)} placeholder="From AI" />
                    <input value={hTo} onChange={(e) => setHTo(e.target.value)} placeholder="To AI" />
                  </div>
                  <input
                    required
                    value={hSubject}
                    onChange={(e) => setHSubject(e.target.value)}
                    placeholder="Subject"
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
                    placeholder="Current state & next steps..."
                  />
                  <button type="submit" className="btn-primary">
                    Send Handoff
                  </button>
                </form>
              </section>

              <section className="card">
                <h2>Handoff Mailbox</h2>
                <div className="list">
                  {handoffs.length === 0 && <p className="muted">No cross-AI handoffs yet.</p>}
                  {handoffs.map((h) => (
                    <div key={h.id} className="list-row">
                      <div>
                        <strong>{h.subject}</strong>
                        <div className="muted">
                          {h.from_ai} → {h.to_ai} · {h.goal}
                        </div>
                      </div>
                      <span className="pill pill-blue">{h.status}</span>
                    </div>
                  ))}
                </div>
              </section>
            </div>
          )}

          {tab === "undo" && (
            <section className="card">
              <div className="card-header">
                <h2>Activity Timeline & 1-Click Undo</h2>
                <button className="btn-danger" onClick={() => handleUndo()}>
                  Undo Last Change
                </button>
              </div>
              <div className="list">
                {snapshots.length === 0 && <p className="muted">No snapshots recorded yet.</p>}
                {snapshots.map((s) => (
                  <div key={s.id} className="list-row">
                    <div>
                      <strong>{s.actor}</strong> <span className="pill pill-muted">{s.action}</span>
                      <div className="muted mono-xs">
                        {s.rel_path} · {new Date(s.timestamp).toLocaleString()}
                      </div>
                    </div>
                    <button className="btn-secondary btn-sm" onClick={() => handleUndo(s.id)}>
                      Restore
                    </button>
                  </div>
                ))}
              </div>
            </section>
          )}

          {tab === "settings" && (
            <div className="two-col">
              <section className="card">
                <h2>Vault Engine Settings</h2>
                <form onSubmit={handleSaveSettings} className="form">
                  <label className="field-label">
                    Automation Mode
                    <select value={autonomy} onChange={(e) => setAutonomy(e.target.value)}>
                      <option value="autopilot">Autopilot (Auto-save & link + 1-Click Undo)</option>
                      <option value="inbox">Inbox (Stage drafts in _Inbox/ for review)</option>
                      <option value="strict">Strict (Require explicit approval per write)</option>
                    </select>
                  </label>

                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={autoLink}
                      onChange={(e) => setAutoLink(e.target.checked)}
                    />
                    <span>Automatic Obsidian [[wikilinking]]</span>
                  </label>

                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={secretGuard}
                      onChange={(e) => setSecretGuard(e.target.checked)}
                    />
                    <span>SecretGuard (Block API keys & tokens)</span>
                  </label>

                  <label className="field-label">
                    Optional AI Summary Provider
                    <select value={llmProvider} onChange={(e) => setLlmProvider(e.target.value)}>
                      <option value="none">Offline / Local Only</option>
                      <option value="ollama">Local Ollama</option>
                      <option value="openai">OpenAI Compatible API</option>
                    </select>
                  </label>

                  {llmProvider !== "none" && (
                    <div className="row">
                      <input
                        value={llmEndpoint}
                        onChange={(e) => setLlmEndpoint(e.target.value)}
                        placeholder="Endpoint URL"
                      />
                      <input
                        value={llmModel}
                        onChange={(e) => setLlmModel(e.target.value)}
                        placeholder="Model"
                      />
                    </div>
                  )}

                  <button type="submit" className="btn-primary">
                    Save Settings & Firewall
                  </button>
                </form>
              </section>

              <section className="card">
                <h2>Per-AI Permission Firewall</h2>
                <p className="muted">Control read and write access for each AI harness on this vault:</p>
                <div className="list">
                  {aiPermissions.map((rule) => (
                    <div key={rule.ai_name} className="list-row">
                      <strong>{rule.ai_name}</strong>
                      <div style={{ display: "flex", gap: 18 }}>
                        <label className="toggle-row">
                          <input
                            type="checkbox"
                            checked={rule.can_read}
                            onChange={() => toggleAiPerm(rule.ai_name, "can_read")}
                          />
                          <span>Read</span>
                        </label>
                        <label className="toggle-row">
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
              </section>
            </div>
          )}

          {tab === "help" && (
            <div className="two-col">
              <section className="card">
                <h2>Trigger Cheat Sheet (Say Inside Any AI)</h2>
                <div className="list">
                  <div className="list-row">
                    <strong>"MemoryLink In"</strong>
                    <span className="muted">Load context, top hubs & pending handoffs</span>
                  </div>
                  <div className="list-row">
                    <strong>"MemoryLink Out"</strong>
                    <span className="muted">Save session + learnings + Obsidian [[links]]</span>
                  </div>
                  <div className="list-row">
                    <strong>"MemoryLink Save"</strong>
                    <span className="muted">Quickly save & auto-link one fact or idea</span>
                  </div>
                  <div className="list-row">
                    <strong>"MemoryLink Handoff to Claude / Gemini / Codex"</strong>
                    <span className="muted">Hand off your current task to another AI</span>
                  </div>
                  <div className="list-row">
                    <strong>"MemoryLink Undo"</strong>
                    <span className="muted">1-click undo of the last MemoryLink save</span>
                  </div>
                </div>
              </section>

              <section className="card">
                <h2>Modular Second Brain Structure</h2>
                <div className="list">
                  <div className="list-row">
                    <strong>00_Wiki_Raw/</strong>
                    <span className="muted">Auto-watched raw intake folder</span>
                  </div>
                  <div className="list-row">
                    <strong>01_Agents/</strong>
                    <span className="muted">AI roles, personas & handoff rules</span>
                  </div>
                  <div className="list-row">
                    <strong>02_Skills/</strong>
                    <span className="muted">Reusable workflows, SOPs & playbooks</span>
                  </div>
                  <div className="list-row">
                    <strong>03_Knowledges/</strong>
                    <span className="muted">Evergreen wiki notes, concepts & decisions</span>
                  </div>
                  <div className="list-row">
                    <strong>04_Memories/</strong>
                    <span className="muted">Sessions, preferences & Cross-AI Handoffs</span>
                  </div>
                </div>
              </section>
            </div>
          )}
        </main>
      </div>

      {/* Global Ctrl+K Command Palette */}
      {cmdOpen && (
        <div className="modal-backdrop" onClick={() => setCmdOpen(false)}>
          <div className="cmd-palette" onClick={(e) => e.stopPropagation()}>
            <div className="cmd-input-row">
              <IconSearch size={16} />
              <input
                autoFocus
                placeholder="Search notes, modules, or tags..."
                value={cmdQuery}
                onChange={(e) => setCmdQuery(e.target.value)}
              />
              <kbd>ESC</kbd>
            </div>
            <div className="cmd-list">
              {cmdMatches.map((n) => (
                <button
                  key={n.id}
                  className="cmd-item"
                  onClick={() => {
                    setCmdOpen(false);
                    setTab("brain");
                    handleSelectNode(n);
                  }}
                >
                  <div>
                    <strong>{n.title}</strong>
                    <span className="muted mono-xs" style={{ marginLeft: 8 }}>
                      {n.rel_path}
                    </span>
                  </div>
                  <span className="pill pill-muted">Hub {n.hub_score}</span>
                </button>
              ))}
              {cmdMatches.length === 0 && (
                <div className="muted" style={{ padding: 16 }}>
                  No matching notes found.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* New Vault Modal */}
      {showNewVault && (
        <div className="modal-backdrop" onClick={() => setShowNewVault(false)}>
          <div className="card modal-card" onClick={(e) => e.stopPropagation()}>
            <h2>Create New Second Brain Vault</h2>
            <form onSubmit={handleCreateVault} className="form">
              <input
                required
                autoFocus
                placeholder="Vault Name (e.g. Ian Personal, Acme Studio)"
                value={newVaultName}
                onChange={(e) => setNewVaultName(e.target.value)}
              />
              <select value={newVaultScope} onChange={(e) => setNewVaultScope(e.target.value)}>
                <option value="personal">Scope: Personal</option>
                <option value="organisation">Scope: Organisation</option>
                <option value="client">Scope: Client</option>
              </select>
              <input
                placeholder="Optional custom folder path"
                value={newVaultFolder}
                onChange={(e) => setNewVaultFolder(e.target.value)}
              />
              <div className="row">
                <button type="button" className="btn-secondary" onClick={() => setShowNewVault(false)}>
                  Cancel
                </button>
                <button type="submit" className="btn-primary">
                  Create Vault
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Temporal Supersede Modal */}
      {supersedeOpen && noteDetail && (
        <div className="modal-backdrop" onClick={() => setSupersedeOpen(false)}>
          <div className="card modal-card" onClick={(e) => e.stopPropagation()}>
            <h2>Supersede "{noteDetail.frontmatter.title}"</h2>
            <p className="muted">
              Creates a fresh updated note and marks the old one <code>superseded</code> so AIs always
              prioritize the latest truth.
            </p>
            <form onSubmit={handleSupersede} className="form">
              <input
                required
                autoFocus
                placeholder="New Note Title"
                value={supTitle}
                onChange={(e) => setSupTitle(e.target.value)}
              />
              <textarea
                required
                rows={5}
                placeholder="Updated decision or knowledge..."
                value={supBody}
                onChange={(e) => setSupBody(e.target.value)}
              />
              <div className="row">
                <button type="button" className="btn-secondary" onClick={() => setSupersedeOpen(false)}>
                  Cancel
                </button>
                <button type="submit" className="btn-primary">
                  Supersede & Link
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
