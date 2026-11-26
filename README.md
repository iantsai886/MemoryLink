# MemoryLink

**One smart, modular, Obsidian-compatible Second Brain for every AI you use** (Claude, ChatGPT, Gemini, Antigravity, Hermes, Muse, Cursor, and more) — built in **Rust** for instant speed, tiny RAM footprint, and commercial-grade reliability.

## Architecture

```text
AI Clients (Claude, ChatGPT, Gemini, Antigravity, Hermes, Muse...)
                          │  ▲  (Universal MCP / CLI)
                          ▼  │
WIKI RAW ──────────► [ MemoryLink Core (Rust) ] ──────────► Obsidian-Ready Second Brain
                       • Auto-Classifier                     ├── 00_Wiki_Raw/
                       • Obsidian [[Auto-Linker]]            ├── 01_Agents/
                       • BM25 + Graph Search                 ├── 02_Skills/
                       • SecretGuard (PII/Keys)              ├── 03_Knowledges/
                       • 1-Click Undo Snapshots              ├── 04_Memories/
                       • 3 Autonomy Modes                    └── 05_Modules/ (Extensible)
```

## Workspace Crates

- `crates/ml-core` — Vault manager, modular configuration (`Autopilot` / `Inbox` / `Strict`), Markdown+YAML frontmatter parser, `SecretGuard`, and 1-click `SnapshotManager`.
- `crates/ml-graph` — Obsidian `[[wikilink]]` parser, safe `AutoLinker` (injects `[[links]]` + `## Related`), `KnowledgeGraph`, `VaultHealthReport`, and Mermaid exporter.
- `crates/ml-search` — Local hybrid RAG engine: heading-aware Markdown chunker, local ONNX embeddings (`all-MiniLM-L6-v2-q`) with disk cache, BM25 + vector + graph RRF fusion, optional wiki-layer prior, and cited `ContextPacket` builder.
- `crates/ml-ingest` — `SmartOrganizer`, pluggable `LlmEnricher` (OpenAI / Ollama / Gemini / Claude compatible with offline fallback), and real-time `WikiRawWatcher` (`notify`).
- `crates/ml-mcp` — Universal Model Context Protocol (JSON-RPC 2.0 over stdio) server (10 tools including Cross-AI Handoffs).
- `crates/ml-server` — Local HTTP REST API & static asset server powering MemoryLink Studio.
- `crates/ml-cli` — `memorylink` CLI binary (`init`, `note`, `ingest-raw`, `watch`, `search`, `graph`, `health`, `undo`, `handoff`, `handoffs`, `add-module`, `studio`, `mcp`).
- `apps/studio` — **MemoryLink Studio** (React + TypeScript + Vite + Tauri v2 native desktop app) with interactive Obsidian Knowledge Graph, Smart Capture, 1-Click Undo timeline, Cross-AI Handoff mailbox, and 1-click MCP config generator.

## Quickstart

```powershell
# Fetch and SHA-256-verify the pinned local ONNX model (one-time on a fresh clone)
cargo run -p ml-cli -- fetch-model

# Build & test all 7 Rust crates
cargo test --workspace

# Initialize a new Obsidian-ready Second Brain vault
cargo run -p ml-cli -- init ./demo-vault --name "My Second Brain"

# Smart-create notes (auto-classified & auto-linked!)
cargo run -p ml-cli -- note --vault ./demo-vault --title "Rust Core" --body "Fast local engine for MemoryLink."
cargo run -p ml-cli -- note --vault ./demo-vault --title "Release Workflow" --body "Step-by-step SOP to build Rust Core and ship installers."

# Watch 00_Wiki_Raw/ in real time for dropped files
cargo run -p ml-cli -- watch --vault ./demo-vault

# Send a Cross-AI Handoff (e.g., Gemini -> Claude)
cargo run -p ml-cli -- handoff --vault ./demo-vault --from Gemini --to Claude --subject "Review UI" --goal "Audit Studio" --state "Built v0.2"

# Launch MemoryLink Studio (Web UI + Local API at http://127.0.0.1:3456)
cargo run -p ml-cli -- studio --vault ./demo-vault

# Or run as a Native Tauri Desktop App
cd apps/studio && cargo tauri dev

# Start the Universal MCP Server for Claude / Gemini / Antigravity / Cursor / Hermes
cargo run -p ml-cli -- mcp --vault ./demo-vault

# Search with local hybrid RAG and vault-relative citations
cargo run -p ml-cli -- search "release workflow" --vault ./demo-vault --cited
```

## Local Hybrid RAG

MemoryLink runs **100% local hybrid RAG** with zero cloud embedding APIs:

- **Chunking:** Notes are split by Markdown headings (`#`–`######`) with code-fence safety, configurable size caps, and `SecretGuard` filtering.
- **Local ONNX Embeddings:** Uses `all-MiniLM-L6-v2-q` (384-dim quantized int8) via ONNX Runtime, cached locally under `<vault>/.memorylink/models/` and `<vault>/.memorylink/embeddings/index.json`.
- **Hybrid Fusion:** Blends chunk-level BM25, vector cosine similarity (RRF), backlink/PageRank graph authority, and an optional wiki-layer prior (`00_MemoryLink_Home.md` / MOC notes, or `00 MAP.md` / `00 INDEX.md` when present). Turning embeddings off (`--no-embeddings` or `[rag] enabled = false`) cleanly falls back to BM25 + graph.
- **Reliable Citations:** Every `vault_search` hit, `context_packet` excerpt, and `--cited` CLI result includes its vault-relative path (e.g. `[02_Skills/Release Workflow.md#Verification]`).

See [docs/RAG.md](docs/RAG.md) for full configuration, model options, and architecture details.
