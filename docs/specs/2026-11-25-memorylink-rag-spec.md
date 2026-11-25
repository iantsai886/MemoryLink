---
type: spec
status: active
owner: Antigravity Neon (Orchestrator)
ai_platform: Google Antigravity
agent_or_role: Antigravity Neon (Orchestrator)
session_or_task_id: neon-memorylink-rag-2026-11-25
written_at: '2026-11-25T15:46:00+08:00'
source: ANTIGRAVITY_TASK.md (2026-11-25 Neon brief — MemoryLink RAG)
confidence: high
product: MemoryLink
version_target: '0.2.0'
tags:
- MemoryLink
- RAG
- ONNX
- hybrid-search
- spec
---

# MemoryLink v0.2.0 — Local Hybrid RAG Specification & Vertical-Slice Tickets

Made by Antigravity Neon (Orchestrator).

## 1. Outcome Statement

When this work is complete, **MemoryLink** (`crates/ml-search`, wired into `ml-core`, `ml-mcp`, `ml-cli`, and `ml-server`) will provide **commercial-grade, 100% local hybrid RAG** combining Markdown chunking, local ONNX vector embeddings with on-disk caching, BM25 lexical scoring, backlink/PageRank graph authority, an optional additive wiki-layer prior, and reliable vault-relative path citations — while preserving MemoryLink's native vault layout (`00_Wiki_Raw/`, `01_Agents/`, `02_Skills/`, `03_Knowledges/`, `04_Memories/`, `05_Modules/`), `SecretGuard` protections, and zero-spend local-only operation.

## 2. Constraints & Non-Goals

- **Separate product:** MemoryLink remains a standalone commercial Rust product; do not merge with BrainLink or migrate customer vaults to Iango Brain folder names.
- **Zero cloud embedding APIs / zero spend:** All embeddings run locally via ONNX Runtime (`fastembed` / `ort`) using an open-weight model (`Xenova/all-MiniLM-L6-v2` quantized int8, 384 dims, Apache-2.0). No API keys or paid subscriptions.
- **Backwards compatibility:** Existing `SearchEngine::search` and `SearchEngine::context_packet` APIs remain valid and continue working with embeddings disabled.
- **SecretGuard enforcement:** Notes or chunks containing secrets detected by `ml_core::SecretGuard` must never be indexed, embedded, or cited.
- **Git discipline:** Local commits on branch `neon/memorylink-rag` only. No `git push`, no release publishing.

## 3. Business Rules

1. **Markdown Chunking (`S1`):**
   - Notes are split into chunks before embedding and chunk-level scoring.
   - Primary boundaries are Markdown ATX headings (`#` through `######`), ignoring headings inside fenced code blocks (` ``` ` or `~~~`).
   - Each chunk records its `note_id`, `rel_path`, `title`, `module`, `chunk_index`, `heading_path` (breadcrumb, e.g. `Architecture > Search`), `heading_anchor` (URL-safe slug), `text`, and deterministic `content_hash`.
   - Sections exceeding `max_chunk_chars` (default `1000` chars) are split on paragraph/line boundaries with `overlap_chars` (default `120` chars) overlap.
   - Chunks matching `SecretGuard::scan` are excluded from indexing and retrieval.

2. **Local ONNX Embeddings & Persistent Cache (`S2`):**
   - Implemented behind a clean `Embedder` trait in `crates/ml-search`.
   - Production implementation `OnnxEmbedder` runs local ONNX inference (`AllMiniLML6V2Q`, 384-dim, cosine-normalized) with model assets cached under `<vault>/.memorylink/models/` (or user-configured model cache directory).
   - Chunk embeddings are persisted to `<vault>/.memorylink/embeddings/index.json` keyed by `(model_id, rel_path, chunk_index, content_hash)` so unchanged chunks are never re-embedded.
   - `VaultConfig` gains an optional `[rag]` section (`enabled: bool`, `model: String`, `use_wiki_prior: bool`, `max_chunk_chars: usize`, `overlap_chars: usize`) with safe defaults so existing `config.toml` files load without breaking.
   - If embeddings are disabled or the local ONNX model is unavailable offline, search degrades gracefully to BM25 + graph (+ wiki prior) without failing.

3. **Hybrid Fusion: BM25 + Vector + Graph (`S3`):**
   - Lexical signal: chunk-level BM25 (with title, tags, aliases, and heading boosts), aggregated to note level by best-scoring chunk while keeping the winning chunk's heading and excerpt.
   - Semantic signal: cosine similarity between query vector and chunk vectors; note vector score is the maximum chunk cosine similarity above a noise floor (`min_vector_score = 0.25`).
   - Graph authority signal: `KnowledgeGraph` incoming backlinks (`ln_1p(backlinks)`) and normalized PageRank `hub_score`.
   - Fusion rule: weighted Reciprocal Rank Fusion (RRF, `k = 60.0`) over BM25 rank and Vector rank (`w_bm25 = 1.0`, `w_vec = 1.0`), plus bounded graph authority bonus and wiki-layer prior boost. Notes with `status == "superseded"` are penalized (`* 0.35`).
   - Abstention guard: queries with zero lexical match and no chunk exceeding the vector noise floor return empty results (supporting unanswerable/abstention queries cleanly).

4. **Wiki-Layer Prior & Path Citations (`S4`):**
   - **Addendum A compatibility (optional, additive):** If a vault contains `00 MAP.md` at the root and/or folder-level `00 INDEX.md` files, parse their Markdown link tables (`[Title](<path.md>)` / `[[Wikilink]]`). Matching query terms against MAP folder summaries and INDEX row titles/summaries produces a first-stage prior boost for the linked target notes (skipping `superseded` rows; following `superseded_by` pointers when present).
   - **Native MemoryLink wiki layer:** In native MemoryLink vaults without `00 MAP.md`, treat `00_MemoryLink_Home.md`, folder-level `README.md` / `00_INDEX.md`, and notes tagged `moc` or `index` as the wiki layer. Files inside `00_Wiki_Raw/` are explicitly excluded from the wiki layer.
   - Responses report `wiki_layer_present: bool`, `wiki_layer_kind: Option<String>`, and `retrieval_mode: String` (`"hybrid"` or `"bm25_graph"`).
   - **Citations:** Every `SearchHit` includes `rel_path`, optional `heading`, and formatted `citation` (`[rel_path]` or `[rel_path#Heading]`). Every `ContextPacket` includes `citations: Vec<String>` and a `formatted_context` block where every excerpt is explicitly attributed to its vault-relative path.

5. **Commercial Documentation & Benchmark Comparison (`S5`):**
   - `README.md` and `docs/RAG.md` document local ONNX setup, model choice, hybrid fusion, wiki-layer behavior, cache location, and citation format in clear commercial language.
   - Benchmark adapter runs `brain-bench-v1.json` (read-only against a Brain-only snapshot) and a native MemoryLink vault fixture, comparing **Search-Only** vs **Wiki-Layer + Search** with exact Top-1, Top-5, and Abstention scores.

## 4. Vertical-Slice Tickets

Each slice delivers data + search/API + tests together, following TDD (tests first, then implementation).

| Ticket | Scope | User-Visible Flow & Verification |
|---|---|---|
| **S1 — Markdown Chunking** | `crates/ml-search/src/chunker.rs` | Heading-aware chunking with code-fence safety, size cap, overlap, anchor slugs, and `SecretGuard` filtering. Unit tests written first. |
| **S2 — Local ONNX Embeddings & Cache** | `crates/ml-core/src/config.rs`, `crates/ml-search/src/embed.rs`, `crates/ml-search/Cargo.toml` | `Embedder` trait, `OnnxEmbedder` (`AllMiniLML6V2Q`), `VectorCache` in `.memorylink/embeddings/index.json`, `RagConfig` in `VaultConfig`. Unit tests with deterministic stub embedder + cache hit/invalidation tests + real ONNX smoke test. |
| **S3 — Hybrid BM25 + Vector + Graph Fusion** | `crates/ml-search/src/lib.rs` | Chunk-level BM25 + vector cosine + graph authority RRF fusion, embeddings-off fallback, superseded penalty, abstention guard. Unit tests for hybrid ranking, semantic-only recall, fallback, and abstention. |
| **S4 — Wiki-Layer Prior, Citations & Surfaces** | `crates/ml-search/src/wiki.rs`, `ml-mcp`, `ml-cli`, `ml-server`, `README.md`, `docs/RAG.md` | Addendum A (`00 MAP.md` / `00 INDEX.md`) and native MemoryLink MOC wiki prior; `citation`, `citations`, `formatted_context`, `wiki_layer_present` on `SearchHit`/`ContextPacket`; wired into MCP, CLI, and Studio API; commercial docs + E2E tests. |
| **S5 — Friday RSI Benchmark Comparison** | `crates/ml-search/examples/brain_bench.rs` | Reproducible runner comparing Search-Only vs Wiki-Layer + Search on `brain-bench-v1.json` (Brain-only read-only snapshot) and a native MemoryLink fixture; raw Top-1 / Top-5 / Abstention results recorded in the run report. |

## 5. Done Criteria

- [ ] Spec and tickets filed before implementation commits.
- [ ] TDD followed per slice; `cargo test --workspace` passes with all new tests green.
- [ ] Local ONNX embeddings work offline after model download, cached under `.memorylink/`, zero cloud calls.
- [ ] Hybrid BM25 + vector + graph fusion works; embeddings-off fallback preserves BM25 + graph.
- [ ] Wiki-layer prior works for both Addendum A and native MemoryLink vaults; degrades cleanly when absent.
- [ ] Vault-relative path citations are present and tested on `vault_search`, `context_packet`, CLI `search`, and Studio `/api/search`.
- [ ] Commercial docs (`README.md` + `docs/RAG.md`) updated.
- [ ] Search-only vs wiki+search comparison executed and recorded with real commands and raw scores.
- [ ] Final diff reviewed; local commits only on `neon/memorylink-rag`; run report filed in `Brain/Grok/Antigravity/`.
