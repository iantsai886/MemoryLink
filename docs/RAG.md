# MemoryLink Local Hybrid RAG

MemoryLink includes a **100% local, zero-cloud Hybrid RAG engine** (`crates/ml-search`) that combines Markdown chunking, pinned local ONNX embeddings with SHA-256 verification, BM25 lexical ranking, knowledge-graph authority, an optional wiki-layer prior, and reliable vault-relative path citations.

No note content is ever sent to a cloud embedding API.

## How Retrieval Works

1. **Heading-Aware Markdown Chunking**
   - Notes are split by Markdown headings (`#`–`######`) while ignoring headings inside fenced code blocks (` ``` ` / `~~~`).
   - Each chunk preserves its vault-relative path (`rel_path`), heading breadcrumb (e.g. `Architecture > Search Engine`), and anchor slug.
   - Sections longer than `max_chunk_chars` (default `1000` characters) are split on line/word boundaries with `overlap_chars` (default `120`) overlap.
   - A default `max_chunks_per_note = 24` cap prevents multi-hundred-kilobyte auto-generated logs or dump files from dominating CPU embedding time.
   - **SecretGuard & raw-inbox protection:** Notes inside `00_Wiki_Raw/` and notes/chunks matching `SecretGuard` credential patterns are excluded before chunking, vector caching, scoring, or citation.

2. **Pinned Local ONNX Embeddings, All-5-File SHA-256 Verification & Fail-Closed Offline Mode**
   - Supported pinned model: **`all-MiniLM-L6-v2-q`** (`Xenova/all-MiniLM-L6-v2`, quantized int8, 384 dimensions, Apache-2.0), pinned to immutable Hugging Face revision **`751bff37182d3f1213fa05d7196b954e230abad9`**. Unpinned non-default model names are rejected (fail closed).
   - On every load (and download), MemoryLink verifies the SHA-256 digest of **all 5 snapshot files** before initializing ONNX Runtime:
     - `onnx/model_quantized.onnx`: `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1`
     - `tokenizer.json`: `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0`
     - `config.json`: `7135149f7cffa1a573466c6e4d8423ed73b62fd2332c575bf738a0d033f70df7`
     - `special_tokens_map.json`: `b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3`
     - `tokenizer_config.json`: `9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3`
   - **Fail-closed integrity & sanitized errors:** `SearchEngine::search_vault` propagates SHA-256, unpinned-model, and offline missing-model errors directly (`Err`) using short client-facing error codes (`MODEL_INTEGRITY_ERROR`, `MODEL_UNPINNED_ERROR`, `MODEL_OFFLINE_MISSING`, `MODEL_LOAD_ERROR`) without exposing absolute filesystem paths or raw hashes to CLI/MCP/HTTP clients (detailed diagnostics go to local stderr logs). Callers who want keyword + graph search without embeddings explicitly set `[rag] enabled = false`, `--no-embeddings`, or `use_embeddings: false`.
   - **Deterministic provisioning on a fresh clone:** Run `cargo run -p ml-cli -- fetch-model` (or set `MEMORYLINK_ONNX_MODEL_DIR`) to download and SHA-256-verify the pinned snapshot before running `cargo test --workspace`.
   - **Offline / Bundled Local Path:** Set `model_path = "/path/to/snapshot"` and/or `offline = true` under `[rag]` in `.memorylink/config.toml` to load strictly from local disk with zero network calls.
   - Chunk vectors are cached in `<vault>/.memorylink/embeddings/index.json` keyed by `(model_id, rel_path#chunk_index, content_hash)` so unchanged chunks are never re-embedded.

3. **Hybrid Fusion (BM25 + Vector + Graph) & Abstention Thresholds**
   - **Lexical signal:** Chunk-level BM25 (`k1 = 1.5`, `b = 0.75`) with title, tag, alias, and heading boosts.
   - **Semantic signal:** Cosine similarity between the query vector and chunk vectors, filtered by `min_vector_score`.
   - **Graph authority:** Incoming `[[wikilink]]` backlink count and PageRank `hub_score` from `ml-graph`.
   - **Fusion rule:** Weighted Reciprocal Rank Fusion (RRF, `k = 60`) over BM25 and vector ranks, plus bounded graph authority and wiki-layer boosts. Retired notes (`status: superseded`, `archived`, `superseded_by`, or `SUPERSEDED`/`BACKUP ` titles) are penalized (`× 0.25`).
   - **Strict grounding invariant:** Wiki-layer prior and graph authority are **re-ranking signals only** and can never promote an ungrounded note into results.

### Retrieval & Abstention Thresholds

| Parameter | Default | Engineering Rationale |
|---|---|---|
| `min_lexical_idf_coverage` | `0.48` | Applied to long natural-language queries (≥ 4 non-stopword content tokens). Requires the winning chunk (plus its curated wiki-index row if present) to cover at least 48% of the query's total IDF weight, filtering out partial-overlap noise where only common entity words match while high-IDF discriminative terms are absent. |
| `min_vector_score` | `0.35` | Minimum cosine similarity for a chunk vector to participate in hybrid RRF ranking. Chosen over `0.25` to eliminate low-similarity background noise in multi-thousand-note vaults while preserving semantic recall. |
| Long-query vector-only floor | `0.55` (and `0.72` if requested head attribute tokens are absent) | When a long query (≥ 4 content tokens) has no lexically grounded match, requiring ≥ `0.55` cosine similarity prevents generic topic-level embeddings from turning unanswerable queries into false hits. For direct `"What is <attribute> ..."` queries, if none of the requested head attribute tokens appear in the chunk, a stricter `0.72` semantic bar applies. |
| Structural sensitive-value classifier | Enabled when `secret_guard = true` | Replaces keyword/substring bypasses with structural query-intent + subject-clause classification: refuses standalone PII (`SSN`, `IBAN`, `CVV`, etc.), stored credential extraction (even when system names like `storage` or `manager` appear), and real personal financial balances, while allowing procedural how-to questions (`how do I reset my password in the app`), governance policies (`password rotation policy`), and synthetic/demo fixtures (`account balance of the demo fixture`). |

4. **Optional Wiki-Layer Prior**
   - **Native MemoryLink vaults:** Uses `00_MemoryLink_Home.md`, folder-level `README.md` / `00_INDEX.md`, and notes tagged `moc` or `index` as routing maps (excluding `00_Wiki_Raw/`).
   - **MAP / INDEX vaults (optional, additive):** If a vault uses a root `00 MAP.md` and per-folder `00 INDEX.md` tables, MemoryLink automatically uses them as a first-stage routing prior without requiring folder renaming.
   - If no wiki/map notes are present, responses report `"wiki_layer_present": false` and hybrid search runs normally.

5. **Path Citations**
   - Every `SearchHit` includes `rel_path`, optional `heading`, and a formatted `citation` (e.g. `[03_Knowledges/Rust Core.md#Architecture]`).
   - Every `ContextPacket` includes a deduplicated `citations` list and an answer-ready `formatted_context` block with explicit `[rel_path]` attributions on every excerpt.

## Configuration

In `<vault>/.memorylink/config.toml`:

```toml
[rag]
enabled = true
model = "all-MiniLM-L6-v2-q"
# Optional: point to a local/bundled model snapshot directory for air-gapped offline use
# model_path = "/path/to/751bff37182d3f1213fa05d7196b954e230abad9"
offline = false
use_wiki_prior = true
max_chunk_chars = 1000
overlap_chars = 120
```

Set `enabled = false` to run purely on chunk-level BM25 + graph authority without ONNX embeddings.

## CLI & MCP Usage

```powershell
# Hybrid search (JSON with scores, signals, and citations)
memorylink search "how to rollback an AI edit" --vault ./demo-vault

# Human-readable cited excerpts
memorylink search "deployment checklist" --vault ./demo-vault --cited

# Disable local ONNX embeddings (BM25 + graph fallback)
memorylink search "deployment checklist" --vault ./demo-vault --no-embeddings

# Disable wiki-layer prior
memorylink search "deployment checklist" --vault ./demo-vault --no-wiki-prior
```

MCP tools `vault_search` and `context_packet` support the same `use_embeddings` and `use_wiki_prior` boolean overrides and return `retrieval_mode`, `wiki_layer_present`, `citations`, and `formatted_context`.
