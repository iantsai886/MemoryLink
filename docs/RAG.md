# MemoryLink Local Hybrid RAG

MemoryLink includes a **100% local, zero-cloud Hybrid RAG engine** (`crates/ml-search`) that combines Markdown chunking, local ONNX embeddings, BM25 lexical ranking, knowledge-graph authority, an optional wiki-layer prior, and reliable vault-relative path citations.

No note content is ever sent to a cloud embedding API.

## How Retrieval Works

1. **Heading-Aware Markdown Chunking**
   - Notes are split by Markdown headings (`#`–`######`) while ignoring headings inside fenced code blocks (` ``` ` / `~~~`).
   - Each chunk preserves its vault-relative path (`rel_path`), heading breadcrumb (e.g. `Architecture > Search Engine`), and anchor slug.
   - Sections longer than `max_chunk_chars` (default `1000` characters) are split on line/word boundaries with `overlap_chars` (default `120`) overlap.
   - **SecretGuard protection:** Any chunk matching a credential pattern in `SecretGuard` is skipped before indexing, embedding, or citation.

2. **Local ONNX Embeddings & Persistent Cache**
   - Default model: **`all-MiniLM-L6-v2-q`** (quantized int8, 384 dimensions, Apache-2.0), executed locally via ONNX Runtime (`fastembed` / `ort`) on Windows, macOS, and Linux.
   - Supported models in `.memorylink/config.toml`: `all-MiniLM-L6-v2-q` (default), `all-MiniLM-L6-v2`, `bge-small-en-v1.5-q`, `bge-small-en-v1.5`.
   - Model files are downloaded once (free public weights, no API key) and cached under `<vault>/.memorylink/models/`.
   - Chunk vectors are cached in `<vault>/.memorylink/embeddings/index.json` keyed by `(model_id, chunk_id, content_hash)` so unchanged chunks are never re-embedded.
   - **Graceful offline fallback:** If embeddings are disabled or the model is not yet downloaded while offline, MemoryLink automatically falls back to BM25 + graph authority (+ wiki-layer prior).

3. **Hybrid Fusion (BM25 + Vector + Graph)**
   - **Lexical signal:** Chunk-level BM25 (`k1 = 1.5`, `b = 0.75`) with title, tag, alias, and heading boosts.
   - **Semantic signal:** Cosine similarity between the query vector and chunk vectors, filtered by a relevance floor to avoid noisy matches on unrelated queries.
   - **Graph authority:** Incoming `[[wikilink]]` backlink count and PageRank `hub_score` from `ml-graph`.
   - **Fusion rule:** Weighted Reciprocal Rank Fusion (RRF, `k = 60`) over BM25 and vector ranks, plus bounded graph authority and wiki-layer boosts. Notes with `status: superseded` are penalized (`× 0.35`) so current decisions outrank outdated ones.

4. **Optional Wiki-Layer Prior**
   - **Native MemoryLink vaults:** Uses `00_MemoryLink_Home.md`, folder-level `README.md` / `00_INDEX.md`, and notes tagged `moc` or `index` as routing maps (excluding `00_Wiki_Raw/` raw inbox files).
   - **MAP / INDEX vaults (optional, additive):** If a vault uses a root `00 MAP.md` and per-folder `00 INDEX.md` tables, MemoryLink automatically uses them as a first-stage routing prior without requiring any folder renaming.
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
