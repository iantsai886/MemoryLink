use crate::chunker::NoteChunk;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Bounded ONNX inference parameters to prevent ONNX Runtime's CPU memory arena from
/// growing to multi-gigabyte high-water marks (e.g. [256, 12, 512, 512] FP32 attention).
/// `all-MiniLM-L6-v2` has a native 256-token sequence length; sub-batching sequentially
/// at 16 keeps attention tensors small (~50 MB) and prevents Rayon x intra-op thread oversubscription.
pub const ONNX_MAX_BATCH_SIZE: usize = 16;
pub const ONNX_MAX_LENGTH: usize = 256;

/// Pinned Hugging Face repository and immutable commit revision for the default quantized ONNX model.
pub const PINNED_MINILM_REPO: &str = "Xenova/all-MiniLM-L6-v2";
pub const PINNED_MINILM_REVISION: &str = "751bff37182d3f1213fa05d7196b954e230abad9";
pub const PINNED_MINILM_ONNX_SHA256: &str =
    "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1";
pub const PINNED_MINILM_TOKENIZER_SHA256: &str =
    "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0";
pub const PINNED_MINILM_CONFIG_SHA256: &str =
    "7135149f7cffa1a573466c6e4d8423ed73b62fd2332c575bf738a0d033f70df7";
pub const PINNED_MINILM_SPECIAL_TOKENS_SHA256: &str =
    "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3";
pub const PINNED_MINILM_TOKENIZER_CONFIG_SHA256: &str =
    "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3";

/// Expected SHA-256 digests for all 5 files in a pinned ONNX model snapshot.
#[derive(Debug, Clone, Copy)]
pub struct PinnedSnapshotHashes {
    pub onnx: &'static str,
    pub tokenizer: &'static str,
    pub config: &'static str,
    pub special_tokens_map: &'static str,
    pub tokenizer_config: &'static str,
}

pub const PINNED_MINILM_HASHES: PinnedSnapshotHashes = PinnedSnapshotHashes {
    onnx: PINNED_MINILM_ONNX_SHA256,
    tokenizer: PINNED_MINILM_TOKENIZER_SHA256,
    config: PINNED_MINILM_CONFIG_SHA256,
    special_tokens_map: PINNED_MINILM_SPECIAL_TOKENS_SHA256,
    tokenizer_config: PINNED_MINILM_TOKENIZER_CONFIG_SHA256,
};

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{:02x}", b);
    }
    out
}

/// Verify that `bytes` matches `expected_hex` (case-insensitive SHA-256).
pub fn verify_sha256(bytes: &[u8], expected_hex: &str, label: &str) -> anyhow::Result<()> {
    let actual = compute_sha256_hex(bytes);
    if !actual.eq_ignore_ascii_case(expected_hex.trim()) {
        anyhow::bail!(
            "SHA-256 verification failed for {}: expected {}, got {}",
            label,
            expected_hex.to_lowercase(),
            actual
        );
    }
    Ok(())
}

/// Return a short, sanitized client-facing error code with zero absolute filesystem paths or
/// SHA-256 hex digests. Stderr only logs the short code by default; set `MEMORYLINK_DEBUG=1`
/// (or pass `--debug` to the CLI) to emit full internal paths and digests to stderr.
pub fn sanitize_model_error(err: anyhow::Error) -> anyhow::Error {
    let detail = err.to_string();
    let (code, public_msg) = if detail.contains("SHA-256 verification failed") {
        (
            "MODEL_INTEGRITY_ERROR",
            "MODEL_INTEGRITY_ERROR: local embedding model failed integrity verification (run with --debug for local diagnostics).",
        )
    } else if detail.contains("Unsupported or unpinned ONNX model") {
        (
            "MODEL_UNPINNED_ERROR",
            "MODEL_UNPINNED_ERROR: requested embedding model is not in the pinned allowlist.",
        )
    } else if detail.contains("Offline mode is enabled")
        || detail.contains("Offline ONNX model file not found")
        || detail.contains("cannot find the path")
        || detail.contains("No such file")
    {
        (
            "MODEL_OFFLINE_MISSING",
            "MODEL_OFFLINE_MISSING: local embedding model snapshot is not available offline.",
        )
    } else {
        (
            "MODEL_LOAD_ERROR",
            "MODEL_LOAD_ERROR: failed to initialize local embedding model (run with --debug for local diagnostics).",
        )
    };

    if std::env::var("MEMORYLINK_DEBUG").as_deref() == Ok("1") {
        eprintln!("[ml-search] {} detail: {}", code, detail);
    } else {
        eprintln!("[ml-search] {}", code);
    }
    anyhow::anyhow!("{}", public_msg)
}

/// Local embedding backend interface (Phase 2 ONNX or test stub).
pub trait Embedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn dimension(&self) -> usize;
    fn embed_batch(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>>;

    fn embed_one(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        let mut batch = self.embed_batch(&[text.to_string()])?;
        batch
            .pop()
            .ok_or_else(|| anyhow::anyhow!("Embedder returned empty batch for single input"))
    }
}

/// Cosine similarity between two equal-length vectors. Returns 0.0 for empty/zero vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-8 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedChunkVector {
    pub rel_path: String,
    pub content_hash: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyncStats {
    pub total_chunks: usize,
    pub cache_hits: usize,
    pub newly_embedded: usize,
    pub evicted: usize,
}

/// Persistent local vector cache stored under `<vault>/.memorylink/embeddings/index.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorCache {
    pub model_id: String,
    pub dimension: usize,
    pub entries: HashMap<String, CachedChunkVector>,
}

impl VectorCache {
    pub fn new(model_id: impl Into<String>, dimension: usize) -> Self {
        Self {
            model_id: model_id.into(),
            dimension,
            entries: HashMap::new(),
        }
    }

    pub fn cache_file_for_vault(vault_root: &Path) -> PathBuf {
        vault_root
            .join(".memorylink")
            .join("embeddings")
            .join("index.json")
    }

    pub fn model_dir_for_vault(vault_root: &Path) -> PathBuf {
        vault_root.join(".memorylink").join("models")
    }

    pub fn load(path: &Path) -> Option<Self> {
        let raw = std::fs::read_to_string(path).ok()?;
        serde_json::from_str(&raw).ok()
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        {
            let file = std::fs::File::create(&tmp)?;
            let writer = std::io::BufWriter::new(file);
            serde_json::to_writer(writer, self)?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Synchronize the cache with the latest chunks: reuse unchanged hashes, evict deleted chunks,
    /// and batch-embed only new or modified chunks.
    pub fn sync_chunks(
        &mut self,
        chunks: &[NoteChunk],
        embedder: &dyn Embedder,
    ) -> anyhow::Result<SyncStats> {
        if self.model_id != embedder.model_id() || self.dimension != embedder.dimension() {
            self.model_id = embedder.model_id().to_string();
            self.dimension = embedder.dimension();
            self.entries.clear();
        }

        let active_ids: HashSet<&str> = chunks.iter().map(|c| c.chunk_id.as_str()).collect();
        let before_len = self.entries.len();
        self.entries.retain(|id, _| active_ids.contains(id.as_str()));
        let evicted = before_len.saturating_sub(self.entries.len());

        let mut to_embed: Vec<&NoteChunk> = Vec::new();
        let mut cache_hits = 0usize;

        for chunk in chunks {
            if let Some(existing) = self.entries.get(&chunk.chunk_id) {
                if existing.content_hash == chunk.content_hash
                    && existing.vector.len() == embedder.dimension()
                {
                    cache_hits += 1;
                    continue;
                }
            }
            to_embed.push(chunk);
        }

        let newly_embedded = to_embed.len();
        if !to_embed.is_empty() {
            // Embed in small bounded batches so ONNX Runtime's CPU memory arena stays flat
            for batch in to_embed.chunks(ONNX_MAX_BATCH_SIZE) {
                let texts: Vec<String> = batch.iter().map(|c| c.text.clone()).collect();
                let vectors = embedder.embed_batch(&texts)?;
                if vectors.len() != batch.len() {
                    anyhow::bail!(
                        "Embedder returned {} vectors for {} chunks",
                        vectors.len(),
                        batch.len()
                    );
                }
                for (chunk, vec) in batch.iter().zip(vectors.into_iter()) {
                    self.entries.insert(
                        chunk.chunk_id.clone(),
                        CachedChunkVector {
                            rel_path: chunk.rel_path.clone(),
                            content_hash: chunk.content_hash.clone(),
                            vector: vec,
                        },
                    );
                }
            }
        }

        Ok(SyncStats {
            total_chunks: chunks.len(),
            cache_hits,
            newly_embedded,
            evicted,
        })
    }

    pub fn get_vector(&self, chunk_id: &str) -> Option<&[f32]> {
        self.entries.get(chunk_id).map(|e| e.vector.as_slice())
    }
}

/// Deterministic zero-dependency local embedder for fast unit testing (hashed token + trigram projection).
pub struct HashEmbedder {
    dim: usize,
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(16) }
    }

    fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0_f32; self.dim];
        let lower = text.to_lowercase();
        for token in lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 2)
        {
            let h = fnv1a_u64(token.as_bytes());
            let idx = (h as usize) % self.dim;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign;
        }
        // L2 normalize
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 {
            for x in &mut vec {
                *x /= norm;
            }
        }
        vec
    }
}

impl Embedder for HashEmbedder {
    fn model_id(&self) -> &str {
        "test-hash-embedder"
    }

    fn dimension(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_text(t)).collect())
    }
}

fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Local ONNX embedding backend backed by `fastembed` (ONNX Runtime, zero cloud APIs).
/// Pins `Xenova/all-MiniLM-L6-v2` to immutable revision `751bff37182d3f1213fa05d7196b954e230abad9`
/// and verifies SHA-256 on load, with an explicit offline local-directory loader.
#[cfg(feature = "local-onnx")]
pub struct OnnxEmbedder {
    model_id: String,
    dim: usize,
    inner: std::sync::Mutex<fastembed::TextEmbedding>,
}

#[cfg(feature = "local-onnx")]
impl OnnxEmbedder {
    /// Download (if missing) and SHA-256-verify all 5 files of the pinned ONNX snapshot into `cache_dir`.
    /// Returns the local snapshot directory path.
    pub fn ensure_pinned_snapshot(cache_dir: &Path) -> anyhow::Result<PathBuf> {
        let snapshot_dir = cache_dir
            .join("models--Xenova--all-MiniLM-L6-v2")
            .join("snapshots")
            .join(PINNED_MINILM_REVISION);

        let required_files: [(&str, &str); 5] = [
            ("onnx/model_quantized.onnx", PINNED_MINILM_ONNX_SHA256),
            ("tokenizer.json", PINNED_MINILM_TOKENIZER_SHA256),
            ("config.json", PINNED_MINILM_CONFIG_SHA256),
            ("special_tokens_map.json", PINNED_MINILM_SPECIAL_TOKENS_SHA256),
            ("tokenizer_config.json", PINNED_MINILM_TOKENIZER_CONFIG_SHA256),
        ];

        for (rel, expected_sha) in &required_files {
            let dst = snapshot_dir.join(rel);
            if dst.is_file() {
                let bytes = std::fs::read(&dst)?;
                verify_sha256(&bytes, expected_sha, rel)?;
                continue;
            }
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                PINNED_MINILM_REPO, PINNED_MINILM_REVISION, rel
            );
            let resp = ureq::get(&url).call().map_err(|e| {
                anyhow::anyhow!("Failed to download pinned ONNX asset {}: {}", url, e)
            })?;
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes)?;
            verify_sha256(&bytes, expected_sha, rel)?;
            std::fs::write(&dst, &bytes)?;
        }

        Ok(snapshot_dir)
    }

    pub fn try_new(model_name: &str, cache_dir: PathBuf) -> anyhow::Result<Self> {
        Self::try_new_with_options(model_name, cache_dir, None, false)
    }

    /// Load a pinned ONNX model strictly from a local directory with zero network access,
    /// verifying SHA-256 integrity of the ONNX weights, tokenizer, and all 3 sidecar configs
    /// before initializing ONNX Runtime.
    pub fn try_new_from_local_dir(
        model_dir: &Path,
        expected: PinnedSnapshotHashes,
    ) -> anyhow::Result<Self> {
        use fastembed::{InitOptionsUserDefined, Pooling, TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel};

        let onnx_candidates = [
            model_dir.join("onnx").join("model_quantized.onnx"),
            model_dir.join("model_quantized.onnx"),
            model_dir.join("onnx").join("model.onnx"),
            model_dir.join("model.onnx"),
        ];
        let onnx_path = onnx_candidates
            .iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Offline ONNX model file not found in {} (expected onnx/model_quantized.onnx or model_quantized.onnx)",
                    model_dir.display()
                )
            })?;

        let onnx_file = std::fs::read(onnx_path)?;
        verify_sha256(&onnx_file, expected.onnx, &onnx_path.display().to_string())?;

        let tokenizer_file = std::fs::read(model_dir.join("tokenizer.json"))?;
        verify_sha256(&tokenizer_file, expected.tokenizer, "tokenizer.json")?;

        let config_file = std::fs::read(model_dir.join("config.json"))?;
        verify_sha256(&config_file, expected.config, "config.json")?;

        let special_tokens_map_file = std::fs::read(model_dir.join("special_tokens_map.json"))?;
        verify_sha256(
            &special_tokens_map_file,
            expected.special_tokens_map,
            "special_tokens_map.json",
        )?;

        let tokenizer_config_file = std::fs::read(model_dir.join("tokenizer_config.json"))?;
        verify_sha256(
            &tokenizer_config_file,
            expected.tokenizer_config,
            "tokenizer_config.json",
        )?;

        let user_model = UserDefinedEmbeddingModel::new(
            onnx_file,
            TokenizerFiles {
                tokenizer_file,
                config_file,
                special_tokens_map_file,
                tokenizer_config_file,
            },
        )
        .with_pooling(Pooling::Mean);

        let model = TextEmbedding::try_new_from_user_defined(
            user_model,
            InitOptionsUserDefined::new().with_max_length(ONNX_MAX_LENGTH),
        )?;
        Ok(Self {
            model_id: format!("all-MiniLM-L6-v2-q@{}", &PINNED_MINILM_REVISION[..8]),
            dim: 384,
            inner: std::sync::Mutex::new(model),
        })
    }

    /// Initialize local ONNX embedder with optional local `model_path` and `offline` flag.
    /// Only pinned, SHA-256-verified models are permitted (`all-MiniLM-L6-v2-q` at revision
    /// `751bff37182d3f1213fa05d7196b954e230abad9`); unpinned model names fail closed.
    pub fn try_new_with_options(
        model_name: &str,
        cache_dir: PathBuf,
        local_model_path: Option<&Path>,
        offline: bool,
    ) -> anyhow::Result<Self> {
        let lower = model_name.to_lowercase();
        let is_default_pinned = lower.is_empty()
            || lower == "all-minilm-l6-v2-q"
            || lower == format!("all-minilm-l6-v2-q@{}", &PINNED_MINILM_REVISION[..8]);

        if !is_default_pinned {
            anyhow::bail!(
                "Unsupported or unpinned ONNX model '{}': only pinned SHA-256-verified model 'all-MiniLM-L6-v2-q' (rev {}) is permitted.",
                model_name,
                PINNED_MINILM_REVISION
            );
        }

        if let Some(dir) = local_model_path {
            return Self::try_new_from_local_dir(dir, PINNED_MINILM_HASHES);
        }

        let snapshot_dir = cache_dir
            .join("models--Xenova--all-MiniLM-L6-v2")
            .join("snapshots")
            .join(PINNED_MINILM_REVISION);

        let required_files: [(&str, &str); 5] = [
            ("onnx/model_quantized.onnx", PINNED_MINILM_ONNX_SHA256),
            ("tokenizer.json", PINNED_MINILM_TOKENIZER_SHA256),
            ("config.json", PINNED_MINILM_CONFIG_SHA256),
            ("special_tokens_map.json", PINNED_MINILM_SPECIAL_TOKENS_SHA256),
            ("tokenizer_config.json", PINNED_MINILM_TOKENIZER_CONFIG_SHA256),
        ];
        let all_present = required_files
            .iter()
            .all(|(rel, _)| snapshot_dir.join(rel).is_file());

        if !all_present {
            if offline {
                anyhow::bail!(
                    "Offline mode is enabled and pinned ONNX snapshot {} is not present in {}",
                    PINNED_MINILM_REVISION,
                    snapshot_dir.display()
                );
            }
            for (rel, expected_sha) in &required_files {
                let dst = snapshot_dir.join(rel);
                if dst.is_file() {
                    continue;
                }
                if let Some(parent) = dst.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let url = format!(
                    "https://huggingface.co/{}/resolve/{}/{}",
                    PINNED_MINILM_REPO, PINNED_MINILM_REVISION, rel
                );
                let resp = ureq::get(&url).call().map_err(|e| {
                    anyhow::anyhow!("Failed to download pinned ONNX asset {}: {}", url, e)
                })?;
                let mut bytes = Vec::new();
                std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes)?;
                verify_sha256(&bytes, expected_sha, rel)?;
                std::fs::write(&dst, &bytes)?;
            }
        }

        Self::try_new_from_local_dir(&snapshot_dir, PINNED_MINILM_HASHES)
    }
}

#[cfg(feature = "local-onnx")]
impl Embedder for OnnxEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimension(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("ONNX embedder lock poisoned"))?;
        let mut all_vectors = Vec::with_capacity(texts.len());
        // Process in sequential sub-batches of at most ONNX_MAX_BATCH_SIZE so fastembed's
        // internal `par_chunks` never runs concurrent ONNX sessions and the CPU memory arena
        // stays bounded to a single small batch.
        for sub in texts.chunks(ONNX_MAX_BATCH_SIZE) {
            let mut vectors = guard.embed(sub.to_vec(), Some(sub.len()))?;
            for v in &mut vectors {
                let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-8 {
                    for x in v.iter_mut() {
                        *x /= norm;
                    }
                }
            }
            all_vectors.extend(vectors);
        }
        Ok(all_vectors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::{chunk_note, ChunkConfig};
    use ml_core::{MemoryType, Note, VaultScope};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingEmbedder {
        inner: HashEmbedder,
        calls: AtomicUsize,
    }

    impl CountingEmbedder {
        fn new() -> Self {
            Self {
                inner: HashEmbedder::new(64),
                calls: AtomicUsize::new(0),
            }
        }
        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl Embedder for CountingEmbedder {
        fn model_id(&self) -> &str {
            "counting-hash-v1"
        }
        fn dimension(&self) -> usize {
            self.inner.dimension()
        }
        fn embed_batch(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            self.calls.fetch_add(texts.len(), Ordering::SeqCst);
            self.inner.embed_batch(texts)
        }
    }

    #[test]
    fn vector_cache_hits_unchanged_and_reembeds_modified_chunks() -> anyhow::Result<()> {
        let note = Note::new(
            "03_Knowledges/Rust.md".into(),
            "Rust".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Overview\nRust is memory safe.\n\n# Performance\nZero cost abstractions.".into(),
        );
        let chunks = chunk_note(&note, &ChunkConfig::default());
        let embedder = CountingEmbedder::new();
        let mut cache = VectorCache::new(embedder.model_id(), embedder.dimension());

        let s1 = cache.sync_chunks(&chunks, &embedder)?;
        assert_eq!(s1.total_chunks, 2);
        assert_eq!(s1.newly_embedded, 2);
        assert_eq!(s1.cache_hits, 0);
        assert_eq!(embedder.call_count(), 2);

        // Second sync with identical chunks -> 100% cache hits, 0 new embed calls
        let s2 = cache.sync_chunks(&chunks, &embedder)?;
        assert_eq!(s2.cache_hits, 2);
        assert_eq!(s2.newly_embedded, 0);
        assert_eq!(embedder.call_count(), 2);

        // Modify second chunk -> only 1 chunk re-embedded
        let mut modified = chunks.clone();
        modified[1].text.push_str(" Great concurrency.");
        modified[1].content_hash = crate::chunker::content_hash(&modified[1].text);
        let s3 = cache.sync_chunks(&modified, &embedder)?;
        assert_eq!(s3.cache_hits, 1);
        assert_eq!(s3.newly_embedded, 1);
        assert_eq!(embedder.call_count(), 3);

        // Persist and reload from disk
        let tmp = std::env::temp_dir().join(format!("ml_vec_cache_{}.json", std::process::id()));
        cache.save(&tmp)?;
        let loaded = VectorCache::load(&tmp).expect("cache should reload");
        assert_eq!(loaded.entries.len(), 2);
        let _ = std::fs::remove_file(&tmp);
        Ok(())
    }

    #[test]
    fn cosine_similarity_ranks_matching_text_higher() -> anyhow::Result<()> {
        let emb = HashEmbedder::new(64);
        let q = emb.embed_one("Rust hybrid search ONNX")?;
        let good = emb.embed_one("Rust hybrid search with ONNX embeddings")?;
        let bad = emb.embed_one("Banana smoothie recipe for breakfast")?;
        assert!(cosine_similarity(&q, &good) > cosine_similarity(&q, &bad));
        Ok(())
    }

    #[test]
    fn verify_sha256_accepts_matching_and_rejects_tampered_bytes() {
        let payload = b"memorylink-onnx-integrity-check";
        let digest = compute_sha256_hex(payload);
        assert!(verify_sha256(payload, &digest, "test.onnx").is_ok());

        let tampered = b"memorylink-onnx-integrity-checx";
        let err = verify_sha256(tampered, &digest, "test.onnx").unwrap_err();
        assert!(err.to_string().contains("SHA-256 verification failed"));
    }

    #[cfg(feature = "local-onnx")]
    #[test]
    fn offline_loader_rejects_missing_dir_without_network() {
        let missing = std::env::temp_dir().join("memorylink_nonexistent_model_dir_xyz");
        let err = OnnxEmbedder::try_new_with_options(
            "all-MiniLM-L6-v2-q",
            missing.clone(),
            Some(&missing),
            true,
        )
        .err()
        .expect("missing local dir must fail cleanly");
        assert!(err.to_string().contains("Offline ONNX model file not found"));

        let err2 = OnnxEmbedder::try_new_with_options("all-MiniLM-L6-v2-q", missing, None, true)
            .err()
            .expect("offline mode with empty cache must fail without downloading");
        assert!(err2.to_string().contains("Offline mode is enabled"));
    }

    #[cfg(feature = "local-onnx")]
    #[test]
    fn unpinned_non_default_model_fails_closed() -> anyhow::Result<()> {
        let tmp = std::env::temp_dir().join(format!("ml_unpinned_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut vault = ml_core::Vault::init(
            &tmp,
            "Unpinned Test",
            ml_core::VaultScope::Personal,
            ml_core::AutonomyMode::Autopilot,
        )?;
        vault.config.rag.model = "bge-small-en-v1.5".to_string();
        vault.config.rag.offline = true;
        vault
            .config
            .save(&tmp.join(".memorylink").join("config.toml"))?;

        let err = crate::SearchEngine::search_vault(&vault, "test", None, 5, 200, Some(true), None)
            .err()
            .expect("unpinned model must fail closed in search_vault");
        let msg = err.to_string();
        assert!(msg.contains("MODEL_UNPINNED_ERROR"), "unexpected error: {}", msg);
        assert!(!msg.contains(":\\") && !msg.contains("/Users/") && !msg.contains("snapshots"));
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[cfg(feature = "local-onnx")]
    #[test]
    fn tampered_all_five_snapshot_files_fail_closed_with_sanitized_errors() -> anyhow::Result<()> {
        let src = std::env::temp_dir()
            .join("memorylink_onnx_test_models")
            .join("models--Xenova--all-MiniLM-L6-v2")
            .join("snapshots")
            .join(PINNED_MINILM_REVISION);
        assert!(
            src.join("onnx").join("model_quantized.onnx").is_file(),
            "Pinned ONNX snapshot is required for tamper tests; run `cargo run -p ml-cli -- fetch-model`"
        );

        let copy_snapshot = |dst: &Path| -> anyhow::Result<()> {
            let _ = std::fs::remove_dir_all(dst);
            std::fs::create_dir_all(dst.join("onnx"))?;
            for rel in [
                "onnx/model_quantized.onnx",
                "tokenizer.json",
                "config.json",
                "special_tokens_map.json",
                "tokenizer_config.json",
            ] {
                std::fs::copy(src.join(rel), dst.join(rel))?;
            }
            Ok(())
        };

        let tmp_vault = std::env::temp_dir().join(format!("ml_tamper_vault_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_vault);
        let mut vault = ml_core::Vault::init(
            &tmp_vault,
            "Tamper Vault",
            ml_core::VaultScope::Personal,
            ml_core::AutonomyMode::Autopilot,
        )?;
        vault.config.rag.offline = true;

        for (label, rel_to_corrupt) in [
            ("onnx", "onnx/model_quantized.onnx"),
            ("tokenizer", "tokenizer.json"),
            ("config_sidecar", "config.json"),
            ("special_tokens_map", "special_tokens_map.json"),
            ("tokenizer_config", "tokenizer_config.json"),
        ] {
            let snap_copy = std::env::temp_dir()
                .join(format!("ml_tamper_snap_{}_{}", label, std::process::id()));
            copy_snapshot(&snap_copy)?;

            // Flip 1 byte in target file
            let target = snap_copy.join(rel_to_corrupt);
            let mut bytes = std::fs::read(&target)?;
            bytes[0] ^= 0xFF;
            std::fs::write(&target, &bytes)?;

            // 1. Direct loader must fail closed with detailed SHA-256 error
            let loader_err = OnnxEmbedder::try_new_from_local_dir(&snap_copy, PINNED_MINILM_HASHES)
                .err()
                .unwrap_or_else(|| panic!("loader must reject tampered {}", label));
            assert!(
                loader_err.to_string().contains("SHA-256 verification failed"),
                "loader error for {}: {}",
                label,
                loader_err
            );

            // 2. Production SearchEngine::search_vault must fail closed with sanitized short code
            //    (no absolute filesystem paths and no raw SHA-256 hashes exposed to clients)
            vault.config.rag.model_path = Some(snap_copy.to_string_lossy().to_string());
            let search_err =
                crate::SearchEngine::search_vault(&vault, "MemoryLink", None, 5, 200, Some(true), None)
                    .err()
                    .unwrap_or_else(|| panic!("search_vault must fail closed on tampered {}", label));
            let msg = search_err.to_string();
            assert!(
                msg.contains("MODEL_INTEGRITY_ERROR"),
                "search_vault error for {}: {}",
                label,
                msg
            );
            assert!(!msg.contains(":\\"), "leaked Windows path: {}", msg);
            assert!(!msg.contains("/Users/"), "leaked macOS path: {}", msg);
            assert!(!msg.contains("snapshots"), "leaked snapshot path: {}", msg);
            assert!(!msg.contains(PINNED_MINILM_ONNX_SHA256), "leaked SHA-256: {}", msg);

            let _ = std::fs::remove_dir_all(&snap_copy);
        }

        let _ = std::fs::remove_dir_all(&tmp_vault);
        Ok(())
    }

    #[test]
    fn privacy_gate_with_embeddings_on_excludes_secret_from_vector_cache_and_citations() {
        let notes = vec![
            Note::new(
                "03_Knowledges/Clean Guide.md".into(),
                "Clean Guide".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Personal,
                "# Safe\nquarry_embed_probe architecture guide.".into(),
            ),
            Note::new(
                "03_Knowledges/Secret Note.md".into(),
                "Secret Note".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Personal,
                "# Leak\nquarry_embed_probe sk-proj-abcdefghijklmnopqrstuvwxyz123456".into(),
            ),
            Note::new(
                "00_Wiki_Raw/Raw Inbox.md".into(),
                "Raw Inbox".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Personal,
                "# Raw\nquarry_embed_probe raw inbox scratchpad.".into(),
            ),
        ];

        let emb = HashEmbedder::new(64);
        let mut cache = VectorCache::new(emb.model_id(), emb.dimension());
        let opts = crate::SearchOptions {
            use_embeddings: true,
            use_wiki_prior: true,
            secret_guard: true,
            ..crate::SearchOptions::default()
        };
        let resp = crate::SearchEngine::search_hybrid(
            &notes,
            "quarry_embed_probe",
            &opts,
            Some(&emb),
            Some(&mut cache),
        );
        assert_eq!(resp.retrieval_mode, "hybrid");
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].rel_path, "03_Knowledges/Clean Guide.md");

        // Verify neither the secret note nor 00_Wiki_Raw ever entered the vector cache
        for entry in cache.entries.values() {
            assert_ne!(entry.rel_path, "03_Knowledges/Secret Note.md");
            assert_ne!(entry.rel_path, "00_Wiki_Raw/Raw Inbox.md");
        }

        let pkt = crate::SearchEngine::packet_from_response(resp, 1000);
        assert_eq!(pkt.citations, vec!["03_Knowledges/Clean Guide.md"]);
        assert!(!pkt.formatted_context.contains("Secret Note.md"));
        assert!(!pkt.formatted_context.contains("Raw Inbox.md"));
        assert!(!pkt.formatted_context.contains("sk-proj-"));
    }

    /// Real local ONNX smoke test (loads pinned revision 751bff37... with SHA-256 verification).
    /// Run explicitly with: `cargo test -p ml-search -- --ignored onnx_smoke_test`
    #[cfg(feature = "local-onnx")]
    #[test]
    #[ignore]
    fn onnx_smoke_test_embeds_semantically_similar_sentences() -> anyhow::Result<()> {
        let cache_dir = std::env::temp_dir().join("memorylink_onnx_test_models");
        let embedder = OnnxEmbedder::try_new("all-MiniLM-L6-v2-q", cache_dir)?;
        assert_eq!(embedder.dimension(), 384);

        let vecs = embedder.embed_batch(&[
            "How do I rollback an accidental AI edit?".to_string(),
            "1-click undo snapshots restore previous note versions safely.".to_string(),
            "Today I ate spicy ramen noodles for lunch.".to_string(),
        ])?;
        assert_eq!(vecs.len(), 3);
        assert_eq!(vecs[0].len(), 384);

        let sim_relevant = cosine_similarity(&vecs[0], &vecs[1]);
        let sim_unrelated = cosine_similarity(&vecs[0], &vecs[2]);
        assert!(
            sim_relevant > sim_unrelated + 0.15,
            "expected semantic similarity ({:.3}) >> unrelated ({:.3})",
            sim_relevant,
            sim_unrelated
        );
        Ok(())
    }
}
