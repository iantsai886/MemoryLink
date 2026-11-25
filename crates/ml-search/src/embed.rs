use crate::chunker::NoteChunk;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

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
        let json = serde_json::to_string(self)?;
        std::fs::write(path, json)?;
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
            // Embed in bounded batches of 64 to keep peak RAM low
            for batch in to_embed.chunks(64) {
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
#[cfg(feature = "local-onnx")]
pub struct OnnxEmbedder {
    model_id: String,
    dim: usize,
    inner: std::sync::Mutex<fastembed::TextEmbedding>,
}

#[cfg(feature = "local-onnx")]
impl OnnxEmbedder {
    pub fn try_new(model_name: &str, cache_dir: PathBuf) -> anyhow::Result<Self> {
        use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};

        std::fs::create_dir_all(&cache_dir)?;
        let (fe_model, canonical_id, dim) = match model_name.to_lowercase().as_str() {
            "all-minilm-l6-v2" => (EmbeddingModel::AllMiniLML6V2, "all-MiniLM-L6-v2", 384),
            "bge-small-en-v1.5-q" => (EmbeddingModel::BGESmallENV15Q, "bge-small-en-v1.5-q", 384),
            "bge-small-en-v1.5" => (EmbeddingModel::BGESmallENV15, "bge-small-en-v1.5", 384),
            _ => (EmbeddingModel::AllMiniLML6V2Q, "all-MiniLM-L6-v2-q", 384),
        };

        let opts = InitOptions::new(fe_model)
            .with_cache_dir(cache_dir)
            .with_show_download_progress(false);

        let model = TextEmbedding::try_new(opts)?;
        Ok(Self {
            model_id: canonical_id.to_string(),
            dim,
            inner: std::sync::Mutex::new(model),
        })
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
        let mut vectors = guard.embed(texts.to_vec(), None)?;
        // Ensure L2 normalization
        for v in &mut vectors {
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-8 {
                for x in v.iter_mut() {
                    *x /= norm;
                }
            }
        }
        Ok(vectors)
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

    /// Real local ONNX smoke test (downloads/uses cached AllMiniLML6V2Q locally, zero cloud API).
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
