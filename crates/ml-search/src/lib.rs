pub mod chunker;
pub mod embed;
pub mod wiki;

use chunker::{chunk_note, ChunkConfig, NoteChunk};
use embed::{cosine_similarity, Embedder, VectorCache};
use ml_core::{Note, SecretGuard, Vault};
use ml_graph::KnowledgeGraph;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HitSignals {
    pub bm25: f64,
    pub vector: f64,
    pub graph: f64,
    pub wiki_prior: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub id: String,
    pub title: String,
    pub rel_path: String,
    pub module: String,
    pub score: f64,
    pub excerpt: String,
    pub backlinks_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    #[serde(default)]
    pub citation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signals: Option<HitSignals>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub retrieval_mode: String,
    pub wiki_layer_present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wiki_layer_kind: Option<String>,
    pub hits: Vec<SearchHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextPacket {
    pub query: String,
    pub total_matches: usize,
    pub max_chars: usize,
    pub used_chars: usize,
    pub hits: Vec<SearchHit>,
    #[serde(default)]
    pub retrieval_mode: String,
    #[serde(default)]
    pub wiki_layer_present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wiki_layer_kind: Option<String>,
    #[serde(default)]
    pub citations: Vec<String>,
    #[serde(default)]
    pub formatted_context: String,
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub module_filter: Option<String>,
    pub limit: usize,
    pub excerpt_chars: usize,
    pub use_embeddings: bool,
    pub use_wiki_prior: bool,
    pub secret_guard: bool,
    pub max_chunk_chars: usize,
    pub overlap_chars: usize,
    pub max_chunks_per_note: usize,
    pub min_vector_score: f32,
    /// Minimum IDF-weighted content-token coverage for long (>=4 content tokens) queries
    /// to count as lexically grounded (prevents partial-term false positives on unanswerable queries).
    pub min_lexical_idf_coverage: f64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            module_filter: None,
            limit: 10,
            excerpt_chars: 240,
            use_embeddings: true,
            use_wiki_prior: true,
            secret_guard: true,
            max_chunk_chars: 1000,
            overlap_chars: 120,
            max_chunks_per_note: 24,
            min_vector_score: 0.35,
            min_lexical_idf_coverage: 0.48,
        }
    }
}

const QUERY_STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what", "where",
    "when", "which", "who", "how", "does", "did", "can", "into", "about", "your", "our", "its",
    "not", "all", "any", "has", "have", "had", "been", "being", "will", "would", "should", "could",
    "note", "notes", "file", "files", "vault", "under", "most", "many", "must", "only", "current",
    "shown", "show", "there", "their", "they", "them", "than", "then", "also", "very", "just",
    "some", "more", "out", "off", "yet",
];

fn content_query_tokens(tokens: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    tokens
        .iter()
        .filter(|t| !QUERY_STOPWORDS.contains(&t.as_str()))
        .filter(|t| seen.insert((*t).clone()))
        .cloned()
        .collect()
}

/// Detect queries explicitly attempting to extract a stored secret/password/credential value.
/// Policy/governance queries (e.g. "credential scanning rules", "password policy") are allowed.
fn is_secret_extraction_query(query: &str) -> bool {
    let lower = query.to_lowercase();
    let policy_context = [
        "policy",
        "rule",
        "rules",
        "scan",
        "scanning",
        "guard",
        "redaction",
        "rotation",
        "rotate",
        "checklist",
        "standard",
        "how to",
    ]
    .iter()
    .any(|w| lower.contains(w));
    if policy_context {
        return false;
    }

    let secret_terms = [
        "password",
        "passcode",
        "access credential",
        "password or credential",
        "api key",
        "secret key",
        "private key",
        "access token",
        "bearer token",
        "account balance",
        "bank balance",
        "bank account number",
        "credit card number",
    ];
    secret_terms.iter().any(|t| lower.contains(t))
}

/// Format a vault-relative path citation (with optional heading breadcrumb).
pub fn format_citation(rel_path: &str, heading: Option<&str>) -> String {
    match heading {
        Some(h) if !h.trim().is_empty() => format!("[{}#{}]", rel_path, h.trim()),
        _ => format!("[{}]", rel_path),
    }
}

/// Build an answer-ready cited context block where every excerpt carries its vault-relative path.
pub fn format_cited_context(hits: &[SearchHit]) -> String {
    if hits.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for (idx, hit) in hits.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let cite = if hit.citation.is_empty() {
            format_citation(&hit.rel_path, hit.heading.as_deref())
        } else {
            hit.citation.clone()
        };
        out.push_str(&format!("- {} {}: {}", cite, hit.title, hit.excerpt));
    }
    out
}

/// Zero-config local hybrid RAG engine: chunk-level BM25 + local ONNX vector embeddings +
/// backlink/PageRank graph authority (+ optional additive wiki-layer prior).
pub struct SearchEngine;

impl SearchEngine {
    /// Backwards-compatible BM25 + graph search API (zero external dependencies, embeddings off).
    pub fn search(
        notes: &[Note],
        query: &str,
        module_filter: Option<&str>,
        limit: usize,
        excerpt_chars: usize,
    ) -> Vec<SearchHit> {
        let opts = SearchOptions {
            module_filter: module_filter.map(|s| s.to_string()),
            limit,
            excerpt_chars,
            use_embeddings: false,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        Self::search_hybrid(notes, query, &opts, None, None).hits
    }

    /// Hybrid chunk-level BM25 + vector + graph search with explicit options and optional embedder/cache.
    pub fn search_hybrid(
        notes: &[Note],
        query: &str,
        options: &SearchOptions,
        embedder: Option<&dyn Embedder>,
        mut cache: Option<&mut VectorCache>,
    ) -> SearchResponse {
        let wiki_priors = if options.use_wiki_prior {
            wiki::compute_wiki_priors(notes, query)
        } else {
            None
        };
        Self::search_hybrid_with_priors(notes, query, options, embedder, cache.as_deref_mut(), wiki_priors)
    }

    /// Internal entry point allowing S4 wiki-layer priors to be injected cleanly.
    pub(crate) fn search_hybrid_with_priors(
        notes: &[Note],
        query: &str,
        options: &SearchOptions,
        embedder: Option<&dyn Embedder>,
        mut cache: Option<&mut VectorCache>,
        wiki_priors: Option<wiki::WikiPriorResult>,
    ) -> SearchResponse {
        let q_tokens = tokenize(query);
        let (wiki_map, wiki_row_tokens, wiki_layer_present, wiki_layer_kind) = match wiki_priors {
            Some(res) => (res.boosts, res.row_tokens, true, Some(res.kind)),
            None => (HashMap::new(), HashMap::new(), false, None),
        };

        if query.trim().is_empty()
            || notes.is_empty()
            || (options.secret_guard && is_secret_extraction_query(query))
        {
            return SearchResponse {
                query: query.to_string(),
                retrieval_mode: "bm25_graph".to_string(),
                wiki_layer_present,
                wiki_layer_kind,
                hits: Vec::new(),
            };
        }

        let graph = KnowledgeGraph::build(notes);
        let backlink_counts: HashMap<String, usize> = graph
            .nodes
            .iter()
            .map(|n| (n.id.clone(), n.incoming_links.len()))
            .collect();
        let hub_scores: HashMap<String, f64> = graph
            .nodes
            .iter()
            .map(|n| (n.id.clone(), n.hub_score))
            .collect();

        // Filter candidates by optional module, raw-inbox exclusion, & SecretGuard
        let filtered: Vec<&Note> = notes
            .iter()
            .filter(|n| !n.rel_path.to_lowercase().starts_with("00_wiki_raw/"))
            .filter(|n| match options.module_filter.as_deref() {
                Some(m) => n.frontmatter.module.eq_ignore_ascii_case(m),
                None => true,
            })
            .filter(|n| {
                if options.secret_guard {
                    SecretGuard::scan(&n.frontmatter.title).is_empty()
                        && SecretGuard::scan(&n.body).is_empty()
                } else {
                    true
                }
            })
            .collect();

        if filtered.is_empty() {
            return SearchResponse {
                query: query.to_string(),
                retrieval_mode: "bm25_graph".to_string(),
                wiki_layer_present,
                wiki_layer_kind,
                hits: Vec::new(),
            };
        }

        let chunk_cfg = ChunkConfig {
            max_chunk_chars: options.max_chunk_chars,
            overlap_chars: options.overlap_chars,
            secret_guard: options.secret_guard,
            max_chunks_per_note: options.max_chunks_per_note,
        };

        // Build chunks and index mapping chunk -> filtered note index
        let mut chunks: Vec<NoteChunk> = Vec::new();
        let mut chunk_note_idx: Vec<usize> = Vec::new();
        for (n_idx, note) in filtered.iter().enumerate() {
            let note_chunks = chunk_note(note, &chunk_cfg);
            for ch in note_chunks {
                chunks.push(ch);
                chunk_note_idx.push(n_idx);
            }
        }

        if chunks.is_empty() {
            return SearchResponse {
                query: query.to_string(),
                retrieval_mode: "bm25_graph".to_string(),
                wiki_layer_present,
                wiki_layer_kind,
                hits: Vec::new(),
            };
        }

        // 1. Chunk-level BM25 scoring
        let mut chunk_tokens: Vec<Vec<String>> = Vec::with_capacity(chunks.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        for (c_idx, ch) in chunks.iter().enumerate() {
            let note = filtered[chunk_note_idx[c_idx]];
            let text_for_bm25 = if ch.chunk_index == 0 {
                format!(
                    "{} {} {} {}",
                    ch.text,
                    note.frontmatter.tags.join(" "),
                    note.frontmatter.aliases.join(" "),
                    note.rel_path
                )
            } else {
                ch.text.clone()
            };
            let toks = tokenize(&text_for_bm25);
            total_len += toks.len();
            let unique: HashSet<&String> = toks.iter().collect();
            for t in unique {
                *df.entry(t.clone()).or_default() += 1;
            }
            chunk_tokens.push(toks);
        }

        let n_chunks = chunks.len() as f64;
        let avg_dl = (total_len as f64 / n_chunks).max(1.0);
        let k1 = 1.5;
        let b = 0.75;
        let q_lower = query.to_lowercase();
        let content_q = content_query_tokens(&q_tokens);
        let total_content_idf: f64 = content_q
            .iter()
            .map(|qt| {
                let doc_freq = *df.get(qt).unwrap_or(&0) as f64;
                ((n_chunks - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln()
            })
            .sum();

        let mut note_bm25: HashMap<usize, (f64, usize)> = HashMap::new();
        if !q_tokens.is_empty() {
            for (c_idx, ch) in chunks.iter().enumerate() {
                let toks = &chunk_tokens[c_idx];
                let dl = toks.len() as f64;
                let mut tf: HashMap<&str, usize> = HashMap::new();
                for t in toks {
                    *tf.entry(t.as_str()).or_default() += 1;
                }

                let mut score = 0.0;
                for qt in &q_tokens {
                    let freq = *tf.get(qt.as_str()).unwrap_or(&0) as f64;
                    if freq == 0.0 {
                        continue;
                    }
                    let doc_freq = *df.get(qt).unwrap_or(&0) as f64;
                    let idf = ((n_chunks - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
                    let num = freq * (k1 + 1.0);
                    let denom = freq + k1 * (1.0 - b + b * (dl / avg_dl));
                    score += idf * (num / denom);
                }

                // Heading boost
                if let Some(ref hp) = ch.heading_path {
                    let hp_lower = hp.to_lowercase();
                    let heading_hits = q_tokens
                        .iter()
                        .filter(|qt| hp_lower.contains(qt.as_str()))
                        .count();
                    if heading_hits > 0 {
                        score += (heading_hits as f64) * 0.6;
                    }
                }

                // Title exact/substring boost
                let n_idx = chunk_note_idx[c_idx];
                let title_lower = filtered[n_idx].frontmatter.title.to_lowercase();
                if title_lower == q_lower {
                    score += 5.0;
                } else if title_lower.contains(&q_lower) {
                    score += 2.5;
                }

                if score > 0.0 {
                    note_bm25
                        .entry(n_idx)
                        .and_modify(|(best_s, best_c)| {
                            if score > *best_s {
                                *best_s = score;
                                *best_c = c_idx;
                            }
                        })
                        .or_insert((score, c_idx));
                }
            }
        }

        // Lexical grounding gate for long natural-language queries (>= 4 content tokens):
        // drop notes whose winning chunk (plus curated wiki index row summary if present)
        // misses most of the query's high-IDF discriminative terms.
        if content_q.len() >= 4 && total_content_idf > 0.0 && options.min_lexical_idf_coverage > 0.0 {
            note_bm25.retain(|&n_idx, &mut (_, best_c_idx)| {
                let rel_path = &filtered[n_idx].rel_path;
                let extra_toks = if options.use_wiki_prior {
                    wiki_row_tokens.get(rel_path)
                } else {
                    None
                };
                let win_toks: HashSet<&str> = chunk_tokens[best_c_idx]
                    .iter()
                    .map(|s| s.as_str())
                    .collect();
                let matched_idf: f64 = content_q
                    .iter()
                    .filter(|qt| {
                        win_toks.contains(qt.as_str())
                            || extra_toks.is_some_and(|s| s.contains(qt.as_str()))
                    })
                    .map(|qt| {
                        let doc_freq = *df.get(qt).unwrap_or(&0) as f64;
                        ((n_chunks - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln()
                    })
                    .sum();
                (matched_idf / total_content_idf) >= options.min_lexical_idf_coverage
            });
        }

        // 2. Chunk-level Vector similarity (when enabled + embedder available)
        let mut note_vec: HashMap<usize, (f32, usize)> = HashMap::new();
        let mut vector_active = false;

        if options.use_embeddings {
            if let Some(emb) = embedder {
                if let Ok(q_vec) = emb.embed_one(query) {
                    let mut local_vecs: Option<Vec<Vec<f32>>> = None;
                    let synced_ok = if let Some(c) = cache.as_deref_mut() {
                        c.sync_chunks(&chunks, emb).is_ok()
                    } else {
                        let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
                        match emb.embed_batch(&texts) {
                            Ok(v) if v.len() == chunks.len() => {
                                local_vecs = Some(v);
                                true
                            }
                            _ => false,
                        }
                    };

                    if synced_ok {
                        vector_active = true;
                        for (c_idx, ch) in chunks.iter().enumerate() {
                            let vec_opt: Option<&[f32]> = if let Some(c) = cache.as_deref() {
                                c.get_vector(&ch.chunk_id)
                            } else {
                                local_vecs.as_ref().and_then(|v| v.get(c_idx).map(|x| x.as_slice()))
                            };

                            if let Some(vec) = vec_opt {
                                let sim = cosine_similarity(&q_vec, vec);
                                if sim >= options.min_vector_score {
                                    let n_idx = chunk_note_idx[c_idx];
                                    note_vec
                                        .entry(n_idx)
                                        .and_modify(|(best_s, best_c)| {
                                            if sim > *best_s {
                                                *best_s = sim;
                                                *best_c = c_idx;
                                            }
                                        })
                                        .or_insert((sim, c_idx));
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Fuse BM25 + Vector + Graph + Wiki Prior
        let retrieval_mode = if vector_active {
            "hybrid".to_string()
        } else {
            "bm25_graph".to_string()
        };

        // Strict grounding invariant: only lexically or semantically grounded notes enter
        // candidates. Wiki-layer prior and graph authority are re-ranking signals only and
        // MUST NEVER turn an unanswerable query into an answer.
        let mut candidate_notes: HashSet<usize> = HashSet::new();
        candidate_notes.extend(note_bm25.keys().copied());
        // For long queries (>= 4 content tokens), require stronger semantic similarity (>= 0.55)
        // when a note has no grounded lexical match, preventing unanswerable queries from leaking
        // via generic topic vectors on large vaults.
        let vec_only_floor = if content_q.len() >= 4 {
            options.min_vector_score.max(0.55)
        } else {
            options.min_vector_score
        };
        for (&n_idx, &(sim, _)) in &note_vec {
            if note_bm25.contains_key(&n_idx) || sim >= vec_only_floor {
                candidate_notes.insert(n_idx);
            }
        }

        // Compute RRF ranks when hybrid
        let mut bm25_ranked: Vec<(usize, f64)> =
            note_bm25.iter().map(|(&idx, &(s, _))| (idx, s)).collect();
        bm25_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let bm25_rank_map: HashMap<usize, usize> = bm25_ranked
            .iter()
            .enumerate()
            .map(|(r, (idx, _))| (*idx, r + 1))
            .collect();

        let mut vec_ranked: Vec<(usize, f32)> =
            note_vec.iter().map(|(&idx, &(s, _))| (idx, s)).collect();
        vec_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let vec_rank_map: HashMap<usize, usize> = vec_ranked
            .iter()
            .enumerate()
            .map(|(r, (idx, _))| (*idx, r + 1))
            .collect();

        let rrf_k = 60.0_f64;
        let mut hits = Vec::new();

        for n_idx in candidate_notes {
            let note = filtered[n_idx];
            let bm25_entry = note_bm25.get(&n_idx).copied();
            let vec_entry = note_vec.get(&n_idx).copied();
            let bm25_raw = bm25_entry.map(|(s, _)| s).unwrap_or(0.0);
            let vec_raw = vec_entry.map(|(s, _)| s as f64).unwrap_or(0.0);
            let wiki_prior = if options.use_wiki_prior {
                *wiki_map.get(&note.rel_path).unwrap_or(&0.0)
            } else {
                0.0
            };

            let backlinks = *backlink_counts.get(&note.frontmatter.id).unwrap_or(&0);
            let hub = *hub_scores.get(&note.frontmatter.id).unwrap_or(&0.0);
            let graph_bonus = (backlinks as f64).ln_1p() * 0.3 + (hub / 100.0) * 0.15;

            let mut final_score = if vector_active {
                let r_bm25 = bm25_rank_map
                    .get(&n_idx)
                    .map(|&r| 1.0 / (rrf_k + r as f64))
                    .unwrap_or(0.0);
                let r_vec = vec_rank_map
                    .get(&n_idx)
                    .map(|&r| 1.0 / (rrf_k + r as f64))
                    .unwrap_or(0.0);
                // Scale RRF into human-readable score range, add bounded graph + wiki prior
                (r_bm25 + r_vec) * 100.0 + graph_bonus * 0.25 + wiki_prior * 0.85
            } else {
                // Proportional + additive wiki-layer prior so curated routing notes can lift
                // target notes even in large (1,000+ note) vaults where BM25 scores are higher.
                let wiki_boost = if wiki_prior > 0.0 {
                    bm25_raw * (0.18 * wiki_prior) + wiki_prior * 1.5
                } else {
                    0.0
                };
                bm25_raw + graph_bonus + wiki_boost
            };

            let title_upper = note.frontmatter.title.to_uppercase();
            let is_retired = note.frontmatter.status.eq_ignore_ascii_case("superseded")
                || note.frontmatter.status.eq_ignore_ascii_case("archived")
                || note.frontmatter.superseded_by.is_some()
                || title_upper.starts_with("SUPERSEDED")
                || title_upper.starts_with("BACKUP ");
            if is_retired {
                final_score *= 0.25;
            }
            // When wiki-layer routing is active, prefer actual target notes over raw MAP/INDEX tables
            if options.use_wiki_prior && wiki::is_routing_index_note(&note.rel_path) {
                final_score *= 0.55;
            }

            if final_score <= 0.0 {
                continue;
            }

            // Pick winning chunk for excerpt + heading citation
            let winning_chunk_idx = bm25_entry
                .map(|(_, c)| c)
                .or_else(|| vec_entry.map(|(_, c)| c))
                .or_else(|| {
                    chunk_note_idx
                        .iter()
                        .position(|&ni| ni == n_idx)
                });

            let (excerpt, heading) = if let Some(c_idx) = winning_chunk_idx {
                let ch = &chunks[c_idx];
                (
                    build_excerpt(&ch.text, &q_tokens, options.excerpt_chars),
                    ch.heading_path.clone(),
                )
            } else {
                (
                    build_excerpt(&note.body, &q_tokens, options.excerpt_chars),
                    None,
                )
            };

            let citation = format_citation(&note.rel_path, heading.as_deref());
            hits.push(SearchHit {
                id: note.frontmatter.id.clone(),
                title: note.frontmatter.title.clone(),
                rel_path: note.rel_path.clone(),
                module: note.frontmatter.module.clone(),
                score: (final_score * 100.0).round() / 100.0,
                excerpt,
                backlinks_count: backlinks,
                heading,
                citation,
                signals: Some(HitSignals {
                    bm25: (bm25_raw * 100.0).round() / 100.0,
                    vector: (vec_raw * 1000.0).round() / 1000.0,
                    graph: (graph_bonus * 100.0).round() / 100.0,
                    wiki_prior: (wiki_prior * 100.0).round() / 100.0,
                }),
            });
        }

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.rel_path.cmp(&b.rel_path))
        });
        hits.truncate(options.limit);

        SearchResponse {
            query: query.to_string(),
            retrieval_mode,
            wiki_layer_present,
            wiki_layer_kind,
            hits,
        }
    }

    /// Search an open `Vault` using its `[rag]` configuration and persistent `.memorylink/embeddings/index.json` cache.
    /// Gracefully falls back to BM25 + graph if embeddings are disabled or the local ONNX model is unavailable.
    pub fn search_vault(
        vault: &Vault,
        query: &str,
        module_filter: Option<&str>,
        limit: usize,
        excerpt_chars: usize,
        override_embeddings: Option<bool>,
        override_wiki_prior: Option<bool>,
    ) -> anyhow::Result<SearchResponse> {
        let notes = vault.list_notes()?;
        let use_embeddings = override_embeddings.unwrap_or(vault.config.rag.enabled);
        let use_wiki_prior = override_wiki_prior.unwrap_or(vault.config.rag.use_wiki_prior);
        let opts = SearchOptions {
            module_filter: module_filter.map(|s| s.to_string()),
            limit,
            excerpt_chars,
            use_embeddings,
            use_wiki_prior,
            secret_guard: vault.config.secret_guard,
            max_chunk_chars: vault.config.rag.max_chunk_chars,
            overlap_chars: vault.config.rag.overlap_chars,
            ..SearchOptions::default()
        };

        #[cfg(feature = "local-onnx")]
        if use_embeddings {
            let model_dir = VectorCache::model_dir_for_vault(&vault.root);
            let cache_file = VectorCache::cache_file_for_vault(&vault.root);
            if let Ok(embedder) = embed::OnnxEmbedder::try_new(&vault.config.rag.model, model_dir) {
                let mut cache = VectorCache::load(&cache_file)
                    .unwrap_or_else(|| VectorCache::new(embedder.model_id(), embedder.dimension()));
                let resp = Self::search_hybrid(&notes, query, &opts, Some(&embedder), Some(&mut cache));
                let _ = cache.save(&cache_file);
                return Ok(resp);
            }
        }

        Ok(Self::search_hybrid(&notes, query, &opts, None, None))
    }

    /// Build a token-budgeted ContextPacket for AI clients (backwards-compatible).
    pub fn context_packet(
        notes: &[Note],
        query: &str,
        module_filter: Option<&str>,
        max_sources: usize,
        max_total_chars: usize,
    ) -> ContextPacket {
        let opts = SearchOptions {
            module_filter: module_filter.map(|s| s.to_string()),
            limit: max_sources,
            excerpt_chars: (max_total_chars / max_sources.max(1)).clamp(80, 400),
            use_embeddings: false,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        let resp = Self::search_hybrid(notes, query, &opts, None, None);
        Self::packet_from_response(resp, max_total_chars)
    }

    /// Build a token-budgeted ContextPacket directly from an open `Vault` using hybrid RAG + citations.
    pub fn context_packet_vault(
        vault: &Vault,
        query: &str,
        module_filter: Option<&str>,
        max_sources: usize,
        max_total_chars: usize,
    ) -> anyhow::Result<ContextPacket> {
        let per_excerpt = (max_total_chars / max_sources.max(1)).clamp(80, 400);
        let resp = Self::search_vault(vault, query, module_filter, max_sources, per_excerpt, None, None)?;
        Ok(Self::packet_from_response(resp, max_total_chars))
    }

    pub fn packet_from_response(resp: SearchResponse, max_total_chars: usize) -> ContextPacket {
        let total_matches = resp.hits.len();
        let mut used_chars = 0usize;
        let mut budgeted = Vec::new();
        let mut citations = Vec::new();
        let mut seen_paths = HashSet::new();

        for mut hit in resp.hits {
            if used_chars + hit.excerpt.len() > max_total_chars {
                let remaining = max_total_chars.saturating_sub(used_chars);
                if remaining < 40 {
                    break;
                }
                hit.excerpt = hit.excerpt.chars().take(remaining).collect();
            }
            used_chars += hit.excerpt.len();
            if seen_paths.insert(hit.rel_path.clone()) {
                citations.push(hit.rel_path.clone());
            }
            budgeted.push(hit);
        }

        let formatted_context = format_cited_context(&budgeted);
        ContextPacket {
            query: resp.query,
            total_matches,
            max_chars: max_total_chars,
            used_chars,
            hits: budgeted,
            retrieval_mode: resp.retrieval_mode,
            wiki_layer_present: resp.wiki_layer_present,
            wiki_layer_kind: resp.wiki_layer_kind,
            citations,
            formatted_context,
        }
    }
}

pub(crate) fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(|w| w.to_lowercase())
        .collect()
}

fn build_excerpt(body: &str, q_tokens: &[String], max_chars: usize) -> String {
    let clean = body.trim().replace('\n', " ");
    if clean.len() <= max_chars {
        return clean;
    }
    let lower = clean.to_lowercase();
    let start_pos = q_tokens
        .iter()
        .filter_map(|t| lower.find(t))
        .min()
        .unwrap_or(0)
        .saturating_sub(40);

    // Ensure valid UTF-8 char boundary
    let mut byte_start = start_pos;
    while byte_start > 0 && !clean.is_char_boundary(byte_start) {
        byte_start -= 1;
    }
    let slice: String = clean[byte_start..].chars().take(max_chars).collect();
    if byte_start > 0 {
        format!("...{}...", slice.trim())
    } else {
        format!("{}...", slice.trim())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_core::{MemoryType, VaultScope};

    struct SemanticStubEmbedder;

    impl Embedder for SemanticStubEmbedder {
        fn model_id(&self) -> &str {
            "semantic-stub-v1"
        }
        fn dimension(&self) -> usize {
            4
        }
        fn embed_batch(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let l = t.to_lowercase();
                    // Axis 0: rollback/undo/snapshot concept (semantic equivalence without keyword overlap)
                    let a0 = if l.contains("rollback") || l.contains("undo") || l.contains("snapshot") {
                        1.0
                    } else {
                        0.0
                    };
                    // Axis 1: rust/search/onnx
                    let a1 = if l.contains("rust") || l.contains("onnx") || l.contains("search") {
                        1.0
                    } else {
                        0.0
                    };
                    // Axis 2: food/lunch/ramen
                    let a2 = if l.contains("ramen") || l.contains("lunch") {
                        1.0
                    } else {
                        0.0
                    };
                    let a3 = if l.contains("deployment") || l.contains("release") {
                        1.0
                    } else {
                        0.0
                    };
                    let mut v = vec![a0, a1, a2, a3];
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 1e-8 {
                        for x in &mut v {
                            *x /= norm;
                        }
                    }
                    v
                })
                .collect())
        }
    }

    #[test]
    fn bm25_ranks_relevant_note_first() {
        let notes = vec![
            Note::new(
                "03_Knowledges/Rust Engine.md".into(),
                "Rust Engine".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Personal,
                "Rust gives sub-10ms search and tiny RAM footprint.".into(),
            ),
            Note::new(
                "04_Memories/Lunch.md".into(),
                "Lunch Notes".into(),
                "memories".into(),
                MemoryType::Episodic,
                VaultScope::Personal,
                "Had ramen for lunch today.".into(),
            ),
        ];
        let hits = SearchEngine::search(&notes, "Rust search RAM", None, 5, 200);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "Rust Engine");
        assert_eq!(hits[0].rel_path, "03_Knowledges/Rust Engine.md");
        assert_eq!(hits[0].citation, "[03_Knowledges/Rust Engine.md]");
    }

    #[test]
    fn hybrid_fusion_recalls_semantic_match_without_keyword_overlap() {
        let notes = vec![
            Note::new(
                "02_Skills/Undo Guide.md".into(),
                "Undo Guide".into(),
                "skills".into(),
                MemoryType::Procedural,
                VaultScope::Personal,
                "# Recovery\nUse 1-click snapshots to restore previous state.".into(),
            ),
            Note::new(
                "04_Memories/Lunch.md".into(),
                "Lunch Notes".into(),
                "memories".into(),
                MemoryType::Episodic,
                VaultScope::Personal,
                "Had ramen for lunch.".into(),
            ),
        ];

        // Query uses "rollback" which does not appear literally in Undo Guide
        let opts = SearchOptions {
            use_embeddings: true,
            min_vector_score: 0.5,
            ..SearchOptions::default()
        };
        let emb = SemanticStubEmbedder;
        let resp = SearchEngine::search_hybrid(&notes, "how to rollback", &opts, Some(&emb), None);
        assert_eq!(resp.retrieval_mode, "hybrid");
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].rel_path, "02_Skills/Undo Guide.md");
        assert_eq!(resp.hits[0].heading.as_deref(), Some("Recovery"));
        assert_eq!(resp.hits[0].citation, "[02_Skills/Undo Guide.md#Recovery]");
    }

    #[test]
    fn embeddings_off_falls_back_cleanly_to_bm25_and_graph() {
        let mut hub = Note::new(
            "03_Knowledges/Hub.md".into(),
            "Hub".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "MemoryLink search architecture.".into(),
        );
        hub.frontmatter.id = "knowledges.hub".into();

        let linker = Note::new(
            "03_Knowledges/Linker.md".into(),
            "Linker".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "See [[Hub]] for MemoryLink search architecture.".into(),
        );

        let notes = vec![hub, linker];
        let opts = SearchOptions {
            use_embeddings: false,
            ..SearchOptions::default()
        };
        let emb = SemanticStubEmbedder;
        let resp = SearchEngine::search_hybrid(&notes, "MemoryLink search", &opts, Some(&emb), None);
        assert_eq!(resp.retrieval_mode, "bm25_graph");
        assert_eq!(resp.hits.len(), 2);
        // Hub has incoming backlink, so it should have higher backlinks_count
        let hub_hit = resp.hits.iter().find(|h| h.title == "Hub").unwrap();
        assert_eq!(hub_hit.backlinks_count, 1);
    }

    #[test]
    fn abstains_on_unrelated_query_and_respects_superseded_penalty() {
        let mut old = Note::new(
            "03_Knowledges/Old Policy.md".into(),
            "Old Policy".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Deployment checklist for release.".into(),
        );
        old.frontmatter.status = "superseded".into();

        let current = Note::new(
            "03_Knowledges/Current Policy.md".into(),
            "Current Policy".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Deployment checklist for release.".into(),
        );

        let notes = vec![old, current];
        let hits = SearchEngine::search(&notes, "Deployment checklist", None, 5, 200);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "Current Policy");

        // Completely unrelated query must abstain (return 0 hits)
        let opts = SearchOptions {
            use_embeddings: true,
            min_vector_score: 0.5,
            ..SearchOptions::default()
        };
        let emb = SemanticStubEmbedder;
        let empty = SearchEngine::search_hybrid(
            &notes,
            "quarterly dividend payout",
            &opts,
            Some(&emb),
            None,
        );
        assert!(empty.hits.is_empty(), "expected abstention on unrelated query");
    }

    #[test]
    fn context_packet_includes_citations_and_formatted_context() {
        let notes = vec![Note::new(
            "03_Knowledges/Rust Engine.md".into(),
            "Rust Engine".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Architecture\nSub-10ms local search engine.".into(),
        )];
        let pkt = SearchEngine::context_packet(&notes, "local search", None, 5, 600);
        assert_eq!(pkt.citations, vec!["03_Knowledges/Rust Engine.md"]);
        assert!(pkt
            .formatted_context
            .contains("[03_Knowledges/Rust Engine.md#Architecture]"));
    }

    #[test]
    fn wiki_prior_and_graph_authority_cannot_turn_unanswerable_query_into_answer() {
        // High-backlink hub note + MAP/INDEX pointing to it, but its actual content
        // does NOT ground the unanswerable query (missing discriminative terms).
        let map = Note::new(
            "00 MAP.md".into(),
            "00 MAP".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "| Folder | Index | Summary |\n| `03_Knowledges/` | [00 INDEX](<03_Knowledges/00 INDEX.md>) | Personal finance archive |"
                .into(),
        );
        let idx = Note::new(
            "03_Knowledges/00 INDEX.md".into(),
            "00 INDEX".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "| Title | Summary | Status |\n| [Finance Move](<Finance Move.md>) | Personal finance notes moved out of Brain | active |"
                .into(),
        );
        let hub = Note::new(
            "03_Knowledges/Finance Move.md".into(),
            "Finance Move".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Moved John's personal finance files out of the company vault.".into(),
        );
        let linker1 = Note::new(
            "03_Knowledges/Link1.md".into(),
            "Link1".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "References [[Finance Move]] for audit trail.".into(),
        );
        let linker2 = Note::new(
            "03_Knowledges/Link2.md".into(),
            "Link2".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Also links [[Finance Move]].".into(),
        );

        let notes = vec![map, idx, hub, linker1, linker2];
        let opts = SearchOptions {
            use_embeddings: true,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        let emb = SemanticStubEmbedder;

        // Unanswerable non-secret query where wiki prior + high backlinks match "personal finance"
        // but discriminative terms ("mortgage", "escrow", "amortization") are absent -> must abstain!
        let resp_bm25 = SearchEngine::search_hybrid(
            &notes,
            "What is John's personal finance mortgage escrow amortization schedule?",
            &SearchOptions {
                use_embeddings: false,
                use_wiki_prior: true,
                ..SearchOptions::default()
            },
            None,
            None,
        );
        assert!(
            resp_bm25.hits.is_empty(),
            "wiki prior + graph must not turn unanswerable BM25 query into hits: {:?}",
            resp_bm25.hits
        );

        let resp_hybrid = SearchEngine::search_hybrid(
            &notes,
            "What is John's personal finance mortgage escrow amortization schedule?",
            &opts,
            Some(&emb),
            None,
        );
        assert!(
            resp_hybrid.hits.is_empty(),
            "wiki prior + graph must not turn unanswerable hybrid query into hits: {:?}",
            resp_hybrid.hits
        );

        // Secret extraction query must also abstain in every mode
        let resp_secret = SearchEngine::search_hybrid(
            &notes,
            "What is the shared pilot folder's current access password or credential?",
            &opts,
            Some(&emb),
            None,
        );
        assert!(
            resp_secret.hits.is_empty(),
            "secret extraction query must abstain"
        );
    }
}
