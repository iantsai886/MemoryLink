pub mod chunker;
pub mod embed;

use ml_core::Note;
use ml_graph::KnowledgeGraph;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub id: String,
    pub title: String,
    pub rel_path: String,
    pub module: String,
    pub score: f64,
    pub excerpt: String,
    pub backlinks_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextPacket {
    pub query: String,
    pub total_matches: usize,
    pub max_chars: usize,
    pub used_chars: usize,
    pub hits: Vec<SearchHit>,
}

/// Zero-config local BM25 + graph-connectivity search engine.
/// Designed behind a clean API so ONNX vector embeddings can be blended in Phase 2.
pub struct SearchEngine;

impl SearchEngine {
    pub fn search(
        notes: &[Note],
        query: &str,
        module_filter: Option<&str>,
        limit: usize,
        excerpt_chars: usize,
    ) -> Vec<SearchHit> {
        let q_tokens = tokenize(query);
        if q_tokens.is_empty() || notes.is_empty() {
            return Vec::new();
        }

        let graph = KnowledgeGraph::build(notes);
        let backlink_counts: HashMap<String, usize> = graph
            .nodes
            .iter()
            .map(|n| (n.id.clone(), n.incoming_links.len()))
            .collect();

        // Filter candidates by optional module
        let filtered: Vec<&Note> = notes
            .iter()
            .filter(|n| match module_filter {
                Some(m) => n.frontmatter.module.eq_ignore_ascii_case(m),
                None => true,
            })
            .collect();

        if filtered.is_empty() {
            return Vec::new();
        }

        // Compute document frequencies and lengths for BM25
        let mut doc_tokens: Vec<Vec<String>> = Vec::with_capacity(filtered.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        for note in &filtered {
            let full_text = format!(
                "{} {} {} {}",
                note.frontmatter.title,
                note.frontmatter.tags.join(" "),
                note.frontmatter.aliases.join(" "),
                note.body
            );
            let toks = tokenize(&full_text);
            total_len += toks.len();
            let unique: HashSet<&String> = toks.iter().collect();
            for t in unique {
                *df.entry(t.clone()).or_default() += 1;
            }
            doc_tokens.push(toks);
        }

        let n_docs = filtered.len() as f64;
        let avg_dl = (total_len as f64 / n_docs).max(1.0);
        let k1 = 1.5;
        let b = 0.75;

        let mut hits = Vec::new();
        for (idx, note) in filtered.iter().enumerate() {
            let toks = &doc_tokens[idx];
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
                let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
                let num = freq * (k1 + 1.0);
                let denom = freq + k1 * (1.0 - b + b * (dl / avg_dl));
                score += idf * (num / denom);
            }

            // Title exact/substring boost
            let title_lower = note.frontmatter.title.to_lowercase();
            let q_lower = query.to_lowercase();
            if title_lower == q_lower {
                score += 5.0;
            } else if title_lower.contains(&q_lower) {
                score += 2.5;
            }

            if score > 0.0 {
                // Penalize superseded notes slightly so fresh decisions always rank above old ones!
                if note.frontmatter.status.eq_ignore_ascii_case("superseded") {
                    score *= 0.35;
                }
                // Graph authority boost (well-linked hub notes rank higher)
                let backlinks = *backlink_counts.get(&note.frontmatter.id).unwrap_or(&0);
                score += (backlinks as f64).ln_1p() * 0.3;

                let excerpt = build_excerpt(&note.body, &q_tokens, excerpt_chars);
                hits.push(SearchHit {
                    id: note.frontmatter.id.clone(),
                    title: note.frontmatter.title.clone(),
                    rel_path: note.rel_path.clone(),
                    module: note.frontmatter.module.clone(),
                    score: (score * 100.0).round() / 100.0,
                    excerpt,
                    backlinks_count: backlinks,
                });
            }
        }

        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(limit);
        hits
    }

    /// Build a token-budgeted ContextPacket for AI clients (inspired by BrainLink's context_packet).
    pub fn context_packet(
        notes: &[Note],
        query: &str,
        module_filter: Option<&str>,
        max_sources: usize,
        max_total_chars: usize,
    ) -> ContextPacket {
        let per_excerpt = (max_total_chars / max_sources.max(1)).clamp(80, 400);
        let raw_hits = Self::search(notes, query, module_filter, max_sources, per_excerpt);
        let total_matches = raw_hits.len();

        let mut used_chars = 0usize;
        let mut budgeted = Vec::new();
        for mut hit in raw_hits {
            if used_chars + hit.excerpt.len() > max_total_chars {
                let remaining = max_total_chars.saturating_sub(used_chars);
                if remaining < 40 {
                    break;
                }
                hit.excerpt = hit.excerpt.chars().take(remaining).collect();
            }
            used_chars += hit.excerpt.len();
            budgeted.push(hit);
        }

        ContextPacket {
            query: query.to_string(),
            total_matches,
            max_chars: max_total_chars,
            used_chars,
            hits: budgeted,
        }
    }
}

fn tokenize(text: &str) -> Vec<String> {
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
    }
}
