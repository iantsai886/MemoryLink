use ml_core::Note;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Result of evaluating the optional wiki-layer prior against a query.
#[derive(Debug, Clone)]
pub struct WikiPriorResult {
    /// Map of vault-relative `rel_path` -> additive prior boost score.
    pub boosts: HashMap<String, f64>,
    /// Map of vault-relative `rel_path` -> tokens from the matching curated wiki/index row(s).
    pub row_tokens: HashMap<String, HashSet<String>>,
    /// Detected wiki convention: "addendum_a" or "native_moc".
    pub kind: String,
}

pub fn is_routing_index_note(rel_path: &str) -> bool {
    is_addendum_a_map(rel_path) || is_addendum_a_index(rel_path)
}

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what", "where",
    "when", "which", "who", "how", "does", "did", "can", "into", "about", "your", "our", "its",
    "not", "all", "any", "has", "have", "had", "been", "being", "will", "would", "should", "could",
    "note", "notes", "file", "files", "vault", "under", "most", "many", "must", "only",
];

fn content_tokens(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(|w| w.to_lowercase())
        .filter(|w| w.len() >= 2 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}

fn is_addendum_a_map(rel_path: &str) -> bool {
    rel_path.eq_ignore_ascii_case("00 MAP.md")
}

fn is_addendum_a_index(rel_path: &str) -> bool {
    let lower = rel_path.to_lowercase();
    lower == "00 index.md" || lower.ends_with("/00 index.md")
}

fn is_native_wiki_note(note: &Note) -> bool {
    let rel_lower = note.rel_path.to_lowercase();
    // Never treat the raw intake inbox as a curated wiki layer
    if rel_lower.starts_with("00_wiki_raw/") {
        return false;
    }
    if rel_lower == "00_memorylink_home.md"
        || rel_lower == "readme.md"
        || rel_lower.ends_with("/readme.md")
        || rel_lower.ends_with("/00_index.md")
        || rel_lower.ends_with("/index.md")
    {
        return true;
    }
    note.frontmatter
        .tags
        .iter()
        .any(|t| t.eq_ignore_ascii_case("moc") || t.eq_ignore_ascii_case("index"))
}

/// Extract Markdown links `[label](<target>)` or `[label](target)` and `[[Wikilink]]` targets from a line.
fn extract_line_targets(
    line: &str,
    base_dir: &str,
    title_to_path: &HashMap<String, String>,
    known_paths: &HashMap<String, String>,
) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;

    // 1. Markdown links: [label](<path>) or [label](path)
    while i < bytes.len() {
        if bytes[i] == b'[' && (i + 1 >= bytes.len() || bytes[i + 1] != b'[') {
            if let Some(close_br) = line[i + 1..].find("](") {
                let label_start = i + 1;
                let label_end = label_start + close_br;
                let after_open = label_end + 2;
                if let Some(close_paren) = line[after_open..].find(')') {
                    let label = line[label_start..label_end].trim();
                    let raw_target = line[after_open..after_open + close_paren]
                        .trim()
                        .trim_start_matches('<')
                        .trim_end_matches('>');
                    if !raw_target.starts_with("http://")
                        && !raw_target.starts_with("https://")
                        && raw_target.to_lowercase().ends_with(".md")
                    {
                        let resolved = resolve_rel_path(base_dir, raw_target);
                        let canonical = known_paths
                            .get(&resolved.to_lowercase())
                            .cloned()
                            .unwrap_or(resolved);
                        results.push((label.to_string(), canonical));
                    }
                    i = after_open + close_paren + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    // 2. Obsidian [[Wikilinks]]
    let mut pos = 0;
    while let Some(start) = line[pos..].find("[[") {
        let abs_start = pos + start + 2;
        if let Some(end) = line[abs_start..].find("]]") {
            let inner = line[abs_start..abs_start + end].trim();
            let target_title = inner
                .split('|')
                .next()
                .unwrap_or(inner)
                .split('#')
                .next()
                .unwrap_or(inner)
                .trim();
            if let Some(path) = title_to_path.get(&target_title.to_lowercase()) {
                results.push((target_title.to_string(), path.clone()));
            }
            pos = abs_start + end + 2;
        } else {
            break;
        }
    }

    results
}

fn resolve_rel_path(base_dir: &str, target: &str) -> String {
    let clean = target.replace('\\', "/");
    let clean = clean.strip_prefix("./").unwrap_or(&clean);
    if base_dir.is_empty() || clean.starts_with('/') {
        clean.trim_start_matches('/').to_string()
    } else {
        format!("{}/{}", base_dir.trim_end_matches('/'), clean)
    }
}

fn parent_dir(rel_path: &str) -> String {
    Path::new(rel_path)
        .parent()
        .and_then(|p| p.to_str())
        .unwrap_or("")
        .replace('\\', "/")
}

fn score_overlap(q_tokens: &HashSet<String>, line_tokens: &HashSet<String>, label_tokens: &HashSet<String>) -> f64 {
    if q_tokens.is_empty() || line_tokens.is_empty() {
        return 0.0;
    }
    let matched_line = q_tokens.iter().filter(|t| line_tokens.contains(*t)).count();
    let matched_label = q_tokens.iter().filter(|t| label_tokens.contains(*t)).count();
    if matched_line == 0 {
        return 0.0;
    }
    let coverage = matched_line as f64 / q_tokens.len() as f64;
    // Require meaningful signal so unrelated rows don't trigger false positives
    if matched_line < 2 && matched_label == 0 && coverage < 0.5 {
        return 0.0;
    }
    let label_bonus = (matched_label as f64) * 1.1;
    let raw = (matched_line as f64) * 0.75 + coverage * 2.0 + label_bonus;
    raw.min(6.0)
}

/// Compute optional wiki-layer prior boosts for a query.
/// - If Addendum A routing files (`00 MAP.md` / `*/00 INDEX.md`) exist, uses MAP -> INDEX -> note routing.
/// - Otherwise, if native MemoryLink wiki/MOC notes exist (excluding `00_Wiki_Raw/`), uses MOC/index routing.
/// - Returns `None` if no wiki layer is present in the vault.
pub fn compute_wiki_priors(notes: &[Note], query: &str) -> Option<WikiPriorResult> {
    let addendum_maps: Vec<&Note> = notes
        .iter()
        .filter(|n| is_addendum_a_map(&n.rel_path))
        .collect();
    let addendum_indexes: Vec<&Note> = notes
        .iter()
        .filter(|n| is_addendum_a_index(&n.rel_path))
        .collect();

    let has_addendum_a = !addendum_maps.is_empty() || !addendum_indexes.is_empty();
    let native_wikis: Vec<&Note> = if has_addendum_a {
        Vec::new()
    } else {
        notes.iter().filter(|n| is_native_wiki_note(n)).collect()
    };

    if !has_addendum_a && native_wikis.is_empty() {
        return None;
    }

    let kind = if has_addendum_a {
        "addendum_a".to_string()
    } else {
        "native_moc".to_string()
    };

    let q_tokens = content_tokens(query);
    if q_tokens.is_empty() {
        return Some(WikiPriorResult {
            boosts: HashMap::new(),
            row_tokens: HashMap::new(),
            kind,
        });
    }

    // Lookup tables for resolving wikilinks and case-insensitive paths
    let mut title_to_path: HashMap<String, String> = HashMap::new();
    let mut known_paths: HashMap<String, String> = HashMap::new();
    for n in notes {
        known_paths.insert(n.rel_path.to_lowercase(), n.rel_path.clone());
        title_to_path.insert(n.frontmatter.title.to_lowercase(), n.rel_path.clone());
        if let Some(stem) = Path::new(&n.rel_path).file_stem().and_then(|s| s.to_str()) {
            title_to_path
                .entry(stem.to_lowercase())
                .or_insert_with(|| n.rel_path.clone());
        }
        for alias in &n.frontmatter.aliases {
            title_to_path
                .entry(alias.to_lowercase())
                .or_insert_with(|| n.rel_path.clone());
        }
    }

    let mut boosts: HashMap<String, f64> = HashMap::new();
    let mut row_tokens: HashMap<String, HashSet<String>> = HashMap::new();

    if has_addendum_a {
        // Stage 1: Parse 00 MAP.md for folder priors and direct entry-note boosts
        let mut folder_priors: HashMap<String, f64> = HashMap::new();
        for map_note in &addendum_maps {
            let base = parent_dir(&map_note.rel_path);
            for line in map_note.body.lines() {
                let lower_line = line.to_lowercase();
                if lower_line.contains("| superseded |") || lower_line.contains("| archived |") {
                    continue;
                }
                let targets = extract_line_targets(line, &base, &title_to_path, &known_paths);
                if targets.is_empty() {
                    continue;
                }
                let line_toks = content_tokens(line);
                for (label, target_path) in targets {
                    let label_toks = content_tokens(&label);
                    let s = score_overlap(&q_tokens, &line_toks, &label_toks);
                    if s > 0.0 {
                        if is_addendum_a_index(&target_path) {
                            let folder = parent_dir(&target_path).to_lowercase();
                            folder_priors
                                .entry(folder)
                                .and_modify(|v| *v = v.max(s * 0.35))
                                .or_insert(s * 0.35);
                        } else if !is_addendum_a_map(&target_path) {
                            row_tokens
                                .entry(target_path.clone())
                                .or_default()
                                .extend(line_toks.iter().cloned());
                            boosts
                                .entry(target_path)
                                .and_modify(|v| *v = v.max(s * 1.15))
                                .or_insert(s * 1.15);
                        }
                    }
                }
            }
        }

        // Stage 2: Parse each folder's 00 INDEX.md
        for idx_note in &addendum_indexes {
            let base = parent_dir(&idx_note.rel_path);
            let folder_bonus = *folder_priors.get(&base.to_lowercase()).unwrap_or(&0.0);
            let mut current_heading = String::new();
            for line in idx_note.body.lines() {
                let trimmed = line.trim();
                if trimmed.starts_with('#') {
                    current_heading = trimmed.trim_start_matches('#').trim().to_string();
                    continue;
                }
                let lower_line = trimmed.to_lowercase();
                if lower_line.contains("| superseded |") || lower_line.contains("| archived |") {
                    continue;
                }
                let targets = extract_line_targets(trimmed, &base, &title_to_path, &known_paths);
                if targets.is_empty() {
                    continue;
                }
                let enriched_line = if current_heading.is_empty() {
                    trimmed.to_string()
                } else {
                    format!("{} {}", current_heading, trimmed)
                };
                let line_toks = content_tokens(&enriched_line);
                for (label, target_path) in targets {
                    if is_addendum_a_map(&target_path) || is_addendum_a_index(&target_path) {
                        continue;
                    }
                    let label_toks = content_tokens(&label);
                    let s = score_overlap(&q_tokens, &line_toks, &label_toks);
                    if s > 0.0 {
                        let total = (s + folder_bonus).min(6.5);
                        row_tokens
                            .entry(target_path.clone())
                            .or_default()
                            .extend(line_toks.iter().cloned());
                        boosts
                            .entry(target_path)
                            .and_modify(|v| *v = v.max(total))
                            .or_insert(total);
                    }
                }
            }
        }
    } else {
        // Native MemoryLink MOC / Home / folder README routing
        for wiki_note in &native_wikis {
            let base = parent_dir(&wiki_note.rel_path);
            let mut current_heading = String::new();
            for line in wiki_note.body.lines() {
                let trimmed = line.trim();
                if trimmed.starts_with('#') {
                    current_heading = trimmed.trim_start_matches('#').trim().to_string();
                    continue;
                }
                let targets = extract_line_targets(trimmed, &base, &title_to_path, &known_paths);
                if targets.is_empty() {
                    continue;
                }
                let enriched = if current_heading.is_empty() {
                    trimmed.to_string()
                } else {
                    format!("{} {}", current_heading, trimmed)
                };
                let line_toks = content_tokens(&enriched);
                for (label, target_path) in targets {
                    if target_path == wiki_note.rel_path {
                        continue;
                    }
                    let label_toks = content_tokens(&label);
                    let s = score_overlap(&q_tokens, &line_toks, &label_toks);
                    if s > 0.0 {
                        row_tokens
                            .entry(target_path.clone())
                            .or_default()
                            .extend(line_toks.iter().cloned());
                        boosts
                            .entry(target_path)
                            .and_modify(|v| *v = v.max(s))
                            .or_insert(s);
                    }
                }
            }
        }
    }

    Some(WikiPriorResult {
        boosts,
        row_tokens,
        kind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SearchEngine, SearchOptions};
    use ml_core::{MemoryType, VaultScope};

    fn make_note(rel_path: &str, title: &str, body: &str, tags: Vec<&str>) -> Note {
        let mut n = Note::new(
            rel_path.to_string(),
            title.to_string(),
            "knowledges".to_string(),
            MemoryType::Semantic,
            VaultScope::Personal,
            body.to_string(),
        );
        n.frontmatter.tags = tags.into_iter().map(|s| s.to_string()).collect();
        n
    }

    #[test]
    fn addendum_a_map_and_index_boost_target_note_over_distractor() {
        let map = make_note(
            "00 MAP.md",
            "00 MAP",
            "| Folder | Index | Summary |\n| `60 Skills/` | [00 INDEX](<60 Skills/00 INDEX.md>) | Engineering standards and playbooks |",
            vec!["map"],
        );
        let idx = make_note(
            "60 Skills/00 INDEX.md",
            "00 INDEX",
            "| Title | Summary | Status |\n| [Release Checklist](<Release Checklist.md>) | Canonical release verification steps | active |",
            vec!["index"],
        );
        let target = make_note(
            "60 Skills/Release Checklist.md",
            "Release Checklist",
            "Run cargo test and verify package hashes.",
            vec![],
        );
        let distractor = make_note(
            "40 Intake/Random Chat.md",
            "Random Chat",
            "We talked about release verification steps in passing during coffee.",
            vec![],
        );

        let notes = vec![map, idx, target, distractor];
        let prior = compute_wiki_priors(&notes, "canonical release verification steps").unwrap();
        assert_eq!(prior.kind, "addendum_a");
        assert!(
            prior.boosts.get("60 Skills/Release Checklist.md").copied().unwrap_or(0.0) > 0.0
        );

        let opts = SearchOptions {
            use_embeddings: false,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        let resp = SearchEngine::search_hybrid(&notes, "canonical release verification steps", &opts, None, None);
        assert!(resp.wiki_layer_present);
        assert_eq!(resp.wiki_layer_kind.as_deref(), Some("addendum_a"));
        assert_eq!(resp.hits[0].rel_path, "60 Skills/Release Checklist.md");
    }

    #[test]
    fn native_memorylink_moc_boosts_linked_note_and_ignores_wiki_raw() {
        let home = make_note(
            "00_MemoryLink_Home.md",
            "MemoryLink Home",
            "## Core Architecture\n- [[Search Engine]] — Hybrid local ONNX and BM25 retrieval guide",
            vec!["moc"],
        );
        let raw_inbox = make_note(
            "00_Wiki_Raw/Dump.md",
            "Dump",
            "- [[Distractor]] — Hybrid local ONNX and BM25 retrieval guide",
            vec!["moc"],
        );
        let target = make_note(
            "03_Knowledges/Search Engine.md",
            "Search Engine",
            "Combines lexical and vector ranking.",
            vec![],
        );
        let distractor = make_note(
            "04_Memories/Distractor.md",
            "Distractor",
            "Random note mentioning lexical ranking.",
            vec![],
        );

        let notes = vec![home, raw_inbox, target, distractor];
        let prior = compute_wiki_priors(&notes, "hybrid ONNX retrieval guide").unwrap();
        assert_eq!(prior.kind, "native_moc");
        assert!(prior.boosts.contains_key("03_Knowledges/Search Engine.md"));
        assert!(!prior.boosts.contains_key("04_Memories/Distractor.md"));
    }

    #[test]
    fn reports_wiki_layer_absent_when_no_map_or_moc_exists() {
        let notes = vec![make_note(
            "03_Knowledges/Plain.md",
            "Plain Note",
            "Just a regular note about Rust.",
            vec![],
        )];
        let opts = SearchOptions {
            use_embeddings: false,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        let resp = SearchEngine::search_hybrid(&notes, "Rust", &opts, None, None);
        assert!(!resp.wiki_layer_present);
        assert_eq!(resp.wiki_layer_kind, None);
        assert_eq!(resp.hits.len(), 1);
    }
}
