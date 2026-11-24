pub mod gardener;
pub use gardener::{BrainGardener, GardenerHealReport, GardenerScanReport};

use ml_core::Note;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

/// Extract Obsidian wikilink targets (`[[Target]]`, `[[Target|Alias]]`, `[[Target#Heading]]`).
pub fn extract_wikilinks(markdown: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"\[\[([^\[\]]+)\]\]").unwrap());

    let mut links = Vec::new();
    let mut seen = HashSet::new();
    for cap in re.captures_iter(markdown) {
        let inner = cap[1].trim();
        let target = inner
            .split('|')
            .next()
            .unwrap_or(inner)
            .split('#')
            .next()
            .unwrap_or(inner)
            .trim();
        if !target.is_empty() && seen.insert(target.to_lowercase()) {
            links.push(target.to_string());
        }
    }
    links
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoLinkResult {
    pub body: String,
    pub linked_titles: Vec<String>,
}

/// Automatically links mentions of existing vault note titles/aliases using Obsidian `[[Wikilinks]]`
/// and appends/refreshes a `## Related` section while skipping fenced code blocks and existing links.
pub struct AutoLinker;

impl AutoLinker {
    pub fn link_note(
        current_title: &str,
        body: &str,
        existing_notes: &[Note],
        add_related_section: bool,
    ) -> AutoLinkResult {
        // Build candidate list sorted longest-first to avoid partial matches
        let mut candidates: Vec<(String, String)> = Vec::new();
        let current_lower = current_title.to_lowercase();
        for n in existing_notes {
            let t = n.frontmatter.title.trim();
            if t.len() >= 3 && t.to_lowercase() != current_lower {
                candidates.push((t.to_string(), t.to_string()));
            }
            for alias in &n.frontmatter.aliases {
                let a = alias.trim();
                if a.len() >= 3 && a.to_lowercase() != current_lower {
                    candidates.push((a.to_string(), t.to_string()));
                }
            }
        }
        candidates.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let already_linked: HashSet<String> = extract_wikilinks(body)
            .into_iter()
            .map(|s| s.to_lowercase())
            .collect();

        let mut linked_titles: BTreeSet<String> = BTreeSet::new();
        let mut out_lines = Vec::new();
        let mut in_code_fence = false;

        for line in body.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("```") {
                in_code_fence = !in_code_fence;
                out_lines.push(line.to_string());
                continue;
            }
            if in_code_fence || trimmed.starts_with('#') {
                out_lines.push(line.to_string());
                continue;
            }

            let mut updated = line.to_string();
            for (needle, canonical) in &candidates {
                let canon_lower = canonical.to_lowercase();
                if already_linked.contains(&canon_lower) || linked_titles.contains(canonical) {
                    continue;
                }
                if let Some(replaced) = replace_first_unlinked(&updated, needle, canonical) {
                    updated = replaced;
                    linked_titles.insert(canonical.clone());
                }
            }
            out_lines.push(updated);
        }

        let mut new_body = out_lines.join("\n");

        // Collect all linked targets (existing + newly added) for Related section
        let all_links: Vec<String> = extract_wikilinks(&new_body);
        if add_related_section && !all_links.is_empty() && !new_body.contains("\n## Related") {
            new_body.push_str("\n\n## Related\n");
            for target in &all_links {
                new_body.push_str(&format!("- [[{}]]\n", target));
            }
        }

        AutoLinkResult {
            body: new_body,
            linked_titles: linked_titles.into_iter().collect(),
        }
    }
}

fn replace_first_unlinked(line: &str, needle: &str, canonical: &str) -> Option<String> {
    let escaped = regex::escape(needle);
    let pattern = format!(r"(?i)\b{}\b", escaped);
    let re = Regex::new(&pattern).ok()?;

    // Walk matches and skip any match inside [[...]] or `...`
    for m in re.find_iter(line) {
        let before = &line[..m.start()];
        let open_brackets = before.matches("[[").count();
        let close_brackets = before.matches("]]").count();
        if open_brackets > close_brackets {
            continue;
        }
        let backticks = before.matches('`').count();
        if backticks % 2 == 1 {
            continue;
        }
        let matched = m.as_str();
        let replacement = if matched.eq_ignore_ascii_case(canonical) {
            format!("[[{}]]", canonical)
        } else {
            format!("[[{}|{}]]", canonical, matched)
        };
        let mut out = String::with_capacity(line.len() + replacement.len());
        out.push_str(&line[..m.start()]);
        out.push_str(&replacement);
        out.push_str(&line[m.end()..]);
        return Some(out);
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: String,
    pub title: String,
    pub rel_path: String,
    pub module: String,
    pub status: String,
    pub hub_score: f64,
    pub tags: Vec<String>,
    pub outgoing_links: Vec<String>,
    pub incoming_links: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub from: String,
    pub to: String,
    pub predicate: String,
    pub kind: String, // "wikilink" or "typed"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultHealthReport {
    pub total_notes: usize,
    pub total_links: usize,
    pub orphan_notes: Vec<String>,
    pub broken_links: Vec<(String, String)>,
    pub duplicate_titles: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeGraph {
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
}

impl KnowledgeGraph {
    pub fn build(notes: &[Note]) -> Self {
        let mut title_to_id: HashMap<String, String> = HashMap::new();
        for n in notes {
            title_to_id.insert(n.frontmatter.title.to_lowercase(), n.frontmatter.id.clone());
            for alias in &n.frontmatter.aliases {
                title_to_id.insert(alias.to_lowercase(), n.frontmatter.id.clone());
            }
        }

        let mut incoming: HashMap<String, BTreeSet<String>> = HashMap::new();
        let mut edges: Vec<GraphEdge> = Vec::new();
        let mut outgoing_map: HashMap<String, Vec<String>> = HashMap::new();

        for n in notes {
            let wikilinks = extract_wikilinks(&n.body);
            for target in &wikilinks {
                if let Some(target_id) = title_to_id.get(&target.to_lowercase()) {
                    incoming
                        .entry(target_id.clone())
                        .or_default()
                        .insert(n.frontmatter.title.clone());
                    edges.push(GraphEdge {
                        from: n.frontmatter.id.clone(),
                        to: target_id.clone(),
                        predicate: "links_to".to_string(),
                        kind: "wikilink".to_string(),
                    });
                }
            }
            for rel in &n.frontmatter.relations {
                incoming
                    .entry(rel.target.clone())
                    .or_default()
                    .insert(n.frontmatter.title.clone());
                edges.push(GraphEdge {
                    from: n.frontmatter.id.clone(),
                    to: rel.target.clone(),
                    predicate: rel.predicate.clone(),
                    kind: "typed".to_string(),
                });
            }
            outgoing_map.insert(n.frontmatter.id.clone(), wikilinks);
        }

        // Compute lightweight PageRank hub scores (12 iterations, damping = 0.85)
        let n_count = notes.len().max(1);
        let mut adj_out: HashMap<&str, Vec<&str>> = HashMap::new();
        for e in &edges {
            adj_out.entry(e.from.as_str()).or_default().push(e.to.as_str());
        }
        let mut ranks: HashMap<&str, f64> = notes
            .iter()
            .map(|n| (n.frontmatter.id.as_str(), 1.0 / n_count as f64))
            .collect();
        let damping = 0.85;
        for _ in 0..12 {
            let mut next: HashMap<&str, f64> = notes
                .iter()
                .map(|n| (n.frontmatter.id.as_str(), (1.0 - damping) / n_count as f64))
                .collect();
            for n in notes {
                let id = n.frontmatter.id.as_str();
                let r = *ranks.get(id).unwrap_or(&0.0);
                if let Some(outs) = adj_out.get(id) {
                    if !outs.is_empty() {
                        let share = damping * r / outs.len() as f64;
                        for target in outs {
                            if let Some(slot) = next.get_mut(target) {
                                *slot += share;
                            }
                        }
                    }
                }
            }
            ranks = next;
        }
        let max_rank = ranks
            .values()
            .cloned()
            .fold(0.0_f64, f64::max)
            .max(0.0001);

        let nodes = notes
            .iter()
            .map(|n| {
                let inc = incoming
                    .get(&n.frontmatter.id)
                    .map(|s| s.iter().cloned().collect())
                    .unwrap_or_default();
                let out = outgoing_map
                    .get(&n.frontmatter.id)
                    .cloned()
                    .unwrap_or_default();
                let raw_rank = *ranks.get(n.frontmatter.id.as_str()).unwrap_or(&0.0);
                let hub_score = ((raw_rank / max_rank) * 100.0).round();
                GraphNode {
                    id: n.frontmatter.id.clone(),
                    title: n.frontmatter.title.clone(),
                    rel_path: n.rel_path.clone(),
                    module: n.frontmatter.module.clone(),
                    status: n.frontmatter.status.clone(),
                    hub_score,
                    tags: n.frontmatter.tags.clone(),
                    outgoing_links: out,
                    incoming_links: inc,
                }
            })
            .collect();

        Self { nodes, edges }
    }

    pub fn health(&self) -> VaultHealthReport {
        let mut title_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut known_titles: HashSet<String> = HashSet::new();
        for node in &self.nodes {
            let lower = node.title.to_lowercase();
            *title_counts.entry(lower.clone()).or_default() += 1;
            known_titles.insert(lower);
        }

        let duplicate_titles = title_counts
            .into_iter()
            .filter(|(_, c)| *c > 1)
            .map(|(t, _)| t)
            .collect();

        let mut orphan_notes = Vec::new();
        let mut broken_links = Vec::new();
        for node in &self.nodes {
            if node.outgoing_links.is_empty() && node.incoming_links.is_empty() {
                orphan_notes.push(node.rel_path.clone());
            }
            for out in &node.outgoing_links {
                if !known_titles.contains(&out.to_lowercase()) {
                    broken_links.push((node.rel_path.clone(), out.clone()));
                }
            }
        }

        VaultHealthReport {
            total_notes: self.nodes.len(),
            total_links: self.edges.len(),
            orphan_notes,
            broken_links,
            duplicate_titles,
        }
    }

    pub fn to_mermaid(&self) -> String {
        let mut out = String::from("graph LR\n");
        let mut id_map: HashMap<&str, String> = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            let safe_id = format!("N{}", i);
            let label = n.title.replace('"', "'");
            out.push_str(&format!("    {}[\"{} ({})\"]\n", safe_id, label, n.module));
            id_map.insert(n.id.as_str(), safe_id);
        }
        for e in &self.edges {
            if let (Some(a), Some(b)) = (id_map.get(e.from.as_str()), id_map.get(e.to.as_str())) {
                if e.kind == "typed" {
                    out.push_str(&format!("    {} -->|{}| {}\n", a, e.predicate, b));
                } else {
                    out.push_str(&format!("    {} --> {}\n", a, b));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_core::{MemoryType, VaultScope};

    #[test]
    fn auto_linker_injects_obsidian_wikilinks_safely() {
        let existing = vec![Note::new(
            "03_Knowledges/Rust Core.md".into(),
            "Rust Core".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Core engine".into(),
        )];
        let body = "MemoryLink uses Rust Core for speed.\n```\nRust Core in code\n```";
        let res = AutoLinker::link_note("Architecture", body, &existing, true);
        assert!(res.body.contains("uses [[Rust Core]] for speed."));
        assert!(res.body.contains("```\nRust Core in code\n```"));
        assert!(res.body.contains("## Related\n- [[Rust Core]]"));
    }
}
