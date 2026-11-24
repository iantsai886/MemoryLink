use crate::{IngestRequest, SmartOrganizer};
use ml_core::Vault;
use ml_graph::KnowledgeGraph;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportRulesResult {
    pub format: String,
    pub filename: String,
    pub notes_included: usize,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupersedeRequest {
    pub old_rel_path: String,
    pub new_title: String,
    pub new_body: String,
    pub actor: String,
    #[serde(default)]
    pub module: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupersedeResult {
    pub old_rel_path: String,
    pub new_rel_path: String,
    pub message: String,
}

/// Compiles the active MemoryLink vault into portable AI instruction files
/// (`CLAUDE.md`, `.cursorrules`, `GEMINI.md`, `AGENTS.md`) ranked by PageRank Hub Score.
pub struct AiRulesExporter;

impl AiRulesExporter {
    pub fn export(vault: &Vault, format: &str) -> anyhow::Result<ExportRulesResult> {
        let notes = vault.list_notes()?;
        let graph = KnowledgeGraph::build(&notes);

        let (filename, header) = match format.to_lowercase().as_str() {
            "cursor" | "cursorrules" | ".cursorrules" => (
                ".cursorrules",
                "# MemoryLink Compiled Rules for Cursor\n",
            ),
            "gemini" | "gemini.md" => (
                "GEMINI.md",
                "# MemoryLink Compiled Context for Gemini / Antigravity\n",
            ),
            "agents" | "agents.md" => (
                "AGENTS.md",
                "# MemoryLink Compiled Operating Guide (AGENTS.md)\n",
            ),
            _ => (
                "CLAUDE.md",
                "# MemoryLink Compiled Context for Claude\n",
            ),
        };

        let mut ranked: Vec<_> = notes
            .iter()
            .filter(|n| !n.frontmatter.status.eq_ignore_ascii_case("superseded"))
            .filter(|n| n.rel_path != "00_MemoryLink_Home.md")
            .map(|n| {
                let score = graph
                    .nodes
                    .iter()
                    .find(|gn| gn.id == n.frontmatter.id)
                    .map(|gn| gn.hub_score)
                    .unwrap_or(0.0);
                (score, n)
            })
            .collect();

        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut out = String::new();
        out.push_str(header);
        out.push_str(&format!(
            "> Generated automatically from vault **{}** ({} active notes). Say `Link In` or `Link Out` anytime.\n\n",
            vault.config.vault_name,
            ranked.len()
        ));

        let mut included = 0usize;
        for (section_label, module_id) in [
            ("## Active Agents & Roles", "agents"),
            ("## Reusable Skills & Workflows", "skills"),
            ("## Core Knowledge & Decisions", "knowledges"),
            ("## Recent Memories & Preferences", "memories"),
        ] {
            let items: Vec<_> = ranked
                .iter()
                .filter(|(_, n)| n.frontmatter.module.eq_ignore_ascii_case(module_id))
                .take(8)
                .collect();
            if items.is_empty() {
                continue;
            }
            out.push_str(section_label);
            out.push_str("\n\n");
            for (score, note) in items {
                let snippet: String = note
                    .body
                    .lines()
                    .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("<!--"))
                    .take(4)
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(280)
                    .collect();
                out.push_str(&format!(
                    "- **{}** *(Hub: {:.0})*: {}\n",
                    note.frontmatter.title, score, snippet
                ));
                included += 1;
            }
            out.push('\n');
        }

        Ok(ExportRulesResult {
            format: format.to_string(),
            filename: filename.to_string(),
            notes_included: included,
            content: out,
        })
    }

    /// Temporal Superseding: creates a new note that replaces an outdated decision/fact,
    /// marking the old note `status: superseded` so search prioritizes the fresh truth.
    pub fn supersede(vault: &Vault, req: SupersedeRequest) -> anyhow::Result<SupersedeResult> {
        let mut old_note = vault.read_note(&req.old_rel_path)?;
        let old_title = old_note.frontmatter.title.clone();

        let body_with_ref = format!(
            "> **Supersedes**: [[{}]]\n\n{}",
            old_title,
            req.new_body.trim()
        );
        let report = SmartOrganizer::organize(
            vault,
            IngestRequest {
                title: req.new_title.clone(),
                body: body_with_ref,
                module_hint: req
                    .module
                    .or_else(|| Some(old_note.frontmatter.module.clone())),
                tags: req.tags,
                source: Some(format!("Supersedes [[{}]]", old_title)),
                actor: req.actor.clone(),
                confirm: true,
            },
        )?;

        // Update the new note's `supersedes` frontmatter
        if let Ok(mut created) = vault.read_note(&report.rel_path) {
            created.frontmatter.supersedes = Some(old_title.clone());
            let _ = vault.write_note(created, &req.actor, true);
        }

        // Mark the old note as superseded (preserving history!)
        old_note.frontmatter.status = "superseded".to_string();
        old_note.frontmatter.superseded_by = Some(req.new_title.clone());
        old_note.body = format!(
            "> **Superseded by**: [[{}]]\n\n{}",
            req.new_title, old_note.body
        );
        vault.write_note(old_note, &req.actor, true)?;

        Ok(SupersedeResult {
            old_rel_path: req.old_rel_path,
            new_rel_path: report.rel_path.clone(),
            message: format!(
                "Created '{}' and marked '{}' as superseded.",
                req.new_title, old_title
            ),
        })
    }
}
