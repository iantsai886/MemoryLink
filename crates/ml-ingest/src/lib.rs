pub mod close_loop;
pub mod exporter;
pub mod importer;
pub mod llm;
pub mod watcher;

use chrono::Utc;
use llm::LlmEnricher;
use ml_core::{MemoryType, Note, Vault, WriteOutcome};
use ml_graph::AutoLinker;
use serde::{Deserialize, Serialize};
use std::path::Path;
use walkdir::WalkDir;

pub use close_loop::{CloseLoopEngine, CloseLoopReport, CloseLoopRequest, ExtractedLearning};
pub use exporter::{AiRulesExporter, ExportRulesResult, SupersedeRequest, SupersedeResult};
pub use importer::{ChatImporter, ImportSummary};
pub use llm::LlmEnrichment;
pub use watcher::{process_single_raw_file, WikiRawWatcher};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestRequest {
    pub title: String,
    pub body: String,
    pub module_hint: Option<String>,
    pub tags: Vec<String>,
    pub source: Option<String>,
    pub actor: String,
    pub confirm: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestReport {
    pub title: String,
    pub chosen_module: String,
    pub rel_path: String,
    pub merged_into_existing: bool,
    pub auto_linked_notes: Vec<String>,
    pub written: bool,
    pub preview_only: bool,
    pub snapshot_id: Option<String>,
}

/// Smart Auto-Organizer:
/// 1. Classifies content into the right Module (Agents / Skills / Knowledges / Memories / Custom)
/// 2. Checks for an existing note with the same title/alias (smart append instead of duplicate!)
/// 3. Auto-links Obsidian `[[Wikilinks]]` and `## Related`
/// 4. Writes safely with SecretGuard + AutonomyMode + 1-Click Undo Snapshot
pub struct SmartOrganizer;

impl SmartOrganizer {
    pub fn classify_module(vault: &Vault, title: &str, body: &str, hint: Option<&str>) -> String {
        if let Some(h) = hint {
            if let Some(m) = vault.config.find_module(h) {
                return m.id.clone();
            }
        }

        let combined = format!("{} {}", title, body).to_lowercase();
        let mut best_id = "knowledges".to_string();
        let mut best_score = 0usize;

        for m in &vault.config.modules {
            if !m.enabled {
                continue;
            }
            let score = m
                .keywords
                .iter()
                .filter(|kw| combined.contains(&kw.to_lowercase()))
                .count();
            if score > best_score {
                best_score = score;
                best_id = m.id.clone();
            }
        }
        best_id
    }

    pub fn organize(vault: &Vault, mut req: IngestRequest) -> anyhow::Result<IngestReport> {
        let existing_notes = vault.list_notes()?;

        // Optional pluggable LLM enrichment (falls back seamlessly to local heuristics if off/offline)
        let llm_hint = if req.module_hint.is_none() {
            LlmEnricher::enrich(&vault.config.llm, &vault.config.modules, &req.title, &req.body)
        } else {
            None
        };
        if let Some(ref enriched) = llm_hint {
            if let Some(ref suggested) = enriched.suggested_module {
                if vault.config.find_module(suggested).is_some() {
                    req.module_hint = Some(suggested.clone());
                }
            }
            for tag in &enriched.tags {
                if !req.tags.contains(tag) {
                    req.tags.push(tag.clone());
                }
            }
            if let Some(ref summary) = enriched.summary {
                if !req.body.contains("## Summary") {
                    req.body = format!("> **Summary**: {}\n\n{}", summary.trim(), req.body);
                }
            }
        }

        let module_id = Self::classify_module(
            vault,
            &req.title,
            &req.body,
            req.module_hint.as_deref(),
        );
        let memory_type = vault
            .config
            .find_module(&module_id)
            .map(|m| m.default_memory_type)
            .unwrap_or(MemoryType::Semantic);

        // Deduplicate by exact title or alias match
        let existing_match = existing_notes.iter().find(|n| {
            n.frontmatter.title.eq_ignore_ascii_case(&req.title)
                || n.frontmatter
                    .aliases
                    .iter()
                    .any(|a| a.eq_ignore_ascii_case(&req.title))
        });

        let (mut note, merged_into_existing) = if let Some(found) = existing_match {
            let mut updated = found.clone();
            let stamp = Utc::now().format("%Y-%m-%d");
            updated.body.push_str(&format!(
                "\n\n### Update ({} — {})\n\n{}\n",
                stamp, req.actor, req.body.trim()
            ));
            for tag in &req.tags {
                if !updated.frontmatter.tags.contains(tag) {
                    updated.frontmatter.tags.push(tag.clone());
                }
            }
            (updated, true)
        } else {
            let rel_path = vault.resolve_target_path(&module_id, &req.title, false);
            let mut created = Note::new(
                rel_path,
                req.title.clone(),
                module_id.clone(),
                memory_type,
                vault.config.scope,
                req.body.clone(),
            );
            created.frontmatter.tags = req.tags.clone();
            created.frontmatter.source = req.source.clone();
            created.frontmatter.made_by = Some(req.actor.clone());
            (created, false)
        };

        // Run Obsidian Auto-Linker
        let auto_linked_notes = if vault.config.auto_link {
            let linked = AutoLinker::link_note(
                &note.frontmatter.title,
                &note.body,
                &existing_notes,
                true,
            );
            note.body = linked.body;
            linked.linked_titles
        } else {
            Vec::new()
        };

        let outcome: WriteOutcome = vault.write_note(note, &req.actor, req.confirm)?;

        Ok(IngestReport {
            title: req.title,
            chosen_module: module_id,
            rel_path: outcome.rel_path,
            merged_into_existing,
            auto_linked_notes,
            written: outcome.written,
            preview_only: outcome.preview_only,
            snapshot_id: outcome.snapshot_id,
        })
    }

    /// Scans `00_Wiki_Raw/` for Markdown/Text files and automatically organizes them into the Second Brain.
    pub fn process_wiki_raw(
        vault: &Vault,
        actor: &str,
        confirm: bool,
    ) -> anyhow::Result<Vec<IngestReport>> {
        let raw_dir = vault.root.join(&vault.config.raw_folder);
        if !raw_dir.exists() {
            return Ok(Vec::new());
        }

        let mut reports = Vec::new();
        for entry in WalkDir::new(&raw_dir)
            .max_depth(3)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let ext = entry
                .path()
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            if ext != "md" && ext != "txt" {
                continue;
            }
            let title = entry
                .path()
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Untitled")
                .to_string();
            let body = std::fs::read_to_string(entry.path())?;
            let rel_source = Path::new(&vault.config.raw_folder)
                .join(entry.path().strip_prefix(&raw_dir)?)
                .to_string_lossy()
                .replace('\\', "/");

            let report = Self::organize(
                vault,
                IngestRequest {
                    title,
                    body,
                    module_hint: None,
                    tags: vec!["wiki-raw".into()],
                    source: Some(format!("[[{}]]", rel_source)),
                    actor: actor.to_string(),
                    confirm,
                },
            )?;
            reports.push(report);
        }
        Ok(reports)
    }
}
