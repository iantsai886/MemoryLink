use crate::{AutoLinker, KnowledgeGraph, VaultHealthReport};
use chrono::Utc;
use ml_core::{MemoryType, Vault};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GardenerScanReport {
    pub health: VaultHealthReport,
    pub stale_working_notes: Vec<String>,
    pub healable_notes_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GardenerHealReport {
    pub notes_updated: usize,
    pub total_new_links: usize,
    pub updated_paths: Vec<String>,
    pub remaining_orphans: usize,
}

/// Brain Gardener: keeps the Second Brain clean, connected, and rot-free with 1-click Auto-Heal.
pub struct BrainGardener;

impl BrainGardener {
    pub fn scan(vault: &Vault) -> anyhow::Result<GardenerScanReport> {
        let notes = vault.list_notes()?;
        let graph = KnowledgeGraph::build(&notes);
        let health = graph.health();
        let now = Utc::now();

        let stale_working_notes: Vec<String> = notes
            .iter()
            .filter(|n| {
                n.frontmatter.memory_type == MemoryType::Working
                    && (now - n.frontmatter.updated_at).num_days() >= 14
            })
            .map(|n| n.rel_path.clone())
            .collect();

        let mut healable_notes_count = 0usize;
        for note in &notes {
            let res = AutoLinker::link_note(&note.frontmatter.title, &note.body, &notes, true);
            if !res.linked_titles.is_empty() || res.body != note.body {
                healable_notes_count += 1;
            }
        }

        Ok(GardenerScanReport {
            health,
            stale_working_notes,
            healable_notes_count,
        })
    }

    /// Automatically scans every note in the vault, injects missing Obsidian `[[wikilinks]]`
    /// and `## Related` sections, and records a 1-click Undo snapshot for each updated note.
    pub fn heal(vault: &Vault) -> anyhow::Result<GardenerHealReport> {
        let notes = vault.list_notes()?;
        let mut notes_updated = 0usize;
        let mut total_new_links = 0usize;
        let mut updated_paths = Vec::new();

        for note in &notes {
            let linked = AutoLinker::link_note(&note.frontmatter.title, &note.body, &notes, true);
            if linked.body != note.body {
                let mut updated = note.clone();
                updated.body = linked.body;
                let outcome = vault.write_note(updated, "Brain Gardener", true)?;
                if outcome.written {
                    notes_updated += 1;
                    total_new_links += linked.linked_titles.len();
                    updated_paths.push(outcome.rel_path);
                }
            }
        }

        let after_notes = vault.list_notes()?;
        let remaining_orphans = KnowledgeGraph::build(&after_notes)
            .health()
            .orphan_notes
            .len();

        Ok(GardenerHealReport {
            notes_updated,
            total_new_links,
            updated_paths,
            remaining_orphans,
        })
    }
}
