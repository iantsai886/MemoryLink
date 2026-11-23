use crate::{IngestReport, IngestRequest, SmartOrganizer};
use chrono::Utc;
use ml_core::{MemoryType, Note, Vault};
use ml_graph::AutoLinker;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedLearning {
    pub title: String,
    pub body: String,
    /// Optional module hint: "agents" | "skills" | "knowledges" | "memories" | custom
    #[serde(default)]
    pub module: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloseLoopRequest {
    pub title: String,
    pub ai_platform: String,
    pub goal: String,
    pub outcome: String,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub next_steps: Vec<String>,
    #[serde(default)]
    pub learnings: Vec<ExtractedLearning>,
    #[serde(default = "default_true")]
    pub confirm: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloseLoopReport {
    pub session_rel_path: String,
    pub session_snapshot_id: Option<String>,
    pub learnings_saved: Vec<IngestReport>,
    pub total_auto_links: usize,
    pub undo_hint: String,
}

/// One-shot "Close Loop" engine triggered when the user says "close loop" inside any AI harness.
/// 1. Extracts & files reusable learnings into their structured modules (Agents/Skills/Knowledges/Memories)
/// 2. Saves the episodic Session Summary in `04_Memories/Sessions/` linking to all extracted learnings
/// 3. Runs Obsidian `[[wikilinking]]`, SecretGuard, and 1-Click Undo Snapshots automatically.
pub struct CloseLoopEngine;

impl CloseLoopEngine {
    pub fn execute(vault: &Vault, req: CloseLoopRequest) -> anyhow::Result<CloseLoopReport> {
        let now = Utc::now();
        let date_str = now.format("%Y-%m-%d").to_string();
        let clean_title = ml_core::sanitize_filename(&req.title);
        let session_rel_path = format!("04_Memories/Sessions/{}_{}.md", date_str, clean_title);

        // Step 1: File each reusable learning first so the session note can [[wikilink]] directly to them!
        let mut learnings_saved = Vec::new();
        let mut total_auto_links = 0usize;

        for item in &req.learnings {
            let report = SmartOrganizer::organize(
                vault,
                IngestRequest {
                    title: item.title.clone(),
                    body: item.body.clone(),
                    module_hint: item.module.clone(),
                    tags: item.tags.clone(),
                    source: Some(format!("[[{}]]", format!("Session - {}", req.title))),
                    actor: req.ai_platform.clone(),
                    confirm: req.confirm,
                },
            )?;
            total_auto_links += report.auto_linked_notes.len();
            learnings_saved.push(report);
        }

        // Step 2: Build the structured Episodic Session Summary note
        let mut body = String::new();
        body.push_str(&format!("# Session: {}\n\n", req.title));
        body.push_str(&format!(
            "- **AI Harness**: {}\n- **Date**: {}\n",
            req.ai_platform, date_str
        ));
        body.push_str(&format!("\n## Goal\n{}\n", req.goal.trim()));
        body.push_str(&format!("\n## Outcome\n{}\n", req.outcome.trim()));

        if !req.decisions.is_empty() {
            body.push_str("\n## Key Decisions\n");
            for d in &req.decisions {
                body.push_str(&format!("- {}\n", d));
            }
        }

        if !req.next_steps.is_empty() {
            body.push_str("\n## Next Steps\n");
            for step in &req.next_steps {
                body.push_str(&format!("- [ ] {}\n", step));
            }
        }

        if !learnings_saved.is_empty() {
            body.push_str("\n## Extracted to Second Brain\n");
            for l in &learnings_saved {
                body.push_str(&format!("- [[{}]] (`{}`)\n", l.title, l.chosen_module));
            }
        }

        // Step 3: Auto-link the session note against the full updated vault
        let existing_notes = vault.list_notes()?;
        let session_title = format!("Session - {}", req.title);
        if vault.config.auto_link {
            let linked = AutoLinker::link_note(&session_title, &body, &existing_notes, true);
            total_auto_links += linked.linked_titles.len();
            body = linked.body;
        }

        let mut session_note = Note::new(
            session_rel_path.clone(),
            session_title,
            "memories".to_string(),
            MemoryType::Episodic,
            vault.config.scope,
            body,
        );
        session_note.frontmatter.tags = vec![
            "session".into(),
            "close-loop".into(),
            req.ai_platform.to_lowercase().replace(' ', "-"),
        ];
        session_note.frontmatter.made_by = Some(req.ai_platform.clone());

        let outcome = vault.write_note(session_note, &req.ai_platform, req.confirm)?;

        Ok(CloseLoopReport {
            session_rel_path: outcome.rel_path,
            session_snapshot_id: outcome.snapshot_id,
            learnings_saved,
            total_auto_links,
            undo_hint: "Say 'undo memorylink' or click Undo in MemoryLink Studio to revert."
                .to_string(),
        })
    }
}
