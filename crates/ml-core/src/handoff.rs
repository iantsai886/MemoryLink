use crate::config::MemoryType;
use crate::note::{sanitize_filename, Note};
use crate::vault::Vault;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffMessage {
    pub id: String,
    pub from_ai: String,
    pub to_ai: String,
    pub subject: String,
    pub goal: String,
    pub current_state: String,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub next_steps: Vec<String>,
    #[serde(default)]
    pub source_refs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ack_of: Option<String>,
    pub status: String,
    pub created_at: DateTime<Utc>,
    pub rel_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SendHandoffRequest {
    pub from_ai: String,
    pub to_ai: String,
    pub subject: String,
    pub goal: String,
    pub current_state: String,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub next_steps: Vec<String>,
    #[serde(default)]
    pub source_refs: Vec<String>,
    #[serde(default)]
    pub ack_of: Option<String>,
    #[serde(default)]
    pub confirm: bool,
}

pub struct HandoffMailbox;

impl HandoffMailbox {
    pub const FOLDER: &'static str = "04_Memories/Handoffs";

    pub fn send(vault: &Vault, req: SendHandoffRequest) -> anyhow::Result<HandoffMessage> {
        let now = Utc::now();
        let id = Uuid::new_v4().to_string();
        let short_id = &id[..8];
        let slug = sanitize_filename(&req.subject);
        let rel_path = format!(
            "{}/{}_{}_{}.md",
            Self::FOLDER,
            now.format("%Y-%m-%d"),
            short_id,
            slug
        );

        let mut body = String::new();
        body.push_str(&format!("# Handoff: {}\n\n", req.subject));
        body.push_str(&format!(
            "- **From**: {}\n- **To**: {}\n- **Status**: open\n",
            req.from_ai, req.to_ai
        ));
        if let Some(ack) = &req.ack_of {
            body.push_str(&format!("- **Ack Of**: [[{}]]\n", ack));
        }
        body.push_str(&format!("\n## Goal\n{}\n", req.goal.trim()));
        body.push_str(&format!(
            "\n## Current State\n{}\n",
            req.current_state.trim()
        ));

        if !req.decisions.is_empty() {
            body.push_str("\n## Decisions\n");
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
        if !req.source_refs.is_empty() {
            body.push_str("\n## References\n");
            for r in &req.source_refs {
                body.push_str(&format!("- [[{}]]\n", r));
            }
        }

        let mut note = Note::new(
            rel_path.clone(),
            format!("Handoff - {}", req.subject),
            "memories".to_string(),
            MemoryType::Working,
            vault.config.scope,
            body,
        );
        note.frontmatter.tags = vec![
            "handoff".into(),
            format!("from/{}", req.from_ai.to_lowercase().replace(' ', "-")),
            format!("to/{}", req.to_ai.to_lowercase().replace(' ', "-")),
        ];
        note.frontmatter.made_by = Some(req.from_ai.clone());
        note.frontmatter.source = req.ack_of.clone();

        // Store structured JSON metadata block for lossless programmatic parsing
        let msg = HandoffMessage {
            id,
            from_ai: req.from_ai.clone(),
            to_ai: req.to_ai,
            subject: req.subject,
            goal: req.goal,
            current_state: req.current_state,
            decisions: req.decisions,
            next_steps: req.next_steps,
            source_refs: req.source_refs,
            ack_of: req.ack_of,
            status: "open".to_string(),
            created_at: now,
            rel_path: rel_path.clone(),
        };

        let meta_json = serde_json::to_string(&msg)?;
        note.body.push_str(&format!(
            "\n<!-- memorylink-handoff:{} -->\n",
            meta_json
        ));

        let outcome = vault.write_note(note, &req.from_ai, req.confirm)?;
        if !outcome.written {
            anyhow::bail!(
                "Handoff requires confirmation in Strict mode. Re-run with confirm=true."
            );
        }
        Ok(msg)
    }

    pub fn list(vault: &Vault, recipient_filter: Option<&str>) -> anyhow::Result<Vec<HandoffMessage>> {
        let notes = vault.list_notes()?;
        let mut results = Vec::new();
        for note in notes {
            if !note.rel_path.starts_with(Self::FOLDER) {
                continue;
            }
            if let Some(start) = note.body.find("<!-- memorylink-handoff:") {
                let after = &note.body[start + "<!-- memorylink-handoff:".len()..];
                if let Some(end) = after.find(" -->") {
                    let json_str = &after[..end];
                    if let Ok(msg) = serde_json::from_str::<HandoffMessage>(json_str) {
                        let matches = match recipient_filter {
                            Some(r) => msg.to_ai.to_lowercase().contains(&r.to_lowercase()),
                            None => true,
                        };
                        if matches {
                            results.push(msg);
                        }
                    }
                }
            }
        }
        results.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        Ok(results)
    }
}
