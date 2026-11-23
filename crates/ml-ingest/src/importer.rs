use crate::{IngestRequest, SmartOrganizer};
use ml_core::Vault;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportSummary {
    pub detected_format: String,
    pub total_found: usize,
    pub imported_count: usize,
    pub skipped_count: usize,
    pub saved_paths: Vec<String>,
}

/// 1-Click Past Chat Importer for ChatGPT (`conversations.json`), Claude (`conversations.json`),
/// and generic JSON/Markdown conversation exports.
pub struct ChatImporter;

impl ChatImporter {
    pub fn import_json(
        vault: &Vault,
        raw_json: &str,
        max_conversations: usize,
    ) -> anyhow::Result<ImportSummary> {
        let parsed: Value = serde_json::from_str(raw_json)
            .map_err(|e| anyhow::anyhow!("Invalid JSON export file: {}", e))?;

        let items: Vec<&Value> = if let Some(arr) = parsed.as_array() {
            arr.iter().collect()
        } else if let Some(arr) = parsed.get("conversations").and_then(|v| v.as_array()) {
            arr.iter().collect()
        } else {
            vec![&parsed]
        };

        let total_found = items.len();
        let mut detected_format = "Generic JSON".to_string();
        let mut imported_count = 0usize;
        let mut skipped_count = 0usize;
        let mut saved_paths = Vec::new();

        for item in items.into_iter().take(max_conversations.max(1)) {
            let extracted = if item.get("mapping").is_some() {
                detected_format = "ChatGPT Export".to_string();
                extract_chatgpt_conversation(item)
            } else if item.get("chat_messages").is_some() {
                detected_format = "Claude Export".to_string();
                extract_claude_conversation(item)
            } else {
                extract_generic_conversation(item)
            };

            let Some((title, body, source_ai)) = extracted else {
                skipped_count += 1;
                continue;
            };

            if body.trim().len() < 40 {
                skipped_count += 1;
                continue;
            }

            let res = SmartOrganizer::organize(
                vault,
                IngestRequest {
                    title,
                    body,
                    module_hint: None, // Let SmartOrganizer classify into Agents/Skills/Knowledges/Memories!
                    tags: vec![
                        "imported".into(),
                        source_ai.to_lowercase().replace(' ', "-"),
                    ],
                    source: Some(format!("Imported from {}", source_ai)),
                    actor: format!("{} Importer", source_ai),
                    confirm: true,
                },
            );

            match res {
                Ok(report) if report.written => {
                    imported_count += 1;
                    saved_paths.push(report.rel_path);
                }
                _ => {
                    skipped_count += 1;
                }
            }
        }

        Ok(ImportSummary {
            detected_format,
            total_found,
            imported_count,
            skipped_count,
            saved_paths,
        })
    }
}

fn extract_chatgpt_conversation(item: &Value) -> Option<(String, String, &'static str)> {
    let title = item
        .get("title")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Imported ChatGPT Conversation")
        .to_string();

    let mapping = item.get("mapping")?.as_object()?;
    let mut turns: Vec<(f64, String, String)> = Vec::new();

    for node in mapping.values() {
        let Some(msg) = node.get("message") else {
            continue;
        };
        let role = msg
            .pointer("/author/role")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if role != "user" && role != "assistant" {
            continue;
        }
        let ts = msg
            .get("create_time")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let parts = msg
            .pointer("/content/parts")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| p.as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        if !parts.trim().is_empty() {
            turns.push((ts, role.to_string(), parts.trim().to_string()));
        }
    }

    if turns.is_empty() {
        return None;
    }
    turns.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut body = format!("# {}\n\n*Imported from ChatGPT*\n\n", title);
    for (_, role, text) in turns.into_iter().take(24) {
        let label = if role == "user" { "User" } else { "ChatGPT" };
        let clipped: String = text.chars().take(1200).collect();
        body.push_str(&format!("**{}**: {}\n\n", label, clipped));
    }

    Some((title, body, "ChatGPT"))
}

fn extract_claude_conversation(item: &Value) -> Option<(String, String, &'static str)> {
    let title = item
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Imported Claude Conversation")
        .to_string();

    let msgs = item.get("chat_messages")?.as_array()?;
    if msgs.is_empty() {
        return None;
    }

    let mut body = format!("# {}\n\n*Imported from Claude*\n\n", title);
    for msg in msgs.iter().take(24) {
        let sender = msg
            .get("sender")
            .and_then(|v| v.as_str())
            .unwrap_or("assistant");
        let label = if sender == "human" { "User" } else { "Claude" };
        let text = msg
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if !text.is_empty() {
            let clipped: String = text.chars().take(1200).collect();
            body.push_str(&format!("**{}**: {}\n\n", label, clipped));
        }
    }

    Some((title, body, "Claude"))
}

fn extract_generic_conversation(item: &Value) -> Option<(String, String, &'static str)> {
    let title = item
        .get("title")
        .or_else(|| item.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("Imported Chat")
        .to_string();
    let body = item
        .get("body")
        .or_else(|| item.get("content"))
        .or_else(|| item.get("text"))
        .and_then(|v| v.as_str())?
        .to_string();
    Some((title, body, "AI Export"))
}
