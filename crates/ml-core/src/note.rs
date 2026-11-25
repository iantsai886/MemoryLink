use crate::config::{MemoryType, VaultScope};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TypedRelation {
    pub predicate: String,
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
}

fn default_confidence() -> f32 {
    0.85
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteFrontmatter {
    pub id: String,
    pub title: String,
    pub module: String,
    #[serde(default)]
    pub memory_type: MemoryType,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default)]
    pub scope: VaultScope,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub made_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<TypedRelation>,
}

fn default_status() -> String {
    "active".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Note {
    /// Relative path inside the vault using forward slashes (e.g. "03_Knowledges/Rust Core.md")
    pub rel_path: String,
    pub frontmatter: NoteFrontmatter,
    pub body: String,
}

impl Note {
    pub fn new(
        rel_path: String,
        title: String,
        module: String,
        memory_type: MemoryType,
        scope: VaultScope,
        body: String,
    ) -> Self {
        let now = Utc::now();
        let slug = slugify(&title);
        let id = format!("{}.{}", module.to_lowercase(), slug);
        Self {
            rel_path,
            frontmatter: NoteFrontmatter {
                id,
                title,
                module,
                memory_type,
                status: "active".to_string(),
                scope,
                tags: Vec::new(),
                aliases: Vec::new(),
                created_at: now,
                updated_at: now,
                made_by: None,
                source: None,
                supersedes: None,
                superseded_by: None,
                relations: Vec::new(),
            },
            body,
        }
    }

    pub fn render_markdown(&self) -> anyhow::Result<String> {
        let yaml = serde_yaml::to_string(&self.frontmatter)?;
        let mut out = String::new();
        out.push_str("---\n");
        out.push_str(&yaml);
        if !yaml.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("---\n\n");
        out.push_str(self.body.trim_start_matches('\n'));
        if !out.ends_with('\n') {
            out.push('\n');
        }
        Ok(out)
    }

    pub fn parse_markdown(rel_path: String, raw: &str, fallback_module: &str) -> Self {
        let normalized = raw.replace("\r\n", "\n");
        if let Some(rest) = normalized.strip_prefix("---\n") {
            if let Some(end_idx) = rest.find("\n---\n") {
                let yaml_str = &rest[..end_idx];
                let body = rest[end_idx + 5..].trim_start_matches('\n').to_string();
                if let Ok(fm) = serde_yaml::from_str::<NoteFrontmatter>(yaml_str) {
                    return Self {
                        rel_path,
                        frontmatter: fm,
                        body,
                    };
                }
            }
        }

        // Graceful fallback for plain Obsidian / raw Markdown notes without MemoryLink frontmatter
        let title = PathBuf::from(&rel_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled")
            .to_string();

        let mut note = Self::new(
            rel_path,
            title,
            fallback_module.to_string(),
            MemoryType::Semantic,
            VaultScope::Personal,
            normalized.clone(),
        );

        // Still extract common Obsidian YAML fields (status, tags, aliases, superseded_by) if present
        if let Some(rest) = normalized.strip_prefix("---\n") {
            if let Some(end_idx) = rest.find("\n---\n") {
                let yaml_str = &rest[..end_idx];
                note.body = rest[end_idx + 5..].trim_start_matches('\n').to_string();
                if let Ok(val) = serde_yaml::from_str::<serde_yaml::Value>(yaml_str) {
                    if let Some(s) = val.get("status").and_then(|v| v.as_str()) {
                        note.frontmatter.status = s.to_string();
                    }
                    if let Some(sb) = val.get("superseded_by").and_then(|v| v.as_str()) {
                        if !sb.trim().is_empty() && sb.trim() != "—" {
                            note.frontmatter.superseded_by = Some(sb.to_string());
                        }
                    }
                    if let Some(arr) = val.get("tags").and_then(|v| v.as_sequence()) {
                        note.frontmatter.tags = arr
                            .iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect();
                    }
                    if let Some(arr) = val.get("aliases").and_then(|v| v.as_sequence()) {
                        note.frontmatter.aliases = arr
                            .iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect();
                    }
                }
            }
        }
        note
    }
}

pub fn slugify(input: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "note".to_string()
    } else {
        trimmed
    }
}

pub fn sanitize_filename(title: &str) -> String {
    let cleaned: String = title
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '-',
            _ => c,
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.').to_string();
    if trimmed.is_empty() {
        "Untitled".to_string()
    } else {
        trimmed
    }
}
