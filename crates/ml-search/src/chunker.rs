use ml_core::{Note, SecretGuard};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkConfig {
    pub max_chunk_chars: usize,
    pub overlap_chars: usize,
    pub secret_guard: bool,
    /// Optional cap on chunks emitted per note (0 = unlimited). Prevents 500KB+ auto-generated
    /// log/lint dumps from dominating local ONNX embedding time.
    #[serde(default = "default_max_chunks_per_note")]
    pub max_chunks_per_note: usize,
}

fn default_max_chunks_per_note() -> usize {
    24
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_chunk_chars: 1000,
            overlap_chars: 120,
            secret_guard: true,
            max_chunks_per_note: default_max_chunks_per_note(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteChunk {
    pub chunk_id: String,
    pub note_id: String,
    pub rel_path: String,
    pub title: String,
    pub module: String,
    pub chunk_index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading_anchor: Option<String>,
    pub text: String,
    pub content_hash: String,
}

pub fn slugify_anchor(heading: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in heading.trim().chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_dash = false;
        } else if (ch.is_whitespace() || ch == '-' || ch == '_') && !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

/// Deterministic 64-bit FNV-1a hex digest for chunk cache invalidation.
pub fn content_hash(text: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in text.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", hash)
}

#[derive(Debug)]
struct RawSection {
    heading_path: Option<String>,
    heading_anchor: Option<String>,
    body: String,
}

fn parse_atx_heading(line: &str) -> Option<(usize, String)> {
    let trimmed = line.trim_start();
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() {
        return None;
    }
    Some((hashes, title.to_string()))
}

fn split_into_sections(body: &str) -> Vec<RawSection> {
    let mut sections: Vec<RawSection> = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut current_lines: Vec<&str> = Vec::new();
    let mut current_heading_path: Option<String> = None;
    let mut current_heading_anchor: Option<String> = None;
    let mut active_fence: Option<char> = None;

    let flush = |sections: &mut Vec<RawSection>,
                 lines: &mut Vec<&str>,
                 hp: &Option<String>,
                 ha: &Option<String>| {
        let text = lines.join("\n").trim().to_string();
        if !text.is_empty() {
            sections.push(RawSection {
                heading_path: hp.clone(),
                heading_anchor: ha.clone(),
                body: text,
            });
        }
        lines.clear();
    };

    // Use normalized owned string so slices stay valid for the loop
    let normalized = body.replace("\r\n", "\n");
    for line in normalized.lines() {
        let trimmed = line.trim_start();
        if let Some(fence_ch) = active_fence {
            if (fence_ch == '`' && trimmed.starts_with("```"))
                || (fence_ch == '~' && trimmed.starts_with("~~~"))
            {
                active_fence = None;
            }
            current_lines.push(line);
            continue;
        }

        if trimmed.starts_with("```") {
            active_fence = Some('`');
            current_lines.push(line);
            continue;
        }
        if trimmed.starts_with("~~~") {
            active_fence = Some('~');
            current_lines.push(line);
            continue;
        }

        if let Some((level, title)) = parse_atx_heading(line) {
            flush(
                &mut sections,
                &mut current_lines,
                &current_heading_path,
                &current_heading_anchor,
            );
            while heading_stack.last().is_some_and(|(lvl, _)| *lvl >= level) {
                heading_stack.pop();
            }
            heading_stack.push((level, title.clone()));
            let breadcrumb = heading_stack
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            current_heading_path = Some(breadcrumb);
            current_heading_anchor = Some(slugify_anchor(&title));
            continue;
        }

        current_lines.push(line);
    }

    flush(
        &mut sections,
        &mut current_lines,
        &current_heading_path,
        &current_heading_anchor,
    );

    sections
}

fn split_with_overlap(text: &str, max_chars: usize, overlap_chars: usize) -> Vec<String> {
    let cap = max_chars.max(64);
    let overlap = overlap_chars.min(cap / 2);
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= cap {
        return vec![text.to_string()];
    }

    let mut pieces = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = (start + cap).min(chars.len());
        if end < chars.len() {
            // Try to break cleanly on a newline or whitespace near the end
            let search_floor = start + (cap * 2 / 3);
            let mut split_at = None;
            for i in (search_floor..end).rev() {
                if chars[i] == '\n' {
                    split_at = Some(i);
                    break;
                }
            }
            if split_at.is_none() {
                for i in (search_floor..end).rev() {
                    if chars[i].is_whitespace() {
                        split_at = Some(i);
                        break;
                    }
                }
            }
            if let Some(idx) = split_at {
                if idx > start {
                    end = idx;
                }
            }
        }

        let piece: String = chars[start..end].iter().collect();
        let trimmed = piece.trim().to_string();
        if !trimmed.is_empty() {
            pieces.push(trimmed);
        }

        if end >= chars.len() {
            break;
        }
        let next_start = end.saturating_sub(overlap);
        start = if next_start <= start { end } else { next_start };
    }
    pieces
}

pub fn chunk_note(note: &Note, config: &ChunkConfig) -> Vec<NoteChunk> {
    let safe_title = if config.secret_guard {
        SecretGuard::redact_secrets(&note.frontmatter.title)
    } else {
        note.frontmatter.title.clone()
    };
    let sections = split_into_sections(&note.body);
    let mut chunks = Vec::new();
    let mut chunk_index = 0usize;

    if sections.is_empty() {
        let fallback_text = if note.frontmatter.tags.is_empty() {
            safe_title.clone()
        } else {
            format!(
                "{} [{}]",
                safe_title,
                note.frontmatter.tags.join(", ")
            )
        };
        if !config.secret_guard || SecretGuard::scan(&fallback_text).is_empty() {
            let hash = content_hash(&fallback_text);
            chunks.push(NoteChunk {
                chunk_id: format!("{}#0", note.rel_path),
                note_id: note.frontmatter.id.clone(),
                rel_path: note.rel_path.clone(),
                title: safe_title,
                module: note.frontmatter.module.clone(),
                chunk_index: 0,
                heading_path: None,
                heading_anchor: None,
                text: fallback_text,
                content_hash: hash,
            });
        }
        return chunks;
    }

    for sec in sections {
        // Content-level redaction FIRST so search and read surfaces share the exact same guarantee
        let effective_body = if config.secret_guard {
            SecretGuard::redact_secrets(&sec.body)
        } else {
            sec.body.clone()
        };
        // Defense-in-depth: skip any section that still triggers hard-token scan after redaction
        if config.secret_guard && !SecretGuard::scan(&effective_body).is_empty() {
            continue;
        }
        let pieces = split_with_overlap(&effective_body, config.max_chunk_chars, config.overlap_chars);
        for piece in pieces {
            if config.max_chunks_per_note > 0 && chunks.len() >= config.max_chunks_per_note {
                return chunks;
            }
            let contextual_text = match &sec.heading_path {
                Some(hp) => format!("{} > {}\n{}", safe_title, hp, piece),
                None => format!("{}\n{}", safe_title, piece),
            };
            if config.secret_guard && !SecretGuard::scan(&contextual_text).is_empty() {
                continue;
            }
            let hash = content_hash(&contextual_text);
            chunks.push(NoteChunk {
                chunk_id: format!("{}#{}", note.rel_path, chunk_index),
                note_id: note.frontmatter.id.clone(),
                rel_path: note.rel_path.clone(),
                title: safe_title.clone(),
                module: note.frontmatter.module.clone(),
                chunk_index,
                heading_path: sec.heading_path.clone(),
                heading_anchor: sec.heading_anchor.clone(),
                text: contextual_text,
                content_hash: hash,
            });
            chunk_index += 1;
        }
    }

    chunks
}

pub fn chunk_notes(notes: &[Note], config: &ChunkConfig) -> Vec<NoteChunk> {
    notes.iter().flat_map(|n| chunk_note(n, config)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_core::{MemoryType, VaultScope};

    fn make_note(rel_path: &str, title: &str, body: &str) -> Note {
        Note::new(
            rel_path.to_string(),
            title.to_string(),
            "knowledges".to_string(),
            MemoryType::Semantic,
            VaultScope::Personal,
            body.to_string(),
        )
    }

    #[test]
    fn splits_by_headings_and_tracks_breadcrumbs_and_anchors() {
        let body = "\
Intro overview before headings.

# Architecture
Core engine overview.

## Search Engine
BM25 and ONNX hybrid ranking.

### Vector Cache
Stored locally in .memorylink/embeddings.

## Graph Engine
Wikilink backlinks and PageRank.";
        let note = make_note("03_Knowledges/Design.md", "Design", body);
        let chunks = chunk_note(&note, &ChunkConfig::default());

        assert_eq!(chunks.len(), 5);
        assert_eq!(chunks[0].rel_path, "03_Knowledges/Design.md");
        assert_eq!(chunks[0].heading_path, None);
        assert_eq!(chunks[1].heading_path.as_deref(), Some("Architecture"));
        assert_eq!(chunks[1].heading_anchor.as_deref(), Some("architecture"));
        assert_eq!(
            chunks[2].heading_path.as_deref(),
            Some("Architecture > Search Engine")
        );
        assert_eq!(chunks[2].heading_anchor.as_deref(), Some("search-engine"));
        assert_eq!(
            chunks[3].heading_path.as_deref(),
            Some("Architecture > Search Engine > Vector Cache")
        );
        assert_eq!(
            chunks[4].heading_path.as_deref(),
            Some("Architecture > Graph Engine")
        );
        assert_eq!(chunks[4].heading_anchor.as_deref(), Some("graph-engine"));
        assert!(!chunks[0].content_hash.is_empty());
        assert_ne!(chunks[1].content_hash, chunks[2].content_hash);
    }

    #[test]
    fn ignores_headings_inside_fenced_code_blocks() {
        let body = "\
# Setup
Run these commands:
```bash
# Not a markdown heading
## Also not a heading
cargo test --workspace
```
Done with setup.";
        let note = make_note("02_Skills/Setup.md", "Setup", body);
        let chunks = chunk_note(&note, &ChunkConfig::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].heading_path.as_deref(), Some("Setup"));
        assert!(chunks[0].text.contains("# Not a markdown heading"));
    }

    #[test]
    fn splits_oversized_sections_with_overlap() {
        let para = "Rust hybrid retrieval blends BM25 lexical scoring with local ONNX vector similarity. ";
        let long_body = format!("# Deep Dive\n\n{}", para.repeat(12));
        let note = make_note("03_Knowledges/DeepDive.md", "Deep Dive", &long_body);
        let cfg = ChunkConfig {
            max_chunk_chars: 250,
            overlap_chars: 50,
            secret_guard: true,
            ..ChunkConfig::default()
        };
        let chunks = chunk_note(&note, &cfg);
        assert!(chunks.len() >= 3, "expected >= 3 chunks, got {}", chunks.len());
        for c in &chunks {
            assert_eq!(c.heading_path.as_deref(), Some("Deep Dive"));
            assert!(c.text.chars().count() <= 350); // allows heading prefix + bounded slice
        }
        // Verify sequential chunk indices and unique IDs
        assert_eq!(chunks[0].chunk_index, 0);
        assert_eq!(chunks[1].chunk_index, 1);
        assert_ne!(chunks[0].chunk_id, chunks[1].chunk_id);
    }

    #[test]
    fn secret_guard_skips_chunks_with_credentials() {
        let body = "\
# Public Info
Safe architectural notes about MemoryLink.

# Leaked Creds
Do not share sk-proj-abcdefghijklmnopqrstuvwxyz123456 with anyone.";
        let note = make_note("03_Knowledges/Mixed.md", "Mixed", body);
        let chunks = chunk_note(&note, &ChunkConfig::default());
        assert!(!chunks.is_empty());
        assert_eq!(chunks[0].heading_path.as_deref(), Some("Public Info"));
        for c in &chunks {
            assert!(!c.text.contains("sk-proj-"), "raw credential leaked in chunk: {}", c.text);
        }
        assert!(
            chunks.iter().any(|c| c.text.contains("[REDACTED:API_KEY]")),
            "expected redacted placeholder in chunked output"
        );
    }

    #[test]
    fn handles_utf8_cjk_and_empty_body_safely() {
        let note = make_note("03_Knowledges/Empty.md", "Empty Note", "   \n  ");
        let chunks = chunk_note(&note, &ChunkConfig::default());
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].text.contains("Empty Note"));

        let cjk = make_note(
            "03_Knowledges/中文筆記.md",
            "中文筆記",
            "# 架構說明\n這是一段包含中文的測試段落。".repeat(30).as_str(),
        );
        let cfg = ChunkConfig {
            max_chunk_chars: 80,
            overlap_chars: 20,
            secret_guard: true,
            ..ChunkConfig::default()
        };
        let cjk_chunks = chunk_note(&cjk, &cfg);
        assert!(cjk_chunks.len() > 1);
    }
}
