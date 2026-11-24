use regex::Regex;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;
use zip::ZipArchive;

pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "md", "txt", "pdf", "docx", "pptx", "xlsx", "csv", "tsv", "html", "htm", "json",
];

pub fn is_supported_extension(ext: &str) -> bool {
    let lower = ext.to_lowercase();
    SUPPORTED_EXTENSIONS.iter().any(|e| *e == lower)
}

pub fn is_supported_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    path.extension()
        .and_then(|s| s.to_str())
        .map(is_supported_extension)
        .unwrap_or(false)
}

/// Pure-Rust universal text extractor for PDF, Word (.docx), PowerPoint (.pptx),
/// Excel (.xlsx), CSV/TSV, HTML, JSON, Markdown, and plain text.
pub fn extract_file_to_markdown(path: &Path) -> anyhow::Result<String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let bytes = std::fs::read(path)?;
    extract_bytes_to_markdown(&ext, &bytes)
}

pub fn extract_bytes_to_markdown(ext: &str, bytes: &[u8]) -> anyhow::Result<String> {
    let raw = match ext.to_lowercase().as_str() {
        "md" | "txt" => String::from_utf8_lossy(bytes).into_owned(),
        "pdf" => extract_pdf(bytes)?,
        "docx" => extract_office_zip(bytes, &["word/document.xml"], false)?,
        "pptx" => extract_office_zip(bytes, &["ppt/slides/slide"], true)?,
        "xlsx" => extract_office_zip(bytes, &["xl/sharedStrings.xml"], false)?,
        "csv" => format_delimited_table(&String::from_utf8_lossy(bytes), ','),
        "tsv" => format_delimited_table(&String::from_utf8_lossy(bytes), '\t'),
        "html" | "htm" => html_to_markdown(&String::from_utf8_lossy(bytes)),
        "json" => format_json(&String::from_utf8_lossy(bytes)),
        other => anyhow::bail!("Unsupported file format '.{}'", other),
    };

    // Cap very large extracted documents to keep Obsidian notes crisp & fast
    let max_chars = 24_000;
    if raw.chars().count() > max_chars {
        let truncated: String = raw.chars().take(max_chars).collect();
        Ok(format!(
            "{}\n\n> *[Truncated at {} characters by MemoryLink Extractor]*",
            truncated.trim(),
            max_chars
        ))
    } else {
        Ok(raw.trim().to_string())
    }
}

/// Fetches a Web URL and extracts its `<title>` and clean Markdown body.
pub fn fetch_url_to_markdown(url: &str) -> anyhow::Result<(String, String)> {
    let trimmed = url.trim();
    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        anyhow::bail!("URL must start with http:// or https://");
    }
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(15))
        .build();
    let html = agent
        .get(trimmed)
        .set("User-Agent", "MemoryLink/0.2 (Second Brain Clipper)")
        .call()?
        .into_string()?;

    let title = extract_html_title(&html).unwrap_or_else(|| {
        trimmed
            .trim_start_matches("https://")
            .trim_start_matches("http://")
            .chars()
            .take(60)
            .collect()
    });
    let text = html_to_markdown(&html);
    let body = format!("> **Source URL**: {}\n\n{}", trimmed, text);
    Ok((title, body))
}

fn extract_pdf(bytes: &[u8]) -> anyhow::Result<String> {
    let text = pdf_extract::extract_text_from_mem(bytes)
        .map_err(|e| anyhow::anyhow!("PDF extraction failed: {}", e))?;
    Ok(collapse_whitespace(&text))
}

fn extract_office_zip(
    bytes: &[u8],
    prefixes: &[&str],
    is_prefix_match: bool,
) -> anyhow::Result<String> {
    let cursor = Cursor::new(bytes);
    let mut archive = ZipArchive::new(cursor)?;
    let mut names: Vec<String> = (0..archive.len())
        .filter_map(|i| archive.by_index(i).ok().map(|f| f.name().to_string()))
        .filter(|name| {
            if is_prefix_match {
                prefixes.iter().any(|p| name.starts_with(p) && name.ends_with(".xml"))
            } else {
                prefixes.iter().any(|p| name == p)
            }
        })
        .collect();
    names.sort();

    let mut sections = Vec::new();
    for name in names {
        if let Ok(mut file) = archive.by_name(&name) {
            let mut xml = String::new();
            if file.read_to_string(&mut xml).is_ok() {
                let text = strip_xml_tags(&xml);
                if !text.trim().is_empty() {
                    sections.push(text);
                }
            }
        }
    }

    if sections.is_empty() {
        anyhow::bail!("No readable text found inside Office document.");
    }
    Ok(sections.join("\n\n---\n\n"))
}

fn strip_xml_tags(xml: &str) -> String {
    static PARA_RE: OnceLock<Regex> = OnceLock::new();
    static TAG_RE: OnceLock<Regex> = OnceLock::new();
    let para_re = PARA_RE.get_or_init(|| Regex::new(r"</(?:w:p|a:p|si|t|p|div|li|tr)>").unwrap());
    let tag_re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());

    let with_breaks = para_re.replace_all(xml, "\n");
    let stripped = tag_re.replace_all(&with_breaks, " ");
    collapse_whitespace(&decode_entities(&stripped))
}

pub fn html_to_markdown(html: &str) -> String {
    static SCRIPT_RE: OnceLock<Regex> = OnceLock::new();
    static STYLE_RE: OnceLock<Regex> = OnceLock::new();
    static BLOCK_RE: OnceLock<Regex> = OnceLock::new();
    static TAG_RE: OnceLock<Regex> = OnceLock::new();

    let script_re = SCRIPT_RE.get_or_init(|| Regex::new(r"(?is)<script[^>]*>.*?</script>").unwrap());
    let style_re = STYLE_RE.get_or_init(|| Regex::new(r"(?is)<style[^>]*>.*?</style>").unwrap());
    let block_re = BLOCK_RE
        .get_or_init(|| Regex::new(r"(?i)</?(?:p|div|br|h1|h2|h3|h4|li|tr|section|article)[^>]*>").unwrap());
    let tag_re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());

    let no_script = script_re.replace_all(html, "");
    let no_style = style_re.replace_all(&no_script, "");
    let with_breaks = block_re.replace_all(&no_style, "\n");
    let stripped = tag_re.replace_all(&with_breaks, " ");
    collapse_whitespace(&decode_entities(&stripped))
}

fn extract_html_title(html: &str) -> Option<String> {
    static TITLE_RE: OnceLock<Regex> = OnceLock::new();
    let re = TITLE_RE.get_or_init(|| Regex::new(r"(?is)<title[^>]*>(.*?)</title>").unwrap());
    re.captures(html)
        .and_then(|c| c.get(1))
        .map(|m| decode_entities(m.as_str()).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn format_delimited_table(text: &str, delim: char) -> String {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).take(80).collect();
    if lines.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for (idx, line) in lines.iter().enumerate() {
        let cells: Vec<String> = line
            .split(delim)
            .map(|c| c.trim().trim_matches('"').replace('|', "\\|"))
            .collect();
        out.push_str("| ");
        out.push_str(&cells.join(" | "));
        out.push_str(" |\n");
        if idx == 0 {
            let sep = vec!["---"; cells.len().max(1)].join(" | ");
            out.push_str(&format!("| {} |\n", sep));
        }
    }
    out
}

fn format_json(text: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(text) {
        Ok(val) => format!(
            "```json\n{}\n```",
            serde_json::to_string_pretty(&val).unwrap_or_else(|_| text.to_string())
        ),
        Err(_) => text.to_string(),
    }
}

fn decode_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = Vec::new();
    for line in s.lines() {
        let cleaned = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !cleaned.is_empty() {
            out.push(cleaned);
        }
    }
    out.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_csv_and_html_cleanly() {
        let csv = "Name,Role\nIan,Founder\nClaude,AI";
        let md = extract_bytes_to_markdown("csv", csv.as_bytes()).unwrap();
        assert!(md.contains("| Name | Role |"));
        assert!(md.contains("| Ian | Founder |"));

        let html = "<html><head><title>Test</title><style>body{}</style></head><body><h1>Hello</h1><p>World &amp; AI</p></body></html>";
        let hmd = extract_bytes_to_markdown("html", html.as_bytes()).unwrap();
        assert!(hmd.contains("Hello"));
        assert!(hmd.contains("World & AI"));
        assert!(!hmd.contains("body{}"));
    }
}
