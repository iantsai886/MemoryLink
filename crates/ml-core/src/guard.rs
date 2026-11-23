use regex::Regex;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct SecretFinding {
    pub kind: &'static str,
    pub snippet: String,
}

pub struct SecretGuard;

impl SecretGuard {
    fn patterns() -> &'static Vec<(&'static str, Regex)> {
        static PATTERNS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
        PATTERNS.get_or_init(|| {
            vec![
                (
                    "OpenAI / Anthropic API Key",
                    Regex::new(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}\b").unwrap(),
                ),
                (
                    "Google API Key",
                    Regex::new(r"\bAIza[0-9A-Za-z\-_]{35}\b").unwrap(),
                ),
                (
                    "GitHub Token",
                    Regex::new(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b").unwrap(),
                ),
                (
                    "AWS Access Key",
                    Regex::new(r"\bAKIA[0-9A-Z]{16}\b").unwrap(),
                ),
                (
                    "Slack Token",
                    Regex::new(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b").unwrap(),
                ),
                (
                    "Private Key Block",
                    Regex::new(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----").unwrap(),
                ),
            ]
        })
    }

    pub fn scan(content: &str) -> Vec<SecretFinding> {
        let mut findings = Vec::new();
        for (kind, re) in Self::patterns() {
            if let Some(m) = re.find(content) {
                let raw = m.as_str();
                let masked = if raw.len() > 8 {
                    format!("{}...{}", &raw[..4], &raw[raw.len() - 3..])
                } else {
                    "***".to_string()
                };
                findings.push(SecretFinding {
                    kind,
                    snippet: masked,
                });
            }
        }
        findings
    }

    pub fn ensure_clean(content: &str) -> anyhow::Result<()> {
        let findings = Self::scan(content);
        if findings.is_empty() {
            Ok(())
        } else {
            let summary: Vec<String> = findings
                .iter()
                .map(|f| format!("{} ({})", f.kind, f.snippet))
                .collect();
            anyhow::bail!(
                "SecretGuard blocked write: detected sensitive credential(s): {}",
                summary.join(", ")
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_openai_key() {
        let text = "my key is sk-proj-abcdefghijklmnopqrstuvwxyz123456";
        assert!(SecretGuard::ensure_clean(text).is_err());
    }

    #[test]
    fn allows_normal_notes() {
        let text = "MemoryLink connects [[Claude]] and [[Gemini]] via MCP.";
        assert!(SecretGuard::ensure_clean(text).is_ok());
    }
}
