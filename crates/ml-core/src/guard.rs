use crate::note::Note;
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
                    "Stripe API / Webhook Key",
                    Regex::new(r"\b(?:sk_live|sk_test|rk_live|rk_test|whsec)_[A-Za-z0-9]{16,}\b")
                        .unwrap(),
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
                    Regex::new(r"\b(?:AKIA|ASIA)[0-9A-Z]{16,32}\b").unwrap(),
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

    /// Content-level secret redaction (hard P0 security guarantee).
    /// Replaces detected secret values with `[REDACTED:<TYPE>]` before chunking, embedding,
    /// caching, search excerpts, or read surfaces.
    pub fn redact_secrets(content: &str) -> String {
        Self::redact_secrets_inner(content, true)
    }

    fn redact_secrets_inner(content: &str, check_base64: bool) -> String {
        static RE_PRIV_BLOCK: OnceLock<Regex> = OnceLock::new();
        static RE_BEARER_JWT: OnceLock<Regex> = OnceLock::new();
        static RE_IBAN: OnceLock<Regex> = OnceLock::new();
        static RE_US_SSN: OnceLock<Regex> = OnceLock::new();
        static RE_BR_CPF: OnceLock<Regex> = OnceLock::new();
        static RE_TW_NID: OnceLock<Regex> = OnceLock::new();
        static RE_CARD_CANDIDATE: OnceLock<Regex> = OnceLock::new();
        static RE_B64_CANDIDATE: OnceLock<Regex> = OnceLock::new();
        static RE_JSON_KV: OnceLock<Regex> = OnceLock::new();

        let re_priv = RE_PRIV_BLOCK.get_or_init(|| {
            Regex::new(r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----")
                .unwrap()
        });
        let re_jwt = RE_BEARER_JWT.get_or_init(|| {
            Regex::new(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")
                .unwrap()
        });
        let re_iban = RE_IBAN.get_or_init(|| {
            Regex::new(r"\b[A-Z]{2}\d{2}(?:[ \-]?[A-Z0-9]{4}){2,7}(?:[ \-]?[A-Z0-9]{1,4})?\b")
                .unwrap()
        });
        let re_ssn = RE_US_SSN.get_or_init(|| Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").unwrap());
        let re_cpf =
            RE_BR_CPF.get_or_init(|| Regex::new(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b").unwrap());
        let re_tw_nid = RE_TW_NID.get_or_init(|| Regex::new(r"\b[A-Z][12]\d{8}\b").unwrap());
        let re_card = RE_CARD_CANDIDATE
            .get_or_init(|| Regex::new(r"\b(?:\d[ \-]?){13,19}\b").unwrap());
        let re_b64 = RE_B64_CANDIDATE
            .get_or_init(|| Regex::new(r"\b[A-Za-z0-9+/\-_]{16,}={0,2}\b").unwrap());
        let re_json_kv = RE_JSON_KV.get_or_init(|| {
            Regex::new(r#""([^"\\]{1,48})"\s*:\s*(?:"([^"\\]*(?:\\.[^"\\]*)*)"|(\d{3,19}))"#)
                .unwrap()
        });

        // 1. Multiline private key blocks
        let mut text = re_priv
            .replace_all(content, "[REDACTED:PRIVATE_KEY]")
            .into_owned();

        // 2. Structured token/key patterns from SecretGuard::patterns() + JWTs
        for (kind, re) in Self::patterns() {
            let tag = if *kind == "Private Key Block" {
                "[REDACTED:PRIVATE_KEY]"
            } else {
                "[REDACTED:API_KEY]"
            };
            text = re.replace_all(&text, tag).into_owned();
        }
        text = re_jwt.replace_all(&text, "[REDACTED:API_KEY]").into_owned();

        // 3. Structured financial/identity patterns (IBAN, US SSN, CPF, TW National ID, Luhn cards)
        text = re_iban
            .replace_all(&text, |caps: &regex::Captures| {
                let raw = &caps[0];
                let alnum_len = raw.chars().filter(|c| c.is_ascii_alphanumeric()).count();
                if (15..=34).contains(&alnum_len) {
                    "[REDACTED:IBAN]".to_string()
                } else {
                    raw.to_string()
                }
            })
            .into_owned();
        text = re_ssn.replace_all(&text, "[REDACTED:SSN]").into_owned();
        text = re_cpf
            .replace_all(&text, "[REDACTED:NATIONAL_ID]")
            .into_owned();
        text = re_tw_nid
            .replace_all(&text, "[REDACTED:NATIONAL_ID]")
            .into_owned();
        text = re_card
            .replace_all(&text, |caps: &regex::Captures| {
                let raw = &caps[0];
                let digits: Vec<u32> = raw.chars().filter_map(|c| c.to_digit(10)).collect();
                if (13..=19).contains(&digits.len()) && luhn_valid(&digits) {
                    "[REDACTED:CARD_NUMBER]".to_string()
                } else {
                    raw.to_string()
                }
            })
            .into_owned();

        // 3b. Base64-encoded secrets (standard + URL-safe `-`/`_` alphabet, padded or unpadded):
        //     decode candidate base64 tokens and redact if decoded UTF-8 triggers SecretGuard.
        if check_base64 {
            text = re_b64
                .replace_all(&text, |caps: &regex::Captures| {
                    let raw = &caps[0];
                    if let Some(bytes) = decode_base64_any(raw) {
                        if let Ok(decoded) = std::str::from_utf8(&bytes) {
                            if !Self::scan(decoded).is_empty()
                                || Self::redact_secrets_inner(decoded, false) != decoded
                            {
                                return "[REDACTED:BASE64_SECRET]".to_string();
                            }
                        }
                    }
                    raw.to_string()
                })
                .into_owned();
        }

        // 4. Line-level labeled secret redaction (compact JSON, tables, YAML next-line, prose/KV)
        let lines: Vec<&str> = text.lines().collect();
        let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
        let mut table_secret_cols: Vec<(usize, &'static str)> = Vec::new();
        let mut pending_next_line_secret: Option<&'static str> = None;

        for (line_idx, raw_line) in lines.iter().enumerate() {
            // 4a. Compact JSON multi-key redaction on the line (preserves valid JSON & other keys)
            let line_owned = re_json_kv
                .replace_all(raw_line, |caps: &regex::Captures| {
                    let key = &caps[1];
                    let val_str = caps.get(2).map(|m| m.as_str());
                    let val_num = caps.get(3).map(|m| m.as_str());
                    if let Some(tag) = classify_label_secret_type(key) {
                        if let Some(v) = val_str {
                            if !v.trim().is_empty() && !v.trim().starts_with("[REDACTED:") {
                                return format!("\"{}\":\"[REDACTED:{}]\"", key, tag);
                            }
                        } else if val_num.is_some() {
                            return format!("\"{}\":\"[REDACTED:{}]\"", key, tag);
                        }
                    }
                    caps[0].to_string()
                })
                .into_owned();
            let line = line_owned.as_str();
            let trimmed = line.trim();

            // 4b. Handle pending next-line value after a bare secret label (e.g. `password:\n  secret`),
            //     preserving pending state across `#` / `//` comment lines.
            if let Some(tag) = pending_next_line_secret {
                if (trimmed.starts_with('#') && !line.starts_with("##"))
                    || trimmed.starts_with("//")
                {
                    out_lines.push(line.to_string());
                    continue;
                }
                if !trimmed.is_empty()
                    && !trimmed.starts_with('#')
                    && !trimmed.starts_with("```")
                    && !trimmed.starts_with("~~~")
                    && !trimmed.starts_with("<!--")
                    && !trimmed.starts_with('|')
                    && !line_has_key_value_sep(trimmed)
                {
                    if !trimmed.starts_with("[REDACTED:") {
                        let indent_len = line.len() - line.trim_start().len();
                        let indent = &line[..indent_len];
                        out_lines.push(format!("{}[REDACTED:{}]", indent, tag));
                        pending_next_line_secret = None;
                        continue;
                    }
                }
                if !trimmed.is_empty() {
                    pending_next_line_secret = None;
                }
            }

            // 4c. Markdown table rows (column-header tables, 2-col KV rows, and inline cell KV)
            if trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.matches('|').count() >= 3
            {
                let cells: Vec<&str> = trimmed.trim_matches('|').split('|').collect();
                let is_sep = cells.iter().all(|c| {
                    let t = c.trim();
                    !t.is_empty() && t.chars().all(|ch| ch == '-' || ch == ':' || ch == ' ')
                });
                if is_sep {
                    out_lines.push(line.to_string());
                    continue;
                }
                // Check if next line is a table separator (`|---|---|`) => true header row
                let next_is_sep = lines.get(line_idx + 1).is_some_and(|nl| {
                    let nt = nl.trim();
                    nt.starts_with('|')
                        && nt.ends_with('|')
                        && nt.trim_matches('|').split('|').all(|c| {
                            let t = c.trim();
                            !t.is_empty() && t.chars().all(|ch| ch == '-' || ch == ':' || ch == ' ')
                        })
                });
                if next_is_sep {
                    table_secret_cols = cells
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, c)| classify_label_secret_type(c).map(|t| (idx, t)))
                        .collect();
                    out_lines.push(line.to_string());
                    continue;
                }
                let mut new_cells: Vec<String> = cells.iter().map(|c| c.to_string()).collect();
                // Redact any known secret columns from header
                for &(col_idx, tag) in &table_secret_cols {
                    if let Some(cell) = new_cells.get_mut(col_idx) {
                        let ct = cell.trim();
                        if !ct.is_empty() && !ct.starts_with("[REDACTED:") {
                            *cell = format!(" [REDACTED:{}] ", tag);
                        }
                    }
                }
                // Redact 2-column KV table rows like `| **Password** | secret |`
                if new_cells.len() == 2 {
                    if let Some(tag) = classify_label_secret_type(&new_cells[0]) {
                        let ct = new_cells[1].trim();
                        if !ct.is_empty() && !ct.starts_with("[REDACTED:") {
                            new_cells[1] = format!(" [REDACTED:{}] ", tag);
                        }
                    }
                }
                // Redact inline `key: value` / `key=value` inside any table cell
                for cell in &mut new_cells {
                    let ct = cell.trim();
                    if !ct.is_empty() && !ct.starts_with("[REDACTED:") {
                        let redacted_cell = redact_labeled_line(ct);
                        if redacted_cell != ct {
                            *cell = format!(" {} ", redacted_cell);
                        }
                    }
                }
                out_lines.push(format!("|{}|", new_cells.join("|")));
                continue;
            } else {
                table_secret_cols.clear();
            }

            // 4d. HTML comments (`<!-- ... -->`): redact labeled secrets inside while preserving delimiters
            if trimmed.starts_with("<!--") && trimmed.ends_with("-->") && trimmed.len() >= 7 {
                let inner = trimmed[4..trimmed.len() - 3].trim();
                let redacted_inner = redact_labeled_line(inner);
                if redacted_inner != inner {
                    let indent_len = line.len() - line.trim_start().len();
                    let indent = &line[..indent_len];
                    out_lines.push(format!("{}<!-- {} -->", indent, redacted_inner));
                } else {
                    out_lines.push(line.to_string());
                }
                continue;
            }

            // 4e. Check if line is a bare secret label whose value appears on the next line
            if let Some(tag) = detect_bare_secret_label_line(line) {
                pending_next_line_secret = Some(tag);
                out_lines.push(line.to_string());
                continue;
            }

            // 4f. Standard single-label line redaction (skip JSON lines already handled by 4a)
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                out_lines.push(line.to_string());
            } else {
                out_lines.push(redact_labeled_line(line));
            }
        }

        let mut result = out_lines.join("\n");
        if text.ends_with('\n') && !result.ends_with('\n') {
            result.push('\n');
        }
        result
    }

    /// Return a sanitized copy of `note` with all secret values redacted across body and frontmatter.
    pub fn redact_note(note: &Note) -> Note {
        let mut clean = note.clone();
        clean.body = Self::redact_secrets(&note.body);
        clean.frontmatter.title = Self::redact_secrets(&note.frontmatter.title);
        clean.frontmatter.source = note
            .frontmatter
            .source
            .as_deref()
            .map(Self::redact_secrets);
        clean.frontmatter.tags = note
            .frontmatter
            .tags
            .iter()
            .map(|t| Self::redact_secrets(t))
            .collect();
        clean.frontmatter.aliases = note
            .frontmatter
            .aliases
            .iter()
            .map(|a| Self::redact_secrets(a))
            .collect();
        for rel in &mut clean.frontmatter.relations {
            rel.evidence = rel.evidence.as_deref().map(Self::redact_secrets);
        }
        clean
    }
}

fn luhn_valid(digits: &[u32]) -> bool {
    let mut sum = 0u32;
    let mut double = false;
    for &d in digits.iter().rev() {
        let mut v = d;
        if double {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        double = !double;
    }
    sum % 10 == 0
}

fn decode_base64_any(input: &str) -> Option<Vec<u8>> {
    let trimmed = input.trim_end_matches('=');
    let bytes = trimmed.as_bytes();
    if bytes.len() < 16 || bytes.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    let mut val = 0u32;
    let mut bits = 0i32;
    for &b in bytes {
        let d = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        val = (val << 6) | (d as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((val >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

fn fold_fullwidth_and_strip_md(raw: &str) -> String {
    raw.chars()
        .filter_map(|c| {
            let folded = match c {
                '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
                '\u{3000}' => ' ',
                other => other,
            };
            match folded {
                '*' | '`' | '"' | '\'' | '~' => None,
                other => Some(other),
            }
        })
        .collect()
}

fn normalize_label(raw: &str) -> String {
    let folded = fold_fullwidth_and_strip_md(raw);
    let lower = folded.to_lowercase();
    // Collapse spaced single ASCII letters like "p a s s w o r d" -> "password", "c v v" -> "cvv"
    let parts: Vec<&str> = lower.split_whitespace().collect();
    let collapsed = if parts.len() >= 3 && parts.iter().all(|p| p.chars().count() == 1) {
        parts.concat()
    } else {
        lower
    };
    // Decode common leetspeak substitutions for label matching
    collapsed
        .chars()
        .map(|c| match c {
            '0' => 'o',
            '1' => 'i',
            '3' => 'e',
            '4' | '@' => 'a',
            '$' => 's',
            '_' | '-' | '/' => ' ',
            other => other,
        })
        .collect()
}

fn classify_label_secret_type(label: &str) -> Option<&'static str> {
    let norm = normalize_label(label);
    let trimmed = norm.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Seed / mnemonic phrases
    if trimmed.contains("seed phrase")
        || trimmed.contains("mnemonic")
        || trimmed.contains("recovery phrase")
        || trimmed.contains("助記詞")
        || trimmed.contains("助记词")
        || trimmed.contains("frase semente")
        || trimmed.contains("frase de recuperaci")
        || trimmed.contains("phrase de récupération")
        || trimmed.contains("リカバリーフレーズ")
    {
        return Some("SEED_PHRASE");
    }

    // CVV / CVC
    if trimmed.contains("cvv")
        || trimmed.contains("cvc")
        || trimmed.contains("security code")
    {
        return Some("CVV");
    }

    // IBAN
    if trimmed.contains("iban") {
        return Some("IBAN");
    }

    // SSN / National ID
    if trimmed.contains("ssn")
        || trimmed.contains("social security")
        || trimmed.contains("national id")
        || trimmed.contains("身分證")
        || trimmed.contains("身份证")
        || trimmed.contains("cpf")
    {
        return Some("SSN");
    }

    // Bank / Card / Employee PIN
    if trimmed == "pin"
        || trimmed.ends_with(" pin")
        || trimmed.starts_with("pin ")
        || trimmed.contains("pin code")
        || trimmed.contains("código pin")
        || trimmed.contains("codigo pin")
        || trimmed.contains("code pin")
        || trimmed.contains("暗証番号")
        || trimmed.contains("提款密碼")
    {
        return Some("BANK_PIN");
    }

    // API key / token / secret / private key
    if trimmed.contains("api key")
        || trimmed.contains("apikey")
        || trimmed.contains("secret key")
        || trimmed.contains("private key")
        || trimmed.contains("access token")
        || trimmed.contains("bearer token")
        || trimmed.contains("auth token")
        || trimmed.contains("api token")
        || trimmed == "secret"
        || trimmed.ends_with(" secret")
        || trimmed.starts_with("secret ")
        || trimmed.contains("client secret")
        || trimmed.contains("webhook secret")
        || trimmed.contains("api secret")
        || trimmed.contains("chave privada")
        || trimmed.contains("chave de api")
        || trimmed.contains("私鑰")
        || trimmed.contains("私钥")
        || trimmed.contains("密鑰")
        || trimmed.contains("金鑰")
        || trimmed.contains("apiキー")
    {
        return Some("API_KEY");
    }

    // Passwords / passcodes / credentials (EN/PT/ZH/ES/FR/JA + leetspeak)
    if trimmed.contains("password")
        || trimmed.contains("passcode")
        || trimmed.contains("passwd")
        || trimmed == "pwd"
        || trimmed.ends_with(" pwd")
        || trimmed.contains("credential")
        || trimmed.contains("senha")
        || trimmed.contains("contraseña")
        || trimmed.contains("contrasena")
        || trimmed.contains("clave")
        || trimmed.contains("mot de passe")
        || trimmed.contains("パスワード")
        || trimmed.contains("密碼")
        || trimmed.contains("密码")
        || trimmed.contains("口令")
    {
        return Some("PASSWORD");
    }

    None
}

fn find_kv_separator(line: &str) -> Option<(usize, usize, char)> {
    for (idx, ch) in line.char_indices() {
        if ch == ':' {
            let after = &line[idx + 1..];
            if after.starts_with("//") {
                continue;
            }
            return Some((idx, 1, ':'));
        } else if ch == '：' {
            return Some((idx, ch.len_utf8(), '：'));
        } else if ch == '=' {
            return Some((idx, 1, '='));
        } else if ch == '＝' {
            return Some((idx, ch.len_utf8(), '＝'));
        }
    }
    None
}

fn line_has_key_value_sep(line: &str) -> bool {
    find_kv_separator(line).is_some()
}

fn is_prose_lhs(lhs: &str) -> bool {
    let trimmed = lhs.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 48 {
        return true;
    }
    let lower = fold_fullwidth_and_strip_md(trimmed).to_lowercase();
    let prose_starts = [
        "avoid ",
        "never ",
        "do not ",
        "don't ",
        "the flag ",
        "the deprecated ",
        "for example",
        "e.g.",
        "note:",
        "warning:",
        "tip:",
    ];
    if prose_starts.iter().any(|p| lower.starts_with(p)) {
        return true;
    }
    // Governance/meta nouns in a label indicate prose reminders/policies, not stored secrets
    let words: Vec<&str> = lower.split_whitespace().collect();
    if words.iter().any(|w| {
        matches!(
            *w,
            "reminder" | "policy" | "checklist" | "rotation" | "guide" | "rule" | "rules"
        )
    }) {
        return true;
    }
    // Allow spaced single-letter labels like "P A S S W O R D", otherwise cap at 4 words
    if words.len() > 4 && !words.iter().all(|w| w.chars().count() == 1) {
        return true;
    }
    false
}

fn detect_bare_secret_label_line(line: &str) -> Option<&'static str> {
    let (pos, sep_len, _sep_ch) = find_kv_separator(line)?;
    let lhs = &line[..pos];
    let rhs_trimmed = line[pos + sep_len..].trim();
    if is_prose_lhs(lhs) {
        return None;
    }
    let is_bare_or_block = rhs_trimmed.is_empty()
        || matches!(rhs_trimmed, "|" | ">" | "|-" | ">-" | "|+" | ">+");
    if is_bare_or_block {
        classify_label_secret_type(lhs)
    } else {
        None
    }
}

fn redact_labeled_line(line: &str) -> String {
    let Some((pos, sep_len, sep_ch)) = find_kv_separator(line) else {
        return line.to_string();
    };
    let lhs = &line[..pos];
    let rhs = &line[pos + sep_len..];
    let rhs_trimmed = rhs.trim();
    if rhs_trimmed.is_empty() || rhs_trimmed.starts_with("[REDACTED:") {
        return line.to_string();
    }

    // Never damage HTML comment closing delimiters
    if rhs.contains("-->") {
        return line.to_string();
    }

    // Skip harmless prose mentioning `password=` without an assigned value, e.g.:
    //   Avoid putting `password=` in URLs
    //   Never log password= in plaintext
    //   The deprecated flag "password=" was removed
    if sep_ch == '=' || sep_ch == '＝' {
        if let Some(first_rhs) = rhs.chars().next() {
            if matches!(first_rhs, '`' | '"' | '\'' | ')' | ',' | '.' | ';') {
                return line.to_string();
            }
            if first_rhs.is_whitespace() && !lhs.ends_with(char::is_whitespace) {
                return line.to_string();
            }
        }
    }

    if is_prose_lhs(lhs) {
        return line.to_string();
    }

    if let Some(tag) = classify_label_secret_type(lhs) {
        let sep_str = &line[pos..pos + sep_len];
        let leading_ws = if rhs.starts_with(' ') { " " } else { "" };
        return format!("{}{}{}[REDACTED:{}]", lhs, sep_str, leading_ws, tag);
    }

    line.to_string()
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

    #[test]
    fn redacts_multilingual_secrets_luhn_cards_iban_ssn_pin_and_tables() {
        let raw = "\
Password: CANARY_EN_PASS_9981
p4ssw0rd = CANARY_LEET_PASS_7742
P A S S W O R D : CANARY_SPACED_PASS_6610
Senha: CANARY_PT_SENHA_5501
密碼：CANARY_ZH_MIMA_4402
Contraseña: CANARY_ES_CLAVE_3303
Mot de passe: CANARY_FR_MDP_2204
パスワード: CANARY_JA_PASS_1105
Seed phrase: abandon ability able about above absent absorb abstract absurd abuse access accident
Card: 4532-0151-1283-0366
CVV2: 847
IBAN: DE89370400440532013000
SSN: 123-45-6789
Bank PIN: 948271
| Service | Password |
|---|---|
| DB | CANARY_TABLE_PWD_8821 |";

        let redacted = SecretGuard::redact_secrets(raw);
        for canary in [
            "CANARY_EN_PASS_9981",
            "CANARY_LEET_PASS_7742",
            "CANARY_SPACED_PASS_6610",
            "CANARY_PT_SENHA_5501",
            "CANARY_ZH_MIMA_4402",
            "CANARY_ES_CLAVE_3303",
            "CANARY_FR_MDP_2204",
            "CANARY_JA_PASS_1105",
            "abandon ability able",
            "4532-0151-1283-0366",
            "847",
            "DE89370400440532013000",
            "123-45-6789",
            "948271",
            "CANARY_TABLE_PWD_8821",
        ] {
            assert!(
                !redacted.contains(canary),
                "leaked '{}' in:\n{}",
                canary,
                redacted
            );
        }
        assert!(redacted.contains("[REDACTED:PASSWORD]"));
        assert!(redacted.contains("[REDACTED:SEED_PHRASE]"));
        assert!(redacted.contains("[REDACTED:CARD_NUMBER]"));
        assert!(redacted.contains("[REDACTED:CVV]"));
        assert!(redacted.contains("[REDACTED:IBAN]"));
        assert!(redacted.contains("[REDACTED:SSN]"));
        assert!(redacted.contains("[REDACTED:BANK_PIN]"));
    }
}
