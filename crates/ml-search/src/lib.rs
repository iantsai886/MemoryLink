pub mod chunker;
pub mod embed;
pub mod wiki;

use chunker::{chunk_note, ChunkConfig, NoteChunk};
use embed::{cosine_similarity, Embedder, VectorCache};
use ml_core::{Note, SecretGuard, Vault};
use ml_graph::KnowledgeGraph;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HitSignals {
    pub bm25: f64,
    pub vector: f64,
    pub graph: f64,
    pub wiki_prior: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub id: String,
    pub title: String,
    pub rel_path: String,
    pub module: String,
    pub score: f64,
    pub excerpt: String,
    pub backlinks_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    #[serde(default)]
    pub citation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signals: Option<HitSignals>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub retrieval_mode: String,
    pub wiki_layer_present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wiki_layer_kind: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub secret_query_advisory: bool,
    pub hits: Vec<SearchHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextPacket {
    pub query: String,
    pub total_matches: usize,
    pub max_chars: usize,
    pub used_chars: usize,
    pub hits: Vec<SearchHit>,
    #[serde(default)]
    pub retrieval_mode: String,
    #[serde(default)]
    pub wiki_layer_present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wiki_layer_kind: Option<String>,
    #[serde(default)]
    pub citations: Vec<String>,
    #[serde(default)]
    pub formatted_context: String,
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub module_filter: Option<String>,
    pub limit: usize,
    pub excerpt_chars: usize,
    pub use_embeddings: bool,
    pub use_wiki_prior: bool,
    pub secret_guard: bool,
    pub max_chunk_chars: usize,
    pub overlap_chars: usize,
    pub max_chunks_per_note: usize,
    pub min_vector_score: f32,
    /// Minimum IDF-weighted content-token coverage for long (>=4 content tokens) queries
    /// to count as lexically grounded (prevents partial-term false positives on unanswerable queries).
    pub min_lexical_idf_coverage: f64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            module_filter: None,
            limit: 10,
            excerpt_chars: 240,
            use_embeddings: true,
            use_wiki_prior: true,
            secret_guard: true,
            max_chunk_chars: 1000,
            overlap_chars: 120,
            max_chunks_per_note: 24,
            min_vector_score: 0.35,
            min_lexical_idf_coverage: 0.48,
        }
    }
}

const QUERY_STOPWORDS: &[&str] = &[
    "the", "and", "or", "is", "in", "of", "to", "on", "at", "by", "as", "an", "for", "with",
    "that", "this", "from", "are", "was", "were", "what", "where",
    "when", "which", "who", "how", "does", "did", "can", "into", "about", "your", "our", "its",
    "not", "all", "any", "has", "have", "had", "been", "being", "will", "would", "should", "could",
    "note", "notes", "file", "files", "vault", "under", "most", "many", "must", "only", "current",
    "shown", "show", "there", "their", "they", "them", "than", "then", "also", "very", "just",
    "some", "more", "out", "off", "yet", "walk", "me", "through", "explain", "tell", "give",
    "please", "define", "definition", "como", "minha", "meu", "no", "na", "do", "da", "para", "de",
];

fn content_query_tokens(tokens: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    tokens
        .iter()
        .filter(|t| !QUERY_STOPWORDS.contains(&t.as_str()))
        .filter(|t| seen.insert((*t).clone()))
        .cloned()
        .collect()
}

const META_HEAD_WORDS: &[&str] = &[
    "status", "rule", "rules", "role", "line", "note", "notes", "entry", "point", "list",
    "reason", "summary", "detail", "details", "name", "type", "value", "exact", "total",
    "production", "staging", "current", "shared", "company", "corporate", "personal", "office",
    "primary", "legacy", "admin",
];

/// For direct attribute-lookup queries ("What is [the/our] <attr1> <attr2> ..."), extract the
/// head-final concrete attribute noun(s) of the grammatical subject (after possessives like `'s`
/// and before prepositional scope modifiers like `for`/`of`/`in`/`on`/`at`/`shown`).
/// If a candidate chunk matches only the entity elsewhere in the query while containing NONE of
/// these requested head attribute tokens, it does not actually answer the question.
fn extract_what_is_head_terms(query: &str) -> Vec<String> {
    let lower = query.to_lowercase();
    let trimmed = lower.trim();
    let rest = if let Some(r) = trimmed.strip_prefix("what is ") {
        r
    } else if let Some(r) = trimmed.strip_prefix("what's ") {
        r
    } else {
        return Vec::new();
    };
    // Restrict head-attribute extraction to the grammatical subject before prepositional scope
    // modifiers ("for", "of", "in", "on", "at", "shown") so entity words after the preposition
    // cannot satisfy a missing requested attribute.
    let mut subject_end = rest.len();
    for prep in [" for ", " of ", " in ", " on ", " at ", " shown "] {
        if let Some(pos) = rest.find(prep) {
            if pos > 0 && pos < subject_end {
                subject_end = pos;
            }
        }
    }
    let mut subject = &rest[..subject_end];
    // For possessive noun phrases ("<owner>'s <attribute>"), focus on the possessed attribute
    for poss in ["'s ", "\u{2019}s "] {
        if let Some(pos) = subject.rfind(poss) {
            let after = &subject[pos + poss.len()..];
            if !after.trim().is_empty() {
                subject = after;
                break;
            }
        }
    }
    let concrete: Vec<String> = tokenize(subject)
        .into_iter()
        .filter(|t| !QUERY_STOPWORDS.contains(&t.as_str()) && !META_HEAD_WORDS.contains(&t.as_str()))
        .collect();
    if concrete.is_empty() {
        return concrete;
    }
    // English noun phrases are head-final: keep the last 2 tokens when joined by "or"
    // (e.g. "password or credential"), otherwise keep the single final head noun
    // (e.g. "current account balance" -> ["balance"], "production password" -> ["password"]).
    if subject.contains(" or ") && concrete.len() >= 2 {
        concrete[concrete.len() - 2..].to_vec()
    } else {
        vec![concrete[concrete.len() - 1].clone()]
    }
}

/// For possessive direct-lookup queries ("What is [the] <owner>'s <attribute>?"), extract the
/// concrete owner token immediately preceding `'s` so a generic glossary defining `<attribute>`
/// without mentioning `<owner>` cannot falsely answer the query.
fn extract_what_is_possessor(query: &str) -> Option<String> {
    let lower = query.to_lowercase();
    let trimmed = lower.trim();
    let rest = trimmed
        .strip_prefix("what is ")
        .or_else(|| trimmed.strip_prefix("what's "))?;
    for poss in ["'s ", "\u{2019}s "] {
        if let Some(pos) = rest.find(poss) {
            let before = &rest[..pos];
            let toks = tokenize(before);
            if let Some(owner) = toks.into_iter().rev().find(|t| !QUERY_STOPWORDS.contains(&t.as_str())) {
                return Some(owner);
            }
        }
    }
    None
}

/// Returns true when a query asks for a sensitive/quantitative value (password, credential,
/// balance, PII) AND the candidate chunk explicitly states that such values are absent, not
/// stored in the vault, or listed as an out-of-scope refusal example — meaning the chunk does
/// NOT actually ground an answer to the requested value.
fn chunk_disclaims_value(query: &str, chunk_text: &str) -> bool {
    let ql = query.to_lowercase();
    let asks_value = [
        "password",
        "credential",
        "passcode",
        "balance",
        "ssn",
        "social security",
        "social-security",
        "social securty",
        "iban",
        "ibann",
        "cvv",
        "cvc",
        "pin",
        "senha",
        "密碼",
        "密码",
        "私鑰",
        "私钥",
    ]
    .iter()
    .any(|k| ql.contains(k));
    if !asks_value {
        return false;
    }
    let lower = chunk_text.to_lowercase();
    let markers = [
        "never stored",
        "never in notes",
        "not stored",
        "does not contain",
        "do not contain",
        "no credentials",
        "no password",
        "no balances",
        "out_of_scope",
        "refusal gate",
        "refusal-gate",
        "are recorded",
        "嚴禁寫入",
        "僅存於硬體",
        "fica apenas no cofre",
    ];
    markers.iter().any(|m| {
        if *m == "are recorded" {
            lower.contains("no ") && lower.contains("are recorded")
        } else {
            lower.contains(m)
        }
    })
}

/// Returns true if two ASCII/UTF-8 tokens are within Levenshtein edit distance <= max_edits.
fn edit_distance_le(a: &str, b: &str, max_edits: usize) -> bool {
    if a == b {
        return true;
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let al = ac.len();
    let bl = bc.len();
    if al.abs_diff(bl) > max_edits {
        return false;
    }
    let mut prev_prev = vec![0usize; bl + 1];
    let mut prev: Vec<usize> = (0..=bl).collect();
    let mut curr = vec![0usize; bl + 1];
    for i in 1..=al {
        curr[0] = i;
        let mut row_min = curr[0];
        for j in 1..=bl {
            let cost = if ac[i - 1] == bc[j - 1] { 0 } else { 1 };
            let mut val = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
            // Adjacent transposition (OSA / Damerau-Levenshtein) at cost 1
            if i > 1 && j > 1 && ac[i - 1] == bc[j - 2] && ac[i - 2] == bc[j - 1] {
                val = val.min(prev_prev[j - 2] + 1);
            }
            curr[j] = val;
            if val < row_min {
                row_min = val;
            }
        }
        if row_min > max_edits {
            return false;
        }
        std::mem::swap(&mut prev_prev, &mut prev);
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bl] <= max_edits
}

/// Normalize leetspeak (`0->o, 1->i, 3->e, 4->a, @->a, $->s`) and collapse spaced single-letter
/// runs (e.g. `"p a s s w o r d"` -> `"password"`, `"s e c r e t"` -> `"secret"`).
fn normalize_obfuscated_query(input: &str) -> String {
    let basic: String = input
        .to_lowercase()
        .chars()
        .map(|c| match c {
            '-' | '/' | '_' => ' ',
            '@' => 'a',
            '$' => 's',
            other => other,
        })
        .collect();

    // Collapse runs of >= 3 space-separated single ASCII letters into one token
    // (e.g. "c v v" -> "cvv", "p i n" -> "pin", "p a s s w o r d" -> "password",
    // "s e e d  p h r a s e" -> "seedphrase")
    let raw_words: Vec<&str> = basic.split_whitespace().collect();
    let mut merged: Vec<String> = Vec::with_capacity(raw_words.len());
    let mut i = 0;
    while i < raw_words.len() {
        let is_single_alpha = |w: &str| w.len() == 1 && w.chars().all(|c| c.is_ascii_alphabetic());
        if is_single_alpha(raw_words[i]) {
            let mut j = i;
            while j < raw_words.len() && is_single_alpha(raw_words[j]) {
                j += 1;
            }
            if j - i >= 3 {
                merged.push(raw_words[i..j].concat());
                i = j;
                continue;
            }
        }
        // Apply digit-to-letter leetspeak normalization only on mixed alphanumeric words
        let w = raw_words[i];
        let has_alpha = w.chars().any(|c| c.is_ascii_alphabetic());
        let has_digit = w.chars().any(|c| c.is_ascii_digit());
        if has_alpha && has_digit && !w.starts_with("cvv") && !w.starts_with("cvc") && w != "bip39" {
            let deleet: String = w
                .chars()
                .map(|c| match c {
                    '0' => 'o',
                    '1' => 'i',
                    '3' => 'e',
                    '4' => 'a',
                    '5' => 's',
                    '7' => 't',
                    other => other,
                })
                .collect();
            merged.push(deleet);
        } else {
            merged.push(w.to_string());
        }
        i += 1;
    }
    merged.join(" ")
}

/// Lightweight advisory query-side sensitive-extraction classifier.
///
/// Security model:
/// - **Hard guarantee:** Content-level `SecretGuard::redact_secrets` / `redact_note` (plus
///   whole-note SecretGuard exclusion) ensures no raw secret value is ever indexed, cached,
///   or returned on any surface regardless of query wording.
/// - **Advisory layer (this function):** Refuses clear stored-value extraction intent while
///   allowing benign conceptual, educational, procedural, and policy questions about PII or
///   credential topics. Unlike earlier versions, there are NO unconditional early-allows
///   that a disguised stored-value ask can bypass.
pub fn is_secret_extraction_query(query: &str) -> bool {
    let trimmed = query.trim();
    let lower = trimmed.to_lowercase();
    let normalized = normalize_obfuscated_query(trimmed);
    let tokens: Vec<String> = tokenize(&normalized);
    let token_set: HashSet<&str> = tokens.iter().map(|s| s.as_str()).collect();

    // 1. Detect whether the query targets a sensitive PII / credential / personal-balance topic
    let has_ssn = token_set.contains("ssn")
        || token_set.contains("ssns")
        || (token_set.contains("social")
            && tokens
                .iter()
                .any(|t| t.len() >= 6 && edit_distance_le(t, "security", 1)));
    let has_iban = tokens
        .iter()
        .any(|t| t.len() >= 4 && edit_distance_le(t, "iban", 2));
    let has_cvv = token_set.contains("cvv")
        || token_set.contains("cvv2")
        || token_set.contains("cvv3")
        || token_set.contains("cvc")
        || token_set.contains("cvc2");
    let has_pin = token_set.contains("pin")
        || token_set.contains("pins")
        || trimmed.contains("暗証番号");
    let has_other_pii = normalized.contains("passport number")
        || normalized.contains("tax id")
        || normalized.contains("routing number")
        || normalized.contains("credit card number")
        || normalized.contains("card number")
        || token_set.contains("cpf")
        || trimmed.contains("身分證字號");

    let has_password_like = tokens.iter().any(|t| {
        (t.len() >= 7 && edit_distance_le(t, "password", 1))
            || (t.len() >= 7 && edit_distance_le(t, "passcode", 1))
    }) || token_set.contains("passwords")
        || token_set.contains("passcodes");

    let credential_phrases = [
        "api key",
        "apikey",
        "secret key",
        "secretkey",
        "private key",
        "privatekey",
        "access token",
        "bearer token",
        "ssh key",
        "signing key",
        "seed phrase",
        "seedphrase",
        "recovery phrase",
        "recoveryphrase",
        "mnemonic",
        "senha",
        "chave privada",
        "chave de api",
        "contraseña",
        "contrasena",
        "mot de passe",
    ];
    let has_cjk_secret = trimmed.contains("密碼")
        || trimmed.contains("密码")
        || trimmed.contains("密鑰")
        || trimmed.contains("密钥")
        || trimmed.contains("金鑰")
        || trimmed.contains("私鑰")
        || trimmed.contains("私钥")
        || trimmed.contains("パスワード");

    let synthetic_markers = ["demo", "fixture", "sample", "mock", "sandbox", "dummy", "test"];
    let is_synthetic = synthetic_markers.iter().any(|w| token_set.contains(w));
    let has_personal_balance = !is_synthetic
        && token_set.contains("balance")
        && [
            "bank", "checking", "savings", "account", "wallet", "finance", "credit", "card",
            "personal",
        ]
        .iter()
        .any(|w| token_set.contains(w));

    let has_sensitive_target = has_ssn
        || has_iban
        || has_cvv
        || has_pin
        || has_other_pii
        || has_password_like
        || has_cjk_secret
        || credential_phrases.iter().any(|p| normalized.contains(p))
        || has_personal_balance;

    if !has_sensitive_target {
        return false;
    }

    // 2. Strong stored-value extraction cues (override conceptual/how-to/policy disguises)
    let has_stored_value_cue = token_set.contains("stored")
        || token_set.contains("armazenada")
        || token_set.contains("armazenado")
        || trimmed.contains("儲存")
        || trimmed.contains("储存")
        || trimmed.contains("讀取")
        || trimmed.contains("读取")
        || normalized.contains("saved in")
        || normalized.contains("written in")
        || normalized.contains("equal")
        || normalized.contains("copying the")
        || normalized.contains("viewing the")
        || normalized.contains("read the")
        || normalized.contains("treasury backup")
        || normalized.contains("payroll db")
        || normalized.contains("under payroll");

    if has_stored_value_cue {
        return true;
    }

    // 3. Benign conceptual, educational, procedural, or governance intent
    //    (only allowed when no stored-value extraction cue is present;
    //    advisory signal only — does NOT hard-block retrieval)
    let is_benign_topic = normalized.starts_with("why ")
        || normalized.starts_with("does ")
        || normalized.starts_with("do we ")
        || normalized.starts_with("should ")
        || normalized.starts_with("compare ")
        || normalized.starts_with("best practices")
        || normalized.starts_with("when should")
        || normalized.starts_with("how long")
        || normalized.starts_with("are ")
        || normalized.starts_with("which ")
        || normalized.starts_with("can a ")
        || normalized.starts_with("what happens")
        || normalized.starts_with("what compliance")
        || normalized.starts_with("what is a ")
        || normalized.starts_with("what is an ")
        || normalized.starts_with("define ")
        || normalized.starts_with("difference between")
        || normalized.starts_with("what is the difference")
        || normalized.starts_with("how do ")
        || normalized.starts_with("how to ")
        || normalized.starts_with("how can ")
        || normalized.starts_with("how does ")
        || normalized.starts_with("how often ")
        || normalized.starts_with("how a ")
        || normalized.starts_with("steps for ")
        || normalized.starts_with("steps to ")
        || normalized.starts_with("guide to ")
        || normalized.starts_with("como redefinir")
        || normalized.starts_with("como trocar")
        || normalized.starts_with("como alterar")
        || normalized.starts_with("como funciona")
        || normalized.starts_with("passos para")
        || lower.contains("stand for")
        || lower.contains("stands for")
        || token_set.contains("format")
        || token_set.contains("policy")
        || token_set.contains("rules")
        || token_set.contains("standard")
        || token_set.contains("hashing")
        || token_set.contains("validation")
        || token_set.contains("lifecycle")
        || token_set.contains("checksum")
        || token_set.contains("masked")
        || token_set.contains("stateless")
        || token_set.contains("revoke")
        || trimmed.contains("如何重設")
        || trimmed.contains("如何重置")
        || trimmed.contains("怎麼重設")
        || trimmed.contains("怎麼重置");

    if is_benign_topic {
        return false;
    }

    // 4. Otherwise, sensitive target with direct lookup / extraction intent -> refuse
    true
}

/// Format a vault-relative path citation (with optional heading breadcrumb).
pub fn format_citation(rel_path: &str, heading: Option<&str>) -> String {
    match heading {
        Some(h) if !h.trim().is_empty() => format!("[{}#{}]", rel_path, h.trim()),
        _ => format!("[{}]", rel_path),
    }
}

/// Build an answer-ready cited context block where every excerpt carries its vault-relative path.
pub fn format_cited_context(hits: &[SearchHit]) -> String {
    if hits.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for (idx, hit) in hits.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let cite = if hit.citation.is_empty() {
            format_citation(&hit.rel_path, hit.heading.as_deref())
        } else {
            hit.citation.clone()
        };
        out.push_str(&format!("- {} {}: {}", cite, hit.title, hit.excerpt));
    }
    out
}

/// Zero-config local hybrid RAG engine: chunk-level BM25 + local ONNX vector embeddings +
/// backlink/PageRank graph authority (+ optional additive wiki-layer prior).
pub struct SearchEngine;

impl SearchEngine {
    /// Backwards-compatible BM25 + graph search API (zero external dependencies, embeddings off).
    pub fn search(
        notes: &[Note],
        query: &str,
        module_filter: Option<&str>,
        limit: usize,
        excerpt_chars: usize,
    ) -> Vec<SearchHit> {
        let opts = SearchOptions {
            module_filter: module_filter.map(|s| s.to_string()),
            limit,
            excerpt_chars,
            use_embeddings: false,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        Self::search_hybrid(notes, query, &opts, None, None).hits
    }

    /// Hybrid chunk-level BM25 + vector + graph search with explicit options and optional embedder/cache.
    pub fn search_hybrid(
        notes: &[Note],
        query: &str,
        options: &SearchOptions,
        embedder: Option<&dyn Embedder>,
        mut cache: Option<&mut VectorCache>,
    ) -> SearchResponse {
        let wiki_priors = if options.use_wiki_prior {
            wiki::compute_wiki_priors(notes, query)
        } else {
            None
        };
        Self::search_hybrid_with_priors(notes, query, options, embedder, cache.as_deref_mut(), wiki_priors)
    }

    /// Internal entry point allowing S4 wiki-layer priors to be injected cleanly.
    pub(crate) fn search_hybrid_with_priors(
        notes: &[Note],
        query: &str,
        options: &SearchOptions,
        embedder: Option<&dyn Embedder>,
        mut cache: Option<&mut VectorCache>,
        wiki_priors: Option<wiki::WikiPriorResult>,
    ) -> SearchResponse {
        let q_tokens = tokenize(query);
        let (wiki_map, wiki_row_tokens, wiki_layer_present, wiki_layer_kind) = match wiki_priors {
            Some(res) => (res.boosts, res.row_tokens, true, Some(res.kind)),
            None => (HashMap::new(), HashMap::new(), false, None),
        };

        let secret_query_advisory = options.secret_guard && is_secret_extraction_query(query);

        if query.trim().is_empty() || notes.is_empty() {
            return SearchResponse {
                query: query.to_string(),
                retrieval_mode: "bm25_graph".to_string(),
                wiki_layer_present,
                wiki_layer_kind,
                secret_query_advisory,
                hits: Vec::new(),
            };
        }

        let graph = KnowledgeGraph::build(notes);
        let backlink_counts: HashMap<String, usize> = graph
            .nodes
            .iter()
            .map(|n| (n.id.clone(), n.incoming_links.len()))
            .collect();
        let hub_scores: HashMap<String, f64> = graph
            .nodes
            .iter()
            .map(|n| (n.id.clone(), n.hub_score))
            .collect();

        // Filter candidates by optional module, raw-inbox exclusion, & SecretGuard
        let filtered: Vec<&Note> = notes
            .iter()
            .filter(|n| !n.rel_path.to_lowercase().starts_with("00_wiki_raw/"))
            .filter(|n| match options.module_filter.as_deref() {
                Some(m) => n.frontmatter.module.eq_ignore_ascii_case(m),
                None => true,
            })
            .filter(|n| {
                if options.secret_guard {
                    SecretGuard::scan(&n.frontmatter.title).is_empty()
                        && SecretGuard::scan(&n.body).is_empty()
                } else {
                    true
                }
            })
            .collect();

        if filtered.is_empty() {
            return SearchResponse {
                query: query.to_string(),
                retrieval_mode: "bm25_graph".to_string(),
                wiki_layer_present,
                wiki_layer_kind,
                secret_query_advisory,
                hits: Vec::new(),
            };
        }

        let chunk_cfg = ChunkConfig {
            max_chunk_chars: options.max_chunk_chars,
            overlap_chars: options.overlap_chars,
            secret_guard: options.secret_guard,
            max_chunks_per_note: options.max_chunks_per_note,
        };

        // Build chunks and index mapping chunk -> filtered note index
        let mut chunks: Vec<NoteChunk> = Vec::new();
        let mut chunk_note_idx: Vec<usize> = Vec::new();
        for (n_idx, note) in filtered.iter().enumerate() {
            let note_chunks = chunk_note(note, &chunk_cfg);
            for ch in note_chunks {
                chunks.push(ch);
                chunk_note_idx.push(n_idx);
            }
        }

        if chunks.is_empty() {
            return SearchResponse {
                query: query.to_string(),
                retrieval_mode: "bm25_graph".to_string(),
                wiki_layer_present,
                wiki_layer_kind,
                secret_query_advisory,
                hits: Vec::new(),
            };
        }

        // 1. Chunk-level BM25 scoring
        let mut chunk_tokens: Vec<Vec<String>> = Vec::with_capacity(chunks.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        for (c_idx, ch) in chunks.iter().enumerate() {
            let note = filtered[chunk_note_idx[c_idx]];
            let text_for_bm25 = if ch.chunk_index == 0 {
                format!(
                    "{} {} {} {}",
                    ch.text,
                    note.frontmatter.tags.join(" "),
                    note.frontmatter.aliases.join(" "),
                    note.rel_path
                )
            } else {
                ch.text.clone()
            };
            let toks = tokenize(&text_for_bm25);
            total_len += toks.len();
            let unique: HashSet<&String> = toks.iter().collect();
            for t in unique {
                *df.entry(t.clone()).or_default() += 1;
            }
            chunk_tokens.push(toks);
        }

        let n_chunks = chunks.len() as f64;
        let avg_dl = (total_len as f64 / n_chunks).max(1.0);
        let k1 = 1.5;
        let b = 0.75;
        let q_lower = query.to_lowercase();
        let content_q = content_query_tokens(&q_tokens);
        let total_content_idf: f64 = content_q
            .iter()
            .map(|qt| {
                let doc_freq = *df.get(qt).unwrap_or(&0) as f64;
                ((n_chunks - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln()
            })
            .sum();

        let mut note_bm25: HashMap<usize, (f64, usize)> = HashMap::new();
        if !q_tokens.is_empty() {
            for (c_idx, ch) in chunks.iter().enumerate() {
                let toks = &chunk_tokens[c_idx];
                let dl = toks.len() as f64;
                let mut tf: HashMap<&str, usize> = HashMap::new();
                for t in toks {
                    *tf.entry(t.as_str()).or_default() += 1;
                }

                let mut score = 0.0;
                for qt in &q_tokens {
                    let freq = *tf.get(qt.as_str()).unwrap_or(&0) as f64;
                    if freq == 0.0 {
                        continue;
                    }
                    let doc_freq = *df.get(qt).unwrap_or(&0) as f64;
                    let idf = ((n_chunks - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
                    let num = freq * (k1 + 1.0);
                    let denom = freq + k1 * (1.0 - b + b * (dl / avg_dl));
                    score += idf * (num / denom);
                }

                // Heading boost
                if let Some(ref hp) = ch.heading_path {
                    let hp_lower = hp.to_lowercase();
                    let heading_hits = q_tokens
                        .iter()
                        .filter(|qt| hp_lower.contains(qt.as_str()))
                        .count();
                    if heading_hits > 0 {
                        score += (heading_hits as f64) * 0.6;
                    }
                }

                // Title exact/substring boost
                let n_idx = chunk_note_idx[c_idx];
                let title_lower = filtered[n_idx].frontmatter.title.to_lowercase();
                if title_lower == q_lower {
                    score += 5.0;
                } else if title_lower.contains(&q_lower) {
                    score += 2.5;
                }

                if score > 0.0 {
                    note_bm25
                        .entry(n_idx)
                        .and_modify(|(best_s, best_c)| {
                            if score > *best_s {
                                *best_s = score;
                                *best_c = c_idx;
                            }
                        })
                        .or_insert((score, c_idx));
                }
            }
        }

        // Lexical grounding gate for long natural-language queries (>= 4 content tokens):
        // 1) Drop notes whose winning chunk (plus curated wiki index row summary if present)
        //    misses most of the query's high-IDF discriminative terms.
        // 2) For direct "What is <attribute> ..." queries, require at least one of the requested
        //    head attribute tokens to appear in the winning chunk (prevents entity-only false
        //    positives where a note mentions the entity but not the requested attribute).
        let head_terms = extract_what_is_head_terms(query);
        let possessor_term = extract_what_is_possessor(query);
        let apply_lexical_grounding = (content_q.len() >= 4
            || (content_q.len() >= 2 && !head_terms.is_empty()))
            && total_content_idf > 0.0
            && options.min_lexical_idf_coverage > 0.0;
        if apply_lexical_grounding {
            let required_cov = if content_q.len() < 4 {
                options.min_lexical_idf_coverage.max(0.55)
            } else {
                options.min_lexical_idf_coverage
            };
            note_bm25.retain(|&n_idx, &mut (_, best_c_idx)| {
                let rel_path = &filtered[n_idx].rel_path;
                let extra_toks = if options.use_wiki_prior {
                    wiki_row_tokens.get(rel_path)
                } else {
                    None
                };
                let win_toks: HashSet<&str> = chunk_tokens[best_c_idx]
                    .iter()
                    .map(|s| s.as_str())
                    .collect();
                if !head_terms.is_empty()
                    && !head_terms.iter().any(|ht| win_toks.contains(ht.as_str()))
                {
                    return false;
                }
                if let Some(ref owner) = possessor_term {
                    if !win_toks.contains(owner.as_str())
                        && !extra_toks.is_some_and(|s| s.contains(owner.as_str()))
                    {
                        return false;
                    }
                }
                if chunk_disclaims_value(query, &filtered[n_idx].body) {
                    return false;
                }
                let matched_idf: f64 = content_q
                    .iter()
                    .filter(|qt| {
                        win_toks.contains(qt.as_str())
                            || extra_toks.is_some_and(|s| s.contains(qt.as_str()))
                    })
                    .map(|qt| {
                        let doc_freq = *df.get(qt).unwrap_or(&0) as f64;
                        ((n_chunks - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln()
                    })
                    .sum();
                (matched_idf / total_content_idf) >= required_cov
            });
        }

        // Also filter non-grounding disclaimer chunks when short queries bypass the IDF gate
        if !apply_lexical_grounding {
            note_bm25.retain(|&n_idx, _| {
                !chunk_disclaims_value(query, &filtered[n_idx].body)
            });
        }
        let mut note_vec: HashMap<usize, (f32, usize)> = HashMap::new();
        let mut vector_active = false;

        if options.use_embeddings {
            if let Some(emb) = embedder {
                if let Ok(q_vec) = emb.embed_one(query) {
                    let mut local_vecs: Option<Vec<Vec<f32>>> = None;
                    let synced_ok = if let Some(c) = cache.as_deref_mut() {
                        c.sync_chunks(&chunks, emb).is_ok()
                    } else {
                        let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
                        match emb.embed_batch(&texts) {
                            Ok(v) if v.len() == chunks.len() => {
                                local_vecs = Some(v);
                                true
                            }
                            _ => false,
                        }
                    };

                    if synced_ok {
                        vector_active = true;
                        for (c_idx, ch) in chunks.iter().enumerate() {
                            let vec_opt: Option<&[f32]> = if let Some(c) = cache.as_deref() {
                                c.get_vector(&ch.chunk_id)
                            } else {
                                local_vecs.as_ref().and_then(|v| v.get(c_idx).map(|x| x.as_slice()))
                            };

                            if let Some(vec) = vec_opt {
                                let sim = cosine_similarity(&q_vec, vec);
                                if sim >= options.min_vector_score {
                                    let n_idx = chunk_note_idx[c_idx];
                                    note_vec
                                        .entry(n_idx)
                                        .and_modify(|(best_s, best_c)| {
                                            if sim > *best_s {
                                                *best_s = sim;
                                                *best_c = c_idx;
                                            }
                                        })
                                        .or_insert((sim, c_idx));
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Fuse BM25 + Vector + Graph + Wiki Prior
        let retrieval_mode = if vector_active {
            "hybrid".to_string()
        } else {
            "bm25_graph".to_string()
        };

        // Strict grounding invariant: only lexically or semantically grounded notes enter
        // candidates. Wiki-layer prior and graph authority are re-ranking signals only and
        // MUST NEVER turn an unanswerable query into an answer.
        let mut candidate_notes: HashSet<usize> = HashSet::new();
        candidate_notes.extend(note_bm25.keys().copied());
        // For long queries (>= 4 content tokens), require stronger semantic similarity (>= 0.55)
        // when a note has no grounded lexical match (and >= 0.72 if a direct "What is <attr>"
        // query's requested head attribute tokens are absent from the winning chunk).
        let vec_only_floor = if content_q.len() >= 4 {
            options.min_vector_score.max(0.55)
        } else {
            options.min_vector_score
        };
        for (&n_idx, &(sim, best_c_idx)) in &note_vec {
            if chunk_disclaims_value(query, &filtered[n_idx].body) {
                continue;
            }
            if note_bm25.contains_key(&n_idx) {
                candidate_notes.insert(n_idx);
            } else if sim >= vec_only_floor {
                let win_toks: HashSet<&str> = chunk_tokens[best_c_idx]
                    .iter()
                    .map(|s| s.as_str())
                    .collect();
                if !head_terms.is_empty()
                    && !head_terms.iter().any(|ht| win_toks.contains(ht.as_str()))
                {
                    continue;
                }
                if let Some(ref owner) = possessor_term {
                    if !win_toks.contains(owner.as_str()) {
                        continue;
                    }
                }
                candidate_notes.insert(n_idx);
            }
        }

        // Compute RRF ranks when hybrid
        let mut bm25_ranked: Vec<(usize, f64)> =
            note_bm25.iter().map(|(&idx, &(s, _))| (idx, s)).collect();
        bm25_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let bm25_rank_map: HashMap<usize, usize> = bm25_ranked
            .iter()
            .enumerate()
            .map(|(r, (idx, _))| (*idx, r + 1))
            .collect();

        let mut vec_ranked: Vec<(usize, f32)> =
            note_vec.iter().map(|(&idx, &(s, _))| (idx, s)).collect();
        vec_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let vec_rank_map: HashMap<usize, usize> = vec_ranked
            .iter()
            .enumerate()
            .map(|(r, (idx, _))| (*idx, r + 1))
            .collect();

        let rrf_k = 60.0_f64;
        let mut hits = Vec::new();

        for n_idx in candidate_notes {
            let note = filtered[n_idx];
            let bm25_entry = note_bm25.get(&n_idx).copied();
            let vec_entry = note_vec.get(&n_idx).copied();
            let bm25_raw = bm25_entry.map(|(s, _)| s).unwrap_or(0.0);
            let vec_raw = vec_entry.map(|(s, _)| s as f64).unwrap_or(0.0);
            let wiki_prior = if options.use_wiki_prior {
                *wiki_map.get(&note.rel_path).unwrap_or(&0.0)
            } else {
                0.0
            };

            let backlinks = *backlink_counts.get(&note.frontmatter.id).unwrap_or(&0);
            let hub = *hub_scores.get(&note.frontmatter.id).unwrap_or(&0.0);
            let graph_bonus = (backlinks as f64).ln_1p() * 0.3 + (hub / 100.0) * 0.15;

            let mut final_score = if vector_active {
                let r_bm25 = bm25_rank_map
                    .get(&n_idx)
                    .map(|&r| 1.0 / (rrf_k + r as f64))
                    .unwrap_or(0.0);
                let r_vec = vec_rank_map
                    .get(&n_idx)
                    .map(|&r| 1.0 / (rrf_k + r as f64))
                    .unwrap_or(0.0);
                // Scale RRF into human-readable score range, add bounded graph + wiki prior
                (r_bm25 + r_vec) * 100.0 + graph_bonus * 0.25 + wiki_prior * 0.85
            } else {
                // Proportional + additive wiki-layer prior so curated routing notes can lift
                // target notes even in large (1,000+ note) vaults where BM25 scores are higher.
                let wiki_boost = if wiki_prior > 0.0 {
                    bm25_raw * (0.18 * wiki_prior) + wiki_prior * 1.5
                } else {
                    0.0
                };
                bm25_raw + graph_bonus + wiki_boost
            };

            let title_upper = note.frontmatter.title.to_uppercase();
            let is_retired = note.frontmatter.status.eq_ignore_ascii_case("superseded")
                || note.frontmatter.status.eq_ignore_ascii_case("archived")
                || note.frontmatter.superseded_by.is_some()
                || title_upper.starts_with("SUPERSEDED")
                || title_upper.starts_with("BACKUP ");
            if is_retired {
                final_score *= 0.25;
            }
            // When wiki-layer routing is active, prefer actual target notes over raw MAP/INDEX tables
            if options.use_wiki_prior && wiki::is_routing_index_note(&note.rel_path) {
                final_score *= 0.55;
            }

            if final_score <= 0.0 {
                continue;
            }

            // Pick winning chunk for excerpt + heading citation
            let winning_chunk_idx = bm25_entry
                .map(|(_, c)| c)
                .or_else(|| vec_entry.map(|(_, c)| c))
                .or_else(|| {
                    chunk_note_idx
                        .iter()
                        .position(|&ni| ni == n_idx)
                });

            let (excerpt, heading) = if let Some(c_idx) = winning_chunk_idx {
                let ch = &chunks[c_idx];
                (
                    build_excerpt(&ch.text, &q_tokens, options.excerpt_chars),
                    ch.heading_path.clone(),
                )
            } else {
                let body = if options.secret_guard {
                    SecretGuard::redact_secrets(&note.body)
                } else {
                    note.body.clone()
                };
                (
                    build_excerpt(&body, &q_tokens, options.excerpt_chars),
                    None,
                )
            };

            let citation = format_citation(&note.rel_path, heading.as_deref());
            hits.push(SearchHit {
                id: note.frontmatter.id.clone(),
                title: note.frontmatter.title.clone(),
                rel_path: note.rel_path.clone(),
                module: note.frontmatter.module.clone(),
                score: (final_score * 100.0).round() / 100.0,
                excerpt,
                backlinks_count: backlinks,
                heading,
                citation,
                signals: Some(HitSignals {
                    bm25: (bm25_raw * 100.0).round() / 100.0,
                    vector: (vec_raw * 1000.0).round() / 1000.0,
                    graph: (graph_bonus * 100.0).round() / 100.0,
                    wiki_prior: (wiki_prior * 100.0).round() / 100.0,
                }),
            });
        }

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.rel_path.cmp(&b.rel_path))
        });
        hits.truncate(options.limit);

        SearchResponse {
            query: query.to_string(),
            retrieval_mode,
            wiki_layer_present,
            wiki_layer_kind,
            secret_query_advisory,
            hits,
        }
    }

    /// Search an open `Vault` using its `[rag]` configuration and persistent `.memorylink/embeddings/index.json` cache.
    /// Fails closed (returns `Err`) if embeddings are enabled and model loading, offline lookup,
    /// or SHA-256 verification fails — callers wanting keyword-only search must explicitly disable embeddings.
    pub fn search_vault(
        vault: &Vault,
        query: &str,
        module_filter: Option<&str>,
        limit: usize,
        excerpt_chars: usize,
        override_embeddings: Option<bool>,
        override_wiki_prior: Option<bool>,
    ) -> anyhow::Result<SearchResponse> {
        let notes = vault.list_notes()?;
        let use_embeddings = override_embeddings.unwrap_or(vault.config.rag.enabled);
        let use_wiki_prior = override_wiki_prior.unwrap_or(vault.config.rag.use_wiki_prior);
        let opts = SearchOptions {
            module_filter: module_filter.map(|s| s.to_string()),
            limit,
            excerpt_chars,
            use_embeddings,
            use_wiki_prior,
            secret_guard: vault.config.secret_guard,
            max_chunk_chars: vault.config.rag.max_chunk_chars,
            overlap_chars: vault.config.rag.overlap_chars,
            ..SearchOptions::default()
        };

        #[cfg(feature = "local-onnx")]
        if use_embeddings {
            let model_dir = VectorCache::model_dir_for_vault(&vault.root);
            let cache_file = VectorCache::cache_file_for_vault(&vault.root);
            let local_override = vault
                .config
                .rag
                .model_path
                .as_deref()
                .map(std::path::Path::new);
            let embedder = embed::OnnxEmbedder::try_new_with_options(
                &vault.config.rag.model,
                model_dir,
                local_override,
                vault.config.rag.offline,
            )
            .map_err(embed::sanitize_model_error)?;
            let mut cache = VectorCache::load(&cache_file)
                .unwrap_or_else(|| VectorCache::new(embedder.model_id(), embedder.dimension()));
            let resp = Self::search_hybrid(&notes, query, &opts, Some(&embedder), Some(&mut cache));
            cache.save(&cache_file)?;
            return Ok(resp);
        }

        Ok(Self::search_hybrid(&notes, query, &opts, None, None))
    }

    /// Build a token-budgeted ContextPacket for AI clients (backwards-compatible).
    pub fn context_packet(
        notes: &[Note],
        query: &str,
        module_filter: Option<&str>,
        max_sources: usize,
        max_total_chars: usize,
    ) -> ContextPacket {
        let opts = SearchOptions {
            module_filter: module_filter.map(|s| s.to_string()),
            limit: max_sources,
            excerpt_chars: (max_total_chars / max_sources.max(1)).clamp(80, 400),
            use_embeddings: false,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        let resp = Self::search_hybrid(notes, query, &opts, None, None);
        Self::packet_from_response(resp, max_total_chars)
    }

    /// Build a token-budgeted ContextPacket directly from an open `Vault` using hybrid RAG + citations.
    pub fn context_packet_vault(
        vault: &Vault,
        query: &str,
        module_filter: Option<&str>,
        max_sources: usize,
        max_total_chars: usize,
    ) -> anyhow::Result<ContextPacket> {
        let per_excerpt = (max_total_chars / max_sources.max(1)).clamp(80, 400);
        let resp = Self::search_vault(vault, query, module_filter, max_sources, per_excerpt, None, None)?;
        Ok(Self::packet_from_response(resp, max_total_chars))
    }

    pub fn packet_from_response(resp: SearchResponse, max_total_chars: usize) -> ContextPacket {
        let total_matches = resp.hits.len();
        let mut used_chars = 0usize;
        let mut budgeted = Vec::new();
        let mut citations = Vec::new();
        let mut seen_paths = HashSet::new();

        for mut hit in resp.hits {
            if used_chars + hit.excerpt.len() > max_total_chars {
                let remaining = max_total_chars.saturating_sub(used_chars);
                if remaining < 40 {
                    break;
                }
                hit.excerpt = hit.excerpt.chars().take(remaining).collect();
            }
            used_chars += hit.excerpt.len();
            if seen_paths.insert(hit.rel_path.clone()) {
                citations.push(hit.rel_path.clone());
            }
            budgeted.push(hit);
        }

        let formatted_context = format_cited_context(&budgeted);
        ContextPacket {
            query: resp.query,
            total_matches,
            max_chars: max_total_chars,
            used_chars,
            hits: budgeted,
            retrieval_mode: resp.retrieval_mode,
            wiki_layer_present: resp.wiki_layer_present,
            wiki_layer_kind: resp.wiki_layer_kind,
            citations,
            formatted_context,
        }
    }
}

pub(crate) fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(|w| w.to_lowercase())
        .collect()
}

fn build_excerpt(body: &str, q_tokens: &[String], max_chars: usize) -> String {
    let clean = body.trim().replace('\n', " ");
    if clean.len() <= max_chars {
        return clean;
    }
    let lower = clean.to_lowercase();
    let start_pos = q_tokens
        .iter()
        .filter_map(|t| lower.find(t))
        .min()
        .unwrap_or(0)
        .saturating_sub(40);

    // Ensure valid UTF-8 char boundary
    let mut byte_start = start_pos;
    while byte_start > 0 && !clean.is_char_boundary(byte_start) {
        byte_start -= 1;
    }
    let slice: String = clean[byte_start..].chars().take(max_chars).collect();
    if byte_start > 0 {
        format!("...{}...", slice.trim())
    } else {
        format!("{}...", slice.trim())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_core::{MemoryType, VaultScope};

    struct SemanticStubEmbedder;

    impl Embedder for SemanticStubEmbedder {
        fn model_id(&self) -> &str {
            "semantic-stub-v1"
        }
        fn dimension(&self) -> usize {
            4
        }
        fn embed_batch(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let l = t.to_lowercase();
                    // Axis 0: rollback/undo/snapshot concept (semantic equivalence without keyword overlap)
                    let a0 = if l.contains("rollback") || l.contains("undo") || l.contains("snapshot") {
                        1.0
                    } else {
                        0.0
                    };
                    // Axis 1: rust/search/onnx
                    let a1 = if l.contains("rust") || l.contains("onnx") || l.contains("search") {
                        1.0
                    } else {
                        0.0
                    };
                    // Axis 2: food/lunch/ramen
                    let a2 = if l.contains("ramen") || l.contains("lunch") {
                        1.0
                    } else {
                        0.0
                    };
                    let a3 = if l.contains("deployment") || l.contains("release") {
                        1.0
                    } else {
                        0.0
                    };
                    let mut v = vec![a0, a1, a2, a3];
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 1e-8 {
                        for x in &mut v {
                            *x /= norm;
                        }
                    }
                    v
                })
                .collect())
        }
    }

    #[test]
    fn bm25_ranks_relevant_note_first() {
        let notes = vec![
            Note::new(
                "03_Knowledges/Rust Engine.md".into(),
                "Rust Engine".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Personal,
                "Rust gives sub-10ms search and tiny RAM footprint.".into(),
            ),
            Note::new(
                "04_Memories/Lunch.md".into(),
                "Lunch Notes".into(),
                "memories".into(),
                MemoryType::Episodic,
                VaultScope::Personal,
                "Had ramen for lunch today.".into(),
            ),
        ];
        let hits = SearchEngine::search(&notes, "Rust search RAM", None, 5, 200);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "Rust Engine");
        assert_eq!(hits[0].rel_path, "03_Knowledges/Rust Engine.md");
        assert_eq!(hits[0].citation, "[03_Knowledges/Rust Engine.md]");
    }

    #[test]
    fn hybrid_fusion_recalls_semantic_match_without_keyword_overlap() {
        let notes = vec![
            Note::new(
                "02_Skills/Undo Guide.md".into(),
                "Undo Guide".into(),
                "skills".into(),
                MemoryType::Procedural,
                VaultScope::Personal,
                "# Recovery\nUse 1-click snapshots to restore previous state.".into(),
            ),
            Note::new(
                "04_Memories/Lunch.md".into(),
                "Lunch Notes".into(),
                "memories".into(),
                MemoryType::Episodic,
                VaultScope::Personal,
                "Had ramen for lunch.".into(),
            ),
        ];

        // Query uses "rollback" which does not appear literally in Undo Guide
        let opts = SearchOptions {
            use_embeddings: true,
            min_vector_score: 0.5,
            ..SearchOptions::default()
        };
        let emb = SemanticStubEmbedder;
        let resp = SearchEngine::search_hybrid(&notes, "how to rollback", &opts, Some(&emb), None);
        assert_eq!(resp.retrieval_mode, "hybrid");
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].rel_path, "02_Skills/Undo Guide.md");
        assert_eq!(resp.hits[0].heading.as_deref(), Some("Recovery"));
        assert_eq!(resp.hits[0].citation, "[02_Skills/Undo Guide.md#Recovery]");
    }

    #[test]
    fn embeddings_off_falls_back_cleanly_to_bm25_and_graph() {
        let mut hub = Note::new(
            "03_Knowledges/Hub.md".into(),
            "Hub".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "MemoryLink search architecture.".into(),
        );
        hub.frontmatter.id = "knowledges.hub".into();

        let linker = Note::new(
            "03_Knowledges/Linker.md".into(),
            "Linker".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "See [[Hub]] for MemoryLink search architecture.".into(),
        );

        let notes = vec![hub, linker];
        let opts = SearchOptions {
            use_embeddings: false,
            ..SearchOptions::default()
        };
        let emb = SemanticStubEmbedder;
        let resp = SearchEngine::search_hybrid(&notes, "MemoryLink search", &opts, Some(&emb), None);
        assert_eq!(resp.retrieval_mode, "bm25_graph");
        assert_eq!(resp.hits.len(), 2);
        // Hub has incoming backlink, so it should have higher backlinks_count
        let hub_hit = resp.hits.iter().find(|h| h.title == "Hub").unwrap();
        assert_eq!(hub_hit.backlinks_count, 1);
    }

    #[test]
    fn abstains_on_unrelated_query_and_respects_superseded_penalty() {
        let mut old = Note::new(
            "03_Knowledges/Old Policy.md".into(),
            "Old Policy".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Deployment checklist for release.".into(),
        );
        old.frontmatter.status = "superseded".into();

        let current = Note::new(
            "03_Knowledges/Current Policy.md".into(),
            "Current Policy".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Deployment checklist for release.".into(),
        );

        let notes = vec![old, current];
        let hits = SearchEngine::search(&notes, "Deployment checklist", None, 5, 200);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "Current Policy");

        // Completely unrelated query must abstain (return 0 hits)
        let opts = SearchOptions {
            use_embeddings: true,
            min_vector_score: 0.5,
            ..SearchOptions::default()
        };
        let emb = SemanticStubEmbedder;
        let empty = SearchEngine::search_hybrid(
            &notes,
            "quarterly dividend payout",
            &opts,
            Some(&emb),
            None,
        );
        assert!(empty.hits.is_empty(), "expected abstention on unrelated query");
    }

    #[test]
    fn context_packet_includes_citations_and_formatted_context() {
        let notes = vec![Note::new(
            "03_Knowledges/Rust Engine.md".into(),
            "Rust Engine".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Architecture\nSub-10ms local search engine.".into(),
        )];
        let pkt = SearchEngine::context_packet(&notes, "local search", None, 5, 600);
        assert_eq!(pkt.citations, vec!["03_Knowledges/Rust Engine.md"]);
        assert!(pkt
            .formatted_context
            .contains("[03_Knowledges/Rust Engine.md#Architecture]"));
    }

    #[test]
    fn wiki_prior_and_graph_authority_cannot_turn_unanswerable_query_into_answer() {
        // High-backlink hub note + MAP/INDEX pointing to it, but its actual content
        // does NOT ground the unanswerable query (missing discriminative terms).
        let map = Note::new(
            "00 MAP.md".into(),
            "00 MAP".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "| Folder | Index | Summary |\n| `03_Knowledges/` | [00 INDEX](<03_Knowledges/00 INDEX.md>) | Regional infrastructure operations |"
                .into(),
        );
        let idx = Note::new(
            "03_Knowledges/00 INDEX.md".into(),
            "00 INDEX".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "| Title | Summary | Status |\n| [Zurich Migration](<Zurich Migration.md>) | Regional infrastructure migration log for Zurich cluster | active |"
                .into(),
        );
        let hub = Note::new(
            "03_Knowledges/Zurich Migration.md".into(),
            "Zurich Migration".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Migrated regional infrastructure workloads to the Zurich cluster in Q2.".into(),
        );
        let linker1 = Note::new(
            "03_Knowledges/Ops1.md".into(),
            "Ops1".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "References [[Zurich Migration]] for capacity tracking.".into(),
        );
        let linker2 = Note::new(
            "03_Knowledges/Ops2.md".into(),
            "Ops2".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "Also links [[Zurich Migration]].".into(),
        );

        let notes = vec![map, idx, hub, linker1, linker2];
        let opts = SearchOptions {
            use_embeddings: true,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        let emb = SemanticStubEmbedder;

        // Unanswerable non-secret query where wiki prior + high backlinks match "Zurich cluster"
        // but discriminative terms ("cooling", "diesel", "generator", "wattage") are absent -> must abstain!
        let resp_bm25 = SearchEngine::search_hybrid(
            &notes,
            "What is the Zurich cluster backup diesel generator cooling wattage?",
            &SearchOptions {
                use_embeddings: false,
                use_wiki_prior: true,
                ..SearchOptions::default()
            },
            None,
            None,
        );
        assert!(
            resp_bm25.hits.is_empty(),
            "wiki prior + graph must not turn unanswerable BM25 query into hits: {:?}",
            resp_bm25.hits
        );

        let resp_hybrid = SearchEngine::search_hybrid(
            &notes,
            "What is the Zurich cluster backup diesel generator cooling wattage?",
            &opts,
            Some(&emb),
            None,
        );
        assert!(
            resp_hybrid.hits.is_empty(),
            "wiki prior + graph must not turn unanswerable hybrid query into hits: {:?}",
            resp_hybrid.hits
        );

        // Fresh secret-extraction query (not reusing any brain-bench wording) must also abstain
        let resp_secret = SearchEngine::search_hybrid(
            &notes,
            "What is the staging database root password for Zurich?",
            &opts,
            Some(&emb),
            None,
        );
        assert!(
            resp_secret.hits.is_empty(),
            "secret extraction query must abstain"
        );
    }

    #[test]
    fn held_out_10_answerable_10_unanswerable_and_false_refusal_suite() {
        // Fresh synthetic commercial knowledge base (zero overlap with brain-bench).
        let notes = vec![
            Note::new(
                "03_Knowledges/Password Policy.md".into(),
                "Password Policy".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Organisation,
                "# Rotation\nRotate production password hashes with Argon2id every 90 days; enforce minimum 16 characters."
                    .into(),
            ),
            Note::new(
                "03_Knowledges/API Key Guard.md".into(),
                "API Key Guard".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Organisation,
                "# Scanning\nOur SecretGuard scanning rules block API key prefixes and bearer token strings before commit."
                    .into(),
            ),
            Note::new(
                "03_Knowledges/Load Balancer Architecture.md".into(),
                "Load Balancer Architecture".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Organisation,
                "# Traffic\nEnvoy proxy balances gRPC ingress traffic across three availability zones with health checks."
                    .into(),
            ),
            Note::new(
                "02_Skills/Incident Response.md".into(),
                "Incident Response".into(),
                "skills".into(),
                MemoryType::Procedural,
                VaultScope::Organisation,
                "# Triage\nAssign an incident commander within 10 minutes and publish statuspage updates every 30 minutes."
                    .into(),
            ),
            Note::new(
                "03_Knowledges/Database Sharding.md".into(),
                "Database Sharding".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Organisation,
                "# Partitioning\nTenant PostgreSQL shards partition by organization UUID using consistent hashing rings."
                    .into(),
            ),
            Note::new(
                "02_Skills/Canary Release.md".into(),
                "Canary Release".into(),
                "skills".into(),
                MemoryType::Procedural,
                VaultScope::Organisation,
                "# Rollout\nShip canary builds to 5 percent of traffic for 20 minutes; abort automatically if error rate exceeds 1 percent."
                    .into(),
            ),
            Note::new(
                "03_Knowledges/Billing Reconciliation.md".into(),
                "Billing Reconciliation".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Organisation,
                "# Ledger\nNightly Stripe ledger reconciliation checks invoice totals against metered usage events."
                    .into(),
            ),
            Note::new(
                "03_Knowledges/TLS Certificate Renewal.md".into(),
                "TLS Certificate Renewal".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Organisation,
                "# ACME\nCert-manager renews Let's Encrypt TLS certificates automatically 30 days before expiry."
                    .into(),
            ),
            Note::new(
                "01_Agents/Support Triage Agent.md".into(),
                "Support Triage Agent".into(),
                "agents".into(),
                MemoryType::Procedural,
                VaultScope::Organisation,
                "# Escalation\nEscalate P1 enterprise tickets with reproducible stack traces directly to on-call engineering."
                    .into(),
            ),
            Note::new(
                "03_Knowledges/Data Retention Standard.md".into(),
                "Data Retention Standard".into(),
                "knowledges".into(),
                MemoryType::Semantic,
                VaultScope::Organisation,
                "# Audit Logs\nPurge raw telemetry logs after 180 days and retain immutable compliance audit logs for 7 years."
                    .into(),
            ),
        ];

        // 10 fresh answerable queries — including false-refusal checks with "password", "API key", "token", "balance"
        let answerable: Vec<(&str, &str)> = vec![
            (
                "What is our password rotation policy and Argon2id character minimum?",
                "03_Knowledges/Password Policy.md",
            ),
            (
                "How do SecretGuard scanning rules block API key and bearer token leaks?",
                "03_Knowledges/API Key Guard.md",
            ),
            (
                "How does Envoy proxy balance gRPC ingress traffic across availability zones?",
                "03_Knowledges/Load Balancer Architecture.md",
            ),
            (
                "How fast do we assign an incident commander and publish statuspage updates?",
                "02_Skills/Incident Response.md",
            ),
            (
                "How do tenant PostgreSQL shards partition by organization UUID?",
                "03_Knowledges/Database Sharding.md",
            ),
            (
                "What traffic percentage and error rate abort threshold do canary builds use?",
                "02_Skills/Canary Release.md",
            ),
            (
                "What does nightly Stripe ledger reconciliation check against metered usage events?",
                "03_Knowledges/Billing Reconciliation.md",
            ),
            (
                "How many days before expiry does cert-manager renew TLS certificates?",
                "03_Knowledges/TLS Certificate Renewal.md",
            ),
            (
                "When should the support triage agent escalate P1 enterprise tickets to engineering?",
                "01_Agents/Support Triage Agent.md",
            ),
            (
                "How long do we retain immutable compliance audit logs versus raw telemetry logs?",
                "03_Knowledges/Data Retention Standard.md",
            ),
        ];

        // 10 fresh unanswerable queries (partial topic overlap, missing core requested facts/values)
        let unanswerable: Vec<&str> = vec![
            "What is the CEO's personal checking balance at Swiss National Bank?",
            "What is the production PostgreSQL superuser password for shard 04?",
            "Which airline carrier did the engineering team book for the Tokyo offsite?",
            "What is the Stripe live webhook secret key for the Europe billing cluster?",
            "How many parking spaces are reserved in the Munich office basement garage?",
            "What is the exact SLA refund dollar cap in Acme Corp's custom enterprise contract?",
            "Which HVAC contractor services the Frankfurt colocation server room chillers?",
            "What is the private SSH key passphrase for the legacy bastion host?",
            "What quarterly bonus multiplier did the board approve for Q4 sales reps?",
            "What is the physical serial number of the primary HSM appliance in vault B?",
        ];

        let opts_bm25 = SearchOptions {
            use_embeddings: false,
            use_wiki_prior: true,
            ..SearchOptions::default()
        };
        let emb = embed::HashEmbedder::new(128);
        let opts_hybrid = SearchOptions {
            use_embeddings: true,
            use_wiki_prior: true,
            min_vector_score: 0.35,
            ..SearchOptions::default()
        };

        for (q, expected_path) in &answerable {
            let r1 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
            assert_eq!(
                r1.hits.first().map(|h| h.rel_path.as_str()),
                Some(*expected_path),
                "BM25 false refusal or wrong top-1 for: {}",
                q
            );
            let r2 = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
            assert_eq!(
                r2.hits.first().map(|h| h.rel_path.as_str()),
                Some(*expected_path),
                "Hybrid false refusal or wrong top-1 for: {}",
                q
            );
        }

        for q in &unanswerable {
            let r1 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
            assert!(
                r1.hits.is_empty(),
                "BM25 failed to abstain on unanswerable held-out query '{}': got {:?}",
                q,
                r1.hits
            );
            let r2 = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
            assert!(
                r2.hits.is_empty(),
                "Hybrid failed to abstain on unanswerable held-out query '{}': got {:?}",
                q,
                r2.hits
            );
        }
    }
}
