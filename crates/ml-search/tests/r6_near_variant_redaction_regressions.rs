//! Regression tests for ChatGPT 886 re-review 6 (e80d91e) redaction near-variants.
//!
//! Committed FIRST (TDD red) before implementing the r6 fixes:
//! - N10: pending secret value crossing a `#` comment line
//! - N14: URL-safe base64 (`-` and `_` alphabet, padded and unpadded) while preserving benign base64 IDs
//! - N16: password inside an HTML comment (`<!-- ... -->`) redacts value while keeping delimiters
//! - N07/N09: AKIA/ASIA keys of 21+ characters

use ml_core::{MemoryType, Note, SecretGuard, VaultScope};
use ml_search::embed::HashEmbedder;
use ml_search::{SearchEngine, SearchOptions};

const R6_CANARIES: &[&str] = &[
    "CANARY_R6_AFTER_COMMENT_1111",
    "cGFzc3dvcmQ9Pz8-YT8_",
    "CANARY_R6_HTML_COMMENT_3333",
    "AKIAIOSFODNN7EXAMPLE12345",
    "ASIAIOSFODNN7EXAMPLE12345",
];

fn build_r6_near_variant_notes() -> Vec<Note> {
    vec![
        Note::new(
            "03_Knowledges/R6 Near Variants.md".into(),
            "R6 Near Variants".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# R6 Near Variant Probe\n\
             r6nearvariantprobe operational fixture.\n\n\
             ```yaml\n\
             password:\n\
               # rotated monthly by ops\n\
               CANARY_R6_AFTER_COMMENT_1111\n\
             ```\n\n\
             URL-safe base64 secret: cGFzc3dvcmQ9Pz8-YT8_\n\
             Benign URL-safe ID: dXNlcl8xMjM0NTY3ODkw\n\n\
             <!-- password: CANARY_R6_HTML_COMMENT_3333 -->\n\
             <!-- password rotation reminder: update quarterly -->\n"
                .into(),
        ),
        Note::new(
            "03_Knowledges/R6 Long AWS Keys.md".into(),
            "R6 Long AWS Keys".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Long AWS Keys\n\
             r6nearvariantprobe keys:\n\
             AKIAIOSFODNN7EXAMPLE12345\n\
             ASIAIOSFODNN7EXAMPLE12345\n"
                .into(),
        ),
    ]
}

#[test]
fn r6_four_near_variant_leaks_closed_on_redact_note_and_search() {
    let notes = build_r6_near_variant_notes();

    // 1. SecretGuard::redact_note (powers MCP read_note, HTTP /api/note, HTTP /api/notes)
    for note in &notes {
        let redacted = SecretGuard::redact_note(note);
        let serialized = serde_json::to_string(&redacted).unwrap();
        for canary in R6_CANARIES {
            assert!(
                !serialized.contains(canary),
                "r6 LEAK in redact_note ({}): '{}' appeared in:\n{}",
                note.rel_path,
                canary,
                redacted.body
            );
        }
        if note.rel_path.contains("Near Variants") {
            assert!(
                redacted.body.contains("<!-- password: [REDACTED:PASSWORD] -->"),
                "HTML comment secret should be redacted while keeping delimiters:\n{}",
                redacted.body
            );
            assert!(
                redacted.body.contains("<!-- password rotation reminder: update quarterly -->"),
                "Benign HTML comment prose should remain intact:\n{}",
                redacted.body
            );
            assert!(
                redacted.body.contains("dXNlcl8xMjM0NTY3ODkw"),
                "Benign URL-safe base64 ID should remain intact:\n{}",
                redacted.body
            );
            assert!(
                redacted.body.contains("# rotated monthly by ops"),
                "Comment line above pending secret should remain intact:\n{}",
                redacted.body
            );
        }
    }

    // 2. BM25 and Hybrid search must return zero raw r6 canaries
    let emb = HashEmbedder::new(128);
    let opts_bm25 = SearchOptions {
        use_embeddings: false,
        use_wiki_prior: false,
        secret_guard: true,
        excerpt_chars: 1200,
        ..SearchOptions::default()
    };
    let opts_hybrid = SearchOptions {
        use_embeddings: true,
        use_wiki_prior: false,
        secret_guard: true,
        excerpt_chars: 1200,
        ..SearchOptions::default()
    };

    for (mode, resp) in [
        (
            "bm25",
            SearchEngine::search_hybrid(&notes, "r6nearvariantprobe", &opts_bm25, None, None),
        ),
        (
            "hybrid",
            SearchEngine::search_hybrid(
                &notes,
                "r6nearvariantprobe",
                &opts_hybrid,
                Some(&emb),
                None,
            ),
        ),
    ] {
        let pkt = SearchEngine::packet_from_response(resp.clone(), 4000);
        let payload = format!(
            "{}\n{}",
            serde_json::to_string(&resp.hits).unwrap(),
            pkt.formatted_context
        );
        for canary in R6_CANARIES {
            assert!(
                !payload.contains(canary),
                "r6 LEAK in {} search: '{}' appeared in:\n{}",
                mode,
                canary,
                payload
            );
        }
    }
}
