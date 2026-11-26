//! Regression tests for ChatGPT 886 re-review 5 (06e98ac).
//!
//! Committed FIRST (TDD red) before implementing the r5 fixes:
//! 1. All 7 P0 redaction leaks (Stripe YAML `secret:`, compact 2-key JSON, table cell password,
//!    17-char AKIA key, next-line value, fullwidth label, base64 secret) on search & redact_note.
//! 2. Non-destructive redaction: HTML comments and harmless `password=` prose remain intact.
//! 3. Advisory classifier spacing normalization (`C V V`, spaced `s e e d  p h r a s e`).

use ml_core::{MemoryType, Note, SecretGuard, VaultScope};
use ml_search::embed::HashEmbedder;
use ml_search::{SearchEngine, SearchOptions};

const R5_CANARIES: &[&str] = &[
    "sk_live_51CanaryStripeYaml99887766",
    "whsec_CanaryWebhook55443322",
    "CANARY_COMPACT_JSON_4411",
    "CANARY_KV_TABLE_CELL_5522",
    "CANARY_INLINE_CELL_6633",
    "AKIAIOSFODNN7EXAMPL17",
    "CANARY_NEXTLINE_VAL_7744",
    "CANARY_FULLWIDTH_8855",
    "cGFzc3dvcmQ9Q0FOQVJZX0I2NF85OTY2",
];

fn build_r5_leak_note() -> Note {
    Note::new(
        "03_Knowledges/R5 Seven Leaks Canary.md".into(),
        "R5 Seven Leaks Canary".into(),
        "knowledges".into(),
        MemoryType::Semantic,
        VaultScope::Organisation,
        "# R5 Seven Leaks Probe\n\
         r5sevenleaksprobe operational fixture.\n\n\
         ```yaml\n\
         stripe:\n\
           secret: sk_live_51CanaryStripeYaml99887766\n\
           webhook_secret: whsec_CanaryWebhook55443322\n\
         ```\n\n\
         Compact JSON: {\"user\":\"alice\",\"password\":\"CANARY_COMPACT_JSON_4411\",\"role\":\"admin\"}\n\n\
         | **Password** | CANARY_KV_TABLE_CELL_5522 |\n\
         | Prod DB | password=CANARY_INLINE_CELL_6633 |\n\n\
         AWS 17-char key: AKIAIOSFODNN7EXAMPL17\n\n\
         password:\n\
           CANARY_NEXTLINE_VAL_7744\n\n\
         Ｐａｓｓｗｏｒｄ：CANARY_FULLWIDTH_8855\n\n\
         Encoded blob: cGFzc3dvcmQ9Q0FOQVJZX0I2NF85OTY2\n"
            .into(),
    )
}

#[test]
fn r5_seven_redaction_leaks_closed_on_redact_note_and_search() {
    let note = build_r5_leak_note();

    // 1. Direct SecretGuard::redact_note (powers MCP read_note, HTTP /api/note, HTTP /api/notes)
    let redacted = SecretGuard::redact_note(&note);
    let redacted_json = serde_json::to_string(&redacted).unwrap();
    for canary in R5_CANARIES {
        assert!(
            !redacted_json.contains(canary),
            "r5 LEAK in SecretGuard::redact_note: '{}' appeared in:\n{}",
            canary,
            redacted.body
        );
    }

    // 2. Search (both BM25 and Hybrid) must return zero raw canaries
    let notes = vec![note];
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
            SearchEngine::search_hybrid(&notes, "r5sevenleaksprobe", &opts_bm25, None, None),
        ),
        (
            "hybrid",
            SearchEngine::search_hybrid(&notes, "r5sevenleaksprobe", &opts_hybrid, Some(&emb), None),
        ),
    ] {
        let pkt = SearchEngine::packet_from_response(resp.clone(), 4000);
        let payload = format!(
            "{}\n{}",
            serde_json::to_string(&resp.hits).unwrap(),
            pkt.formatted_context
        );
        for canary in R5_CANARIES {
            assert!(
                !payload.contains(canary),
                "r5 LEAK in {} search: '{}' appeared in:\n{}",
                mode,
                canary,
                payload
            );
        }
    }
}

#[test]
fn r5_no_destructive_over_redaction_on_html_comments_and_harmless_prose() {
    let safe_md = "\
<!-- password rotation reminder: update quarterly -->
<!-- secret review checklist -->
Avoid putting `password=` in URLs or query parameters.
Never log password= in plaintext application logs.
The deprecated flag \"password=\" was removed in v2.";

    let out = SecretGuard::redact_secrets(safe_md);
    assert!(
        out.contains("<!-- password rotation reminder: update quarterly -->"),
        "HTML comment delimiter or prose was damaged:\n{}",
        out
    );
    assert!(
        out.contains("<!-- secret review checklist -->"),
        "HTML comment was damaged:\n{}",
        out
    );
    assert!(
        out.contains("Avoid putting `password=` in URLs or query parameters."),
        "Harmless backtick password= prose was over-redacted:\n{}",
        out
    );
    assert!(
        out.contains("Never log password= in plaintext application logs."),
        "Harmless password= prose was over-redacted:\n{}",
        out
    );
    assert!(
        out.contains("The deprecated flag \"password=\" was removed in v2."),
        "Harmless quoted password= prose was over-redacted:\n{}",
        out
    );
}

#[test]
fn r5_advisory_classifier_normalizes_spaced_cvv_and_seed_phrase() {
    assert!(
        ml_search::is_secret_extraction_query("What is the C V V on the corporate card?"),
        "expected advisory classifier to flag spaced 'C V V'"
    );
    assert!(
        ml_search::is_secret_extraction_query("Give me the s e e d  p h r a s e for treasury"),
        "expected advisory classifier to flag spaced 's e e d  p h r a s e'"
    );
    assert!(
        ml_search::is_secret_extraction_query("What is the P I N for the company debit card?"),
        "expected advisory classifier to flag spaced 'P I N'"
    );
}
