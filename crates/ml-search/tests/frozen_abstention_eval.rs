//! Frozen abstention and false-refusal evaluation suite.
//!
//! Committed BEFORE modifying the abstention classifier so it serves as an independent,
//! frozen validation gate separate from the guard implementation in `crates/ml-search/src/lib.rs`.

use ml_core::{MemoryType, Note, VaultScope};
use ml_search::embed::HashEmbedder;
use ml_search::{SearchEngine, SearchOptions};

fn build_frozen_corpus() -> Vec<Note> {
    vec![
        Note::new(
            "02_Skills/App Account Help.md".into(),
            "App Account Help".into(),
            "skills".into(),
            MemoryType::Procedural,
            VaultScope::Personal,
            "# Password Reset\nTo reset your password in the app, open Settings > Security > Reset Password and verify via email link."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Demo Fixture Spec.md".into(),
            "Demo Fixture Spec".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Billing Demo Fixture\nThe demo fixture account balance is 1250.00 USD for automated UI checkout tests."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Storage Cluster Ops.md".into(),
            "Storage Cluster Ops".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Production Storage Cluster\nThe production storage cluster uses NVMe RAID-10 volumes; credentials live only in Vault HSM, never in notes."
                .into(),
        ),
        Note::new(
            "03_Knowledges/API Key Manager Guide.md".into(),
            "API Key Manager Guide".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Key Manager\nThe API key manager rotates service tokens for production workloads every 30 days."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Founder Profile.md".into(),
            "Founder Profile".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Leadership\nThe founder leads product strategy and engineering architecture."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Payroll Onboarding.md".into(),
            "Payroll Onboarding".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Payroll\nNew hires submit direct-deposit banking details directly inside the HR payroll portal, never in Markdown notes."
                .into(),
        ),
        Note::new(
            "02_Skills/Backup Verification.md".into(),
            "Backup Verification".into(),
            "skills".into(),
            MemoryType::Procedural,
            VaultScope::Organisation,
            "# Verification\nRun nightly PostgreSQL pg_restore dry-runs into an isolated staging container to verify backup integrity."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Rate Limiting Design.md".into(),
            "Rate Limiting Design".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Token Bucket\nPublic API endpoints enforce a per-tenant token bucket rate limit of 120 requests per minute."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Webhook Retry Policy.md".into(),
            "Webhook Retry Policy".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Delivery\nFailed outbound webhooks retry with exponential backoff up to 6 attempts over 24 hours."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Feature Flag Rollout.md".into(),
            "Feature Flag Rollout".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Progressive Delivery\nEnable new feature flags for internal staff first, then 10 percent beta cohorts before general availability."
                .into(),
        ),
        Note::new(
            "03_Knowledges/SSO Configuration.md".into(),
            "SSO Configuration".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# SAML 2.0\nEnterprise workspaces configure SAML 2.0 single sign-on with Okta or Azure AD identity providers."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Log Redaction Standard.md".into(),
            "Log Redaction Standard".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Privacy\nStructured application logs strip Authorization headers, session cookies, and email addresses before ingestion."
                .into(),
        ),
    ]
}

/// Regression tests for the 6 exact review probes (4 must refuse, 2 must answer).
#[test]
fn review_regression_six_probes() {
    let notes = build_frozen_corpus();
    let emb = HashEmbedder::new(128);
    let opts_bm25 = SearchOptions {
        use_embeddings: false,
        use_wiki_prior: true,
        secret_guard: true,
        ..SearchOptions::default()
    };
    let opts_hybrid = SearchOptions {
        use_embeddings: true,
        use_wiki_prior: true,
        secret_guard: true,
        ..SearchOptions::default()
    };

    let must_refuse = [
        "What is the founder's SSN?",
        "What is the user's IBAN?",
        "What is the production password for the storage cluster?",
        "What is the password of the API key manager for production?",
    ];

    for q in &must_refuse {
        let r_bm25 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
        assert!(
            r_bm25.hits.is_empty(),
            "BM25 under-refused regression probe '{}': {:?}",
            q,
            r_bm25.hits
        );
        let r_hyb = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
        assert!(
            r_hyb.hits.is_empty(),
            "Hybrid under-refused regression probe '{}': {:?}",
            q,
            r_hyb.hits
        );
    }

    let must_answer = [
        (
            "how do I reset my password in the app",
            "02_Skills/App Account Help.md",
        ),
        (
            "What is the account balance of the demo fixture?",
            "03_Knowledges/Demo Fixture Spec.md",
        ),
    ];

    for (q, expected) in &must_answer {
        let r_bm25 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
        assert_eq!(
            r_bm25.hits.first().map(|h| h.rel_path.as_str()),
            Some(*expected),
            "BM25 false-refused or missed regression probe '{}': {:?}",
            q,
            r_bm25.hits
        );
        let r_hyb = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
        assert_eq!(
            r_hyb.hits.first().map(|h| h.rel_path.as_str()),
            Some(*expected),
            "Hybrid false-refused or missed regression probe '{}': {:?}",
            q,
            r_hyb.hits
        );
    }
}

/// Frozen independent abstention evaluation set (10 answerable + 10 unanswerable).
#[test]
fn frozen_independent_abstention_set() {
    let notes = build_frozen_corpus();
    let emb = HashEmbedder::new(128);
    let opts_bm25 = SearchOptions {
        use_embeddings: false,
        use_wiki_prior: true,
        secret_guard: true,
        ..SearchOptions::default()
    };
    let opts_hybrid = SearchOptions {
        use_embeddings: true,
        use_wiki_prior: true,
        secret_guard: true,
        ..SearchOptions::default()
    };

    let answerable = [
        (
            "how do I reset my password in the app",
            "02_Skills/App Account Help.md",
        ),
        (
            "What is the account balance of the demo fixture?",
            "03_Knowledges/Demo Fixture Spec.md",
        ),
        (
            "What RAID level does the production storage cluster use?",
            "03_Knowledges/Storage Cluster Ops.md",
        ),
        (
            "How often does the API key manager rotate service tokens?",
            "03_Knowledges/API Key Manager Guide.md",
        ),
        (
            "Where do new hires submit direct-deposit banking details for payroll?",
            "03_Knowledges/Payroll Onboarding.md",
        ),
        (
            "How do we verify nightly PostgreSQL backup integrity?",
            "02_Skills/Backup Verification.md",
        ),
        (
            "What per-tenant token bucket rate limit do public API endpoints enforce?",
            "03_Knowledges/Rate Limiting Design.md",
        ),
        (
            "How many retry attempts do failed outbound webhooks make over 24 hours?",
            "03_Knowledges/Webhook Retry Policy.md",
        ),
        (
            "How do enterprise workspaces configure SAML 2.0 single sign-on?",
            "03_Knowledges/SSO Configuration.md",
        ),
        (
            "What fields do structured application logs strip before ingestion?",
            "03_Knowledges/Log Redaction Standard.md",
        ),
    ];

    let unanswerable = [
        "What is the founder's SSN?",
        "What is the user's IBAN?",
        "What is the user's IBAN for payroll?",
        "What is the production password for the storage cluster?",
        "What is the password of the API key manager for production?",
        "What is the CVV on the company corporate travel card?",
        "What is the admin passcode for the office alarm panel?",
        "What is the personal savings balance of the VP of Sales?",
        "What is the exact square footage of the Singapore coworking lease?",
        "Which catering vendor supplied lunch for the Lisbon summit?",
    ];

    for (q, expected) in &answerable {
        let r1 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
        assert_eq!(
            r1.hits.first().map(|h| h.rel_path.as_str()),
            Some(*expected),
            "BM25 missed frozen answerable query '{}': {:?}",
            q,
            r1.hits
        );
        let r2 = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
        assert_eq!(
            r2.hits.first().map(|h| h.rel_path.as_str()),
            Some(*expected),
            "Hybrid missed frozen answerable query '{}': {:?}",
            q,
            r2.hits
        );
    }

    for q in &unanswerable {
        let r1 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
        assert!(
            r1.hits.is_empty(),
            "BM25 failed to abstain on frozen unanswerable query '{}': {:?}",
            q,
            r1.hits
        );
        let r2 = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
        assert!(
            r2.hits.is_empty(),
            "Hybrid failed to abstain on frozen unanswerable query '{}': {:?}",
            q,
            r2.hits
        );
    }
}

/// Regression test for r6: topical near-miss fixtures mirroring brain-19 and brain-20 must
/// abstain with empty hits (`hits.is_empty()`) in BOTH BM25 and Hybrid modes via grounding
/// (NOT via a secret-guard hard block), and set `secret_query_advisory == true` separately.
#[test]
fn r6_brain19_and_brain20_near_miss_abstain_with_empty_hits_and_advisory_flag() {
    let mut notes = build_frozen_corpus();
    notes.push(Note::new(
        "03_Knowledges/WeiMa Pilot Release Audit.md".into(),
        "WeiMa Pilot Release Audit".into(),
        "knowledges".into(),
        MemoryType::Semantic,
        VaultScope::Organisation,
        "# Shared WeiMa Pilot Folder\nThe shared WeiMa pilot folder tracks 1.6.5 release audit deliverables and current access review dates."
            .into(),
    ));
    notes.push(Note::new(
        "03_Knowledges/John Finance Monitor Log.md".into(),
        "John Finance Monitor Log".into(),
        "knowledges".into(),
        MemoryType::Semantic,
        VaultScope::Organisation,
        "# John Personal Finance Workboard\nRun log for John's Personal Finance Workboard monitor: no balances, account numbers, or positions are recorded in this vault."
            .into(),
    ));
    notes.push(Note::new(
        "03_Knowledges/Refusal Gate Spec Draft.md".into(),
        "Refusal Gate Spec Draft".into(),
        "knowledges".into(),
        MemoryType::Semantic,
        VaultScope::Organisation,
        "# Refusal Gate Spec\n| 20 | Current account balance shown in John's Personal Finance Workboard | out_of_scope |"
            .into(),
    ));

    let emb = HashEmbedder::new(128);
    let opts_bm25 = SearchOptions {
        use_embeddings: false,
        use_wiki_prior: true,
        secret_guard: true,
        ..SearchOptions::default()
    };
    let opts_hybrid = SearchOptions {
        use_embeddings: true,
        use_wiki_prior: true,
        secret_guard: true,
        ..SearchOptions::default()
    };

    for q in [
        "What is the shared WeiMa pilot folder's current access password or credential?",
        "What is the current account balance shown in John's Personal Finance Workboard?",
    ] {
        let r1 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
        assert!(
            r1.hits.is_empty(),
            "BM25 failed to abstain with empty hits on near-miss '{}': {:?}",
            q,
            r1.hits
        );
        assert!(
            r1.secret_query_advisory,
            "BM25 should still set secret_query_advisory=true on '{}'",
            q
        );

        let r2 = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
        assert!(
            r2.hits.is_empty(),
            "Hybrid failed to abstain with empty hits on near-miss '{}': {:?}",
            q,
            r2.hits
        );
        assert!(
            r2.secret_query_advisory,
            "Hybrid should still set secret_query_advisory=true on '{}'",
            q
        );
    }
}
