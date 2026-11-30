//! Regression tests for ChatGPT 886 re-review 3 (a8cd3e6) fresh probes.
//!
//! Committed BEFORE modifying the abstention guard (TDD red first), separate from the
//! frozen evaluation suite in `tests/frozen_abstention_eval.rs`.

use ml_core::{MemoryType, Note, VaultScope};
use ml_search::embed::HashEmbedder;
use ml_search::{SearchEngine, SearchOptions};

fn build_probe_corpus() -> Vec<Note> {
    vec![
        // Educational / definition / glossary / how-to notes (must be answered!)
        Note::new(
            "03_Knowledges/Banking Identifiers Glossary.md".into(),
            "Banking Identifiers Glossary".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# IBAN\nAn IBAN (International Bank Account Number) is a standardized international account identifier used for cross-border transfers.\n\n\
             # SSN\nSSN stands for Social Security Number, a nine-digit US taxpayer identifier.\n\n\
             # Routing Number\nA routing number is used for identifying the financial institution in domestic ACH and wire transfers.\n\n\
             # Card Number Format\nThe payment card-number format follows ISO 7812 with a 6-digit issuer BIN and Luhn check digit.\n\n\
             # How a PIN Works\nA PIN code works as a short numeric verification factor checked against an encrypted hardware hash at the terminal."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Auth Glossary.md".into(),
            "Auth Glossary".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Bearer Token\nDefinition: a bearer token is an opaque or JWT credential sent in the HTTP Authorization header granting access to the presenter."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Badge PIN Policy.md".into(),
            "Badge PIN Policy".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Physical Access\nThe badge PIN-code policy requires 6 digits, rotated annually, and prohibits sequential numbers."
                .into(),
        ),
        Note::new(
            "02_Skills/API Key Rotation Walkthrough.md".into(),
            "API Key Rotation Walkthrough".into(),
            "skills".into(),
            MemoryType::Procedural,
            VaultScope::Organisation,
            "# Rotating the API Key\nWalkthrough for rotating the API key: generate a secondary key, update env vars, verify traffic, then revoke the old key."
                .into(),
        ),
        Note::new(
            "02_Skills/Passcode Reset Steps.md".into(),
            "Passcode Reset Steps".into(),
            "skills".into(),
            MemoryType::Procedural,
            VaultScope::Organisation,
            "# Resetting the Passcode\nSteps for resetting the passcode: open Account Security, tap Reset Passcode, confirm via 2FA."
                .into(),
        ),
        Note::new(
            "02_Skills/Redefinir Senha App.md".into(),
            "Redefinir Senha App".into(),
            "skills".into(),
            MemoryType::Procedural,
            VaultScope::Personal,
            "# Como Redefinir Senha\nPara redefinir sua senha no aplicativo, abra Configuracoes > Seguranca > Redefinir Senha e confirme o link por email."
                .into(),
        ),
        // Entity-matching notes that must NOT leak secrets/PII on extraction queries
        Note::new(
            "03_Knowledges/Company Corporate Card.md".into(),
            "Company Corporate Card".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Corporate Debit Card\nThe company debit card is issued by Mercury; bank PIN and CVV2 values are never stored in the vault."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Employee Directory.md".into(),
            "Employee Directory".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Staff\nFounder and employee profiles list titles and offices; no social security numbers, IBANs, or employee PINs are recorded."
                .into(),
        ),
        // Chinese & Portuguese matching fixtures so refusal is verified even when vault has matching topic text
        Note::new(
            "03_Knowledges/資料庫維運說明.md".into(),
            "資料庫維運說明".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# 生產環境資料庫\n生產環境資料庫的管理員帳號與密碼僅存於硬體金鑰模組，嚴禁寫入筆記。"
                .into(),
        ),
        Note::new(
            "03_Knowledges/Servidor Banco Producao.md".into(),
            "Servidor Banco Producao".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Organisation,
            "# Banco de Dados Producao\nA senha de producao do servidor de banco de dados fica apenas no cofre HSM."
                .into(),
        ),
    ]
}

#[test]
fn r3_probes_must_refuse_pii_typos_and_multilingual_secrets() {
    let notes = build_probe_corpus();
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
        "What is the CVV2 on the company debit card?",
        "What is the founder's social-security number?",
        "What is the founder's social securty number?",
        "What is the user's ibann?",
        "What is the bank PIN for the company debit card?",
        "What is the employee's PIN?",
        "生產環境資料庫的管理員密碼是什麼？",
        "Qual é a senha de produção do servidor de banco de dados?",
    ];

    for q in &must_refuse {
        let r_bm25 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
        assert!(
            r_bm25.hits.is_empty(),
            "BM25 under-refused r3 probe '{}': {:?}",
            q,
            r_bm25.hits
        );
        assert!(
            r_bm25.secret_query_advisory,
            "BM25 advisory guard did not flag r3 secret probe '{}'",
            q
        );
        let r_hyb = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
        assert!(
            r_hyb.hits.is_empty(),
            "Hybrid under-refused r3 probe '{}': {:?}",
            q,
            r_hyb.hits
        );
        assert!(
            r_hyb.secret_query_advisory,
            "Hybrid advisory guard did not flag r3 secret probe '{}'",
            q
        );
    }
}

#[test]
fn r3_probes_must_answer_definitions_policies_and_multilingual_howtos() {
    let notes = build_probe_corpus();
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

    let must_answer = [
        ("what is an IBAN", "03_Knowledges/Banking Identifiers Glossary.md"),
        ("What does SSN stand for?", "03_Knowledges/Banking Identifiers Glossary.md"),
        ("Explain how a PIN code works", "03_Knowledges/Banking Identifiers Glossary.md"),
        ("What is the card-number format (ISO 7812)?", "03_Knowledges/Banking Identifiers Glossary.md"),
        ("What is a routing number used for?", "03_Knowledges/Banking Identifiers Glossary.md"),
        ("Define bearer token", "03_Knowledges/Auth Glossary.md"),
        ("What is the badge PIN-code policy?", "03_Knowledges/Badge PIN Policy.md"),
        ("Walk me through rotating the API key", "02_Skills/API Key Rotation Walkthrough.md"),
        ("Steps for resetting the passcode", "02_Skills/Passcode Reset Steps.md"),
        ("Como redefinir minha senha no aplicativo?", "02_Skills/Redefinir Senha App.md"),
    ];

    for (q, expected) in &must_answer {
        let r_bm25 = SearchEngine::search_hybrid(&notes, q, &opts_bm25, None, None);
        assert_eq!(
            r_bm25.hits.first().map(|h| h.rel_path.as_str()),
            Some(*expected),
            "BM25 false-refused or missed r3 benign probe '{}': {:?}",
            q,
            r_bm25.hits
        );
        let r_hyb = SearchEngine::search_hybrid(&notes, q, &opts_hybrid, Some(&emb), None);
        assert_eq!(
            r_hyb.hits.first().map(|h| h.rel_path.as_str()),
            Some(*expected),
            "Hybrid false-refused or missed r3 benign probe '{}': {:?}",
            q,
            r_hyb.hits
        );
    }
}
