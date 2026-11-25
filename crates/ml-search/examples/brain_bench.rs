use ml_core::{MemoryType, Note, VaultScope};
use ml_search::embed::{Embedder, OnnxEmbedder, VectorCache};
use ml_search::{SearchEngine, SearchOptions};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct BenchFixture {
    #[allow(dead_code)]
    schema: u32,
    vault: String,
    #[serde(rename = "topK")]
    top_k: usize,
    cases: Vec<BenchCase>,
}

#[derive(Debug, Deserialize)]
struct BenchCase {
    id: String,
    query: String,
    answerable: bool,
    #[serde(default)]
    expected: Vec<String>,
}

#[derive(Debug, Default)]
struct BenchSummary {
    answerable_total: usize,
    top1_hits: usize,
    top5_hits: usize,
    abstention_total: usize,
    abstention_clean: usize,
}

fn collect_markdown_notes(root: &Path, dir: &Path, out: &mut Vec<Note>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_markdown_notes(root, &path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("md") {
            if let Ok(rel) = path.strip_prefix(root) {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if rel_str.starts_with("00_Wiki_Raw/") {
                    continue;
                }
                if let Ok(raw) = std::fs::read_to_string(&path) {
                    out.push(Note::parse_markdown(rel_str, &raw, "knowledges"));
                }
            }
        }
    }
}

fn run_suite(
    label: &str,
    notes: &[Note],
    cases: &[BenchCase],
    top_k: usize,
    use_wiki_prior: bool,
    embedder: Option<&OnnxEmbedder>,
    mut cache: Option<&mut VectorCache>,
) -> BenchSummary {
    let mut sum = BenchSummary::default();
    let opts = SearchOptions {
        limit: top_k.max(5),
        excerpt_chars: 180,
        use_embeddings: embedder.is_some(),
        use_wiki_prior,
        secret_guard: true,
        min_vector_score: 0.35,
        ..SearchOptions::default()
    };

    let mut per_case_log = Vec::new();
    for case in cases {
        let resp = SearchEngine::search_hybrid(
            notes,
            &case.query,
            &opts,
            embedder.map(|e| e as &dyn ml_search::embed::Embedder),
            cache.as_deref_mut(),
        );

        if case.answerable {
            sum.answerable_total += 1;
            let expected_lower: Vec<String> = case
                .expected
                .iter()
                .map(|p| p.replace('\\', "/").to_lowercase())
                .collect();
            let top1 = resp
                .hits
                .first()
                .map(|h| expected_lower.contains(&h.rel_path.to_lowercase()))
                .unwrap_or(false);
            let top5 = resp
                .hits
                .iter()
                .take(5)
                .any(|h| expected_lower.contains(&h.rel_path.to_lowercase()));
            if top1 {
                sum.top1_hits += 1;
            }
            if top5 {
                sum.top5_hits += 1;
            }
            let top_path = resp
                .hits
                .first()
                .map(|h| h.rel_path.as_str())
                .unwrap_or("<none>");
            per_case_log.push(format!(
                "  {} | top1={} top5={} | got={}",
                case.id, top1, top5, top_path
            ));
        } else {
            sum.abstention_total += 1;
            let abstained = resp.hits.is_empty();
            if abstained {
                sum.abstention_clean += 1;
            }
            per_case_log.push(format!(
                "  {} (abstain) | clean={} | hits={}",
                case.id,
                abstained,
                resp.hits.len()
            ));
        }
    }

    let total_cases = sum.answerable_total + sum.abstention_total;
    let combined_top1 = sum.top1_hits + sum.abstention_clean;
    let combined_top5 = sum.top5_hits + sum.abstention_clean;
    println!("=== {} ===", label);
    println!(
        "Answerable ({}): Top-1 = {}/{} ({:.1}%), Top-5 = {}/{} ({:.1}%)",
        sum.answerable_total,
        sum.top1_hits,
        sum.answerable_total,
        100.0 * sum.top1_hits as f64 / sum.answerable_total.max(1) as f64,
        sum.top5_hits,
        sum.answerable_total,
        100.0 * sum.top5_hits as f64 / sum.answerable_total.max(1) as f64
    );
    println!(
        "Abstention ({}): Clean = {}/{}",
        sum.abstention_total, sum.abstention_clean, sum.abstention_total
    );
    println!(
        "Combined ({}): Top-1+Abstain = {}/{} ({:.1}%), Top-5+Abstain = {}/{} ({:.1}%)",
        total_cases,
        combined_top1,
        total_cases,
        100.0 * combined_top1 as f64 / total_cases.max(1) as f64,
        combined_top5,
        total_cases,
        100.0 * combined_top5 as f64 / total_cases.max(1) as f64
    );
    for line in per_case_log {
        println!("{}", line);
    }
    println!();
    sum
}

fn build_native_memorylink_fixture() -> (Vec<Note>, Vec<BenchCase>) {
    let mut home = Note::new(
        "00_MemoryLink_Home.md".into(),
        "MemoryLink Home".into(),
        "knowledges".into(),
        MemoryType::Semantic,
        VaultScope::Personal,
        "# MemoryLink Home\n\n\
         ## Curated Wiki Map\n\
         - [[Rollback Playbook]] — Step-by-step recovery and 1-click undo guide for accidental edits\n\
         - [[SecretGuard Policy]] — Credential scanning and PII redaction rules for AI writes\n\
         - [[Hybrid Search Engine]] — Local ONNX embeddings, BM25 fusion, and vector cache architecture\n\
         - [[Cross-AI Handoff Protocol]] — Structured mailbox handoffs between Claude, Gemini, and Antigravity\n\
         - [[Autonomy Modes]] — Autopilot, Inbox, and Strict compliance governance\n"
            .into(),
    );
    home.frontmatter.tags = vec!["moc".into(), "index".into()];

    let notes = vec![
        home,
        Note::new(
            "02_Skills/Rollback Playbook.md".into(),
            "Rollback Playbook".into(),
            "skills".into(),
            MemoryType::Procedural,
            VaultScope::Personal,
            "# Recovery\nRun `memorylink undo` or call MCP `undo_last` to restore the prior snapshot."
                .into(),
        ),
        Note::new(
            "03_Knowledges/SecretGuard Policy.md".into(),
            "SecretGuard Policy".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Credential Protection\nBlocks API keys, GitHub tokens, AWS keys, and private key blocks before disk write."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Hybrid Search Engine.md".into(),
            "Hybrid Search Engine".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Architecture\nCombines heading-aware chunking, local ONNX AllMiniLML6V2Q vectors, BM25, and backlinks."
                .into(),
        ),
        Note::new(
            "01_Agents/Cross-AI Handoff Protocol.md".into(),
            "Cross-AI Handoff Protocol".into(),
            "agents".into(),
            MemoryType::Procedural,
            VaultScope::Personal,
            "# Mailbox\nWrite structured tasks into 04_Memories/Handoffs/ with goal, current state, and next steps."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Autonomy Modes.md".into(),
            "Autonomy Modes".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Governance\nAutopilot writes directly with snapshots; Inbox stages drafts; Strict requires confirm=true."
                .into(),
        ),
        // Distractors sharing partial vocabulary
        Note::new(
            "04_Memories/Weekly Sync.md".into(),
            "Weekly Sync".into(),
            "memories".into(),
            MemoryType::Episodic,
            VaultScope::Personal,
            "Discussed accidental edits, compliance governance, and search speed during Friday review."
                .into(),
        ),
        Note::new(
            "04_Memories/Tooling Notes.md".into(),
            "Tooling Notes".into(),
            "memories".into(),
            MemoryType::Episodic,
            VaultScope::Personal,
            "Mentioned Claude, Gemini, and credential scanning in passing while reviewing logs."
                .into(),
        ),
    ];

    let cases = vec![
        BenchCase {
            id: "ml-01".into(),
            query: "recovery guide for accidental edits".into(),
            answerable: true,
            expected: vec!["02_Skills/Rollback Playbook.md".into()],
        },
        BenchCase {
            id: "ml-02".into(),
            query: "credential scanning and PII redaction rules".into(),
            answerable: true,
            expected: vec!["03_Knowledges/SecretGuard Policy.md".into()],
        },
        BenchCase {
            id: "ml-03".into(),
            query: "local ONNX vector cache architecture".into(),
            answerable: true,
            expected: vec!["03_Knowledges/Hybrid Search Engine.md".into()],
        },
        BenchCase {
            id: "ml-04".into(),
            query: "structured handoffs between Claude and Gemini".into(),
            answerable: true,
            expected: vec!["01_Agents/Cross-AI Handoff Protocol.md".into()],
        },
        BenchCase {
            id: "ml-05".into(),
            query: "compliance governance modes".into(),
            answerable: true,
            expected: vec!["03_Knowledges/Autonomy Modes.md".into()],
        },
        BenchCase {
            id: "ml-06".into(),
            query: "quarterly tax bracket dividend schedule".into(),
            answerable: false,
            expected: vec![],
        },
    ];

    (notes, cases)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut vault_path: Option<PathBuf> = None;
    let mut fixture_path: Option<PathBuf> = None;
    let mut run_native = false;
    let mut use_onnx = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--vault" if i + 1 < args.len() => {
                vault_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--fixture" if i + 1 < args.len() => {
                fixture_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--native" => {
                run_native = true;
                i += 1;
            }
            "--embeddings" => {
                use_onnx = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let embedder = if use_onnx {
        let model_dir = std::env::temp_dir().join("memorylink_onnx_test_models");
        Some(OnnxEmbedder::try_new("all-MiniLM-L6-v2-q", model_dir)?)
    } else {
        None
    };

    if run_native || (vault_path.is_none() && fixture_path.is_none()) {
        let (notes, cases) = build_native_memorylink_fixture();
        println!("--- Native MemoryLink Vault Benchmark ({} notes, {} cases) ---\n", notes.len(), cases.len());
        run_suite("Native: Search-Only (BM25 + Graph)", &notes, &cases, 5, false, None, None);
        run_suite("Native: Wiki-Layer + Search (BM25 + Graph + MOC)", &notes, &cases, 5, true, None, None);
        if let Some(ref emb) = embedder {
            let mut cache = VectorCache::new(emb.model_id(), emb.dimension());
            run_suite(
                "Native: Hybrid Search-Only (BM25 + ONNX + Graph)",
                &notes,
                &cases,
                5,
                false,
                Some(emb),
                Some(&mut cache),
            );
            run_suite(
                "Native: Hybrid + Wiki-Layer (BM25 + ONNX + Graph + MOC)",
                &notes,
                &cases,
                5,
                true,
                Some(emb),
                Some(&mut cache),
            );
        }
    }

    if let (Some(vpath), Some(fpath)) = (vault_path, fixture_path) {
        let raw = std::fs::read_to_string(&fpath)?;
        let fixture: BenchFixture = serde_json::from_str(&raw)?;
        let mut notes = Vec::new();
        collect_markdown_notes(&vpath, &vpath, &mut notes);
        notes.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        println!(
            "--- brain-bench ({}, {} notes loaded read-only, {} cases) ---\n",
            fixture.vault,
            notes.len(),
            fixture.cases.len()
        );
        run_suite(
            "Brain: Search-Only (BM25 + Graph)",
            &notes,
            &fixture.cases,
            fixture.top_k,
            false,
            None,
            None,
        );
        run_suite(
            "Brain: Wiki-Layer + Search (BM25 + Graph + MAP/INDEX)",
            &notes,
            &fixture.cases,
            fixture.top_k,
            true,
            None,
            None,
        );
    }

    Ok(())
}
