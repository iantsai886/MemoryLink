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
    mrr_sum: f64,
    abstention_total: usize,
    abstention_clean: usize,
}

const MAX_NOTE_BYTES: u64 = 2 * 1024 * 1024;

fn collect_markdown_notes(root: &Path, dir: &Path, max_notes: Option<usize>, out: &mut Vec<Note>) {
    if max_notes.is_some_and(|cap| out.len() >= cap) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if max_notes.is_some_and(|cap| out.len() >= cap) {
            return;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_markdown_notes(root, &path, max_notes, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("md") {
            if let Ok(meta) = std::fs::metadata(&path) {
                if meta.len() > MAX_NOTE_BYTES {
                    continue;
                }
            }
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
    max_chunks_per_note: usize,
    min_vector_score: f32,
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
        max_chunks_per_note,
        min_vector_score,
        ..SearchOptions::default()
    };

    let mut per_case_log = Vec::new();
    let mut top5_misses = Vec::new();

    for case in cases {
        let resp = SearchEngine::search_hybrid(
            notes,
            &case.query,
            &opts,
            embedder.map(|e| e as &dyn Embedder),
            cache.as_deref_mut(),
        );

        if case.answerable {
            sum.answerable_total += 1;
            let expected_lower: Vec<String> = case
                .expected
                .iter()
                .map(|p| p.replace('\\', "/").to_lowercase())
                .collect();
            let rank = resp
                .hits
                .iter()
                .take(5)
                .position(|h| expected_lower.contains(&h.rel_path.to_lowercase()))
                .map(|idx| idx + 1);

            let top1 = rank == Some(1);
            let top5 = rank.is_some();
            if top1 {
                sum.top1_hits += 1;
            }
            if top5 {
                sum.top5_hits += 1;
            }
            if let Some(r) = rank {
                sum.mrr_sum += 1.0 / (r as f64);
            }
            let top_path = resp
                .hits
                .first()
                .map(|h| h.rel_path.as_str())
                .unwrap_or("<none>");
            per_case_log.push(format!(
                "  {} | rank={:?} | top1={} top5={} | got={}",
                case.id, rank, top1, top5, top_path
            ));
            if !top5 {
                let top3: Vec<String> = resp
                    .hits
                    .iter()
                    .take(3)
                    .map(|h| format!("{} ({:.2})", h.rel_path, h.score))
                    .collect();
                top5_misses.push(format!(
                    "  MISS {} | expected={:?} | top3={:?}",
                    case.id, case.expected, top3
                ));
            }
        } else {
            sum.abstention_total += 1;
            let abstained = resp.hits.is_empty();
            if abstained {
                sum.abstention_clean += 1;
            }
            let top_path = resp
                .hits
                .first()
                .map(|h| format!("{} ({:.2})", h.rel_path, h.score))
                .unwrap_or_else(|| "<abstained>".to_string());
            per_case_log.push(format!(
                "  {} (abstain) | clean={} | hits={} | top1={}",
                case.id,
                abstained,
                resp.hits.len(),
                top_path
            ));
        }
    }

    let mrr = sum.mrr_sum / sum.answerable_total.max(1) as f64;
    let total_cases = sum.answerable_total + sum.abstention_total;
    let combined_top1 = sum.top1_hits + sum.abstention_clean;
    let combined_top5 = sum.top5_hits + sum.abstention_clean;
    println!("=== {} ===", label);
    println!(
        "Answerable ({}): Top-1 = {}/{} ({:.1}%), Top-5 = {}/{} ({:.1}%), MRR@5 = {:.4}",
        sum.answerable_total,
        sum.top1_hits,
        sum.answerable_total,
        100.0 * sum.top1_hits as f64 / sum.answerable_total.max(1) as f64,
        sum.top5_hits,
        sum.answerable_total,
        100.0 * sum.top5_hits as f64 / sum.answerable_total.max(1) as f64,
        mrr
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
    if !top5_misses.is_empty() {
        println!("Top-5 Misses ({}):", top5_misses.len());
        for m in top5_misses {
            println!("{}", m);
        }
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
            "# Recovery\nRun `memorylink undo` or call MCP `undo_last` to restore accidental edits via snapshot."
                .into(),
        ),
        Note::new(
            "03_Knowledges/SecretGuard Policy.md".into(),
            "SecretGuard Policy".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Credential Protection\nCredential scanning and PII redaction rules block API keys, GitHub tokens, AWS keys, and private key blocks."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Hybrid Search Engine.md".into(),
            "Hybrid Search Engine".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Architecture\nCombines heading-aware chunking, local ONNX AllMiniLML6V2Q vector cache, BM25, and backlinks."
                .into(),
        ),
        Note::new(
            "01_Agents/Cross-AI Handoff Protocol.md".into(),
            "Cross-AI Handoff Protocol".into(),
            "agents".into(),
            MemoryType::Procedural,
            VaultScope::Personal,
            "# Mailbox\nWrite structured handoffs between Claude and Gemini into 04_Memories/Handoffs/ with goal, current state, and next steps."
                .into(),
        ),
        Note::new(
            "03_Knowledges/Autonomy Modes.md".into(),
            "Autonomy Modes".into(),
            "knowledges".into(),
            MemoryType::Semantic,
            VaultScope::Personal,
            "# Governance\nAutopilot writes directly with snapshots; Inbox stages drafts; Strict compliance governance requires confirm=true."
                .into(),
        ),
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
    let mut min_vector_score: f32 = 0.35;
    let mut batch_size: usize = ml_search::embed::ONNX_MAX_BATCH_SIZE;
    let mut max_notes: Option<usize> = None;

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
            "--min-vector-score" if i + 1 < args.len() => {
                min_vector_score = args[i + 1].parse().unwrap_or(0.35);
                i += 2;
            }
            "--batch-size" if i + 1 < args.len() => {
                batch_size = args[i + 1]
                    .parse::<usize>()
                    .unwrap_or(ml_search::embed::ONNX_MAX_BATCH_SIZE)
                    .clamp(1, 32);
                i += 2;
            }
            "--max-notes" if i + 1 < args.len() => {
                max_notes = args[i + 1].parse::<usize>().ok().filter(|&n| n > 0);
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
        println!(
            "--- Native MemoryLink Vault Benchmark ({} notes, {} cases, min_vector_score={:.2}) ---\n",
            notes.len(),
            cases.len(),
            min_vector_score
        );
        run_suite("Native: BM25 + Graph", &notes, &cases, 5, false, 24, min_vector_score, None, None);
        run_suite("Native: BM25 + Graph + Wiki (MOC)", &notes, &cases, 5, true, 24, min_vector_score, None, None);
        if let Some(ref emb) = embedder {
            let mut cache = VectorCache::new(emb.model_id(), emb.dimension());
            run_suite(
                "Native: BM25 + Graph + ONNX",
                &notes,
                &cases,
                5,
                false,
                24,
                min_vector_score,
                Some(emb),
                Some(&mut cache),
            );
            run_suite(
                "Native: BM25 + Graph + ONNX + Wiki (MOC)",
                &notes,
                &cases,
                5,
                true,
                24,
                min_vector_score,
                Some(emb),
                Some(&mut cache),
            );
        }
    }

    if let (Some(vpath), Some(fpath)) = (vault_path, fixture_path) {
        let raw = std::fs::read_to_string(&fpath)?;
        let fixture: BenchFixture = serde_json::from_str(&raw)?;
        let mut notes = Vec::new();
        collect_markdown_notes(&vpath, &vpath, max_notes, &mut notes);
        notes.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        println!(
            "--- brain-bench ({}, {} notes loaded read-only, {} cases, min_vector_score={:.2}) ---\n",
            fixture.vault,
            notes.len(),
            fixture.cases.len(),
            min_vector_score
        );

        let brain_max_chunks = 4usize;

        // Mode 1: BM25 + Graph
        run_suite(
            "Brain: 1) BM25 + Graph",
            &notes,
            &fixture.cases,
            fixture.top_k,
            false,
            brain_max_chunks,
            min_vector_score,
            None,
            None,
        );

        // Mode 2: BM25 + Graph + Wiki (MAP/INDEX)
        run_suite(
            "Brain: 2) BM25 + Graph + Wiki (MAP/INDEX)",
            &notes,
            &fixture.cases,
            fixture.top_k,
            true,
            brain_max_chunks,
            min_vector_score,
            None,
            None,
        );

        // Modes 3 & 4: ONNX Hybrid (stored in %TEMP%, never written to Brain!)
        if let Some(ref emb) = embedder {
            let cache_path = std::env::temp_dir().join("memorylink_brain_bench_cache_c4.json");
            let mut cache = VectorCache::load(&cache_path)
                .unwrap_or_else(|| VectorCache::new(emb.model_id(), emb.dimension()));
            // Adopt cache entries if model_id format was updated (same pinned AllMiniLML6V2Q weights)
            if cache.model_id == "all-MiniLM-L6-v2-q" && emb.model_id().starts_with("all-MiniLM-L6-v2-q") {
                cache.model_id = emb.model_id().to_string();
            }

            let chunk_cfg = ml_search::chunker::ChunkConfig {
                max_chunks_per_note: brain_max_chunks,
                ..ml_search::chunker::ChunkConfig::default()
            };
            let chunks = ml_search::chunker::chunk_notes(&notes, &chunk_cfg);
            // Reuse existing vectors indexed by (rel_path, content_hash) if chunk_id format changed
            let by_hash: std::collections::HashMap<(String, String), Vec<f32>> = cache
                .entries
                .values()
                .map(|e| ((e.rel_path.clone(), e.content_hash.clone()), e.vector.clone()))
                .collect();
            for ch in &chunks {
                if !cache.entries.contains_key(&ch.chunk_id) {
                    if let Some(vec) = by_hash.get(&(ch.rel_path.clone(), ch.content_hash.clone())) {
                        cache.entries.insert(
                            ch.chunk_id.clone(),
                            ml_search::embed::CachedChunkVector {
                                rel_path: ch.rel_path.clone(),
                                content_hash: ch.content_hash.clone(),
                                vector: vec.clone(),
                            },
                        );
                    }
                }
            }
            let missing: Vec<_> = chunks
                .iter()
                .filter(|c| {
                    cache
                        .entries
                        .get(&c.chunk_id)
                        .map(|e| e.content_hash != c.content_hash || e.vector.len() != emb.dimension())
                        .unwrap_or(true)
                })
                .collect();

            eprintln!(
                "[brain_bench] ONNX chunks={} (cached={}, to_embed={})...",
                chunks.len(),
                chunks.len() - missing.len(),
                missing.len()
            );

            let t0 = std::time::Instant::now();
            let mut done = 0usize;
            for batch in missing.chunks(batch_size) {
                let texts: Vec<String> = batch.iter().map(|c| c.text.clone()).collect();
                let vecs = emb.embed_batch(&texts)?;
                for (ch, v) in batch.iter().zip(vecs.into_iter()) {
                    cache.entries.insert(
                        ch.chunk_id.clone(),
                        ml_search::embed::CachedChunkVector {
                            rel_path: ch.rel_path.clone(),
                            content_hash: ch.content_hash.clone(),
                            vector: v,
                        },
                    );
                }
                done += batch.len();
                if done % 256 == 0 || done == missing.len() {
                    let _ = cache.save(&cache_path);
                    eprintln!(
                        "[brain_bench] embedded {}/{} ({:.1}s)",
                        done,
                        missing.len(),
                        t0.elapsed().as_secs_f64()
                    );
                }
            }

            // Run Modes 3 & 4 at both 0.25 and 0.35 (or specified score) sharing the same in-memory cache
            for score_threshold in [0.25_f32, 0.35_f32] {
                run_suite(
                    &format!("Brain: 3) BM25 + Graph + ONNX (min_vector_score={:.2})", score_threshold),
                    &notes,
                    &fixture.cases,
                    fixture.top_k,
                    false,
                    brain_max_chunks,
                    score_threshold,
                    Some(emb),
                    Some(&mut cache),
                );
                run_suite(
                    &format!("Brain: 4) BM25 + Graph + ONNX + Wiki (All Three, min_vector_score={:.2})", score_threshold),
                    &notes,
                    &fixture.cases,
                    fixture.top_k,
                    true,
                    brain_max_chunks,
                    score_threshold,
                    Some(emb),
                    Some(&mut cache),
                );
            }
        }
    }

    Ok(())
}
