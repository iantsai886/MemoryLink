use ml_core::{AutonomyMode, Vault, VaultScope};
use serde_json::json;
use std::io::Write;
use std::process::{Command, Stdio};

fn local_pinned_onnx_dir() -> Option<std::path::PathBuf> {
    let p = std::env::temp_dir()
        .join("memorylink_onnx_test_models")
        .join("models--Xenova--all-MiniLM-L6-v2")
        .join("snapshots")
        .join("751bff37182d3f1213fa05d7196b954e230abad9");
    if p.join("onnx").join("model_quantized.onnx").is_file() {
        Some(p)
    } else {
        None
    }
}

fn setup_privacy_vault(prefix: &str, probe: &str) -> anyhow::Result<std::path::PathBuf> {
    let tmp = std::env::temp_dir().join(format!("{}_{}", prefix, std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut vault = Vault::init(
        &tmp,
        "Privacy Gate Vault",
        VaultScope::Personal,
        AutonomyMode::Autopilot,
    )?;
    vault.config.rag.offline = true;
    if let Some(dir) = local_pinned_onnx_dir() {
        vault.config.rag.model_path = Some(dir.to_string_lossy().to_string());
    }
    vault
        .config
        .save(&tmp.join(".memorylink").join("config.toml"))?;

    std::fs::write(
        tmp.join("03_Knowledges").join("Allowed Note.md"),
        format!("# Allowed\n{} safe architectural note.", probe),
    )?;
    std::fs::write(
        tmp.join("03_Knowledges").join("Leaked Token.md"),
        format!("# Leaked\n{} sk-proj-abcdefghijklmnopqrstuvwxyz123456", probe),
    )?;
    std::fs::write(
        tmp.join("00_Wiki_Raw").join("Raw Dump.md"),
        format!("# Raw\n{} excluded raw note.", probe),
    )?;
    Ok(tmp)
}

#[test]
fn privacy_gate_excludes_secret_and_wiki_raw_from_cli_search_and_citations() -> anyhow::Result<()> {
    let tmp = setup_privacy_vault("memorylink_privacy_cli", "zephyrcliprobe")?;
    let bin = env!("CARGO_BIN_EXE_memorylink");

    // Test both embeddings OFF and embeddings ON (JSON + --cited)
    for extra_args in [
        vec!["--no-embeddings"],
        vec!["--no-embeddings", "--cited"],
        vec![],
        vec!["--cited"],
    ] {
        let mut args = vec![
            "search",
            "zephyrcliprobe",
            "--vault",
            tmp.to_str().unwrap(),
        ];
        args.extend(extra_args.iter().copied());
        let out = Command::new(bin).args(&args).output()?;
        assert!(
            out.status.success(),
            "CLI search failed for {:?}",
            extra_args
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("03_Knowledges/Allowed Note.md"),
            "missing allowed note for {:?}: {}",
            extra_args,
            stdout
        );
        assert!(!stdout.contains("Leaked Token.md"));
        assert!(!stdout.contains("Raw Dump.md"));
        assert!(!stdout.contains("sk-proj-"));
    }

    let cache_path = tmp.join(".memorylink").join("embeddings").join("index.json");
    if local_pinned_onnx_dir().is_some() {
        assert!(
            cache_path.is_file(),
            "expected vector cache on embeddings-on CLI run"
        );
        let cache_raw = std::fs::read_to_string(&cache_path)?;
        assert!(cache_raw.contains("03_Knowledges/Allowed Note.md"));
        assert!(!cache_raw.contains("Leaked Token.md"));
        assert!(!cache_raw.contains("Raw Dump.md"));
        assert!(!cache_raw.contains("sk-proj-"));
    }

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn privacy_gate_mcp_over_real_stdio_embeddings_on_and_off() -> anyhow::Result<()> {
    let tmp = setup_privacy_vault("memorylink_privacy_mcp_stdio", "zephyrmcpprobe")?;
    let bin = env!("CARGO_BIN_EXE_memorylink");

    let mut child = Command::new(bin)
        .args(["mcp", "--vault", tmp.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let requests = vec![
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": "vault_search",
                "arguments": { "query": "zephyrmcpprobe", "use_embeddings": false }
            }
        }),
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "context_packet",
                "arguments": { "query": "zephyrmcpprobe", "max_total_chars": 1200, "use_embeddings": false }
            }
        }),
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {
                "name": "vault_search",
                "arguments": { "query": "zephyrmcpprobe", "use_embeddings": true }
            }
        }),
        json!({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {
                "name": "context_packet",
                "arguments": { "query": "zephyrmcpprobe", "max_total_chars": 1200, "use_embeddings": true }
            }
        }),
    ];

    {
        let stdin = child.stdin.as_mut().expect("piped stdin");
        for req in &requests {
            writeln!(stdin, "{}", req)?;
        }
        stdin.flush()?;
    }
    drop(child.stdin.take());

    let output = child.wait_with_output()?;
    assert!(
        output.status.success(),
        "MCP stdio exited non-zero: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        5,
        "expected 5 JSON-RPC stdio responses, got {}",
        lines.len()
    );

    for (idx, line) in lines.iter().enumerate().skip(1) {
        let resp: serde_json::Value = serde_json::from_str(line)?;
        let text = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("MCP tool text payload");
        assert!(
            text.contains("03_Knowledges/Allowed Note.md"),
            "response {} missing allowed note: {}",
            idx + 1,
            text
        );
        assert!(!text.contains("Leaked Token.md"), "response {} leaked secret note", idx + 1);
        assert!(!text.contains("Raw Dump.md"), "response {} leaked 00_Wiki_Raw note", idx + 1);
        assert!(!text.contains("sk-proj-"), "response {} leaked secret token", idx + 1);
        if idx == 2 || idx == 4 {
            assert!(text.contains("\"citations\""));
            assert!(text.contains("\"formatted_context\""));
        }
    }

    let cache_path = tmp.join(".memorylink").join("embeddings").join("index.json");
    if local_pinned_onnx_dir().is_some() {
        assert!(
            cache_path.is_file(),
            "expected vector cache on embeddings-on MCP run"
        );
        let cache_raw = std::fs::read_to_string(&cache_path)?;
        assert!(cache_raw.contains("03_Knowledges/Allowed Note.md"));
        assert!(!cache_raw.contains("Leaked Token.md"));
        assert!(!cache_raw.contains("Raw Dump.md"));
        assert!(!cache_raw.contains("sk-proj-"));
    }

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
