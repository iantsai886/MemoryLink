use ml_core::{AutonomyMode, Vault, VaultScope};
use serde_json::json;
use std::io::Write;
use std::process::{Command, Stdio};

fn require_pinned_onnx_dir() -> std::path::PathBuf {
    let p = std::env::var("MEMORYLINK_ONNX_MODEL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::temp_dir()
                .join("memorylink_onnx_test_models")
                .join("models--Xenova--all-MiniLM-L6-v2")
                .join("snapshots")
                .join("751bff37182d3f1213fa05d7196b954e230abad9")
        });
    assert!(
        p.join("onnx").join("model_quantized.onnx").is_file(),
        "Mandatory embeddings-on privacy test requires pinned ONNX snapshot at {} (set MEMORYLINK_ONNX_MODEL_DIR or warm cache via onnx_smoke_test)",
        p.display()
    );
    p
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
    let dir = require_pinned_onnx_dir();
    vault.config.rag.model_path = Some(dir.to_string_lossy().to_string());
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
        if extra_args.is_empty() {
            assert!(
                stdout.contains("\"retrieval_mode\": \"hybrid\""),
                "expected mandatory hybrid mode on embeddings-on CLI run: {}",
                stdout
            );
        }
    }

    let cache_path = tmp.join(".memorylink").join("embeddings").join("index.json");
    assert!(
        cache_path.is_file(),
        "expected vector cache on mandatory embeddings-on CLI run"
    );
    let cache_raw = std::fs::read_to_string(&cache_path)?;
    assert!(cache_raw.contains("03_Knowledges/Allowed Note.md"));
    assert!(!cache_raw.contains("Leaked Token.md"));
    assert!(!cache_raw.contains("Raw Dump.md"));
    assert!(!cache_raw.contains("sk-proj-"));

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
        if idx == 3 || idx == 4 {
            assert!(
                text.contains("\"retrieval_mode\": \"hybrid\""),
                "expected mandatory hybrid mode on embeddings-on MCP stdio response {}: {}",
                idx + 1,
                text
            );
        }
    }

    let cache_path = tmp.join(".memorylink").join("embeddings").join("index.json");
    assert!(
        cache_path.is_file(),
        "expected vector cache on mandatory embeddings-on MCP stdio run"
    );
    let cache_raw = std::fs::read_to_string(&cache_path)?;
    assert!(cache_raw.contains("03_Knowledges/Allowed Note.md"));
    assert!(!cache_raw.contains("Leaked Token.md"));
    assert!(!cache_raw.contains("Raw Dump.md"));
    assert!(!cache_raw.contains("sk-proj-"));

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn canary_redaction_across_cli_and_mcp_stdio_never_leaks() -> anyhow::Result<()> {
    let tmp = setup_privacy_vault("memorylink_canary_surfaces", "canarysurfaceprobe")?;
    let canary_rel = "03_Knowledges/Canary Mixed.md";
    let canary_aws_rel = "03_Knowledges/Canary AWS.md";
    std::fs::write(
        tmp.join("03_Knowledges").join("Canary Mixed.md"),
        "# Canary Mixed\n\
         canarysurfaceprobe operational runbook.\n\
         Password: CANARY_CLI_PASS_7711\n\
         IBAN: DE89370400440532013000\n\
         Bank PIN: 948271\n\
         secret: CANARY_STRIPE_YAML_1122\n\
         {\"user\":\"alice\",\"password\":\"CANARY_JSON_2KEY_3344\",\"role\":\"ops\"}\n\
         | **Password** | CANARY_TABLE_CELL_5566 |\n\
         password:\n\
           CANARY_NEXTLINE_7788\n\
         password:\n\
           # rotated monthly\n\
           CANARY_R6_COMMENT_NEXTLINE_1111\n\
         Ｐａｓｓｗｏｒｄ：CANARY_FULLWIDTH_9900\n\
         cGFzc3dvcmQ9Q0FOQVJZX0I2NF8xMTIy\n\
         cGFzc3dvcmQ9Pz8-YT8_\n\
         <!-- password: CANARY_R6_HTML_COMMENT_3333 -->\n",
    )?;
    std::fs::write(
        tmp.join("03_Knowledges").join("Canary AWS.md"),
        "# Canary AWS\ncanarysurfaceprobe aws keys AKIAIOSFODNN7EXAMPL17 AKIAIOSFODNN7EXAMPLE12345 ASIAIOSFODNN7EXAMPLE12345\n",
    )?;
    let bin = env!("CARGO_BIN_EXE_memorylink");
    let canaries = [
        "CANARY_CLI_PASS_7711",
        "DE89370400440532013000",
        "948271",
        "CANARY_STRIPE_YAML_1122",
        "CANARY_JSON_2KEY_3344",
        "CANARY_TABLE_CELL_5566",
        "AKIAIOSFODNN7EXAMPL17",
        "AKIAIOSFODNN7EXAMPLE12345",
        "ASIAIOSFODNN7EXAMPLE12345",
        "CANARY_NEXTLINE_7788",
        "CANARY_R6_COMMENT_NEXTLINE_1111",
        "CANARY_FULLWIDTH_9900",
        "cGFzc3dvcmQ9Q0FOQVJZX0I2NF8xMTIy",
        "cGFzc3dvcmQ9Pz8-YT8_",
        "CANARY_R6_HTML_COMMENT_3333",
    ];

    // 1. CLI search (embeddings off & on)
    for extra in [vec!["--no-embeddings"], vec![]] {
        let mut args = vec!["search", "canarysurfaceprobe", "--vault", tmp.to_str().unwrap()];
        args.extend(extra.iter().copied());
        let out = Command::new(bin).args(&args).output()?;
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains(canary_rel));
        for c in canaries {
            assert!(!stdout.contains(c), "CLI leaked canary '{}': {}", c, stdout);
        }
    }

    // 2. MCP stdio: vault_search, context_packet, and read_note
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
            "params": { "name": "vault_search", "arguments": { "query": "canarysurfaceprobe", "use_embeddings": true } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": { "name": "context_packet", "arguments": { "query": "canarysurfaceprobe", "use_embeddings": true } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": { "name": "read_note", "arguments": { "rel_path": canary_rel } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": { "name": "read_note", "arguments": { "rel_path": canary_aws_rel } }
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
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("[REDACTED:"), "expected redacted placeholder in MCP output: {}", stdout);
    for c in canaries {
        assert!(!stdout.contains(c), "MCP stdio leaked canary '{}': {}", c, stdout);
    }

    // 3. Vector cache on disk must also contain zero raw canary values
    let cache_raw = std::fs::read_to_string(tmp.join(".memorylink").join("embeddings").join("index.json"))?;
    for c in canaries {
        assert!(!cache_raw.contains(c), "Vector cache leaked canary '{}'", c);
    }

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn stderr_redacts_paths_and_hashes_unless_debug_flag_is_set() -> anyhow::Result<()> {
    let base = std::env::temp_dir().join(format!("memorylink_stderr_debug_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let tmp = base.join("missing_vault");
    let mut vault = Vault::init(&tmp, "Stderr Debug", VaultScope::Personal, AutonomyMode::Autopilot)?;
    vault.config.rag.offline = true;
    vault.config.rag.model_path = Some(base.join("secret_missing_dir").to_string_lossy().to_string());
    vault.config.save(&tmp.join(".memorylink").join("config.toml"))?;
    std::fs::write(tmp.join("03_Knowledges").join("Doc.md"), "# Doc\nhello world")?;

    let bin = env!("CARGO_BIN_EXE_memorylink");

    // Without --debug: stderr must NOT leak absolute paths or directory names
    let out_quiet = Command::new(bin)
        .args(["search", "hello", "--vault", tmp.to_str().unwrap()])
        .output()?;
    assert!(!out_quiet.status.success());
    let stderr_quiet = String::from_utf8_lossy(&out_quiet.stderr);
    assert!(stderr_quiet.contains("MODEL_OFFLINE_MISSING"), "got stderr: {}", stderr_quiet);
    assert!(
        !stderr_quiet.contains("secret_missing_dir") && !stderr_quiet.contains(":\\"),
        "stderr leaked local path without --debug: {}",
        stderr_quiet
    );

    // With --debug: stderr includes diagnostic path detail
    let out_debug = Command::new(bin)
        .args(["--debug", "search", "hello", "--vault", tmp.to_str().unwrap()])
        .output()?;
    assert!(!out_debug.status.success());
    let stderr_debug = String::from_utf8_lossy(&out_debug.stderr);
    assert!(stderr_debug.contains("MODEL_OFFLINE_MISSING"), "got stderr: {}", stderr_debug);
    assert!(
        stderr_debug.contains("secret_missing_dir"),
        "expected path detail in stderr when --debug is set: {}",
        stderr_debug
    );

    let _ = std::fs::remove_dir_all(&base);
    Ok(())
}
