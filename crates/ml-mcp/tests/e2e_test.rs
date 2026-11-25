use ml_core::{AutonomyMode, Vault, VaultScope};
use ml_mcp::McpServer;
use serde_json::json;

#[test]
fn full_memorylink_e2e_workflow() -> anyhow::Result<()> {
    let tmp = std::env::temp_dir().join(format!("memorylink_e2e_{}", uuid::Uuid::new_v4()));
    let vault = Vault::init(&tmp, "Test Brain", VaultScope::Personal, AutonomyMode::Autopilot)?;

    // Drop a raw file into 00_Wiki_Raw
    std::fs::write(
        tmp.join("00_Wiki_Raw").join("Deployment Playbook.md"),
        "Step-by-step workflow and SOP to deploy MemoryLink Rust Core.",
    )?;

    let server = McpServer::new(tmp.clone());

    // 1. MCP initialize (with Autopilot trigger instructions), prompts/list, & tools/list
    let init = server.handle_json(&json!({"jsonrpc":"2.0","id":1,"method":"initialize"}).to_string())?;
    assert_eq!(init["serverInfo"]["name"], "memorylink");
    assert!(init["instructions"].as_str().unwrap().contains("MemoryLink Out"));

    let prompts = server.handle_json(&json!({"jsonrpc":"2.0","id":10,"method":"prompts/list"}).to_string())?;
    assert_eq!(prompts["prompts"].as_array().unwrap().len(), 2);

    let tools = server.handle_json(&json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}).to_string())?;
    assert_eq!(tools["tools"].as_array().unwrap().len(), 17);

    // 2. Create a Knowledge note via MCP
    let create_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "remember_and_organize",
            "arguments": {
                "title": "Rust Core",
                "body": "Architecture concept for the MemoryLink local engine.",
                "actor": "Antigravity"
            }
        }
    });
    let res = server.handle_json(&create_req.to_string())?;
    let text = res["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("03_Knowledges/Rust Core.md"));

    // 3. Process 00_Wiki_Raw -> should auto-classify to Skills AND auto-link [[Rust Core]]!
    let raw_req = json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "process_wiki_raw",
            "arguments": { "actor": "Claude" }
        }
    });
    let raw_res = server.handle_json(&raw_req.to_string())?;
    let raw_text = raw_res["content"][0]["text"].as_str().unwrap();
    assert!(raw_text.contains("02_Skills/Deployment Playbook.md"));
    assert!(raw_text.contains("Rust Core"));

    let playbook = vault.read_note("02_Skills/Deployment Playbook.md")?;
    assert!(playbook.body.contains("[[Rust Core]]"));
    assert!(playbook.body.contains("## Related"));

    // 4. Context Packet & Vault Search retrieval with path citations and wiki-layer metadata
    let ctx_req = json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "context_packet",
            "arguments": {
                "query": "deploy Rust Core",
                "max_total_chars": 800,
                "use_embeddings": false
            }
        }
    });
    let ctx_res = server.handle_json(&ctx_req.to_string())?;
    let ctx_text = ctx_res["content"][0]["text"].as_str().unwrap();
    assert!(ctx_text.contains("Deployment Playbook"));
    assert!(ctx_text.contains("02_Skills/Deployment Playbook.md"));
    assert!(ctx_text.contains("\"citations\""));
    assert!(ctx_text.contains("\"formatted_context\""));
    assert!(ctx_text.contains("\"wiki_layer_present\": true"));

    let search_req = json!({
        "jsonrpc": "2.0",
        "id": 50,
        "method": "tools/call",
        "params": {
            "name": "vault_search",
            "arguments": {
                "query": "deploy Rust Core",
                "use_embeddings": false
            }
        }
    });
    let search_res = server.handle_json(&search_req.to_string())?;
    let search_text = search_res["content"][0]["text"].as_str().unwrap();
    assert!(search_text.contains("[02_Skills/Deployment Playbook.md]"));
    assert!(search_text.contains("\"retrieval_mode\": \"bm25_graph\""));

    // 5. SecretGuard blocks credential leak
    let secret_req = json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "remember_and_organize",
            "arguments": {
                "title": "Bad Note",
                "body": "key is sk-proj-abcdefghijklmnopqrstuvwxyz123456"
            }
        }
    });
    assert!(server.handle_json(&secret_req.to_string()).is_err());

    // 6. Cross-AI Handoff Mailbox (Gemini -> Claude)
    let handoff_req = json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "send_handoff",
            "arguments": {
                "from_ai": "Gemini",
                "to_ai": "Claude",
                "subject": "Review Studio UI",
                "goal": "Audit React components",
                "current_state": "Phase 3 scaffold ready",
                "next_steps": ["Check graph zoom", "Verify undo button"]
            }
        }
    });
    let h_res = server.handle_json(&handoff_req.to_string())?;
    assert!(h_res["content"][0]["text"].as_str().unwrap().contains("Review Studio UI"));

    let list_h = server.handle_json(&json!({
        "jsonrpc": "2.0",
        "id": 8,
        "method": "tools/call",
        "params": { "name": "list_handoffs", "arguments": { "to_ai": "Claude" } }
    }).to_string())?;
    assert!(list_h["content"][0]["text"].as_str().unwrap().contains("Review Studio UI"));

    // 7. One-Shot "Close Loop" inside an AI harness
    let close_req = json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {
            "name": "close_loop",
            "arguments": {
                "title": "Build MemoryLink Autopilot",
                "ai_platform": "Antigravity",
                "goal": "Enable zero-friction close loop inside AI harnesses",
                "outcome": "Added close_loop MCP tool, instructions, and prompts",
                "decisions": ["Use 1-shot close_loop instead of multi-step approval"],
                "next_steps": ["Connect Claude Desktop"],
                "learnings": [
                    {
                        "title": "MCP Trigger Pattern",
                        "body": "Use MCP initialize instructions with Rust Core to activate on close loop.",
                        "module": "knowledges",
                        "tags": ["mcp", "autopilot"]
                    }
                ]
            }
        }
    });
    let close_res = server.handle_json(&close_req.to_string())?;
    let close_text = close_res["content"][0]["text"].as_str().unwrap();
    assert!(close_text.contains("04_Memories/Sessions/"));
    assert!(close_text.contains("MCP Trigger Pattern"));

    // 8. 1-Click Undo removes the last created note (the session summary)
    let undo_req = json!({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {
            "name": "undo_last",
            "arguments": {}
        }
    });
    server.handle_json(&undo_req.to_string())?;

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn privacy_gate_excludes_secret_and_wiki_raw_notes_from_mcp_citations() -> anyhow::Result<()> {
    let tmp = std::env::temp_dir().join(format!("memorylink_privacy_mcp_{}", uuid::Uuid::new_v4()));
    let _vault = Vault::init(&tmp, "Privacy Test", VaultScope::Personal, AutonomyMode::Autopilot)?;

    // 1. Clean note in 03_Knowledges/
    std::fs::write(
        tmp.join("03_Knowledges").join("Allowed Note.md"),
        "# Allowed\nzephyr_privacy_probe public architectural summary.",
    )?;
    // 2. On-disk note containing a credential (must be filtered by SecretGuard)
    std::fs::write(
        tmp.join("03_Knowledges").join("Leaked Token.md"),
        "# Leaked\nzephyr_privacy_probe token is sk-proj-abcdefghijklmnopqrstuvwxyz123456.",
    )?;
    // 3. Raw inbox note in 00_Wiki_Raw/ (must be excluded from search & citations)
    std::fs::write(
        tmp.join("00_Wiki_Raw").join("Unprocessed Dump.md"),
        "# Raw Dump\nzephyr_privacy_probe raw inbox scratchpad.",
    )?;

    let server = McpServer::new(tmp.clone());

    let search_res = server.handle_json(
        &json!({
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {
                "name": "vault_search",
                "arguments": { "query": "zephyr_privacy_probe", "use_embeddings": false }
            }
        })
        .to_string(),
    )?;
    let search_text = search_res["content"][0]["text"].as_str().unwrap();
    assert!(search_text.contains("03_Knowledges/Allowed Note.md"));
    assert!(!search_text.contains("Leaked Token.md"));
    assert!(!search_text.contains("Unprocessed Dump.md"));
    assert!(!search_text.contains("sk-proj-"));

    let ctx_res = server.handle_json(
        &json!({
            "jsonrpc": "2.0",
            "id": 102,
            "method": "tools/call",
            "params": {
                "name": "context_packet",
                "arguments": {
                    "query": "zephyr_privacy_probe",
                    "max_total_chars": 1200,
                    "use_embeddings": false
                }
            }
        })
        .to_string(),
    )?;
    let ctx_text = ctx_res["content"][0]["text"].as_str().unwrap();
    assert!(ctx_text.contains("03_Knowledges/Allowed Note.md"));
    assert!(!ctx_text.contains("Leaked Token.md"));
    assert!(!ctx_text.contains("Unprocessed Dump.md"));
    assert!(!ctx_text.contains("sk-proj-"));

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
