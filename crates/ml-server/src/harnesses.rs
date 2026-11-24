use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessStatus {
    pub id: String,
    pub name: String,
    pub installed: bool,
    pub connected: bool,
    pub config_path: String,
    pub transport: String, // "stdio-json" | "stdio-toml" | "http-mcp"
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallResult {
    pub id: String,
    pub name: String,
    pub config_path: String,
    pub backup_path: Option<String>,
    pub message: String,
}

struct HarnessSpec {
    id: &'static str,
    name: &'static str,
    detect_dir: PathBuf,
    config_path: PathBuf,
    transport: &'static str,
    note: &'static str,
}

fn user_home() -> PathBuf {
    std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn claude_desktop_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        std::env::var("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| user_home().join("AppData").join("Roaming"))
            .join("Claude")
    }
    #[cfg(target_os = "macos")]
    {
        user_home()
            .join("Library")
            .join("Application Support")
            .join("Claude")
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        std::env::var("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| user_home().join(".config"))
            .join("Claude")
    }
}

fn detect_chatgpt_desktop_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let pkgs = PathBuf::from(&local).join("Packages");
            if let Ok(entries) = std::fs::read_dir(&pkgs) {
                for e in entries.flatten() {
                    let name = e.file_name().to_string_lossy().to_string();
                    if name.starts_with("OpenAI.ChatGPT-Desktop") {
                        return e.path();
                    }
                }
            }
            let prog = PathBuf::from(&local).join("Programs").join("ChatGPT");
            if prog.exists() {
                return prog;
            }
        }
        user_home()
            .join("AppData")
            .join("Local")
            .join("Packages")
            .join("OpenAI.ChatGPT-Desktop")
    }
    #[cfg(target_os = "macos")]
    {
        PathBuf::from("/Applications/ChatGPT.app")
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        user_home().join(".config").join("chatgpt")
    }
}

fn specs() -> Vec<HarnessSpec> {
    let home = user_home();
    let claude_dir = claude_desktop_dir();
    let chatgpt_dir = detect_chatgpt_desktop_path();
    vec![
        HarnessSpec {
            id: "antigravity",
            name: "Google Antigravity",
            detect_dir: home.join(".gemini").join("antigravity"),
            config_path: home
                .join(".gemini")
                .join("antigravity")
                .join("mcp_config.json"),
            transport: "stdio-json",
            note: "Restart Antigravity or reload MCP servers after connecting.",
        },
        HarnessSpec {
            id: "gemini",
            name: "Google Gemini (CLI / Desktop)",
            detect_dir: home.join(".gemini"),
            config_path: home.join(".gemini").join("settings.json"),
            transport: "stdio-json",
            note: "Restart Gemini CLI / Desktop after connecting.",
        },
        HarnessSpec {
            id: "chatgpt-codex",
            name: "ChatGPT Codex CLI",
            detect_dir: home.join(".codex"),
            config_path: home.join(".codex").join("config.toml"),
            transport: "stdio-toml",
            note: "Start a new `codex` session after connecting.",
        },
        HarnessSpec {
            id: "chatgpt-desktop",
            name: "ChatGPT Desktop & Web",
            detect_dir: chatgpt_dir,
            config_path: PathBuf::from("http://127.0.0.1:3456/mcp"),
            transport: "http-mcp",
            note: "In ChatGPT Settings -> Apps & Connectors -> Add MCP URL: http://127.0.0.1:3456/mcp (or tunnel via ngrok/cloudflared for web).",
        },
        HarnessSpec {
            id: "claude-desktop",
            name: "Claude Desktop",
            detect_dir: claude_dir.clone(),
            config_path: claude_dir.join("claude_desktop_config.json"),
            transport: "stdio-json",
            note: "Restart Claude Desktop after connecting.",
        },
        HarnessSpec {
            id: "claude-code",
            name: "Claude Code CLI",
            detect_dir: home.join(".claude"),
            config_path: home.join(".claude.json"),
            transport: "stdio-json",
            note: "Start a new `claude` session after connecting.",
        },
        HarnessSpec {
            id: "cursor",
            name: "Cursor IDE",
            detect_dir: home.join(".cursor"),
            config_path: home.join(".cursor").join("mcp.json"),
            transport: "stdio-json",
            note: "Reload Cursor MCP tools in Settings -> MCP.",
        },
        HarnessSpec {
            id: "windsurf",
            name: "Windsurf IDE",
            detect_dir: home.join(".codeium").join("windsurf"),
            config_path: home
                .join(".codeium")
                .join("windsurf")
                .join("mcp_config.json"),
            transport: "stdio-json",
            note: "Refresh MCP servers in Windsurf settings.",
        },
    ]
}

fn is_memorylink_configured(spec: &HarnessSpec) -> bool {
    match spec.transport {
        "http-mcp" => true, // Built-in HTTP /mcp endpoint is always live while Studio runs
        "stdio-toml" => std::fs::read_to_string(&spec.config_path)
            .map(|t| t.contains("[mcp_servers.memorylink]"))
            .unwrap_or(false),
        _ => {
            let Ok(text) = std::fs::read_to_string(&spec.config_path) else {
                return false;
            };
            let Ok(val) = serde_json::from_str::<Value>(&text) else {
                return false;
            };
            val.get("mcpServers")
                .and_then(|s| s.get("memorylink"))
                .is_some()
        }
    }
}

pub fn scan_harnesses() -> Vec<HarnessStatus> {
    specs()
        .into_iter()
        .map(|s| {
            let installed = if s.transport == "http-mcp" {
                s.detect_dir.exists()
            } else {
                s.detect_dir.exists() || s.config_path.exists()
            };
            let connected = is_memorylink_configured(&s);
            HarnessStatus {
                id: s.id.to_string(),
                name: s.name.to_string(),
                installed,
                connected,
                config_path: s.config_path.to_string_lossy().to_string(),
                transport: s.transport.to_string(),
                note: s.note.to_string(),
            }
        })
        .collect()
}

fn resolve_mcp_binary(base_dir: &Path) -> String {
    #[cfg(target_os = "windows")]
    let names = ["MemoryLink.exe", "memorylink.exe"];
    #[cfg(not(target_os = "windows"))]
    let names = ["memorylink", "MemoryLink"];

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            search_dirs.push(dir.to_path_buf());
        }
    }
    search_dirs.push(base_dir.to_path_buf());
    if let Ok(cwd) = std::env::current_dir() {
        search_dirs.push(cwd);
    }

    for dir in search_dirs {
        for name in names {
            let candidate = dir.join(name);
            if candidate.exists() {
                return candidate.to_string_lossy().to_string();
            }
            let fallback = dir.join("target").join("release").join(name);
            if fallback.exists() {
                return fallback.to_string_lossy().to_string();
            }
        }
    }
    names[0].to_string()
}

pub fn install_harness(
    harness_id: &str,
    base_dir: &Path,
    vault_path: &Path,
) -> anyhow::Result<InstallResult> {
    let spec = specs()
        .into_iter()
        .find(|s| s.id == harness_id)
        .ok_or_else(|| anyhow::anyhow!("Unknown AI harness '{}'", harness_id))?;

    if spec.transport == "http-mcp" {
        return Ok(InstallResult {
            id: spec.id.to_string(),
            name: spec.name.to_string(),
            config_path: "http://127.0.0.1:3456/mcp".to_string(),
            backup_path: None,
            message: format!("HTTP MCP endpoint is live at http://127.0.0.1:3456/mcp! {}", spec.note),
        });
    }

    if let Some(parent) = spec.config_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mcp_bin = resolve_mcp_binary(base_dir);
    let vault_str = vault_path.to_string_lossy().to_string();

    // Handle TOML config (ChatGPT Codex CLI: ~/.codex/config.toml)
    if spec.transport == "stdio-toml" {
        let backup_path = if spec.config_path.exists() {
            let bak = spec.config_path.with_extension("toml.memorylink.bak");
            let _ = std::fs::copy(&spec.config_path, &bak);
            Some(bak.to_string_lossy().to_string())
        } else {
            None
        };

        let existing = std::fs::read_to_string(&spec.config_path).unwrap_or_default();
        let bin_escaped = mcp_bin.replace('\\', "\\\\");
        let vault_escaped = vault_str.replace('\\', "\\\\");
        let block = format!(
            "\n# Added by MemoryLink\n[mcp_servers.memorylink]\ncommand = \"{}\"\nargs = [\"mcp\", \"--vault\", \"{}\"]\n",
            bin_escaped, vault_escaped
        );

        let updated = if let Some(idx) = existing.find("[mcp_servers.memorylink]") {
            // Replace existing memorylink section up to the next [section] header or EOF
            let before = existing[..idx].trim_end();
            let after_start = existing[idx + "[mcp_servers.memorylink]".len()..]
                .find("\n[")
                .map(|off| idx + "[mcp_servers.memorylink]".len() + off)
                .unwrap_or(existing.len());
            let after = &existing[after_start..];
            format!("{}\n{}{}", before, block, after)
        } else {
            format!("{}{}", existing.trim_end(), block)
        };

        std::fs::write(&spec.config_path, updated)?;
        return Ok(InstallResult {
            id: spec.id.to_string(),
            name: spec.name.to_string(),
            config_path: spec.config_path.to_string_lossy().to_string(),
            backup_path,
            message: format!("Connected {} to MemoryLink! {}", spec.name, spec.note),
        });
    }

    // Handle JSON configs (Antigravity, Claude Desktop, Claude Code, Cursor, Windsurf)
    let backup_path = if spec.config_path.exists() {
        let bak = spec.config_path.with_extension("json.memorylink.bak");
        let _ = std::fs::copy(&spec.config_path, &bak);
        Some(bak.to_string_lossy().to_string())
    } else {
        None
    };

    let mut root: Value = if spec.config_path.exists() {
        let existing = std::fs::read_to_string(&spec.config_path)?;
        serde_json::from_str(&existing).unwrap_or_else(|_| json!({}))
    } else {
        json!({})
    };

    if !root.is_object() {
        root = json!({});
    }

    let servers = root
        .as_object_mut()
        .unwrap()
        .entry("mcpServers")
        .or_insert_with(|| json!({}));

    if let Some(map) = servers.as_object_mut() {
        map.insert(
            "memorylink".to_string(),
            json!({
                "command": mcp_bin,
                "args": ["mcp", "--vault", vault_str]
            }),
        );
    }

    std::fs::write(&spec.config_path, serde_json::to_string_pretty(&root)?)?;

    if spec.id == "antigravity" || spec.id == "gemini" {
        // Also wire ~/.gemini/config/mcp_config.json (used by Gemini Desktop App!)
        let gemini_desktop_cfg = user_home()
            .join(".gemini")
            .join("config")
            .join("mcp_config.json");
        if let Some(parent) = gemini_desktop_cfg.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if gemini_desktop_cfg.exists() {
            let bak = gemini_desktop_cfg.with_extension("json.memorylink.bak");
            let _ = std::fs::copy(&gemini_desktop_cfg, &bak);
        }
        let mut g_root: Value = std::fs::read_to_string(&gemini_desktop_cfg)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| json!({}));
        if !g_root.is_object() {
            g_root = json!({});
        }
        if let Some(map) = g_root
            .as_object_mut()
            .unwrap()
            .entry("mcpServers")
            .or_insert_with(|| json!({}))
            .as_object_mut()
        {
            map.insert(
                "memorylink".to_string(),
                json!({
                    "command": mcp_bin,
                    "args": ["mcp", "--vault", vault_str]
                }),
            );
        }
        let _ = std::fs::write(
            &gemini_desktop_cfg,
            serde_json::to_string_pretty(&g_root).unwrap_or_default(),
        );

        let skill_dir = user_home()
            .join(".gemini")
            .join("config")
            .join("skills")
            .join("memorylink-autopilot");
        let _ = std::fs::create_dir_all(&skill_dir);
        let src_skill = base_dir
            .join("skills")
            .join("memorylink-autopilot")
            .join("SKILL.md");
        if src_skill.exists() {
            let _ = std::fs::copy(&src_skill, skill_dir.join("SKILL.md"));
        }
    }

    Ok(InstallResult {
        id: spec.id.to_string(),
        name: spec.name.to_string(),
        config_path: spec.config_path.to_string_lossy().to_string(),
        backup_path,
        message: format!("Connected {} to MemoryLink! {}", spec.name, spec.note),
    })
}
