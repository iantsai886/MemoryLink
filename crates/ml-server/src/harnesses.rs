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

fn specs() -> Vec<HarnessSpec> {
    let home = user_home();
    let claude_dir = claude_desktop_dir();
    vec![
        HarnessSpec {
            id: "antigravity",
            name: "Google Antigravity",
            detect_dir: home.join(".gemini").join("antigravity"),
            config_path: home.join(".gemini").join("antigravity").join("mcp_config.json"),
            note: "Restart Antigravity or reload MCP servers after connecting.",
        },
        HarnessSpec {
            id: "claude-desktop",
            name: "Claude Desktop",
            detect_dir: claude_dir.clone(),
            config_path: claude_dir.join("claude_desktop_config.json"),
            note: "Restart Claude Desktop after connecting.",
        },
        HarnessSpec {
            id: "claude-code",
            name: "Claude Code CLI",
            detect_dir: home.join(".claude"),
            config_path: home.join(".claude.json"),
            note: "Start a new `claude` session after connecting.",
        },
        HarnessSpec {
            id: "cursor",
            name: "Cursor IDE",
            detect_dir: home.join(".cursor"),
            config_path: home.join(".cursor").join("mcp.json"),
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
            note: "Refresh MCP servers in Windsurf settings.",
        },
    ]
}

fn is_memorylink_configured(config_path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    val.get("mcpServers")
        .and_then(|s| s.get("memorylink"))
        .is_some()
}

pub fn scan_harnesses() -> Vec<HarnessStatus> {
    specs()
        .into_iter()
        .map(|s| {
            let installed = s.detect_dir.exists() || s.config_path.exists();
            let connected = is_memorylink_configured(&s.config_path);
            HarnessStatus {
                id: s.id.to_string(),
                name: s.name.to_string(),
                installed,
                connected,
                config_path: s.config_path.to_string_lossy().to_string(),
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

    for name in names {
        let candidate = base_dir.join(name);
        if candidate.exists() {
            return candidate.to_string_lossy().to_string();
        }
        let fallback = base_dir.join("target").join("release").join(name);
        if fallback.exists() {
            return fallback.to_string_lossy().to_string();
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

    if let Some(parent) = spec.config_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    // Create a safety backup if the config file already exists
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

    let mcp_bin = resolve_mcp_binary(base_dir);
    let vault_str = vault_path.to_string_lossy().to_string();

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

    // For Antigravity, also install the memorylink-autopilot Skill so "close loop" works natively!
    if spec.id == "antigravity" {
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
