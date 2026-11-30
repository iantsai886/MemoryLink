use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AutonomyMode {
    /// Automatically create, link, and organize notes with 1-click undo snapshots.
    Autopilot,
    /// Draft and auto-link notes into `_Inbox/` for quick human review.
    Inbox,
    /// Preview-only until explicitly confirmed (enterprise/client compliance mode).
    Strict,
}

impl Default for AutonomyMode {
    fn default() -> Self {
        Self::Autopilot
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VaultScope {
    Personal,
    Organisation,
    Client,
}

impl Default for VaultScope {
    fn default() -> Self {
        Self::Personal
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryType {
    Working,
    Episodic,
    Semantic,
    Procedural,
}

impl Default for MemoryType {
    fn default() -> Self {
        Self::Semantic
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleDefinition {
    pub id: String,
    pub name: String,
    pub folder: String,
    pub description: String,
    pub default_memory_type: MemoryType,
    pub enabled: bool,
    #[serde(default)]
    pub keywords: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    /// "none" | "openai" | "ollama" | "gemini" | "claude"
    pub provider: String,
    pub endpoint: String,
    pub model: String,
    /// Environment variable name holding the API key (never store raw keys in config!).
    pub api_key_env: String,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: "none".to_string(),
            endpoint: "http://localhost:11434/v1/chat/completions".to_string(),
            model: "llama3.2".to_string(),
            api_key_env: "OPENAI_API_KEY".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiPermissionRule {
    pub ai_name: String,
    pub can_read: bool,
    pub can_write: bool,
    /// Empty list means all modules are allowed; otherwise restricted to listed module IDs.
    #[serde(default)]
    pub allowed_modules: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagConfig {
    /// Enable local ONNX vector embeddings in hybrid search (no cloud API).
    #[serde(default = "default_rag_true")]
    pub enabled: bool,
    /// Local ONNX model identifier (default: "all-MiniLM-L6-v2-q").
    #[serde(default = "default_rag_model")]
    pub model: String,
    /// Optional local directory containing a pre-downloaded/bundled ONNX model snapshot.
    /// When set, MemoryLink loads directly from disk with zero network requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    /// When true, never download models from the network; load only from `model_path` or local cache.
    #[serde(default)]
    pub offline: bool,
    /// Enable wiki-layer prior (00 MAP / 00 INDEX or native MOC notes).
    #[serde(default = "default_rag_true")]
    pub use_wiki_prior: bool,
    /// Maximum characters per Markdown chunk.
    #[serde(default = "default_max_chunk_chars")]
    pub max_chunk_chars: usize,
    /// Overlap characters between adjacent chunks of oversized sections.
    #[serde(default = "default_overlap_chars")]
    pub overlap_chars: usize,
}

fn default_rag_true() -> bool {
    true
}

fn default_rag_model() -> String {
    "all-MiniLM-L6-v2-q".to_string()
}

fn default_max_chunk_chars() -> usize {
    1000
}

fn default_overlap_chars() -> usize {
    120
}

impl Default for RagConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            model: default_rag_model(),
            model_path: None,
            offline: false,
            use_wiki_prior: true,
            max_chunk_chars: default_max_chunk_chars(),
            overlap_chars: default_overlap_chars(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultConfig {
    pub vault_name: String,
    pub scope: VaultScope,
    pub autonomy: AutonomyMode,
    pub raw_folder: String,
    pub inbox_folder: String,
    pub auto_link: bool,
    pub secret_guard: bool,
    #[serde(default)]
    pub llm: LlmConfig,
    #[serde(default)]
    pub rag: RagConfig,
    #[serde(default)]
    pub ai_permissions: Vec<AiPermissionRule>,
    pub modules: Vec<ModuleDefinition>,
}

impl VaultConfig {
    pub fn default_for(name: impl Into<String>, scope: VaultScope, autonomy: AutonomyMode) -> Self {
        Self {
            vault_name: name.into(),
            scope,
            autonomy,
            raw_folder: "00_Wiki_Raw".to_string(),
            inbox_folder: "_Inbox".to_string(),
            auto_link: true,
            secret_guard: true,
            llm: LlmConfig::default(),
            rag: RagConfig::default(),
            ai_permissions: Self::default_ai_permissions(),
            modules: Self::builtin_modules(),
        }
    }

    pub fn default_ai_permissions() -> Vec<AiPermissionRule> {
        ["Antigravity", "Claude", "Gemini", "ChatGPT", "Cursor", "Hermes"]
            .into_iter()
            .map(|name| AiPermissionRule {
                ai_name: name.to_string(),
                can_read: true,
                can_write: true,
                allowed_modules: Vec::new(),
            })
            .collect()
    }

    pub fn check_ai_write(&self, actor: &str, module_id: &str) -> anyhow::Result<()> {
        let lower = actor.to_lowercase();
        if let Some(rule) = self
            .ai_permissions
            .iter()
            .find(|r| lower.contains(&r.ai_name.to_lowercase()))
        {
            if !rule.can_write {
                anyhow::bail!(
                    "Permission Firewall blocked write: '{}' has write access disabled for vault '{}'.",
                    rule.ai_name,
                    self.vault_name
                );
            }
            if !rule.allowed_modules.is_empty()
                && !rule
                    .allowed_modules
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(module_id))
            {
                anyhow::bail!(
                    "Permission Firewall blocked write: '{}' is not allowed to write to module '{}'.",
                    rule.ai_name,
                    module_id
                );
            }
        }
        Ok(())
    }

    pub fn check_ai_read(&self, actor: &str, module_id: &str) -> bool {
        let lower = actor.to_lowercase();
        if let Some(rule) = self
            .ai_permissions
            .iter()
            .find(|r| lower.contains(&r.ai_name.to_lowercase()))
        {
            if !rule.can_read {
                return false;
            }
            if !rule.allowed_modules.is_empty()
                && !rule
                    .allowed_modules
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(module_id))
            {
                return false;
            }
        }
        true
    }

    pub fn builtin_modules() -> Vec<ModuleDefinition> {
        vec![
            ModuleDefinition {
                id: "agents".to_string(),
                name: "Agents".to_string(),
                folder: "01_Agents".to_string(),
                description: "AI personas, operating roles, system prompts, and handoff rules."
                    .to_string(),
                default_memory_type: MemoryType::Procedural,
                enabled: true,
                keywords: vec![
                    "agent".into(),
                    "persona".into(),
                    "role".into(),
                    "system prompt".into(),
                    "chief of staff".into(),
                    "assistant".into(),
                    "handoff".into(),
                ],
            },
            ModuleDefinition {
                id: "skills".to_string(),
                name: "Skills".to_string(),
                folder: "02_Skills".to_string(),
                description: "Reusable workflows, SOPs, playbooks, and tested methods.".to_string(),
                default_memory_type: MemoryType::Procedural,
                enabled: true,
                keywords: vec![
                    "skill".into(),
                    "workflow".into(),
                    "sop".into(),
                    "playbook".into(),
                    "how to".into(),
                    "checklist".into(),
                    "procedure".into(),
                    "runbook".into(),
                    "step-by-step".into(),
                ],
            },
            ModuleDefinition {
                id: "knowledges".to_string(),
                name: "Knowledges".to_string(),
                folder: "03_Knowledges".to_string(),
                description: "Evergreen wiki notes, concepts, research, architecture, and decisions."
                    .to_string(),
                default_memory_type: MemoryType::Semantic,
                enabled: true,
                keywords: vec![
                    "concept".into(),
                    "architecture".into(),
                    "decision".into(),
                    "research".into(),
                    "wiki".into(),
                    "guide".into(),
                    "reference".into(),
                    "strategy".into(),
                    "knowledge".into(),
                ],
            },
            ModuleDefinition {
                id: "memories".to_string(),
                name: "Memories".to_string(),
                folder: "04_Memories".to_string(),
                description: "Episodic session logs, preferences, working state, and daily captures."
                    .to_string(),
                default_memory_type: MemoryType::Episodic,
                enabled: true,
                keywords: vec![
                    "memory".into(),
                    "session".into(),
                    "meeting".into(),
                    "preference".into(),
                    "remember".into(),
                    "journal".into(),
                    "today".into(),
                    "summary".into(),
                ],
            },
        ]
    }

    pub fn find_module(&self, id: &str) -> Option<&ModuleDefinition> {
        let lower = id.to_lowercase();
        self.modules
            .iter()
            .find(|m| m.enabled && (m.id.to_lowercase() == lower || m.name.to_lowercase() == lower))
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&text)?;
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self)?;
        std::fs::write(path, text)?;
        Ok(())
    }
}
