use crate::config::{AutonomyMode, MemoryType, ModuleDefinition, VaultConfig, VaultScope};
use crate::guard::SecretGuard;
use crate::note::{sanitize_filename, Note};
use crate::snapshot::{SnapshotManager, SnapshotRecord};
use chrono::Utc;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Debug, Clone)]
pub struct WriteOutcome {
    pub rel_path: String,
    pub written: bool,
    pub preview_only: bool,
    pub snapshot_id: Option<String>,
    pub rendered_markdown: String,
}

pub struct Vault {
    pub root: PathBuf,
    pub config: VaultConfig,
}

impl Vault {
    pub fn init(
        root: impl AsRef<Path>,
        name: impl Into<String>,
        scope: VaultScope,
        autonomy: AutonomyMode,
    ) -> anyhow::Result<Self> {
        let root = root.as_ref().to_path_buf();
        std::fs::create_dir_all(&root)?;

        let config = VaultConfig::default_for(name, scope, autonomy);
        let ml_dir = root.join(".memorylink");
        std::fs::create_dir_all(ml_dir.join("snapshots"))?;
        config.save(&ml_dir.join("config.toml"))?;

        // Create clean Obsidian-compatible modular folders
        std::fs::create_dir_all(root.join(&config.raw_folder))?;
        std::fs::create_dir_all(root.join(&config.inbox_folder))?;
        std::fs::create_dir_all(root.join("05_Modules"))?;
        for m in &config.modules {
            std::fs::create_dir_all(root.join(&m.folder))?;
        }

        // Create a welcome MOC (Map of Content) note if vault is empty
        let welcome_path = root.join("00_MemoryLink_Home.md");
        if !welcome_path.exists() {
            let mut home = Note::new(
                "00_MemoryLink_Home.md".to_string(),
                "MemoryLink Home".to_string(),
                "knowledges".to_string(),
                MemoryType::Semantic,
                scope,
                format!(
                    "# {} — Second Brain\n\n\
                     Welcome to **MemoryLink**, your modular, Obsidian-compatible Second Brain hub for all AI clients.\n\n\
                     ## Modules\n\
                     - `00_Wiki_Raw/` — Drop raw notes, transcripts, clips, and dumps here for automatic organization.\n\
                     - `01_Agents/` — AI personas, roles, and handoff rules.\n\
                     - `02_Skills/` — Reusable workflows, SOPs, and playbooks.\n\
                     - `03_Knowledges/` — Evergreen wiki notes, concepts, and decisions.\n\
                     - `04_Memories/` — Episodic session logs, working state, and preferences.\n\
                     - `05_Modules/` — Custom user or marketplace modules.\n",
                    config.vault_name
                ),
            );
            home.frontmatter.tags = vec!["moc".into(), "memorylink".into()];
            home.frontmatter.made_by = Some("MemoryLink Core".into());
            std::fs::write(&welcome_path, home.render_markdown()?)?;
        }

        Ok(Self { root, config })
    }

    pub fn open(root: impl AsRef<Path>) -> anyhow::Result<Self> {
        let root = root.as_ref().to_path_buf();
        let cfg_path = root.join(".memorylink").join("config.toml");
        if !cfg_path.exists() {
            anyhow::bail!(
                "No MemoryLink vault found at {}. Run `memorylink init` first.",
                root.display()
            );
        }
        let config = VaultConfig::load(&cfg_path)?;
        Ok(Self { root, config })
    }

    pub fn add_module(&mut self, module: ModuleDefinition) -> anyhow::Result<()> {
        if self.config.modules.iter().any(|m| m.id == module.id) {
            anyhow::bail!("Module '{}' already exists.", module.id);
        }
        std::fs::create_dir_all(self.root.join(&module.folder))?;
        self.config.modules.push(module);
        self.config
            .save(&self.root.join(".memorylink").join("config.toml"))?;
        Ok(())
    }

    pub fn list_notes(&self) -> anyhow::Result<Vec<Note>> {
        let mut notes = Vec::new();
        for entry in WalkDir::new(&self.root)
            .into_iter()
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                !name.starts_with('.') || e.depth() == 0
            })
            .filter_map(|e| e.ok())
        {
            if !entry.file_type().is_file() {
                continue;
            }
            if entry.path().extension().and_then(|s| s.to_str()) != Some("md") {
                continue;
            }
            let rel = entry
                .path()
                .strip_prefix(&self.root)?
                .to_string_lossy()
                .replace('\\', "/");
            if rel.starts_with(&format!("{}/", self.config.raw_folder)) {
                continue;
            }
            let raw = std::fs::read_to_string(entry.path())?;
            let fallback_module = self.infer_module_from_path(&rel);
            notes.push(Note::parse_markdown(rel, &raw, &fallback_module));
        }
        notes.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        Ok(notes)
    }

    pub fn read_note(&self, rel_path: &str) -> anyhow::Result<Note> {
        let safe = self.resolve_safe_path(rel_path)?;
        let raw = std::fs::read_to_string(&safe)?;
        let clean_rel = rel_path.replace('\\', "/");
        let fallback_module = self.infer_module_from_path(&clean_rel);
        Ok(Note::parse_markdown(clean_rel, &raw, &fallback_module))
    }

    pub fn resolve_target_path(&self, module_id: &str, title: &str, force_inbox: bool) -> String {
        let filename = format!("{}.md", sanitize_filename(title));
        if force_inbox {
            return format!("{}/{}", self.config.inbox_folder, filename);
        }
        if let Some(m) = self.config.find_module(module_id) {
            format!("{}/{}", m.folder, filename)
        } else {
            format!("03_Knowledges/{}", filename)
        }
    }

    pub fn write_note(
        &self,
        mut note: Note,
        actor: &str,
        confirm: bool,
    ) -> anyhow::Result<WriteOutcome> {
        self.config.check_ai_write(actor, &note.frontmatter.module)?;
        note.frontmatter.updated_at = Utc::now();
        if note.frontmatter.made_by.is_none() {
            note.frontmatter.made_by = Some(actor.to_string());
        }

        // Enforce Inbox routing when AutonomyMode::Inbox is active and not explicitly confirmed
        if self.config.autonomy == AutonomyMode::Inbox && !confirm {
            let filename = Path::new(&note.rel_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Note.md");
            note.rel_path = format!("{}/{}", self.config.inbox_folder, filename);
            note.frontmatter.status = "inbox".to_string();
        }

        let rendered = note.render_markdown()?;
        if self.config.secret_guard {
            SecretGuard::ensure_clean(&rendered)?;
        }

        // Enforce Strict approval mode
        if self.config.autonomy == AutonomyMode::Strict && !confirm {
            return Ok(WriteOutcome {
                rel_path: note.rel_path,
                written: false,
                preview_only: true,
                snapshot_id: None,
                rendered_markdown: rendered,
            });
        }

        let abs_path = self.resolve_safe_path(&note.rel_path)?;
        let previous = if abs_path.exists() {
            Some(std::fs::read_to_string(&abs_path)?)
        } else {
            None
        };

        let action = if previous.is_some() {
            "update_note"
        } else {
            "create_note"
        };
        let snapshots = SnapshotManager::new(&self.root);
        let snap = snapshots.record(actor, action, &note.rel_path, previous)?;

        if let Some(parent) = abs_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&abs_path, &rendered)?;

        Ok(WriteOutcome {
            rel_path: note.rel_path,
            written: true,
            preview_only: false,
            snapshot_id: Some(snap.id),
            rendered_markdown: rendered,
        })
    }

    pub fn snapshots(&self) -> SnapshotManager {
        SnapshotManager::new(&self.root)
    }

    pub fn undo(&self, snapshot_id: Option<&str>) -> anyhow::Result<SnapshotRecord> {
        self.snapshots().undo(&self.root, snapshot_id)
    }

    pub fn resolve_safe_path(&self, rel_path: &str) -> anyhow::Result<PathBuf> {
        let normalized = rel_path.replace('\\', "/");
        if normalized.starts_with('/') || normalized.contains("..") {
            anyhow::bail!("Invalid vault path (path traversal blocked): {}", rel_path);
        }
        Ok(self.root.join(&normalized))
    }

    fn infer_module_from_path(&self, rel_path: &str) -> String {
        for m in &self.config.modules {
            if rel_path.starts_with(&format!("{}/", m.folder)) {
                return m.id.clone();
            }
        }
        "knowledges".to_string()
    }
}
