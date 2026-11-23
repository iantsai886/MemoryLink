use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotRecord {
    pub id: String,
    pub timestamp: DateTime<Utc>,
    pub actor: String,
    pub action: String,
    pub rel_path: String,
    /// None if the file did not exist before this write (undo will delete it).
    pub previous_content: Option<String>,
}

pub struct SnapshotManager {
    snapshots_dir: PathBuf,
}

impl SnapshotManager {
    pub fn new(vault_root: &Path) -> Self {
        Self {
            snapshots_dir: vault_root.join(".memorylink").join("snapshots"),
        }
    }

    pub fn record(
        &self,
        actor: impl Into<String>,
        action: impl Into<String>,
        rel_path: impl Into<String>,
        previous_content: Option<String>,
    ) -> anyhow::Result<SnapshotRecord> {
        std::fs::create_dir_all(&self.snapshots_dir)?;
        let record = SnapshotRecord {
            id: Uuid::new_v4().to_string(),
            timestamp: Utc::now(),
            actor: actor.into(),
            action: action.into(),
            rel_path: rel_path.into(),
            previous_content,
        };
        let filename = format!(
            "{}_{}.json",
            record.timestamp.format("%Y%m%dT%H%M%S%.3fZ"),
            &record.id[..8]
        );
        let path = self.snapshots_dir.join(filename);
        std::fs::write(path, serde_json::to_string_pretty(&record)?)?;
        Ok(record)
    }

    pub fn list(&self, limit: usize) -> anyhow::Result<Vec<SnapshotRecord>> {
        if !self.snapshots_dir.exists() {
            return Ok(Vec::new());
        }
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&self.snapshots_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        entries.sort();
        entries.reverse();

        let mut records = Vec::new();
        for p in entries.into_iter().take(limit) {
            if let Ok(text) = std::fs::read_to_string(&p) {
                if let Ok(rec) = serde_json::from_str::<SnapshotRecord>(&text) {
                    records.push(rec);
                }
            }
        }
        Ok(records)
    }

    pub fn undo(&self, vault_root: &Path, snapshot_id: Option<&str>) -> anyhow::Result<SnapshotRecord> {
        if !self.snapshots_dir.exists() {
            anyhow::bail!("No snapshots available to undo.");
        }
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&self.snapshots_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        entries.sort();
        entries.reverse();

        for path in entries {
            let text = std::fs::read_to_string(&path)?;
            let rec: SnapshotRecord = serde_json::from_str(&text)?;
            let matches = match snapshot_id {
                Some(id) => rec.id == id || rec.id.starts_with(id),
                None => true,
            };
            if matches {
                let target = vault_root.join(&rec.rel_path);
                match &rec.previous_content {
                    Some(prev) => {
                        if let Some(parent) = target.parent() {
                            std::fs::create_dir_all(parent)?;
                        }
                        std::fs::write(&target, prev)?;
                    }
                    None => {
                        if target.exists() {
                            std::fs::remove_file(&target)?;
                        }
                    }
                }
                std::fs::remove_file(&path)?;
                return Ok(rec);
            }
        }
        anyhow::bail!("Snapshot not found.");
    }
}
