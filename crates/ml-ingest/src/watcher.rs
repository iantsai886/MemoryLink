use crate::{IngestReport, IngestRequest, SmartOrganizer};
use ml_core::Vault;
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

/// Live file-system watcher for `00_Wiki_Raw/`.
/// Automatically classifies, deduplicates, links (`[[wikilinks]]`), and organizes dropped `.md`/`.txt` files.
pub struct WikiRawWatcher;

impl WikiRawWatcher {
    pub fn watch_blocking<F>(
        vault_root: PathBuf,
        actor: String,
        confirm: bool,
        mut on_event: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(Result<IngestReport, String>),
    {
        let vault = Vault::open(&vault_root)?;
        let raw_dir = vault.root.join(&vault.config.raw_folder);
        std::fs::create_dir_all(&raw_dir)?;

        let (tx, rx) = channel();
        let mut watcher = RecommendedWatcher::new(
            move |res: notify::Result<Event>| {
                if let Ok(event) = res {
                    let _ = tx.send(event);
                }
            },
            Config::default(),
        )?;

        watcher.watch(&raw_dir, RecursiveMode::Recursive)?;

        let mut last_seen: HashMap<PathBuf, Instant> = HashMap::new();
        let debounce = Duration::from_millis(750);

        for event in rx {
            match event.kind {
                EventKind::Create(_) | EventKind::Modify(_) => {
                    for path in event.paths {
                        if !is_supported_raw_file(&path) {
                            continue;
                        }
                        let now = Instant::now();
                        if let Some(prev) = last_seen.get(&path) {
                            if now.duration_since(*prev) < debounce {
                                continue;
                            }
                        }
                        last_seen.insert(path.clone(), now);

                        match process_single_raw_file(&vault_root, &path, &actor, confirm) {
                            Ok(report) => on_event(Ok(report)),
                            Err(e) => on_event(Err(format!("{}: {}", path.display(), e))),
                        }
                    }
                }
                _ => {}
            }
        }

        Ok(())
    }
}

fn is_supported_raw_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_lowercase())
            .as_deref(),
        Some("md") | Some("txt")
    )
}

pub fn process_single_raw_file(
    vault_root: &Path,
    file_path: &Path,
    actor: &str,
    confirm: bool,
) -> anyhow::Result<IngestReport> {
    let vault = Vault::open(vault_root)?;
    let raw_dir = vault.root.join(&vault.config.raw_folder);
    let title = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled")
        .to_string();
    let body = std::fs::read_to_string(file_path)?;
    let rel_source = file_path
        .strip_prefix(&raw_dir)
        .map(|p| {
            Path::new(&vault.config.raw_folder)
                .join(p)
                .to_string_lossy()
                .replace('\\', "/")
        })
        .unwrap_or_else(|_| file_path.to_string_lossy().to_string());

    SmartOrganizer::organize(
        &vault,
        IngestRequest {
            title,
            body,
            module_hint: None,
            tags: vec!["wiki-raw".into()],
            source: Some(format!("[[{}]]", rel_source)),
            actor: actor.to_string(),
            confirm,
        },
    )
}
