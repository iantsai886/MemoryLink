#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use ml_core::{AutonomyMode, Vault, VaultScope};
use ml_server::StudioServer;
use std::path::PathBuf;

fn main() {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));

    let vault_path = std::env::var("MEMORYLINK_VAULT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let demo = exe_dir.join("demo-vault");
            if demo.exists() {
                demo
            } else {
                exe_dir.join("MySecondBrain")
            }
        });

    if !vault_path.join(".memorylink").join("config.toml").exists() {
        let name = vault_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("My Second Brain");
        let _ = Vault::init(&vault_path, name, VaultScope::Personal, AutonomyMode::Autopilot);
    }

    // Start embedded MemoryLink Rust engine + live 00_Wiki_Raw watcher in background
    std::thread::spawn(move || {
        let server = StudioServer::new(vault_path, None, 3456);
        let _ = server.run();
    });
    // Give the embedded local API a brief moment to bind before WebView fetches /api/guide
    std::thread::sleep(std::time::Duration::from_millis(150));

    tauri::Builder::default()
        .run(tauri::generate_context!())
        .expect("error while running MemoryLink Studio");
}
