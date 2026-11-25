use ml_core::{AutonomyMode, Vault, VaultScope};
use std::process::Command;

#[test]
fn privacy_gate_excludes_secret_and_wiki_raw_from_cli_search_and_citations() -> anyhow::Result<()> {
    let tmp = std::env::temp_dir().join(format!(
        "memorylink_privacy_cli_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let _vault = Vault::init(&tmp, "CLI Privacy", VaultScope::Personal, AutonomyMode::Autopilot)?;

    std::fs::write(
        tmp.join("03_Knowledges").join("Allowed Note.md"),
        "# Allowed\nzephyr_cli_probe safe architectural note.",
    )?;
    std::fs::write(
        tmp.join("03_Knowledges").join("Leaked Token.md"),
        "# Leaked\nzephyr_cli_probe sk-proj-abcdefghijklmnopqrstuvwxyz123456",
    )?;
    std::fs::write(
        tmp.join("00_Wiki_Raw").join("Raw Dump.md"),
        "# Raw\nzephyr_cli_probe excluded raw note.",
    )?;

    let bin = env!("CARGO_BIN_EXE_memorylink");

    // 1. JSON search output
    let json_out = Command::new(bin)
        .args([
            "search",
            "zephyr_cli_probe",
            "--vault",
            tmp.to_str().unwrap(),
            "--no-embeddings",
        ])
        .output()?;
    assert!(json_out.status.success(), "CLI JSON search failed");
    let json_stdout = String::from_utf8_lossy(&json_out.stdout);
    assert!(json_stdout.contains("03_Knowledges/Allowed Note.md"));
    assert!(!json_stdout.contains("Leaked Token.md"));
    assert!(!json_stdout.contains("Raw Dump.md"));
    assert!(!json_stdout.contains("sk-proj-"));

    // 2. Cited answer-style output
    let cited_out = Command::new(bin)
        .args([
            "search",
            "zephyr_cli_probe",
            "--vault",
            tmp.to_str().unwrap(),
            "--no-embeddings",
            "--cited",
        ])
        .output()?;
    assert!(cited_out.status.success(), "CLI --cited search failed");
    let cited_stdout = String::from_utf8_lossy(&cited_out.stdout);
    assert!(cited_stdout.contains("[03_Knowledges/Allowed Note.md#Allowed]"));
    assert!(!cited_stdout.contains("Leaked Token.md"));
    assert!(!cited_stdout.contains("Raw Dump.md"));
    assert!(!cited_stdout.contains("sk-proj-"));

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
