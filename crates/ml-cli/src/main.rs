use clap::{Parser, Subcommand, ValueEnum};
use ml_core::{
    AutonomyMode, HandoffMailbox, MemoryType, ModuleDefinition, SendHandoffRequest, Vault,
    VaultScope,
};
use ml_graph::KnowledgeGraph;
use ml_ingest::{IngestRequest, SmartOrganizer, WikiRawWatcher};
use ml_mcp::McpServer;
use ml_search::SearchEngine;
use ml_server::StudioServer;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "memorylink",
    version,
    about = "MemoryLink: Modular, Obsidian-compatible, auto-organizing Second Brain hub for all AIs"
)]
struct Cli {
    /// Emit verbose local diagnostics (including model paths/digests) to stderr
    #[arg(long, global = true)]
    debug: bool,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Clone, ValueEnum)]
enum ScopeArg {
    Personal,
    Organisation,
    Client,
}

impl From<ScopeArg> for VaultScope {
    fn from(s: ScopeArg) -> Self {
        match s {
            ScopeArg::Personal => VaultScope::Personal,
            ScopeArg::Organisation => VaultScope::Organisation,
            ScopeArg::Client => VaultScope::Client,
        }
    }
}

#[derive(Clone, ValueEnum)]
enum AutonomyArg {
    Autopilot,
    Inbox,
    Strict,
}

impl From<AutonomyArg> for AutonomyMode {
    fn from(a: AutonomyArg) -> Self {
        match a {
            AutonomyArg::Autopilot => AutonomyMode::Autopilot,
            AutonomyArg::Inbox => AutonomyMode::Inbox,
            AutonomyArg::Strict => AutonomyMode::Strict,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize a new Obsidian-compatible MemoryLink vault
    Init {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(long, default_value = "My Second Brain")]
        name: String,
        #[arg(long, value_enum, default_value_t = ScopeArg::Personal)]
        scope: ScopeArg,
        #[arg(long, value_enum, default_value_t = AutonomyArg::Autopilot)]
        autonomy: AutonomyArg,
    },
    /// Smart-create or enrich a note with automatic module classification and Obsidian [[wikilinking]]
    Note {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long)]
        title: String,
        #[arg(long)]
        body: String,
        #[arg(long)]
        module: Option<String>,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long, default_value = "CLI User")]
        actor: String,
        #[arg(long)]
        confirm: bool,
    },
    /// Automatically organize all files in 00_Wiki_Raw/ into structured, interlinked notes
    IngestRaw {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long, default_value = "WikiRaw Processor")]
        actor: String,
        #[arg(long)]
        confirm: bool,
    },
    /// Search across your Second Brain using local hybrid RAG (BM25 + ONNX vectors + graph + wiki prior)
    Search {
        query: String,
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long)]
        module: Option<String>,
        #[arg(long, default_value_t = 8)]
        limit: usize,
        /// Disable local ONNX vector embeddings (fall back to BM25 + graph)
        #[arg(long)]
        no_embeddings: bool,
        /// Disable wiki-layer prior (00 MAP / 00 INDEX or native MOC notes)
        #[arg(long)]
        no_wiki_prior: bool,
        /// Print human-readable cited excerpts instead of JSON
        #[arg(long)]
        cited: bool,
    },
    /// Export the Knowledge Graph (JSON or Mermaid diagram)
    Graph {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long)]
        mermaid: bool,
    },
    /// Run a Vault Health check (orphans, broken links, duplicates)
    Health {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
    },
    /// 1-click undo of the last write (or a specific snapshot id)
    Undo {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        snapshot_id: Option<String>,
    },
    /// Register a new custom Module in the vault (e.g., Projects, CRM, Finance)
    AddModule {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long)]
        id: String,
        #[arg(long)]
        name: String,
        #[arg(long)]
        folder: String,
        #[arg(long)]
        description: String,
        #[arg(long, value_delimiter = ',')]
        keywords: Vec<String>,
    },
    /// Start the Universal MCP Server on stdio (connect Claude, Gemini, ChatGPT, Antigravity, Hermes, Cursor)
    Mcp {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
    },
    /// Watch 00_Wiki_Raw/ in real time and automatically classify, link, and organize new files
    Watch {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long, default_value = "WikiRaw Watcher")]
        actor: String,
        #[arg(long)]
        confirm: bool,
    },
    /// Send a structured cross-AI handoff message into 04_Memories/Handoffs/
    Handoff {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long)]
        from: String,
        #[arg(long)]
        to: String,
        #[arg(long)]
        subject: String,
        #[arg(long)]
        goal: String,
        #[arg(long)]
        state: String,
        #[arg(long, value_delimiter = ',')]
        next: Vec<String>,
    },
    /// List cross-AI handoffs in 04_Memories/Handoffs/
    Handoffs {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long)]
        to: Option<String>,
    },
    /// Launch the MemoryLink Studio local API + Web UI server
    Studio {
        #[arg(long, default_value = ".")]
        vault: PathBuf,
        #[arg(long, default_value_t = 3456)]
        port: u16,
        #[arg(long)]
        static_dir: Option<PathBuf>,
    },
    /// Download and SHA-256-verify the pinned local ONNX embedding model snapshot
    FetchModel {
        /// Optional target cache directory (defaults to %TEMP%/memorylink_onnx_test_models)
        #[arg(long)]
        dir: Option<PathBuf>,
    },
}

fn open_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

fn launch_studio(vault: PathBuf, port: u16, static_dir: Option<PathBuf>, auto_open: bool) -> anyhow::Result<()> {
    if !vault.join(".memorylink").join("config.toml").exists() {
        let name = vault
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("My Second Brain");
        Vault::init(&vault, name, VaultScope::Personal, AutonomyMode::Autopilot)?;
        println!(
            "Created new MemoryLink Second Brain '{}' at {}",
            name,
            vault.display()
        );
    }
    if auto_open {
        let url = format!("http://127.0.0.1:{}", port);
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(600));
            open_in_browser(&url);
        });
    }
    let server = StudioServer::new(vault, static_dir, port);
    server.run()
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    if cli.debug {
        std::env::set_var("MEMORYLINK_DEBUG", "1");
    }
    let Some(command) = cli.command else {
        // Double-click mode: auto-select vault next to MemoryLink.exe and open Studio UI!
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        let demo = exe_dir.join("demo-vault");
        let default_vault = if demo.exists() {
            demo
        } else {
            exe_dir.join("MySecondBrain")
        };
        return launch_studio(default_vault, 3456, None, true);
    };

    match command {
        Commands::Init {
            path,
            name,
            scope,
            autonomy,
        } => {
            let v = Vault::init(&path, name, scope.into(), autonomy.into())?;
            println!(
                "Initialized MemoryLink vault '{}' at {}",
                v.config.vault_name,
                v.root.display()
            );
        }
        Commands::Note {
            vault,
            title,
            body,
            module,
            tags,
            actor,
            confirm,
        } => {
            let v = Vault::open(&vault)?;
            let report = SmartOrganizer::organize(
                &v,
                IngestRequest {
                    title,
                    body,
                    module_hint: module,
                    tags,
                    source: None,
                    actor,
                    confirm,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::IngestRaw {
            vault,
            actor,
            confirm,
        } => {
            let v = Vault::open(&vault)?;
            let reports = SmartOrganizer::process_wiki_raw(&v, &actor, confirm)?;
            println!("{}", serde_json::to_string_pretty(&reports)?);
        }
        Commands::Search {
            query,
            vault,
            module,
            limit,
            no_embeddings,
            no_wiki_prior,
            cited,
        } => {
            let v = Vault::open(&vault)?;
            let resp = SearchEngine::search_vault(
                &v,
                &query,
                module.as_deref(),
                limit,
                200,
                if no_embeddings { Some(false) } else { None },
                if no_wiki_prior { Some(false) } else { None },
            )?;
            if cited {
                if resp.hits.is_empty() {
                    println!("No matching notes found.");
                } else {
                    println!("{}", ml_search::format_cited_context(&resp.hits));
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&resp)?);
            }
        }
        Commands::Graph { vault, mermaid } => {
            let v = Vault::open(&vault)?;
            let notes = v.list_notes()?;
            let graph = KnowledgeGraph::build(&notes);
            if mermaid {
                println!("{}", graph.to_mermaid());
            } else {
                println!("{}", serde_json::to_string_pretty(&graph)?);
            }
        }
        Commands::Health { vault } => {
            let v = Vault::open(&vault)?;
            let notes = v.list_notes()?;
            let report = KnowledgeGraph::build(&notes).health();
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Undo { vault, snapshot_id } => {
            let v = Vault::open(&vault)?;
            let rec = v.undo(snapshot_id.as_deref())?;
            println!("Undid {} on {}", rec.action, rec.rel_path);
        }
        Commands::AddModule {
            vault,
            id,
            name,
            folder,
            description,
            keywords,
        } => {
            let mut v = Vault::open(&vault)?;
            v.add_module(ModuleDefinition {
                id: id.clone(),
                name,
                folder,
                description,
                default_memory_type: MemoryType::Semantic,
                enabled: true,
                keywords,
            })?;
            println!("Added custom module '{}'.", id);
        }
        Commands::Mcp { vault } => {
            let server = McpServer::new(vault);
            server.run_stdio()?;
        }
        Commands::Watch {
            vault,
            actor,
            confirm,
        } => {
            println!(
                "Watching 00_Wiki_Raw/ in {} for new files (Ctrl+C to stop)...",
                vault.display()
            );
            WikiRawWatcher::watch_blocking(vault, actor, confirm, |event| match event {
                Ok(rep) => println!(
                    "[AUTO-ORGANIZED] '{}' -> {} (module: {}, linked: {:?})",
                    rep.title, rep.rel_path, rep.chosen_module, rep.auto_linked_notes
                ),
                Err(err) => eprintln!("[WATCH ERROR] {}", err),
            })?;
        }
        Commands::Handoff {
            vault,
            from,
            to,
            subject,
            goal,
            state,
            next,
        } => {
            let v = Vault::open(&vault)?;
            let msg = HandoffMailbox::send(
                &v,
                SendHandoffRequest {
                    from_ai: from,
                    to_ai: to,
                    subject,
                    goal,
                    current_state: state,
                    decisions: Vec::new(),
                    next_steps: next,
                    source_refs: Vec::new(),
                    ack_of: None,
                    confirm: true,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&msg)?);
        }
        Commands::Handoffs { vault, to } => {
            let v = Vault::open(&vault)?;
            let list = HandoffMailbox::list(&v, to.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&list)?);
        }
        Commands::Studio {
            vault,
            port,
            static_dir,
        } => {
            launch_studio(vault, port, static_dir, true)?;
        }
        Commands::FetchModel { dir } => {
            let target = dir.unwrap_or_else(|| {
                std::env::temp_dir().join("memorylink_onnx_test_models")
            });
            let snap = ml_search::embed::OnnxEmbedder::ensure_pinned_snapshot(&target)?;
            println!(
                "Verified pinned ONNX snapshot ({}) ready at {}",
                ml_search::embed::PINNED_MINILM_REVISION,
                snap.display()
            );
        }
    }
    Ok(())
}
