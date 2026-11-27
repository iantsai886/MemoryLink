pub mod harnesses;

use ml_core::{
    AiPermissionRule, AutonomyMode, HandoffMailbox, LlmConfig, MemoryType, ModuleDefinition,
    SendHandoffRequest, Vault, VaultScope,
};
use ml_graph::{BrainGardener, KnowledgeGraph};
use ml_ingest::{
    AiRulesExporter, ChatImporter, IngestRequest, SmartOrganizer, SupersedeRequest, WikiRawWatcher,
};
use ml_mcp::McpServer;
use ml_search::SearchEngine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

include!(concat!(env!("OUT_DIR"), "/embedded_ui.rs"));

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VaultSummary {
    name: String,
    path: String,
    scope: VaultScope,
    active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct StudioRegistry {
    active_vault: Option<String>,
    known_vaults: Vec<String>,
}

pub struct StudioServer {
    pub active_vault: Arc<Mutex<PathBuf>>,
    pub base_dir: PathBuf,
    pub static_dir: Option<PathBuf>,
    pub port: u16,
}

#[derive(Deserialize)]
struct CreateVaultBody {
    name: String,
    #[serde(default)]
    scope: VaultScope,
    #[serde(default)]
    autonomy: AutonomyMode,
    folder_path: Option<String>,
}

#[derive(Deserialize)]
struct SwitchVaultBody {
    path: String,
}

#[derive(Deserialize)]
struct InstallHarnessBody {
    harness_id: String,
}

#[derive(Deserialize)]
struct CreateNoteBody {
    title: String,
    body: String,
    module: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default = "default_actor")]
    actor: String,
    #[serde(default = "default_true")]
    confirm: bool,
}

#[derive(Deserialize)]
struct UndoBody {
    snapshot_id: Option<String>,
}

#[derive(Deserialize)]
struct AddModuleBody {
    id: String,
    name: String,
    folder: String,
    description: String,
    #[serde(default)]
    keywords: Vec<String>,
}

#[derive(Deserialize)]
struct UploadRawBody {
    filename: String,
    #[serde(default)]
    content: String,
    /// Optional base64-encoded binary payload (for .pdf, .docx, .pptx, .xlsx)
    #[serde(default)]
    base64_content: Option<String>,
}

#[derive(Deserialize)]
struct ClipUrlBody {
    url: String,
}

#[derive(Deserialize)]
struct UpdateSettingsBody {
    autonomy: Option<AutonomyMode>,
    auto_link: Option<bool>,
    secret_guard: Option<bool>,
    llm: Option<LlmConfig>,
    ai_permissions: Option<Vec<AiPermissionRule>>,
}

#[derive(Deserialize)]
struct ImportChatsBody {
    raw_json: String,
    #[serde(default = "default_max_import")]
    max_conversations: usize,
}

fn default_max_import() -> usize {
    50
}

fn default_actor() -> String {
    "MemoryLink Studio".to_string()
}

fn default_true() -> bool {
    true
}

impl StudioServer {
    pub fn new(vault_path: PathBuf, static_dir: Option<PathBuf>, port: u16) -> Self {
        let base_dir = vault_path
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."));
        let registry = Self::load_registry(&base_dir);
        let initial = registry
            .active_vault
            .as_deref()
            .map(PathBuf::from)
            .filter(|p| p.join(".memorylink").join("config.toml").exists())
            .unwrap_or(vault_path);

        let srv = Self {
            active_vault: Arc::new(Mutex::new(initial.clone())),
            base_dir,
            static_dir,
            port,
        };
        srv.register_vault(&initial);
        srv
    }

    fn registry_path(base_dir: &Path) -> PathBuf {
        base_dir.join(".memorylink-studio.json")
    }

    fn load_registry(base_dir: &Path) -> StudioRegistry {
        let path = Self::registry_path(base_dir);
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    fn save_registry(&self, reg: &StudioRegistry) {
        if let Ok(text) = serde_json::to_string_pretty(reg) {
            let _ = std::fs::write(Self::registry_path(&self.base_dir), text);
        }
    }

    fn register_vault(&self, path: &Path) {
        let canonical = path.to_string_lossy().to_string();
        let mut reg = Self::load_registry(&self.base_dir);
        if !reg.known_vaults.iter().any(|p| p.eq_ignore_ascii_case(&canonical)) {
            reg.known_vaults.push(canonical.clone());
        }
        reg.active_vault = Some(canonical);
        self.save_registry(&reg);
    }

    fn current_vault_path(&self) -> PathBuf {
        self.active_vault.lock().unwrap().clone()
    }

    fn list_vaults(&self) -> Vec<VaultSummary> {
        let active = self.current_vault_path();
        let mut candidates: Vec<PathBuf> = Self::load_registry(&self.base_dir)
            .known_vaults
            .into_iter()
            .map(PathBuf::from)
            .collect();

        // Also auto-discover any MemoryLink vault folders inside base_dir
        if let Ok(entries) = std::fs::read_dir(&self.base_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() && p.join(".memorylink").join("config.toml").exists() {
                    if !candidates.iter().any(|c| c == &p) {
                        candidates.push(p);
                    }
                }
            }
        }

        let mut out = Vec::new();
        for p in candidates {
            if let Ok(v) = Vault::open(&p) {
                let is_active = p == active
                    || p.to_string_lossy()
                        .eq_ignore_ascii_case(&active.to_string_lossy());
                out.push(VaultSummary {
                    name: v.config.vault_name,
                    path: p.to_string_lossy().to_string(),
                    scope: v.config.scope,
                    active: is_active,
                });
            }
        }
        out
    }

    pub fn run(&self) -> anyhow::Result<()> {
        // Automatically watch 00_Wiki_Raw/ in the background so users never need a second command!
        let watch_vault = self.current_vault_path();
        std::thread::spawn(move || {
            let _ = WikiRawWatcher::watch_blocking(
                watch_vault,
                "Auto-Watcher".to_string(),
                true,
                |event| {
                    if let Ok(rep) = event {
                        println!(
                            "[Auto-Organized] {} -> {} (linked: {:?})",
                            rep.title, rep.rel_path, rep.auto_linked_notes
                        );
                    }
                },
            );
        });

        let addr = format!("127.0.0.1:{}", self.port);
        let server = Server::http(&addr)
            .map_err(|e| anyhow::anyhow!("Failed to bind Studio server on {}: {}", addr, e))?;
        println!(
            "MemoryLink Studio is ready at http://{} (vault: {})",
            addr,
            self.current_vault_path().display()
        );

        self.serve_requests(&server, None)
    }

    /// Bind and run the production Studio HTTP request loop on a background thread with an
    /// atomic shutdown handle (supports `port == 0` for race-free ephemeral loopback binding).
    pub fn start_with_shutdown(
        self,
    ) -> anyhow::Result<(
        std::net::SocketAddr,
        Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<anyhow::Result<()>>,
    )> {
        let addr = format!("127.0.0.1:{}", self.port);
        let server = Server::http(&addr)
            .map_err(|e| anyhow::anyhow!("Failed to bind Studio server on {}: {}", addr, e))?;
        let bound = server
            .server_addr()
            .to_ip()
            .ok_or_else(|| anyhow::anyhow!("Bound server address is not IP"))?;
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || self.serve_requests(&server, Some(&shutdown_clone)));
        Ok((bound, shutdown, handle))
    }

    fn serve_requests(
        &self,
        server: &Server,
        shutdown: Option<&std::sync::atomic::AtomicBool>,
    ) -> anyhow::Result<()> {
        loop {
            if let Some(flag) = shutdown {
                if flag.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                match server.recv_timeout(std::time::Duration::from_millis(50)) {
                    Ok(Some(req)) => self.handle_http_request(req),
                    Ok(None) => continue,
                    Err(_) => break,
                }
            } else {
                match server.recv() {
                    Ok(req) => self.handle_http_request(req),
                    Err(_) => break,
                }
            }
        }
        Ok(())
    }

    fn handle_http_request(&self, mut req: Request) {
        if req.method() == &Method::Options {
            let _ = req.respond(with_cors(Response::empty(StatusCode(204))));
            return;
        }
        let resp = self.route(&mut req);
        let _ = req.respond(with_cors(resp));
    }

    fn route(&self, req: &mut Request) -> Response<std::io::Cursor<Vec<u8>>> {
        let full_url = req.url().to_string();
        let (path, query) = match full_url.split_once('?') {
            Some((p, q)) => (p, q),
            None => (full_url.as_str(), ""),
        };

        if path == "/mcp" && req.method() == &Method::Post {
            let mut raw = String::new();
            if req.as_reader().read_to_string(&mut raw).is_err() {
                return json_response(400, &json!({ "error": "Invalid MCP request body" }));
            }
            let id = serde_json::from_str::<Value>(&raw)
                .ok()
                .and_then(|v| v.get("id").cloned())
                .unwrap_or(Value::Null);
            let mcp = McpServer::new(self.current_vault_path());
            return match mcp.handle_json(&raw) {
                Ok(result) => json_response(
                    200,
                    &json!({ "jsonrpc": "2.0", "id": id, "result": result }),
                ),
                Err(e) => json_response(
                    200,
                    &json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": e.to_string() } }),
                ),
            };
        }

        if path.starts_with("/api/") {
            let method = req.method().clone();
            match self.handle_api(&method, path, query, req) {
                Ok(val) => json_response(200, &val),
                Err(e) => json_response(400, &json!({ "error": e.to_string() })),
            }
        } else {
            self.serve_static(path)
        }
    }

    fn handle_api(
        &self,
        method: &Method,
        path: &str,
        query: &str,
        req: &mut Request,
    ) -> anyhow::Result<Value> {
        // Multi-vault management endpoints
        match (method, path) {
            (&Method::Get, "/api/vaults") => {
                return Ok(serde_json::to_value(self.list_vaults())?);
            }
            (&Method::Post, "/api/vaults/create") => {
                let payload: CreateVaultBody = read_json(req)?;
                let trimmed = payload.name.trim();
                if trimmed.is_empty() {
                    anyhow::bail!("Please enter a vault name.");
                }
                let folder_name = ml_core::sanitize_filename(trimmed);
                let target_path = match payload.folder_path {
                    Some(p) if !p.trim().is_empty() => PathBuf::from(p.trim()),
                    _ => self.base_dir.join(&folder_name),
                };
                Vault::init(&target_path, trimmed, payload.scope, payload.autonomy)?;
                *self.active_vault.lock().unwrap() = target_path.clone();
                self.register_vault(&target_path);
                return Ok(json!({
                    "created": true,
                    "name": trimmed,
                    "path": target_path.to_string_lossy()
                }));
            }
            (&Method::Post, "/api/vaults/switch") => {
                let payload: SwitchVaultBody = read_json(req)?;
                let target = PathBuf::from(payload.path.trim());
                if !target.join(".memorylink").join("config.toml").exists() {
                    let name = target
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("My Second Brain");
                    Vault::init(&target, name, VaultScope::Personal, AutonomyMode::Autopilot)?;
                }
                *self.active_vault.lock().unwrap() = target.clone();
                self.register_vault(&target);
                return Ok(json!({ "switched": true, "path": target.to_string_lossy() }));
            }
            (&Method::Get, "/api/harnesses/scan") => {
                return Ok(serde_json::to_value(harnesses::scan_harnesses())?);
            }
            (&Method::Post, "/api/harnesses/install") => {
                let payload: InstallHarnessBody = read_json(req)?;
                let active_path = self.current_vault_path();
                let res = harnesses::install_harness(
                    &payload.harness_id,
                    &self.base_dir,
                    &active_path,
                )?;
                return Ok(serde_json::to_value(res)?);
            }
            _ => {}
        }

        let active_path = self.current_vault_path();
        let mut vault = Vault::open(&active_path)?;
        match (method, path) {
            (&Method::Get, "/api/guide") => {
                let notes = vault.list_notes()?;
                let handoffs = HandoffMailbox::list(&vault, None)?;
                Ok(json!({
                    "vault_name": vault.config.vault_name,
                    "vault_path": active_path.to_string_lossy(),
                    "scope": vault.config.scope,
                    "autonomy": vault.config.autonomy,
                    "auto_link": vault.config.auto_link,
                    "secret_guard": vault.config.secret_guard,
                    "llm": vault.config.llm,
                    "ai_permissions": if vault.config.ai_permissions.is_empty() {
                        ml_core::VaultConfig::default_ai_permissions()
                    } else {
                        vault.config.ai_permissions.clone()
                    },
                    "modules": vault.config.modules,
                    "total_notes": notes.len(),
                    "total_handoffs": handoffs.len(),
                }))
            }
            (&Method::Get, "/api/notes") => {
                let notes = vault.list_notes()?;
                let out: Vec<_> = if vault.config.secret_guard {
                    notes.iter().map(ml_core::SecretGuard::redact_note).collect()
                } else {
                    notes
                };
                Ok(serde_json::to_value(out)?)
            }
            (&Method::Get, "/api/note") => {
                let rel_path = query_param(query, "path")
                    .ok_or_else(|| anyhow::anyhow!("Missing ?path=..."))?;
                let note = vault.read_note(&rel_path)?;
                let out = if vault.config.secret_guard {
                    ml_core::SecretGuard::redact_note(&note)
                } else {
                    note
                };
                Ok(serde_json::to_value(out)?)
            }
            (&Method::Post, "/api/note") => {
                let body: CreateNoteBody = read_json(req)?;
                let report = SmartOrganizer::organize(
                    &vault,
                    IngestRequest {
                        title: body.title,
                        body: body.body,
                        module_hint: body.module,
                        tags: body.tags,
                        source: None,
                        actor: body.actor,
                        confirm: body.confirm,
                    },
                )?;
                Ok(serde_json::to_value(report)?)
            }
            (&Method::Get, "/api/search") => {
                let resp = Self::execute_search(&vault, query)?;
                Ok(serde_json::to_value(resp)?)
            }
            (&Method::Get, "/api/graph") => {
                let notes = vault.list_notes()?;
                let graph = KnowledgeGraph::build(&notes);
                let health = graph.health();
                Ok(json!({
                    "graph": graph,
                    "health": health,
                    "mermaid": graph.to_mermaid()
                }))
            }
            (&Method::Get, "/api/snapshots") => {
                let snaps = vault.snapshots().list(30)?;
                Ok(serde_json::to_value(snaps)?)
            }
            (&Method::Post, "/api/undo") => {
                let body: UndoBody = read_json(req).unwrap_or(UndoBody { snapshot_id: None });
                let undone = vault.undo(body.snapshot_id.as_deref())?;
                Ok(json!({ "undone": undone }))
            }
            (&Method::Post, "/api/ingest-raw") => {
                let reports = SmartOrganizer::process_wiki_raw(&vault, "Studio Raw Processor", true)?;
                Ok(json!({ "processed": reports.len(), "reports": reports }))
            }
            (&Method::Get, "/api/handoffs") => {
                let to = query_param(query, "to");
                let list = HandoffMailbox::list(&vault, to.as_deref())?;
                Ok(serde_json::to_value(list)?)
            }
            (&Method::Post, "/api/handoffs") => {
                let payload: SendHandoffRequest = read_json(req)?;
                let msg = HandoffMailbox::send(&vault, payload)?;
                Ok(serde_json::to_value(msg)?)
            }
            (&Method::Post, "/api/modules") => {
                let payload: AddModuleBody = read_json(req)?;
                let module = ModuleDefinition {
                    id: payload.id,
                    name: payload.name,
                    folder: payload.folder,
                    description: payload.description,
                    default_memory_type: MemoryType::Semantic,
                    enabled: true,
                    keywords: payload.keywords,
                };
                vault.add_module(module.clone())?;
                Ok(serde_json::to_value(module)?)
            }
            (&Method::Post, "/api/upload-raw") => {
                let payload: UploadRawBody = read_json(req)?;
                let safe_name = ml_core::sanitize_filename(&payload.filename);
                let ext = Path::new(&safe_name)
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("md")
                    .to_lowercase();
                let raw_bytes = if let Some(b64) = payload.base64_content {
                    decode_base64(&b64)?
                } else {
                    payload.content.as_bytes().to_vec()
                };

                let raw_path = vault.root.join(&vault.config.raw_folder).join(&safe_name);
                if let Some(parent) = raw_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&raw_path, &raw_bytes)?;

                let extracted_md = ml_ingest::extract_bytes_to_markdown(&ext, &raw_bytes)?;
                let title = Path::new(&safe_name)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Untitled")
                    .to_string();
                let report = SmartOrganizer::organize(
                    &vault,
                    IngestRequest {
                        title,
                        body: extracted_md,
                        module_hint: None,
                        tags: vec!["uploaded".into(), ext],
                        source: Some(format!("[[{}/{}]]", vault.config.raw_folder, safe_name)),
                        actor: "Drag & Drop".to_string(),
                        confirm: true,
                    },
                )?;
                Ok(serde_json::to_value(report)?)
            }
            (&Method::Post, "/api/clip-url") => {
                let payload: ClipUrlBody = read_json(req)?;
                let (title, body) = ml_ingest::fetch_url_to_markdown(&payload.url)?;
                let report = SmartOrganizer::organize(
                    &vault,
                    IngestRequest {
                        title,
                        body,
                        module_hint: None,
                        tags: vec!["web-clip".into()],
                        source: Some(payload.url),
                        actor: "Web Clipper".to_string(),
                        confirm: true,
                    },
                )?;
                Ok(serde_json::to_value(report)?)
            }
            (&Method::Post, "/api/settings") => {
                let payload: UpdateSettingsBody = read_json(req)?;
                if let Some(a) = payload.autonomy {
                    vault.config.autonomy = a;
                }
                if let Some(al) = payload.auto_link {
                    vault.config.auto_link = al;
                }
                if let Some(sg) = payload.secret_guard {
                    vault.config.secret_guard = sg;
                }
                if let Some(llm) = payload.llm {
                    vault.config.llm = llm;
                }
                if let Some(perms) = payload.ai_permissions {
                    vault.config.ai_permissions = perms;
                }
                vault
                    .config
                    .save(&vault.root.join(".memorylink").join("config.toml"))?;
                Ok(serde_json::to_value(&vault.config)?)
            }
            (&Method::Get, "/api/gardener/scan") => {
                let report = BrainGardener::scan(&vault)?;
                Ok(serde_json::to_value(report)?)
            }
            (&Method::Post, "/api/gardener/heal") => {
                let report = BrainGardener::heal(&vault)?;
                Ok(serde_json::to_value(report)?)
            }
            (&Method::Post, "/api/import-chats") => {
                let payload: ImportChatsBody = read_json(req)?;
                let summary =
                    ChatImporter::import_json(&vault, &payload.raw_json, payload.max_conversations)?;
                Ok(serde_json::to_value(summary)?)
            }
            (&Method::Get, "/api/export-rules") => {
                let fmt = query_param(query, "format").unwrap_or_else(|| "claude".to_string());
                let res = AiRulesExporter::export(&vault, &fmt)?;
                Ok(serde_json::to_value(res)?)
            }
            (&Method::Post, "/api/supersede") => {
                let payload: SupersedeRequest = read_json(req)?;
                let res = AiRulesExporter::supersede(&vault, payload)?;
                Ok(serde_json::to_value(res)?)
            }
            _ => anyhow::bail!("Not found: {} {}", method, path),
        }
    }

    pub fn execute_search(
        vault: &Vault,
        query: &str,
    ) -> anyhow::Result<ml_search::SearchResponse> {
        let q = query_param(query, "q").unwrap_or_default();
        let module = query_param(query, "module");
        let use_embeddings = query_param(query, "embeddings").map(|v| v != "false" && v != "0");
        let use_wiki_prior = query_param(query, "wiki_prior").map(|v| v != "false" && v != "0");
        SearchEngine::search_vault(
            vault,
            &q,
            module.as_deref(),
            20,
            220,
            use_embeddings,
            use_wiki_prior,
        )
    }

    fn serve_static(&self, req_path: &str) -> Response<std::io::Cursor<Vec<u8>>> {
        let clean = req_path.trim_start_matches('/');
        let target_key = if clean.is_empty() { "index.html" } else { clean };

        // 1. Prefer external static_dir if explicitly provided
        if let Some(ref root) = self.static_dir {
            let candidate = root.join(target_key);
            let file_path = if candidate.is_file() {
                candidate
            } else {
                root.join("index.html")
            };
            if let Ok(bytes) = std::fs::read(&file_path) {
                let content_type = mime_for(&file_path);
                let mut resp = Response::from_data(bytes);
                if let Ok(h) = Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes()) {
                    resp.add_header(h);
                }
                return resp;
            }
        }

        // 2. Fall back to the UI embedded directly inside MemoryLink.exe!
        let embedded = EMBEDDED_UI
            .iter()
            .find(|(k, _)| *k == target_key)
            .or_else(|| EMBEDDED_UI.iter().find(|(k, _)| *k == "index.html"));

        if let Some((path_key, bytes)) = embedded {
            let content_type = mime_for(Path::new(path_key));
            let mut resp = Response::from_data(bytes.to_vec());
            if let Ok(h) = Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes()) {
                resp.add_header(h);
            }
            return resp;
        }

        json_response(
            200,
            &json!({
                "service": "MemoryLink Studio",
                "hint": "UI assets not embedded yet. Build apps/studio first."
            }),
        )
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(req: &mut Request) -> anyhow::Result<T> {
    let mut buf = String::new();
    req.as_reader().read_to_string(&mut buf)?;
    Ok(serde_json::from_str(&buf)?)
}

fn json_response(code: u16, val: &Value) -> Response<std::io::Cursor<Vec<u8>>> {
    let bytes = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::from_data(bytes).with_status_code(StatusCode(code));
    if let Ok(h) = Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..])
    {
        resp.add_header(h);
    }
    resp
}

fn with_cors<R: std::io::Read>(mut resp: Response<R>) -> Response<R> {
    if let Ok(h) = Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]) {
        resp.add_header(h);
    }
    if let Ok(h) = Header::from_bytes(
        &b"Access-Control-Allow-Methods"[..],
        &b"GET, POST, OPTIONS"[..],
    ) {
        resp.add_header(h);
    }
    if let Ok(h) = Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"Content-Type"[..]) {
        resp.add_header(h);
    }
    resp
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(url_decode(v));
            }
        }
    }
    None
}

fn url_decode(s: &str) -> String {
    let mut out: Vec<u8> = Vec::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_decode_handles_utf8_em_dash_and_cjk() {
        let encoded = "04_Memories%2FIan%20Tsai%20%E2%80%94%20%E5%80%8B%E4%BA%BA.md";
        assert_eq!(url_decode(encoded), "04_Memories/Ian Tsai — 個人.md");
    }

    fn http_request(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> anyhow::Result<(u16, String)> {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        let mut stream = TcpStream::connect(addr)?;
        if let Some(b) = body {
            write!(
                stream,
                "{} {} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                method,
                path,
                b.len(),
                b
            )?;
        } else {
            write!(
                stream,
                "{} {} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                method, path
            )?;
        }
        stream.flush()?;
        let mut raw_resp = String::new();
        stream.read_to_string(&mut raw_resp)?;
        let status = raw_resp
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        let resp_body = raw_resp
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or(raw_resp);
        Ok((status, resp_body))
    }

    #[test]
    fn privacy_gate_and_model_integrity_over_real_studio_server_clean_shutdown() -> anyhow::Result<()> {
        let base = std::env::temp_dir().join(format!(
            "memorylink_http_suite_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let tmp = base.join("good_vault");
        let missing_vault_dir = base.join("missing_model_vault");
        let tampered_vault_dir = base.join("tampered_model_vault");
        let tampered_snap = base.join("tampered_snap");

        let pinned_dir = std::env::var("MEMORYLINK_ONNX_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                std::env::temp_dir()
                    .join("memorylink_onnx_test_models")
                    .join("models--Xenova--all-MiniLM-L6-v2")
                    .join("snapshots")
                    .join("751bff37182d3f1213fa05d7196b954e230abad9")
            });
        assert!(
            pinned_dir.join("onnx").join("model_quantized.onnx").is_file(),
            "Mandatory embeddings-on HTTP test requires pinned ONNX snapshot; run `cargo run -p ml-cli -- fetch-model`"
        );

        // 1. Setup good vault with clean note, secret note, and 00_Wiki_Raw note
        let mut vault = Vault::init(&tmp, "HTTP Privacy", VaultScope::Personal, AutonomyMode::Autopilot)?;
        vault.config.rag.offline = true;
        vault.config.rag.model_path = Some(pinned_dir.to_string_lossy().to_string());
        vault.config.save(&tmp.join(".memorylink").join("config.toml"))?;
        std::fs::write(tmp.join("03_Knowledges").join("Allowed Note.md"), "# Allowed\nzephyrsrvprobe safe note.")?;
        std::fs::write(
            tmp.join("03_Knowledges").join("Canary Note.md"),
            "# Canary\nzephyrcanaryprobe runbook.\n\
             Password: CANARY_HTTP_PASS_5512\n\
             IBAN: DE89370400440532013000\n\
             secret: CANARY_HTTP_YAML_1122\n\
             {\"user\":\"bob\",\"password\":\"CANARY_HTTP_JSON_3344\"}\n\
             | **Password** | CANARY_HTTP_TABLE_5566 |\n\
             password:\n\
               CANARY_HTTP_NEXTLINE_7788\n\
             password:\n\
               # rotated monthly\n\
               CANARY_R6_HTTP_COMMENT_1111\n\
             Ｐａｓｓｗｏｒｄ：CANARY_HTTP_FW_9900\n\
             cGFzc3dvcmQ9Q0FOQVJZX0hUVFBfQjY0\n\
             cGFzc3dvcmQ9Pz8-YT8_\n\
             <!-- password: CANARY_R6_HTTP_HTML_3333 -->\n",
        )?;
        std::fs::write(
            tmp.join("03_Knowledges").join("Canary AWS.md"),
            "# Canary AWS\nzephyrcanaryprobe keys AKIAIOSFODNN7EXAMPL17 AKIAIOSFODNN7EXAMPLE12345 ASIAIOSFODNN7EXAMPLE12345\n",
        )?;
        std::fs::write(tmp.join("03_Knowledges").join("Leaked Token.md"), "# Leaked\nzephyrsrvprobe sk-proj-abcdefghijklmnopqrstuvwxyz123456")?;
        std::fs::write(tmp.join("00_Wiki_Raw").join("Raw Dump.md"), "# Raw\nzephyrsrvprobe excluded raw note.")?;

        // 2. Setup offline missing-model vault
        let mut mv = Vault::init(&missing_vault_dir, "Missing Model", VaultScope::Personal, AutonomyMode::Autopilot)?;
        mv.config.rag.offline = true;
        mv.config.rag.model_path = Some(base.join("does_not_exist").to_string_lossy().to_string());
        mv.config.save(&missing_vault_dir.join(".memorylink").join("config.toml"))?;
        std::fs::write(missing_vault_dir.join("03_Knowledges").join("Doc.md"), "# Doc\nzephyrsrvprobe fallback ok.")?;

        // 3. Setup tampered-model vault (1 byte flipped in tokenizer_config.json)
        std::fs::create_dir_all(tampered_snap.join("onnx"))?;
        for rel in [
            "onnx/model_quantized.onnx",
            "tokenizer.json",
            "config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ] {
            std::fs::copy(pinned_dir.join(rel), tampered_snap.join(rel))?;
        }
        let tc = tampered_snap.join("tokenizer_config.json");
        let mut tc_bytes = std::fs::read(&tc)?;
        tc_bytes[0] ^= 0xFF;
        std::fs::write(&tc, &tc_bytes)?;

        let mut tv = Vault::init(&tampered_vault_dir, "Tampered Model", VaultScope::Personal, AutonomyMode::Autopilot)?;
        tv.config.rag.offline = true;
        tv.config.rag.model_path = Some(tampered_snap.to_string_lossy().to_string());
        tv.config.save(&tampered_vault_dir.join(".memorylink").join("config.toml"))?;
        std::fs::write(tampered_vault_dir.join("03_Knowledges").join("Doc.md"), "# Doc\nzephyrsrvprobe fallback ok.")?;

        // Bind atomically on port 0 (zero port-binding race) with clean shutdown handle
        let (addr, shutdown, handle) = StudioServer::new(tmp.clone(), None, 0).start_with_shutdown()?;

        // A) Good vault: embeddings=false and embeddings=true
        for query_str in [
            "/api/search?q=zephyrsrvprobe&embeddings=false",
            "/api/search?q=zephyrsrvprobe&embeddings=true",
        ] {
            let (status, body) = http_request(addr, "GET", query_str, None)?;
            assert_eq!(status, 200, "unexpected HTTP status for {}: {}", query_str, body);
            assert!(body.contains("03_Knowledges/Allowed Note.md"));
            assert!(!body.contains("Leaked Token.md"));
            assert!(!body.contains("Raw Dump.md"));
            assert!(!body.contains("sk-proj-"));
            let parsed: ml_search::SearchResponse = serde_json::from_str(&body)?;
            if query_str.contains("embeddings=true") {
                assert_eq!(parsed.retrieval_mode, "hybrid");
            }
            let pkt = SearchEngine::packet_from_response(parsed, 1000);
            assert_eq!(pkt.citations, vec!["03_Knowledges/Allowed Note.md"]);
            assert!(!pkt.formatted_context.contains("Leaked Token.md"));
        }
        let cache_raw = std::fs::read_to_string(tmp.join(".memorylink").join("embeddings").join("index.json"))?;
        assert!(cache_raw.contains("03_Knowledges/Allowed Note.md"));
        assert!(!cache_raw.contains("Leaked Token.md"));
        assert!(!cache_raw.contains("Raw Dump.md"));
        assert!(!cache_raw.contains("CANARY_HTTP_PASS_5512"));
        assert!(!cache_raw.contains("DE89370400440532013000"));

        // A2) Canary redaction across HTTP /api/search, /api/note, and /api/notes (all 7 r5 leak formats)
        let http_canaries = [
            "CANARY_HTTP_PASS_5512",
            "DE89370400440532013000",
            "CANARY_HTTP_YAML_1122",
            "CANARY_HTTP_JSON_3344",
            "CANARY_HTTP_TABLE_5566",
            "AKIAIOSFODNN7EXAMPL17",
            "AKIAIOSFODNN7EXAMPLE12345",
            "ASIAIOSFODNN7EXAMPLE12345",
            "CANARY_HTTP_NEXTLINE_7788",
            "CANARY_R6_HTTP_COMMENT_1111",
            "CANARY_HTTP_FW_9900",
            "cGFzc3dvcmQ9Q0FOQVJZX0hUVFBfQjY0",
            "cGFzc3dvcmQ9Pz8-YT8_",
            "CANARY_R6_HTTP_HTML_3333",
        ];
        for ep in [
            "/api/search?q=zephyrcanaryprobe&embeddings=true",
            "/api/note?path=03_Knowledges%2FCanary%20Note.md",
            "/api/note?path=03_Knowledges%2FCanary%20AWS.md",
            "/api/notes",
        ] {
            let (st_c, body_c) = http_request(addr, "GET", ep, None)?;
            assert_eq!(st_c, 200, "unexpected status for {}: {}", ep, body_c);
            for canary in http_canaries {
                assert!(!body_c.contains(canary), "{} leaked canary '{}': {}", ep, canary, body_c);
            }
            assert!(body_c.contains("[REDACTED:"), "{} missing [REDACTED: placeholder: {}", ep, body_c);
        }

        // B) Missing-model vault: embeddings=false -> 200; embeddings=true -> 400 with sanitized error code
        let switch_missing = serde_json::json!({ "path": missing_vault_dir.to_string_lossy() }).to_string();
        let (st, _) = http_request(addr, "POST", "/api/vaults/switch", Some(&switch_missing))?;
        assert_eq!(st, 200);
        let (st_bm25, body_bm25) = http_request(addr, "GET", "/api/search?q=zephyrsrvprobe&embeddings=false", None)?;
        assert_eq!(st_bm25, 200);
        assert!(body_bm25.contains("03_Knowledges/Doc.md"));
        let (st_emb, body_emb) = http_request(addr, "GET", "/api/search?q=zephyrsrvprobe&embeddings=true", None)?;
        assert_eq!(st_emb, 400);
        assert!(body_emb.contains("MODEL_OFFLINE_MISSING"), "got: {}", body_emb);
        assert!(!body_emb.contains(":\\") && !body_emb.contains("does_not_exist"), "leaked path: {}", body_emb);

        // C) Tampered-model vault: embeddings=false -> 200; embeddings=true -> 400 with sanitized error code
        let switch_tampered = serde_json::json!({ "path": tampered_vault_dir.to_string_lossy() }).to_string();
        let (st2, _) = http_request(addr, "POST", "/api/vaults/switch", Some(&switch_tampered))?;
        assert_eq!(st2, 200);
        let (st_t_bm25, body_t_bm25) = http_request(addr, "GET", "/api/search?q=zephyrsrvprobe&embeddings=false", None)?;
        assert_eq!(st_t_bm25, 200);
        assert!(body_t_bm25.contains("03_Knowledges/Doc.md"));
        let (st_t_emb, body_t_emb) = http_request(addr, "GET", "/api/search?q=zephyrsrvprobe&embeddings=true", None)?;
        assert_eq!(st_t_emb, 400);
        assert!(body_t_emb.contains("MODEL_INTEGRITY_ERROR"), "got: {}", body_t_emb);
        assert!(!body_t_emb.contains(":\\") && !body_t_emb.contains("tampered_snap"), "leaked path: {}", body_t_emb);

        // Cleanly shut down server thread and join
        shutdown.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().expect("server thread panicked")?;

        let _ = std::fs::remove_dir_all(&base);
        Ok(())
    }
}

fn decode_base64(input: &str) -> anyhow::Result<Vec<u8>> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut val = 0u32;
    let mut bits = 0i32;
    for b in clean {
        if b == b'=' {
            break;
        }
        let d = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => anyhow::bail!("Invalid base64 character"),
        };
        val = (val << 6) | (d as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((val >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

fn mime_for(path: &Path) -> &'static str {
    match path.extension().and_then(|s| s.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "json" => "application/json",
        "png" => "image/png",
        _ => "application/octet-stream",
    }
}
