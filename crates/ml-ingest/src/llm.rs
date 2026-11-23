use ml_core::{LlmConfig, ModuleDefinition};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmEnrichment {
    pub suggested_module: Option<String>,
    pub summary: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Pluggable LLM enricher supporting OpenAI-compatible endpoints (OpenAI, Ollama, LM Studio,
/// OpenRouter, Gemini OpenAI-compat). Never blocks offline operation: returns `None` cleanly
/// if provider is `"none"`, API key is unset, or network is unavailable.
pub struct LlmEnricher;

impl LlmEnricher {
    pub fn enrich(
        cfg: &LlmConfig,
        modules: &[ModuleDefinition],
        title: &str,
        body: &str,
    ) -> Option<LlmEnrichment> {
        let provider = cfg.provider.trim().to_lowercase();
        if provider.is_empty() || provider == "none" {
            return None;
        }

        let api_key = std::env::var(&cfg.api_key_env).ok();
        if provider != "ollama" && api_key.as_deref().unwrap_or("").is_empty() {
            return None;
        }

        let module_list: Vec<String> = modules
            .iter()
            .filter(|m| m.enabled)
            .map(|m| format!("{}: {}", m.id, m.description))
            .collect();

        let prompt = format!(
            "Classify this note into one of these MemoryLink modules: [{}].\n\
             Return ONLY valid JSON with keys: suggested_module (string id), summary (1-2 sentence string), tags (array of 2-5 short lowercase strings).\n\
             Title: {}\n\
             Content:\n{}",
            module_list.join(" | "),
            title,
            body.chars().take(2400).collect::<String>()
        );

        let payload = json!({
            "model": cfg.model,
            "temperature": 0.1,
            "messages": [
                { "role": "system", "content": "You are a precise knowledge organizer. Reply with raw JSON only." },
                { "role": "user", "content": prompt }
            ]
        });

        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(12))
            .build();
        let mut req = agent
            .post(&cfg.endpoint)
            .set("Content-Type", "application/json");
        if let Some(key) = api_key {
            if !key.is_empty() {
                req = req.set("Authorization", &format!("Bearer {}", key));
            }
        }

        let resp: Value = req.send_json(payload).ok()?.into_json().ok()?;
        let content = resp
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())?;

        let cleaned = content
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();

        serde_json::from_str::<LlmEnrichment>(cleaned).ok()
    }
}
