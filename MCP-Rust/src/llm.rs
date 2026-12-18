//! OpenAI-compatible chat client with retry/backoff.

use serde_json::{json, Value};
use std::time::Duration;

/// Minimal OpenAI-compatible configuration container.
#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    /// Maximum generated tokens requested from the provider.
    pub max_tokens: u64,
    pub temperature: f64,
    /// Global timeout for an individual HTTP attempt, in seconds.
    pub timeout_seconds: u64,
    /// Estimated input-token budget used by fingerprint synthesis and merging.
    pub max_prompt_tokens: u64,
    /// Additional transport attempts after the initial request.
    pub max_retries: u32,
    pub backoff_base_seconds: f64,
    pub backoff_max_seconds: f64,
    pub extra_headers: Vec<(String, String)>,
    /// Resolved operator-owned model roster, including per-provider connection settings.
    pub providers: Vec<LlmConfig>,
    /// Optional provider-specific thinking flag; omitted from requests when unset.
    pub think: Option<bool>,
    /// Optional reasoning effort level (e.g., "low", "medium", "high", "xhigh"); sent when thinking is enabled.
    pub reasoning_effort: Option<String>,
 /// Optional structured output constraint for the current request.
 pub response_format: Option<Value>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            base_url: "http://localhost:4045/v1".to_string(),
            model: "gpt-4o-mini".to_string(),
            max_tokens: 6000,
            temperature: 0.2,
            timeout_seconds: 300,
            max_prompt_tokens: 6000,
            max_retries: 6,
            backoff_base_seconds: 2.0,
            backoff_max_seconds: 20.0,
            extra_headers: Vec::new(),
            providers: Vec::new(),
            think: None,
            reasoning_effort: None,
 response_format: None,
        }
    }
}
impl LlmConfig {
    /// Load configuration from a JSON file (same shape as `config.llm.json`).
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read config {}: {e}", path.display()))?;
        let mut config = Self::parse(&raw)
            .map_err(|e| format!("invalid config JSON {}: {e}", path.display()))?;
        let data: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if let Some(file) = data.get("roster_file").and_then(Value::as_str) {
            let roster_path = path
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join(file);
            config.providers = config.load_roster(&roster_path)?;
        }
        Ok(config)
    }

    /// Parse configuration from a JSON string (same shape as `config.llm.json`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let data: Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid config JSON: {e}"))?;
        let mut cfg = LlmConfig::default();
        cfg.think = match data.get("think") {
            Some(Value::Bool(flag)) => Some(*flag),
            Some(Value::String(flag)) => match flag.trim().to_ascii_lowercase().as_str() {
                "true" => Some(true),
                "false" => Some(false),
                _ => None,
            },
            _ => None,
        };
        cfg.reasoning_effort = data
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        if let Some(v) = data.get("api_key").and_then(Value::as_str) {
            cfg.api_key = v.to_string();
        }
        if let Some(v) = data.get("base_url").and_then(Value::as_str) {
            cfg.base_url = v.trim_end_matches('/').to_string();
        }
        if let Some(v) = data.get("model").and_then(Value::as_str) {
            cfg.model = v.to_string();
        }
        if let Some(v) = data.get("max_tokens").and_then(Value::as_u64) {
            cfg.max_tokens = v;
            cfg.max_prompt_tokens = v;
        }
        if let Some(v) = data.get("max_prompt_tokens").and_then(Value::as_u64) {
            cfg.max_prompt_tokens = v;
        }
        if let Some(v) = data.get("temperature").and_then(Value::as_f64) {
            cfg.temperature = v;
        }
        if let Some(v) = data.get("timeout_seconds").and_then(Value::as_u64) {
            cfg.timeout_seconds = v;
        }
        if let Some(v) = data.get("max_retries").and_then(Value::as_u64) {
            cfg.max_retries = u32::try_from(v).map_err(|_| "max_retries exceeds u32 range")?;
        }
        if let Some(v) = data.get("backoff_base_seconds").and_then(Value::as_f64) {
            cfg.backoff_base_seconds = v;
        }
        if let Some(v) = data.get("backoff_max_seconds").and_then(Value::as_f64) {
            cfg.backoff_max_seconds = v;
        }
        if let Some(map) = data.get("extra_headers").and_then(Value::as_object) {
            for (k, v) in map {
                if let Some(s) = v.as_str() {
                    cfg.extra_headers.push((k.clone(), s.to_string()));
                }
            }
        }
        Ok(cfg)
    }

    /// Embedded default configuration: a copy of the Python `config.llm.json`
    /// with the API key left blank, compiled into the binary.
    pub fn embedded_default() -> Self {
        Self::parse(crate::resources::LLM_CONFIG_JSON)
            .expect("embedded resources/config.llm.json is valid JSON")
    }

    /// Temperature scaled by a perplexity-profile multiplier, clamped to sane bounds.
    pub fn scaled_temperature(&self, multiplier: f64) -> f64 {
        (self.temperature * multiplier).clamp(0.0, 2.0)
    }

    /// Resolve a caller-supplied model roster against the server configuration.
    /// Only model identifiers are accepted from MCP callers; endpoint credentials
    /// remain under the server operator's control.
    pub fn model_roster(&self, models: &[String]) -> Result<Vec<Self>, String> {
        if models.is_empty() {
            if !self.providers.is_empty() {
                return Ok(self.providers.clone());
            }
            return Ok(vec![self.clone()]);
        }
        models
            .iter()
            .map(|model| {
                if model.trim().is_empty() {
                    return Err("roster model must not be empty".into());
                }
                if let Some(provider) = self.providers.iter().find(|p| p.model == *model) {
                    return Ok(provider.clone());
                }
                if self.model == *model {
                    return Ok(self.clone());
                }
                Err(format!("model is not in the configured roster: {model}"))
            })
            .collect()
    }

    /// Operator-owned roster; never accept endpoint credentials through MCP arguments.
    pub fn load_roster(&self, path: &std::path::Path) -> Result<Vec<Self>, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read roster {}: {e}", path.display()))?;
        let value: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let entries = value
            .as_array()
            .or_else(|| value.get("roster").and_then(Value::as_array))
            .ok_or("roster must be an array")?;
        let mut result = Vec::new();
        // Begin with inherited connection settings, then overlay each roster entry.
        for entry in entries {
            let mut data = json!({"api_key":self.api_key,"base_url":self.base_url,"model":self.model,"max_tokens":self.max_tokens,"max_prompt_tokens":self.max_prompt_tokens,"temperature":self.temperature,"timeout_seconds":self.timeout_seconds,"max_retries":self.max_retries,"backoff_base_seconds":self.backoff_base_seconds,"backoff_max_seconds":self.backoff_max_seconds,"think":self.think,"reasoning_effort":self.reasoning_effort,"extra_headers":self.extra_headers.iter().cloned().collect::<std::collections::BTreeMap<_,_>>()});
            if let Some(model) = entry.as_str() {
                data["model"] = json!(model);
            } else if let Some(overrides) = entry.as_object() {
                for (key, value) in overrides {
                    if key == "extra_headers" {
                        if let Some(headers) = value.as_object() {
                            for (name, header) in headers {
                                data[key][name] = header.clone();
                            }
                        }
                    } else {
                        // Blank or null overrides keep the inherited default behaviour.
                        let blank = value.is_null()
                            || value.as_str().map(|s| s.trim().is_empty()).unwrap_or(false);
                        if matches!(key.as_str(), "think" | "reasoning_effort") && blank {
                            continue;
                        }
                        data[key] = value.clone();
                    }
                }
            } else {
                continue;
            }
            for key in [
                "max_tokens",
                "max_prompt_tokens",
                "timeout_seconds",
                "max_retries",
            ] {
                if data[key].as_u64().is_none() {
                    return Err(format!("invalid roster numeric field: {key}"));
                }
            }
            for key in ["temperature", "backoff_base_seconds", "backoff_max_seconds"] {
                if data[key].as_f64().is_none() {
                    return Err(format!("invalid roster numeric field: {key}"));
                }
            }
            let think_valid = match data.get("think") {
                None | Some(Value::Null) | Some(Value::Bool(_)) => true,
                Some(Value::String(s)) => {
                    let trimmed = s.trim().to_ascii_lowercase();
                    trimmed.is_empty() || trimmed == "true" || trimmed == "false"
                }
                _ => false,
            };
            if !think_valid {
                return Err("invalid roster field: think (expected a boolean)".into());
            }
            let effort_valid = match data.get("reasoning_effort") {
                None | Some(Value::Null) | Some(Value::String(_)) => true,
                _ => false,
            };
            if !effort_valid {
                return Err("invalid roster field: reasoning_effort (expected a string)".into());
            }
            let config = Self::parse(&data.to_string())?;
            if config.model.trim().is_empty() {
                return Err("empty roster model".into());
            }
            validate_config(&config)?;
            result.push(config);
        }
        if result.is_empty() {
            return Err("roster contains no valid entries".into());
        }
        Ok(result)
    }
}

/// A single chat message.
#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"role": self.role, "content": self.content})
    }
}

/// Successful completion: content plus optional usage payload.
#[derive(Debug, Clone)]
pub struct Completion {
    pub content: String,
    pub usage: Option<Value>,
    pub model: Option<String>,
}

/// Bound diagnostic response excerpts by Unicode characters rather than byte offsets.
fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    s.chars().take(max).collect()
}
/// Cached `ureq` agents keyed by timeout, so repeated calls reuse connections.
static AGENT_CACHE: once_cell::sync::Lazy<
    std::sync::Mutex<std::collections::BTreeMap<u64, ureq::Agent>>,
> = once_cell::sync::Lazy::new(|| std::sync::Mutex::new(std::collections::BTreeMap::new()));

/// Return the cached transport agent for `timeout_seconds`, building it on first use.
fn agent_for(timeout_seconds: u64) -> ureq::Agent {
    let mut cache = AGENT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.entry(timeout_seconds).or_insert_with(|| {
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(timeout_seconds)))
            .http_status_as_error(false)
            .build()
            .into()
    }).clone()
}

/// Validate configuration invariants at startup rather than at first request.
pub fn validate_config(cfg: &LlmConfig) -> Result<(), String> {
    if cfg.max_tokens == 0 {
        return Err("max_tokens must be greater than zero".into());
    }
    if cfg.max_prompt_tokens == 0 {
        return Err("max_prompt_tokens must be greater than zero".into());
    }
    // Input prompt budget and generated-token budget are independent limits.
    if cfg.timeout_seconds == 0 {
        return Err("timeout_seconds must be greater than zero".into());
    }
    if !(0.0..=2.0).contains(&cfg.temperature) {
        return Err("temperature must be within [0, 2]".into());
    }
    if !cfg.backoff_base_seconds.is_finite() || !cfg.backoff_max_seconds.is_finite()
        || cfg.backoff_base_seconds < 0.0 || cfg.backoff_max_seconds < cfg.backoff_base_seconds {
        return Err("backoff bounds are inconsistent".into());
    }
    if cfg.base_url.trim().is_empty() {
        return Err("base_url must not be empty".into());
    }
    if cfg.max_retries > 100 {
        return Err("max_retries must not exceed 100".into());
    }
    for provider in &cfg.providers {
        validate_config(provider)?;
    }
    Ok(())
}

/// Maximum extra provider attempts shared across one logical fingerprint or rewrite run.
/// Initial requests remain available for every chunk; retries consume this budget.
#[derive(Debug)]
pub struct RetryBudget {
    remaining: u32,
}

impl RetryBudget {
    pub fn new(remaining: u32) -> Self { Self { remaining } }
    pub fn take(&mut self) -> bool {
        if self.remaining == 0 { return false; }
        self.remaining -= 1;
        true
    }
}

/// POST to an OpenAI-compatible `/chat/completions` endpoint with retries.
pub fn chat_completions(
    cfg: &LlmConfig,
    messages: &[Message],
    temperature: Option<f64>,
) -> Result<Completion, String> {
    let mut budget = RetryBudget::new(cfg.max_retries);
    chat_completions_budgeted(cfg, messages, temperature, &mut budget)
}

/// Execute a completion while charging transport retries to a shared budget.
pub fn chat_completions_budgeted(
    cfg: &LlmConfig,
    messages: &[Message],
    temperature: Option<f64>,
    budget: &mut RetryBudget,
) -> Result<Completion, String> {
    validate_config(cfg)?;
    let estimated_tokens = crate::text::estimate_tokens_for_messages(messages.iter().map(|m| m.content.as_str()));
    if estimated_tokens as u64 > cfg.max_prompt_tokens {
        return Err(format!("LLM prompt exceeds max_prompt_tokens: estimated {estimated_tokens}, limit {}", cfg.max_prompt_tokens));
    }
    let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let mut payload = json!({
        "model": cfg.model,
        "messages": messages.iter().map(|m| m.to_json()).collect::<Vec<_>>(),
        "max_tokens": cfg.max_tokens,
        "temperature": temperature.unwrap_or(cfg.temperature),
    });
    if let Some(think) = cfg.think {
        payload["think"] = json!(think);
        if let Some(ref effort) = cfg.reasoning_effort {
            payload["reasoning_effort"] = json!(effort);
        } else if cfg.base_url.contains(":11434/") {
            // Ollama's OpenAI-compatible interface uses reasoning_effort.
            payload["reasoning_effort"] = json!(if think { "high" } else { "none" });
        }
    }
 if let Some(format) = &cfg.response_format {
 payload["response_format"] = format.clone();
 }
    // Build the transport agent once per process and reuse it: rebuilding it per
    // call discards the connection pool and pays TLS setup on every chunk.
    // Each configured timeout has its own pool. The cache lock is released
    // before performing network I/O.
    let agent = agent_for(cfg.timeout_seconds);

    let mut last_err = String::from("no attempts made");
    let mut attempts_made = 0u32;
    for attempt in 0..=cfg.max_retries {
        attempts_made += 1;
        eprintln!("[MCP provider] Request attempt {}: model {}; estimated prompt {}/{} tokens; output limit {} tokens", attempts_made, cfg.model, estimated_tokens, cfg.max_prompt_tokens, cfg.max_tokens);
        let mut req = agent
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Authorization", &format!("Bearer {}", cfg.api_key));
        for (k, v) in &cfg.extra_headers {
            req = req.header(k.as_str(), v.as_str());
        }
        match req.send_json(&payload) {
            Ok(mut resp) => {
                let status = resp.status().as_u16();
                eprintln!("[MCP provider] HTTP response: {}", status);
                let body = resp
                    .body_mut()
                    .read_to_string()
                    .unwrap_or_else(|e| format!("read error: {e}"));
                // Retry rate limits and server failures; other HTTP errors are terminal.
                if status == 429 || (500..=599).contains(&status) {
                    last_err = format!("LLM call failed ({status}): {}", truncate(&body, 500));
                } else if status >= 400 {
                    return Err(format!(
                        "LLM call failed ({status}): {}",
                        truncate(&body, 1000)
                    ));
                } else {
                    // A truncated or garbled 2xx body is often transient, so treat a
                    // JSON decode failure or unexpected shape as retryable rather than
                    // terminal. Only a well-formed completion returns early.
                    match serde_json::from_str::<Value>(&body) {
                        Ok(data) => {
                            match data
                                .get("choices")
                                .and_then(|c| c.get(0))
                                .and_then(|c| c.get("message"))
                                .and_then(|m| m.get("content"))
                                .and_then(Value::as_str)
                            {
                                Some(content) => {
                                    return Ok(Completion {
                                        content: content.to_string(),
                                        usage: data.get("usage").cloned(),
                                        model: data.get("model").and_then(Value::as_str).map(str::to_owned),
                                    });
                                }
                                None => {
                                    last_err = format!(
                                        "unexpected LLM response shape (status {status}): {}",
                                        truncate(&body, 500)
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            last_err = format!(
                                "invalid LLM JSON response (status {status}): {e}: {}",
                                truncate(&body, 500)
                            );
                        }
                    }
                }
            }
            Err(e) => last_err = format!("LLM transport error: {e}"),
        }
        // Cap exponential backoff before adding jitter to stagger repeated requests.
        if attempt < cfg.max_retries {
            if !budget.take() { break; }
            let backoff =
                (cfg.backoff_base_seconds * 2f64.powi(attempt as i32)).min(cfg.backoff_max_seconds);
            let jitter = rand::random::<f64>() * backoff * 0.2;
            eprintln!("[MCP provider] Retrying after {:.1}s backoff (attempt {})", backoff + jitter, attempts_made + 1);
            std::thread::sleep(Duration::from_millis(((backoff + jitter) * 1000.0) as u64));
        }
    }
    Err(format!(
        "LLM call failed after {} attempts: {last_err}",
        attempts_made
    ))
}

#[cfg(test)]
mod robustness_tests {
    use super::*;

    #[test]
    fn retries_garbled_2xx_response() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let server = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            for body in ["invalid JSON".to_string(), json!({"choices":[{"message":{"content":"OK"}}]}).to_string()] {
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(std::time::Instant::now() < deadline, "mock request timed out");
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) => panic!("mock accept failed: {e}"),
                    }
                };
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    assert!(reader.read_line(&mut line).unwrap() > 0);
                    if line.trim().is_empty() { break; }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                reader.read_exact(&mut vec![0u8; length]).unwrap();
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
            }
        });
        let cfg = LlmConfig {
            base_url: format!("http://{address}"),
            max_retries: 1,
            timeout_seconds: 5,
            backoff_base_seconds: 0.0,
            backoff_max_seconds: 0.0,
            ..Default::default()
        };
        let mut budget = RetryBudget::new(1);
        let result = chat_completions_budgeted(&cfg, &[Message::user("test")], None, &mut budget).unwrap();
        server.join().unwrap();
        assert_eq!(result.content, "OK");
        assert!(!budget.take());
    }

    #[test]
    fn shared_retry_budget_cannot_be_exceeded() {
        let mut budget = RetryBudget::new(2);
        assert!(budget.take());
        assert!(budget.take());
        assert!(!budget.take());
        assert!(!budget.take());
    }

    #[test]
    fn input_and_output_token_limits_are_independent() {
        let config = LlmConfig { max_tokens: 6000, max_prompt_tokens: 4000, ..Default::default() };
        assert!(validate_config(&config).is_ok());
        let invalid = LlmConfig { max_prompt_tokens: 0, ..config };
        assert!(validate_config(&invalid).is_err());
    }
}

/// Parse model output into JSON, tolerating code fences and surrounding prose.
///
/// Attempt order matches the Python strategy: strict parse first, then a fenced
/// block, then the outermost `{...}` span.
pub fn parse_json_lenient(content: &str) -> Option<Value> {
    let trimmed = content.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return Some(value);
    }

    if let Some(start) = trimmed.find("```") {
        let after = &trimmed[start + 3..];
        let after = after.strip_prefix("json").unwrap_or(after);
        if let Some(end) = after.find("```") {
            if let Ok(value) = serde_json::from_str::<Value>(after[..end].trim()) {
                return Some(value);
            }
        }
    }

    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str::<Value>(&trimmed[start..=end]).ok()
}
