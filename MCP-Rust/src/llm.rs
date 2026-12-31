//! Model client with retry/backoff: OpenAI-compatible HTTP, or the operator's
//! Claude Code sign-in through [`crate::claude_code`].

use crate::control::RunControl;
use crate::settings;
use serde_json::{json, Value};
use std::time::Duration;

/// Prefix of the error raised locally when a prompt does not fit its budget.
pub const PROMPT_TOO_LARGE: &str = "LLM prompt exceeds max_prompt_tokens";
/// Prefix of the error raised when generation stopped at the output limit.
pub const OUTPUT_TRUNCATED: &str = "LLM output truncated at max_tokens";

/// Statuses worth repeating: timeouts, rate limits and server failures, but not
/// 507, which says that the server has no room, such as GPU memory for the model.
fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 500..=506 | 508..=599)
}

/// True when repeating the identical request cannot succeed.
pub fn is_permanent_error(error: &str) -> bool {
    error.starts_with(PROMPT_TOO_LARGE)
        || error.starts_with(OUTPUT_TRUNCATED)
        || settings::is_setup_error(error)
        || error.starts_with(crate::claude_code::UNAVAILABLE)
        || error.starts_with(crate::claude_code::REFUSED)
        || error.starts_with(crate::local_model::UNAVAILABLE)
        || error
            .strip_prefix("LLM call failed (")
            .and_then(|rest| rest.split(')').next())
            .and_then(|status| status.parse::<u16>().ok())
            .is_some_and(|status| status >= 400 && !is_retryable_status(status))
}

/// The word that leaves a limit to the model.
const AUTO: &str = "auto";

/// How requests reach the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Provider {
    #[default]
    OpenAiCompatible,
    ClaudeCode,
}

impl Provider {
    pub fn name(self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "openai_compatible",
            Self::ClaudeCode => "claude_code",
        }
    }

    fn parse(name: &str) -> Result<Self, String> {
        [Self::OpenAiCompatible, Self::ClaudeCode]
            .into_iter()
            .find(|provider| provider.name() == name.trim().to_ascii_lowercase())
            .ok_or_else(|| format!("unknown provider {name:?}: use \"openai_compatible\" or \"claude_code\""))
    }
}

/// Model connection and request settings.
#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub provider: Provider,
    /// Name or absolute path of the `claude` executable; blank finds it.
    pub claude_command: String,
    pub api_key: String,
    pub base_url: String,
    /// How to load the model behind `base_url` on this machine when it is needed.
    pub local_server: Option<crate::local_model::LocalServer>,
    pub model: String,
    /// Maximum generated tokens requested from the provider.
    pub max_tokens: u64,
    pub temperature: f64,
    /// Global timeout for an individual HTTP attempt, in seconds.
    pub timeout_seconds: u64,
    /// Estimated input-token budget used by fingerprint synthesis and merging.
    pub max_prompt_tokens: u64,
    /// Take these two limits from the model where its server reports them (`limits.rs`).
    pub auto_prompt: bool,
    pub auto_output: bool,
    /// The model's context window, once known: prompt and answer together.
    pub context: Option<u64>,
    /// Additional transport attempts after the initial request.
    pub max_retries: u32,
    pub backoff_base_seconds: f64,
    pub backoff_max_seconds: f64,
    pub extra_headers: Vec<(String, String)>,
    /// Resolved operator-owned model roster, including per-provider connection settings.
    pub providers: Vec<LlmConfig>,
    /// Optional operator default; absent preserves roster_file's historical opt-in.
    pub roster_enabled: Option<bool>,
    /// Optional provider-specific thinking flag; omitted from requests when unset.
    pub think: Option<bool>,
    /// Optional reasoning effort level (e.g., "low", "medium", "high", "xhigh"); sent when thinking is enabled.
    pub reasoning_effort: Option<String>,
 /// Optional structured output constraint for the current request.
 pub response_format: Option<Value>,
    /// What the user still has to fill in before requests can be sent.
    pub setup_problem: Option<String>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: Provider::default(),
            claude_command: String::new(),
            api_key: String::new(),
            base_url: "http://localhost:4045/v1".to_string(),
            local_server: None,
            model: "gpt-4o-mini".to_string(),
            max_tokens: 6000,
            temperature: 0.2,
            timeout_seconds: 300,
            max_prompt_tokens: 6000,
            auto_prompt: false,
            auto_output: false,
            context: None,
            max_retries: 6,
            backoff_base_seconds: 2.0,
            backoff_max_seconds: 20.0,
            extra_headers: Vec::new(),
            providers: Vec::new(),
            roster_enabled: None,
            think: None,
            reasoning_effort: None,
 response_format: None,
            setup_problem: None,
        }
    }
}
impl LlmConfig {
    /// Load `config.llm.json`, with `config.llm.private.json` beside it on top.
    ///
    /// Settings that are not filled in are recorded instead of rejected, so that a
    /// server can still start and tell its client what is missing.
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let data = settings::read(path)?;
        let mut config = Self::checked(&data, |problems| settings::message(problems, Some(path)))
            .map_err(|e| format!("invalid config {}: {e}", path.display()))?;
        if let Some(file) = data.get("roster_file").and_then(Value::as_str) {
            let roster_path = path
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join(file);
            config.providers = config.load_roster(&roster_path)?;
        }
        Ok(config)
    }

    /// Parse settings, recording an explanation when required ones are not filled in.
    fn checked(data: &Value, explain: impl Fn(&[String]) -> String) -> Result<Self, String> {
        if !data.is_object() {
            return Err("the settings must be a JSON object".into());
        }
        let problems = settings::connection_problems(data);
        if problems.is_empty() {
            return Self::parse(&data.to_string());
        }
        let mut data = data.clone();
        if data["model"].as_str().is_none() {
            data["model"] = json!("");
        }
        let mut config = Self::parse(&data.to_string())?;
        config.setup_problem = Some(explain(&problems));
        Ok(config)
    }

    /// Fail with instructions when the user has not filled in these settings.
    pub fn require_ready(&self) -> Result<(), String> {
        self.setup_problem.clone().map_or(Ok(()), Err)
    }

    /// Like `require_ready`, for the roster as well.
    pub fn require_all_ready(&self) -> Result<(), String> {
        std::iter::once(self).chain(&self.providers).try_for_each(Self::require_ready)
    }

    /// Parse configuration from a JSON string (same shape as `config.llm.json`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let data: Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid config JSON: {e}"))?;
        let mut cfg = LlmConfig::default();
        if let Some(value) = data.get("roster_enabled") {
            cfg.roster_enabled = Some(value.as_bool().ok_or("roster_enabled must be a boolean")?);
        }
        match data.get("provider") {
            None | Some(Value::Null) => {}
            Some(Value::String(name)) if name.trim().is_empty() => {}
            Some(Value::String(name)) => cfg.provider = Provider::parse(name)?,
            Some(_) => return Err("provider must be a string".into()),
        }
        if let Some(command) = data.get("claude_command").and_then(Value::as_str) {
            cfg.claude_command = command.trim().to_string();
        }
        if cfg.provider == Provider::ClaudeCode && data.get("model").and_then(Value::as_str).is_none() {
            return Err("model is required with provider claude_code".into());
        }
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
        if cfg.provider == Provider::ClaudeCode {
            // Leftovers from the settings template or from an earlier HTTP setup.
            cfg.api_key.clear();
            cfg.base_url.clear();
        } else {
            cfg.local_server = crate::local_model::LocalServer::parse(data.get("local_server"), &cfg.base_url)?;
        }
        if let Some(v) = data.get("model").and_then(Value::as_str) {
            cfg.model = v.to_string();
        }
        let limit = |key: &str| match data.get(key) {
            Some(Value::String(word)) if word.trim().eq_ignore_ascii_case(AUTO) => Ok((None, true)),
            Some(Value::String(_)) => Err(format!("{key} must be a number or \"{AUTO}\"")),
            value => Ok((value.and_then(Value::as_u64), false)),
        };
        let (output, auto_output) = limit("max_tokens")?;
        cfg.max_tokens = output.unwrap_or(cfg.max_tokens);
        cfg.auto_output = auto_output;
        // Without a number of its own, the prompt gets what the model can take.
        let (prompt, _) = limit("max_prompt_tokens")?;
        cfg.max_prompt_tokens = prompt.unwrap_or(cfg.max_tokens);
        cfg.auto_prompt = prompt.is_none();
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

    /// Settings compiled into the binary: the builder's own, without credentials.
    pub fn embedded_default() -> Self {
        let data = serde_json::from_str(crate::resources::LLM_CONFIG_JSON)
            .expect("embedded resources/config.llm.json is valid JSON");
        Self::checked(&data, |problems| settings::message(problems, None))
            .expect("embedded resources/config.llm.json holds valid settings")
    }

    /// Temperature to record for a request: null when the provider has none.
    pub fn recorded_temperature(&self, temperature: f64) -> Value {
        match self.provider {
            Provider::ClaudeCode => Value::Null,
            Provider::OpenAiCompatible => json!(temperature),
        }
    }

    /// Temperature scaled by a perplexity-profile multiplier, clamped to sane bounds.
    pub fn scaled_temperature(&self, multiplier: f64) -> f64 {
        (self.temperature * multiplier).clamp(0.0, 2.0)
    }

    /// Loading a roster file historically enabled rotation by default.
    pub fn default_roster_enabled(&self) -> bool {
        self.roster_enabled.unwrap_or(!self.providers.is_empty())
    }

    /// Resolve the roster for one apply call without mutating server state.
    pub fn resolve_apply_roster(
        &self,
        enabled: Option<bool>,
        models: &[String],
        seed: Option<u64>,
    ) -> Result<(bool, Vec<Self>), String> {
        let explicit_selection = !models.is_empty() || seed.is_some();
        let enabled = enabled.unwrap_or(explicit_selection || self.default_roster_enabled());
        if !enabled {
            if explicit_selection {
                return Err("roster_enabled=false conflicts with roster or roster_seed".into());
            }
            let mut base = self.clone();
            base.providers.clear();
            return Ok((false, vec![base]));
        }
        if models.is_empty() && self.providers.is_empty() {
            return Err("roster is enabled but no providers are configured; configure roster_file or select an allowed model".into());
        }
        Ok((true, self.model_roster(models)?))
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
        let value = settings::read(path)?;
        let entries = value
            .as_array()
            .or_else(|| value.get("roster").and_then(Value::as_array))
            .ok_or("roster must be an array")?;
        let mut result = Vec::new();
        // Begin with inherited connection settings, then overlay each roster entry.
        for (index, entry) in entries.iter().enumerate() {
            let mut data = json!({"provider":self.provider.name(),"claude_command":self.claude_command,"api_key":self.api_key,"base_url":self.base_url,"model":self.model,"max_tokens":if self.auto_output { json!(AUTO) } else { json!(self.max_tokens) },"max_prompt_tokens":if self.auto_prompt { json!(AUTO) } else { json!(self.max_prompt_tokens) },"temperature":self.temperature,"timeout_seconds":self.timeout_seconds,"max_retries":self.max_retries,"backoff_base_seconds":self.backoff_base_seconds,"backoff_max_seconds":self.backoff_max_seconds,"think":self.think,"reasoning_effort":self.reasoning_effort,"local_server":self.local_server.as_ref().map(|server| server.to_json()),"extra_headers":self.extra_headers.iter().cloned().collect::<std::collections::BTreeMap<_,_>>()});
            if let Some(model) = entry.as_str() {
                data["model"] = json!(model);
            } else if let Some(overrides) = entry.as_object() {
                let given = |key: &str| overrides.get(key).and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty());
                if given("base_url") && !given("provider") {
                    // An entry that names its own endpoint is meant to be used over HTTP.
                    data["provider"] = json!(Provider::OpenAiCompatible.name());
                }
                if given("base_url") && overrides["base_url"] != data["base_url"] {
                    // The inherited program serves another address.
                    data["local_server"] = Value::Null;
                }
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
                        if matches!(key.as_str(), "think" | "reasoning_effort" | "provider") && blank {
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
                let automatic = key.ends_with("_tokens") && data[key] == AUTO;
                if data[key].as_u64().is_none() && !automatic {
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
            if data["model"].as_str().is_some_and(|model| model.trim().is_empty()) {
                return Err("empty roster model".into());
            }
            let config = Self::checked(&data, |problems| {
                let problems: Vec<String> =
                    problems.iter().map(|text| format!("entry {}: {text}", index + 1)).collect();
                settings::roster_message(&problems, path)
            })?;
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

/// Prefix of errors for answers that did not arrive in time.
pub const TIMED_OUT: &str = "LLM gave no complete answer within timeout_seconds";

/// Successful completion: content plus optional usage payload.
#[derive(Debug, Clone)]
pub struct Completion {
    pub content: String,
    pub usage: Option<Value>,
    pub model: Option<String>,
    /// Generation stopped at the output limit, so `content` is incomplete.
    pub truncated: bool,
}

/// Bound diagnostic response excerpts by Unicode characters rather than byte offsets.
fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    s.chars().take(max).collect()
}

/// Remove credentials and the endpoint from text that may reach a report.
///
/// Provider error bodies and transport errors can echo the request, and
/// deviations are returned to MCP clients.
fn redact(text: &str, cfg: &LlmConfig) -> String {
    // A provider usually repeats the credential without its `Bearer` scheme.
    let headers = cfg.extra_headers.iter().flat_map(|(_, value)| {
        let value = value.trim();
        [Some(value), value.split_once(' ').map(|(_, credential)| credential.trim())]
    });
    let mut out = text.to_string();
    for secret in std::iter::once(Some(cfg.api_key.trim())).chain(headers).flatten() {
        // Very short values are placeholders and would match ordinary text.
        if secret.len() >= 6 {
            out = out.replace(secret, "[redacted]");
        }
    }
    let base = cfg.base_url.trim_end_matches('/');
    out = out.replace(base, "[endpoint]");
    let host = base.split_once("://").map_or(base, |(_, rest)| rest);
    let host = host.split('/').next().unwrap_or(host);
    if host.len() >= 6 {
        out = out.replace(host, "[endpoint]");
    }
    out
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

/// Add the operator's headers to a request.
fn with_credentials<B>(mut request: ureq::RequestBuilder<B>, cfg: &LlmConfig) -> ureq::RequestBuilder<B> {
    // An operator-supplied Authorization header replaces the bearer token, and
    // servers without authentication receive no empty credential.
    if !cfg.api_key.trim().is_empty() && !cfg.extra_headers.iter().any(|(name, _)| name.eq_ignore_ascii_case("authorization")) {
        request = request.header("Authorization", &format!("Bearer {}", cfg.api_key));
    }
    for (name, value) in &cfg.extra_headers {
        request = request.header(name.as_str(), value.as_str());
    }
    request
}

/// Ask the provider's server for a JSON document; any failure means that it has none.
pub fn get_json(cfg: &LlmConfig, url: &str) -> Option<Value> {
    let mut response = with_credentials(agent_for(10).get(url), cfg).call().ok()?;
    if response.status().as_u16() != 200 {
        return None;
    }
    response.body_mut().read_json().ok()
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
    match cfg.provider {
        Provider::ClaudeCode => crate::claude_code::validate(cfg)?,
        // Settings that are not filled in carry their own explanation.
        Provider::OpenAiCompatible if cfg.setup_problem.is_none() && cfg.base_url.trim().is_empty() => return Err("base_url must not be empty".into()),
        Provider::OpenAiCompatible => {}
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
    /// Cancellation and progress for the run that owns this budget.
    pub control: RunControl,
}

impl RetryBudget {
    #[cfg(test)]
    pub fn new(remaining: u32) -> Self { Self::controlled(remaining, RunControl::default()) }
    pub fn controlled(remaining: u32, control: RunControl) -> Self { Self { remaining, control } }
    pub fn take(&mut self) -> bool {
        if self.remaining == 0 { return false; }
        self.remaining -= 1;
        true
    }
}

/// Ask the model to correct the syntax of its own malformed JSON answer.
pub fn repair_messages(bad_output: &str) -> Vec<Message> {
    let field = |name| crate::resources::prompt("repair_json", name);
    vec![
        Message::system(field("system").unwrap_or("You are a JSON repair tool. Output valid JSON only.")),
        Message::user(
            json!({
                "task": field("task").unwrap_or("Repair the following to be valid JSON."),
                "bad_output": bad_output,
            })
            .to_string(),
        ),
    ]
}

/// Request a JSON object, repairing or repeating malformed answers.
///
/// Each repair and each repetition consumes one retry from `budget`. An answer
/// cut off at the output limit is requested once more, because the length of a
/// reasoning trace varies; a second one means that the limit is too low.
pub fn chat_json(
    cfg: &LlmConfig,
    messages: &[Message],
    budget: &mut RetryBudget,
) -> Result<Value, String> {
    let object = |content: &str, truncated: bool| crate::json_repair::parse_answer(content, truncated).filter(Value::is_object);
    let mut truncated_before = false;
    loop {
        let completion = match chat_completions_budgeted(cfg, messages, None, budget) {
            Ok(completion) if completion.truncated => {
                match object(&completion.content, true) {
                    Some(value) => return Ok(value),
                    None => Err(format!("{OUTPUT_TRUNCATED}={} before the JSON answer was complete; raise max_tokens", cfg.max_tokens)),
                }
            }
            result => result,
        };
        let completion = match completion {
            Err(error) if error.starts_with(OUTPUT_TRUNCATED) && !truncated_before && budget.take() => {
                eprintln!("[MCP provider] Answer cut off; repeating the request once");
                truncated_before = true;
                continue;
            }
            result => result?,
        };
        if let Some(value) = object(&completion.content, false) {
            return Ok(value);
        }
        let invalid = || "LLM returned an invalid JSON object".to_string();
        if completion.content.contains('{') && budget.take() {
            eprintln!("[MCP provider] Malformed JSON answer; requesting repair");
            let repaired = chat_completions_budgeted(cfg, &repair_messages(&completion.content), Some(0.0), budget);
            if let Some(value) = repaired.ok().and_then(|repair| object(&repair.content, repair.truncated)) {
                return Ok(value);
            }
        }
        if !budget.take() {
            return Err(invalid());
        }
        eprintln!("[MCP provider] Malformed JSON answer; repeating the request");
    }
}

/// Request a completion with retries.
#[cfg(test)]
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
    cfg.require_ready()?;
    validate_config(cfg)?;
    let estimated_tokens = crate::text::estimate_tokens_for_messages(messages.iter().map(|m| m.content.as_str()));
    if estimated_tokens as u64 > cfg.max_prompt_tokens {
        return Err(format!("{PROMPT_TOO_LARGE}: estimated {estimated_tokens}, limit {}", cfg.max_prompt_tokens));
    }
    // Some servers refuse a request whose prompt and answer could exceed the context.
    let max_tokens = cfg.context.map_or(cfg.max_tokens, |context| {
        cfg.max_tokens.min(context.saturating_sub(estimated_tokens as u64 * 11 / 10).max(256))
    });
    let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let mut payload = json!({
        "model": cfg.model,
        "messages": messages.iter().map(|m| m.to_json()).collect::<Vec<_>>(),
        "max_tokens": max_tokens,
        "temperature": temperature.unwrap_or(cfg.temperature),
    });
    if let Some(think) = cfg.think {
        payload["think"] = json!(think);
        // Ollama's OpenAI-compatible interface uses reasoning_effort.
        let ollama = cfg.base_url.contains(":11434/");
        match &cfg.reasoning_effort {
            Some(effort) if think => payload["reasoning_effort"] = json!(effort),
            // An effort level inherited from the base configuration must not
            // re-enable the reasoning that this entry switches off.
            _ if ollama => payload["reasoning_effort"] = json!(if think { "high" } else { "none" }),
            _ => {}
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
    let mut timed_out = false;
    let mut attempts_made = 0u32;
    for attempt in 0..=cfg.max_retries {
        budget.control.check()?;
        attempts_made += 1;
        let mut retry_after = None;
        eprintln!("[MCP provider] Request attempt {}: model {}; estimated prompt {}/{} tokens; output limit {} tokens", attempts_made, cfg.model, estimated_tokens, cfg.max_prompt_tokens, cfg.max_tokens);
        if cfg.provider == Provider::ClaudeCode {
            match crate::claude_code::request(cfg, messages, &budget.control) {
                Ok(completion) => return Ok(completion),
                Err(error) => {
                    budget.control.check()?;
                    if is_permanent_error(&error) { return Err(error); }
                    last_err = error;
                }
            }
        } else {
            // Loads the model first if need be, and keeps it loaded until the answer is here.
            let _in_use = crate::local_model::acquire(cfg, &budget.control)?;
            let req = with_credentials(agent.post(&url).header("Content-Type", "application/json"), cfg);
            match req.send_json(&payload) {
                Ok(mut resp) => {
                    let status = resp.status().as_u16();
                    eprintln!("[MCP provider] HTTP response: {}", status);
                    retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| value.trim().parse::<u64>().ok());
                    let body = resp
                        .body_mut()
                        .read_to_string()
                        .unwrap_or_else(|e| format!("read error: {e}"));
                    // Other HTTP errors are terminal.
                    if is_retryable_status(status) {
                        last_err = format!("LLM call failed ({status}): {}", truncate(&redact(&body, cfg), 500));
                    } else if status >= 400 {
                        return Err(format!(
                            "LLM call failed ({status}): {}",
                            truncate(&redact(&body, cfg), 1000)
                        ));
                    } else {
                        // A truncated or garbled 2xx body is often transient, so treat a
                        // JSON decode failure or unexpected shape as retryable rather than
                        // terminal. Only a well-formed completion returns early.
                        match serde_json::from_str::<Value>(&body) {
                            Ok(data) => {
                                // Before any check: an unusable answer used tokens as well.
                                crate::usage::record(cfg, data.get("model").and_then(Value::as_str), &data["usage"]);
                                let choice = data.get("choices").and_then(|c| c.get(0));
                                let truncated = choice
                                    .and_then(|c| c.get("finish_reason"))
                                    .and_then(Value::as_str)
                                    == Some("length");
                                match choice
                                    .and_then(|c| c.get("message"))
                                    .and_then(|m| m.get("content"))
                                    .and_then(Value::as_str)
                                {
                                    // A reasoning model can spend the whole allowance before
                                    // it answers. The same request would only do so again.
                                    content if truncated && content.is_none_or(|c| c.trim().is_empty()) => {
                                        return Err(format!(
                                            "{OUTPUT_TRUNCATED}={}: the model produced no answer; raise max_tokens or reduce reasoning",
                                            cfg.max_tokens
                                        ));
                                    }
                                    Some(content) => {
                                        return Ok(Completion {
                                            content: content.to_string(),
                                            usage: data.get("usage").cloned(),
                                            model: data.get("model").and_then(Value::as_str).map(str::to_owned),
                                            truncated,
                                        });
                                    }
                                    None => {
                                        last_err = format!(
                                            "unexpected LLM response shape (status {status}): {}",
                                            truncate(&redact(&body, cfg), 500)
                                        );
                                    }
                                }
                            }
                            Err(e) => {
                                last_err = format!(
                                    "invalid LLM JSON response (status {status}): {e}: {}",
                                    truncate(&redact(&body, cfg), 500)
                                );
                            }
                        }
                    }
                }
                Err(ureq::Error::Timeout(_)) => last_err = format!("{TIMED_OUT}={}", cfg.timeout_seconds),
                Err(e) => last_err = format!("LLM transport error: {}", redact(&e.to_string(), cfg)),
            }
        }
        // Waiting that long once more is worthwhile only once: a smaller request is better.
        if last_err.starts_with(TIMED_OUT) && std::mem::replace(&mut timed_out, true) {
            return Err(last_err);
        }
        // Cap exponential backoff before adding jitter to stagger repeated requests.
        if attempt < cfg.max_retries {
            if !budget.take() { break; }
            let backoff =
                (cfg.backoff_base_seconds * 2f64.powi(attempt as i32)).min(cfg.backoff_max_seconds);
            // Honour the provider's own estimate, within the operator's request timeout.
            let requested = retry_after.map_or(0.0, |seconds| seconds.min(cfg.timeout_seconds) as f64);
            let delay = backoff.max(requested) + rand::random::<f64>() * backoff * 0.2;
            eprintln!("[MCP provider] Retrying after {:.1}s backoff (attempt {})", delay, attempts_made + 1);
            budget.control.pause(Duration::from_millis((delay * 1000.0) as u64))?;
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

    /// Answer `responses` in order and return the requests that were received.
    fn mock_provider(responses: Vec<String>) -> (LlmConfig, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for response in responses {
                let (mut stream, _) = listener.accept().unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut request = Vec::new();
                let mut buffer = [0u8; 4096];
                loop {
                    let read = stream.read(&mut buffer).unwrap();
                    request.extend_from_slice(&buffer[..read]);
                    let text = String::from_utf8_lossy(&request).to_ascii_lowercase();
                    let complete = text.split_once("\r\n\r\n").is_some_and(|(head, body)| {
                        head.lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .is_some_and(|length| body.len() >= length.trim().parse().unwrap())
                    });
                    if complete || read == 0 { break; }
                }
                requests.push(String::from_utf8_lossy(&request).into_owned());
                stream.write_all(response.as_bytes()).unwrap();
            }
            requests
        });
        let cfg = LlmConfig {
            base_url: format!("http://{address}"),
            timeout_seconds: 5,
            max_retries: 0,
            backoff_base_seconds: 0.0,
            backoff_max_seconds: 0.0,
            ..Default::default()
        };
        (cfg, server)
    }

    fn reply(status: &str, headers: &str, body: &str) -> String {
        format!("HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
    }

    #[test]
    fn provider_errors_never_expose_credentials_or_endpoints() {
        let (mut cfg, server) = mock_provider(vec![reply("401 Unauthorized", "", "bad key top-secret-key for header-secret")]);
        cfg.api_key = "top-secret-key".into();
        cfg.extra_headers = vec![("X-Token".into(), "header-secret".into())];
        let error = chat_completions(&cfg, &[Message::user("hi")], None).unwrap_err();
        server.join().unwrap();
        assert!(error.starts_with("LLM call failed (401)"), "{error}");
        assert!(!error.contains("secret"), "{error}");
        assert!(is_permanent_error(&error));
        assert!(!is_permanent_error("LLM call failed (429): slow down"));
        assert!(is_permanent_error("LLM call failed (507): it needs 8500 MiB of free GPU memory"));
        assert!(!is_permanent_error("LLM call failed after 2 attempts: LLM call failed (500): x"));
        let leaked = redact(&format!("connect to {}/chat/completions failed", cfg.base_url), &cfg);
        assert_eq!(leaked, "connect to [endpoint]/chat/completions failed");
    }

    #[test]
    fn credentials_are_redacted_without_their_scheme_and_across_the_cut() {
        // Only the credential comes back, straddling the 1,000-character limit.
        let body = format!("{}bad key top-secret-credential", "x".repeat(985));
        for bearer in [false, true] {
            let (mut cfg, server) = mock_provider(vec![reply("401 Unauthorized", "", &body)]);
            if bearer {
                cfg.extra_headers = vec![("Authorization".into(), "Bearer top-secret-credential".into())];
            } else {
                cfg.api_key = "top-secret-credential".into();
            }
            let error = chat_completions(&cfg, &[Message::user("hi")], None).unwrap_err();
            server.join().unwrap();
            assert!(error.contains("bad key [redac"), "{error}");
            assert!(!error.contains("top"), "{error}");
        }
    }

    #[test]
    fn cut_off_json_answer_is_requested_once_more() {
        let answer = |finish: &str, content: &str| {
            let body = json!({"choices":[{"finish_reason":finish,"message":{"content":content}}]}).to_string();
            reply("200 OK", "", &body)
        };
        let run = |responses: Vec<String>, retries: u32| {
            let (cfg, server) = mock_provider(responses);
            let result = chat_json(&cfg, &[Message::user("hi")], &mut RetryBudget::new(retries));
            (result, server.join().unwrap().len())
        };
        let cut = || answer("length", "{\"a\": {\"b\": \"c\"}");
        let (result, calls) = run(vec![cut(), answer("stop", "{\"a\": 1}")], 5);
        assert_eq!((result.unwrap(), calls), (json!({"a": 1}), 2));
        let (result, calls) = run(vec![cut(), answer("length", "")], 5);
        assert!(result.unwrap_err().starts_with(OUTPUT_TRUNCATED));
        assert_eq!(calls, 2);
        assert!(run(vec![cut()], 0).0.is_err());
    }

    #[test]
    fn authorization_header_is_sent_once_or_not_at_all() {
        let ok = reply("200 OK", "", r#"{"choices":[{"message":{"content":"OK"}}]}"#);
        let count = |request: &str| request.to_ascii_lowercase().matches("authorization:").count();
        for (key, custom, expected) in [("", false, 0), ("key-value", false, 1), ("key-value", true, 1)] {
            let (mut cfg, server) = mock_provider(vec![ok.clone()]);
            cfg.api_key = key.into();
            if custom {
                cfg.extra_headers = vec![("Authorization".into(), "Basic custom".into())];
            }
            chat_completions(&cfg, &[Message::user("hi")], None).unwrap();
            let requests = server.join().unwrap();
            assert_eq!(count(&requests[0]), expected);
            assert_eq!(requests[0].contains("Basic custom"), custom);
        }
    }

    #[test]
    fn truncated_generation_is_reported() {
        let cut = reply("200 OK", "", r#"{"choices":[{"finish_reason":"length","message":{"content":"{\"final"}}]}"#);
        let (cfg, server) = mock_provider(vec![cut]);
        assert!(chat_completions(&cfg, &[Message::user("hi")], None).unwrap().truncated);
        server.join().unwrap();
        // No answer at all: a second identical request is not worth sending.
        let empty = reply("200 OK", "", r#"{"choices":[{"finish_reason":"length","message":{"content":null}}]}"#);
        let (mut cfg, server) = mock_provider(vec![empty]);
        cfg.max_retries = 3;
        let error = chat_completions(&cfg, &[Message::user("hi")], None).unwrap_err();
        assert!(error.starts_with(OUTPUT_TRUNCATED), "{error}");
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[test]
    fn malformed_json_is_repaired_then_repeated_within_the_budget() {
        let answer = |content: &str| {
            let body = json!({"choices":[{"message":{"content":content}}]}).to_string();
            reply("200 OK", "", &body)
        };
        let run = |responses: Vec<String>, retries: u32| {
            let (cfg, server) = mock_provider(responses);
            let result = chat_json(&cfg, &[Message::user("hi")], &mut RetryBudget::new(retries));
            (result, server.join().unwrap())
        };
        // The repair request carries the malformed answer.
        let (result, requests) = run(vec![answer("{\"a\": oops}"), answer("{\"a\": 1}")], 1);
        assert_eq!(result.unwrap(), json!({"a": 1}));
        assert!(requests[1].contains("oops") && requests[1].contains("bad_output"));
        // Prose cannot be repaired, so the original request is repeated.
        let (result, requests) = run(vec![answer("Sorry, no."), answer("{\"a\": 2}")], 1);
        assert_eq!(result.unwrap(), json!({"a": 2}));
        assert!(!requests[1].contains("bad_output"));
        assert!(run(vec![answer("{\"a\": oops}")], 0).0.is_err());
    }

    #[test]
    fn retry_after_is_honoured() {
        let (mut cfg, server) = mock_provider(vec![
            reply("429 Too Many Requests", "Retry-After: 1\r\n", "slow down"),
            reply("200 OK", "", r#"{"choices":[{"message":{"content":"OK"}}]}"#),
        ]);
        cfg.max_retries = 1;
        let started = std::time::Instant::now();
        assert_eq!(chat_completions(&cfg, &[Message::user("hi")], None).unwrap().content, "OK");
        assert!(started.elapsed() >= Duration::from_millis(1000));
        server.join().unwrap();
    }

    #[test]
    fn disabled_thinking_does_not_send_an_effort_level() {
        let ok = reply("200 OK", "", r#"{"choices":[{"message":{"content":"OK"}}]}"#);
        for (think, expected) in [(Some(true), true), (Some(false), false), (None, false)] {
            let (mut cfg, server) = mock_provider(vec![ok.clone()]);
            cfg.think = think;
            cfg.reasoning_effort = Some("xhigh".into());
            chat_completions(&cfg, &[Message::user("hi")], None).unwrap();
            assert_eq!(server.join().unwrap()[0].contains("reasoning_effort"), expected);
        }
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
