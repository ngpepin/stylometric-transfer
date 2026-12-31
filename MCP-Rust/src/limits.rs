//! What a model can read and write at once, asked from the server that runs it.
//!
//! The answer decides whether a document is rewritten in one go. Only settings that
//! are left to `auto` use it; a number in the settings is the operator's own limit.

use crate::control::RunControl;
use crate::llm::{self, LlmConfig, Message, Provider};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

/// Limits in tokens, as far as the server reports them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Limits {
    /// Prompt and answer together.
    pub context: Option<u64>,
    /// The answer alone, including any reasoning.
    pub output: Option<u64>,
}

/// Every model that Claude Code offers has at least these limits. It reports the exact
/// ones only with an answer.
const CLAUDE_CODE_LEAST: Limits = Limits { context: Some(200_000), output: Some(32_000) };

static KNOWN: once_cell::sync::Lazy<Mutex<HashMap<String, Limits>>> = once_cell::sync::Lazy::new(Mutex::default);

fn key(cfg: &LlmConfig) -> String {
    [cfg.provider.name(), &cfg.base_url, &cfg.model].join(" ")
}

/// Remember limits for the lifetime of this process.
pub fn learn(cfg: &LlmConfig, limits: Limits) {
    KNOWN.lock().unwrap_or_else(|e| e.into_inner()).insert(key(cfg), limits);
}

fn known(cfg: &LlmConfig) -> Option<Limits> {
    KNOWN.lock().unwrap_or_else(|e| e.into_inner()).get(&key(cfg)).copied()
}

/// Replace `auto` settings by the model's own limits, for a text of `text_tokens`.
pub fn resolve(cfg: &LlmConfig, text_tokens: usize, control: &RunControl) -> LlmConfig {
    let mut cfg = cfg.clone();
    if !(cfg.auto_output || cfg.auto_prompt) || cfg.setup_problem.is_some() {
        return cfg;
    }
    let limits = discover(&cfg, text_tokens as u64, control);
    apply(&mut cfg, limits);
    let assumed = cfg.provider == Provider::ClaudeCode && known(&cfg).is_none();
    eprintln!(
        "[MCP provider] {} {}: context {}; output {}; using {} tokens of prompt and {} of output",
        if assumed { "Limits not known yet; assuming the least for" } else { "Limits of" },
        cfg.model,
        limits.context.map_or("not reported".into(), |n| n.to_string()),
        limits.output.map_or("not reported".into(), |n| n.to_string()),
        cfg.max_prompt_tokens,
        cfg.max_tokens
    );
    cfg
}

fn apply(cfg: &mut LlmConfig, limits: Limits) {
    cfg.context = limits.context;
    if cfg.auto_output {
        if let Some(output) = limits.output.or(limits.context.map(|context| context / 2)) {
            cfg.max_tokens = output;
        }
    } else if let Some(output) = limits.output {
        cfg.max_tokens = cfg.max_tokens.min(output);
    }
    match limits.context {
        // Prompt and answer share the context, so leave room for the answer.
        Some(context) if cfg.auto_prompt => cfg.max_prompt_tokens = context - cfg.max_tokens.min(context / 2),
        Some(context) => cfg.max_prompt_tokens = cfg.max_prompt_tokens.min(context),
        None if cfg.auto_prompt => cfg.max_prompt_tokens = cfg.max_tokens,
        None => {}
    }
}

fn discover(cfg: &LlmConfig, text_tokens: u64, control: &RunControl) -> Limits {
    if let Some(limits) = known(cfg) {
        return limits;
    }
    if cfg.provider == Provider::ClaudeCode {
        // A short question reveals the limits. It is worth its tokens only for a text
        // that the least limits would split.
        if text_tokens > CLAUDE_CODE_LEAST.output.unwrap_or(0) / 2 {
            let _ = crate::claude_code::request(cfg, &[Message::user("Reply with OK.")], control);
        }
        return known(cfg).unwrap_or(CLAUDE_CODE_LEAST);
    }
    // Loads a model that is started on demand, which the rewrite needs anyway.
    let Ok(_in_use) = crate::local_model::acquire(cfg, control) else { return Limits::default() };
    let limits = llm::get_json(cfg, &format!("{}/models", cfg.base_url))
        .and_then(|list| from_model_list(&list, &cfg.model))
        .or_else(|| from_local_server(cfg));
    // A local server may report its limits once it has loaded the model.
    if limits.is_some() || !cfg.base_url.starts_with("http://") {
        learn(cfg, limits.unwrap_or_default());
    }
    limits.unwrap_or_default()
}

fn positive(value: &Value) -> Option<u64> {
    value.as_u64().filter(|n| *n > 0)
}

/// Read the OpenAI-compatible model list, to which several servers add limits.
fn from_model_list(list: &Value, model: &str) -> Option<Limits> {
    let models = list["data"].as_array()?;
    let entry = models.iter().find(|entry| entry["id"] == model).or(match models.as_slice() {
        // A server with one model often accepts any name for it.
        [only] => Some(only),
        _ => None,
    })?;
    let context = [
        &entry["meta"]["n_ctx"],                // llama.cpp: the context it runs with
        &entry["max_model_len"],                // vLLM
        &entry["top_provider"]["context_length"], // OpenRouter
        &entry["context_length"],
        &entry["max_input_tokens"], // Anthropic
    ]
    .into_iter()
    .find_map(positive);
    let output = positive(&entry["top_provider"]["max_completion_tokens"])
        .or_else(|| positive(&entry["max_input_tokens"]).and(positive(&entry["max_tokens"])));
    (context.is_some() || output.is_some()).then_some(Limits { context, output })
}

/// Ask older llama.cpp servers and Ollama, which have addresses of their own for this.
fn from_local_server(cfg: &LlmConfig) -> Option<Limits> {
    if !cfg.base_url.starts_with("http://") {
        return None;
    }
    let root = cfg.base_url.trim_end_matches('/').trim_end_matches("/v1");
    let llama = || positive(&llm::get_json(cfg, &format!("{root}/props"))?["default_generation_settings"]["n_ctx"]);
    // Only the running context counts: Ollama cuts longer prompts without a word.
    let ollama = || {
        let running = llm::get_json(cfg, &format!("{root}/api/ps"))?;
        let models = running["models"].as_array()?;
        let named = |name: &Value| name.as_str().is_some_and(|name| name == cfg.model || name.strip_suffix(":latest") == Some(&cfg.model));
        positive(&models.iter().find(|entry| named(&entry["name"]) || named(&entry["model"]))?["context_length"])
    };
    let context = llama().or_else(ollama)?;
    Some(Limits { context: Some(context), output: None })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_the_limits_that_servers_add_to_the_model_list() {
        let limits = |context, output| Some(Limits { context, output });
        for (entry, expected) in [
            (json!({"id": "m", "meta": {"n_ctx": 32768, "n_ctx_train": 262144}}), limits(Some(32768), None)),
            (json!({"id": "m", "max_model_len": 40960}), limits(Some(40960), None)),
            (json!({"id": "m", "context_length": 200000, "top_provider": {"context_length": 131072, "max_completion_tokens": 8192}}), limits(Some(131072), Some(8192))),
            (json!({"id": "m", "context_length": 65536, "top_provider": {"context_length": null, "max_completion_tokens": null}}), limits(Some(65536), None)),
            (json!({"id": "m", "max_input_tokens": 1000000, "max_tokens": 128000}), limits(Some(1000000), Some(128000))),
            (json!({"id": "m", "meta": {"n_ctx_train": 262144}}), None), // not the running context
            (json!({"id": "m", "object": "model"}), None),
        ] {
            assert_eq!(from_model_list(&json!({"data": [entry, {"id": "other", "max_model_len": 1}]}), "m"), expected, "{entry}");
        }
        assert_eq!(from_model_list(&json!({"data": [{"id": "file.gguf", "max_model_len": 9}]}), "any").unwrap().context, Some(9));
        assert_eq!(from_model_list(&json!({"data": [{"id": "a"}, {"id": "b"}]}), "any"), None);
        assert_eq!(from_model_list(&json!({"error": "no"}), "any"), None);
    }

    /// Answer requests for the paths in `pages` until the test ends, and list what was asked.
    fn server(pages: &[(&'static str, Value)]) -> (String, std::sync::Arc<Mutex<Vec<String>>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let asked = std::sync::Arc::new(Mutex::new(Vec::new()));
        let (log, pages) = (asked.clone(), pages.to_vec());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let head: Vec<String> = BufReader::new(&stream).lines().map_while(Result::ok).take_while(|line| !line.is_empty()).collect();
                let path = head[0].split(' ').nth(1).unwrap().to_string();
                assert!(head.iter().any(|line| line.eq_ignore_ascii_case("authorization: Bearer test-key")), "{head:?}");
                let page = pages.iter().find(|(name, _)| *name == path).map(|(_, page)| page.to_string());
                let status = if page.is_some() { "200 OK" } else { "404 Not Found" };
                let body = page.unwrap_or_default();
                log.lock().unwrap().push(path);
                write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        (format!("http://{address}/v1"), asked)
    }

    #[test]
    fn asks_a_server_once_for_the_limits_of_its_model() {
        let plain = json!({"data": [{"id": "m"}]});
        for (pages, context, asked) in [
            (vec![("/v1/models", json!({"data": [{"id": "m", "max_model_len": 40000}]}))], Some(40_000), 1),
            (vec![("/v1/models", plain.clone()), ("/props", json!({"default_generation_settings": {"n_ctx": 50000}}))], Some(50_000), 2),
            (vec![("/v1/models", plain.clone()), ("/api/ps", json!({"models": [{"name": "other", "context_length": 1}, {"name": "m:latest", "context_length": 60000}]}))], Some(60_000), 3),
            // Such a server is asked again next time, because it may still load the model.
            (vec![("/v1/models", plain)], None, 6),
        ] {
            let (base_url, log) = server(&pages);
            let cfg = LlmConfig { base_url, model: "m".into(), api_key: "test-key".into(), max_tokens: 9_000, max_prompt_tokens: 9_000, auto_prompt: true, ..Default::default() };
            for _ in 0..2 {
                let resolved = resolve(&cfg, 100, &RunControl::default());
                assert_eq!(resolved.context, context);
                assert_eq!(resolved.max_prompt_tokens, context.map_or(9_000, |context| context - 9_000));
                assert_eq!(resolved.max_tokens, 9_000);
            }
            assert_eq!(log.lock().unwrap().len(), asked, "{:?}", log.lock().unwrap());
            // Numbers in the settings need no question.
            resolve(&LlmConfig { auto_prompt: false, model: "n".into(), ..cfg }, 100, &RunControl::default());
            assert_eq!(log.lock().unwrap().len(), asked);
        }
    }

    #[test]
    fn only_automatic_settings_grow() {
        let resolved = |auto_prompt, auto_output, limits: (Option<u64>, Option<u64>)| {
            let mut cfg = LlmConfig { max_prompt_tokens: 80_000, max_tokens: 20_000, auto_prompt, auto_output, ..Default::default() };
            apply(&mut cfg, Limits { context: limits.0, output: limits.1 });
            (cfg.max_prompt_tokens, cfg.max_tokens)
        };
        let large = (Some(1_000_000), Some(128_000));
        assert_eq!(resolved(true, true, large), (872_000, 128_000));
        assert_eq!(resolved(true, false, large), (980_000, 20_000));
        assert_eq!(resolved(false, true, large), (80_000, 128_000));
        // The operator's number never exceeds what the model can do.
        assert_eq!(resolved(false, true, (Some(32_768), None)), (32_768, 16_384));
        assert_eq!(resolved(true, false, (Some(32_768), None)), (16_384, 20_000));
        assert_eq!(resolved(true, true, (None, None)), (20_000, 20_000));
    }
}
