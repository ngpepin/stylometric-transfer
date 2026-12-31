//! MCP protocol layer: JSON-RPC 2.0 dispatch and the tool catalogue.
//!
//! [`crate::transport`] carries these messages over stdio and HTTP.
//!
//! Exposes the stylometric pipeline as MCP tools. Fully self-contained: prompts,
//! tunables, spelling rules, and word lists are embedded from `resources/`.

use crate::apply::{apply_fingerprint, ApplyOptions, PersonOverride};
use crate::fingerprint::{build_fingerprint, Document, FingerprintOptions};
use crate::control::RunControl;
use crate::llm::LlmConfig;
use crate::scoring::{
    compute_fingerprint_similarity, compute_style_compliance, style_match_probability,
};
use crate::store;
use crate::text;
use serde_json::{json, Value};
use std::path::PathBuf;

/// Revision assumed when a client does not name one.
pub const PROTOCOL_VERSION: &str = "2024-11-05";
/// Accepted revisions, oldest first. A client asking for any other revision is
/// offered the newest, as the specification recommends.
const SUPPORTED_PROTOCOLS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];
/// Tools that call a language model and may run for many minutes.
const LLM_TOOLS: &[&str] = &["fingerprint", "apply", "parse_humanizer_guidelines"];
/// Usage summary offered to the client model during initialization.
const INSTRUCTIONS: &str = "Build a style fingerprint from a corpus with `fingerprint` (set `store` to receive a GUID), then rewrite Markdown with `apply`, passing the fingerprint or its GUID. Rewrites preserve meaning; always review the returned `deviations`, where `apply.chunk` marks text that could not be rewritten. `rate` and `similarity` are local and fast; `fingerprint` and `apply` call a language model and can take minutes.";
/// Server name reported during `initialize`.
pub const SERVER_NAME: &str = "stylometric-mcp";

/// Resolve the fingerprint store directory (`STYLOMETRIC_MCP_STORE_DIR` wins).
pub fn resolve_store_dir() -> PathBuf {
    match std::env::var("STYLOMETRIC_MCP_STORE_DIR") {
        Ok(value) if !value.trim().is_empty() => {
            let path = PathBuf::from(value);
            store::store_dir(Some(path.as_path()))
        }
        _ => store::store_dir(None),
    }
}

/// Read an optional argument, rejecting a value of the wrong type.
///
/// Ignoring a mistyped argument would silently run the tool with a default the
/// caller did not choose. An explicit null counts as absent.
fn typed<'a, T>(
    args: &'a Value,
    key: &str,
    expected: &str,
    read: impl Fn(&'a Value) -> Option<T>,
) -> Result<Option<T>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => read(value)
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be {expected}")),
    }
}

fn arg_str(args: &Value, key: &str) -> Result<Option<String>, String> {
    typed(args, key, "a string", |value| value.as_str().map(str::to_string))
}

/// Read a string for which an empty value means "not given".
fn arg_name(args: &Value, key: &str) -> Result<Option<String>, String> {
    Ok(arg_str(args, key)?.filter(|value| !value.trim().is_empty()))
}

fn arg_bool(args: &Value, key: &str) -> Result<Option<bool>, String> {
    typed(args, key, "a boolean", Value::as_bool)
}

fn arg_u64(args: &Value, key: &str) -> Result<Option<u64>, String> {
    typed(args, key, "a non-negative integer", Value::as_u64)
}

fn arg_object(args: &Value, key: &str) -> Result<Option<Value>, String> {
    typed(args, key, "an object", |value| Some(value).filter(|v| v.is_object()).cloned())
}

/// Collect documents from `documents[]` or a single `text` string.
fn documents_from(args: &Value) -> Result<Vec<Document>, String> {
    let items = typed(args, "documents", "an array", Value::as_array)?;
    let mut docs = Vec::new();
    for (index, item) in items.into_iter().flatten().enumerate() {
        let text = item
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("documents[{index}].text is required and must be a string"))?;
        let title = item.get("title").and_then(Value::as_str).unwrap_or("");
        docs.push(Document {
            // Untitled documents still need distinguishable names in the report.
            title: if title.trim().is_empty() {
                format!("document-{}", index + 1)
            } else {
                title.to_string()
            },
            text: text.to_string(),
        });
    }
    if !docs.is_empty() {
        return Ok(docs);
    }
    let text = arg_str(args, "text")?.ok_or("provide either `documents` or `text`")?;
    let title = arg_name(args, "title")?.unwrap_or_else(|| "corpus".to_string());
    Ok(vec![Document { title, text }])
}

/// Load a fingerprint supplied inline or referenced by GUID.
fn fingerprint_from(args: &Value, inline: &str, guid: &str) -> Result<Value, String> {
    if let Some(value) = arg_object(args, inline)? {
        return Ok(value);
    }
    let guid = arg_str(args, guid)?.ok_or_else(|| format!("provide either `{inline}` or `{guid}`"))?;
    store::load(&resolve_store_dir(), &guid)
}

/// Map a person override string to its enum value.
fn person_from(value: Option<String>) -> Result<Option<PersonOverride>, String> {
    match value.as_deref() {
        None => Ok(None),
        Some("first" | "1st" | "1st-person") => Ok(Some(PersonOverride::First)),
        Some("second" | "2nd" | "2nd-person") => Ok(Some(PersonOverride::Second)),
        Some("third" | "3rd" | "3rd-person") => Ok(Some(PersonOverride::Third)),
        Some(other) => Err(format!("`person` must be first, second or third, not {other:?}")),
    }
}

/// Tool catalogue returned by `tools/list`.
pub fn tool_definitions() -> Value {
    // Reusable parts of the input schemas.
    let fingerprint = json!({"type": "object", "description": "Inline style fingerprint JSON, as returned by the fingerprint tool."});
    let guid = json!({"type": "string", "description": "GUID of a stored fingerprint; used when no inline fingerprint is given."});
    let documents = json!({
        "type": "array",
        "description": "Corpus documents. Provide this or `text`.",
        "items": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "text": {"type": "string"}},
            "required": ["text"]
        }
    });
    let debug = json!({"type": "boolean", "description": "Log raw model output to the server's stderr."});
    // Hints that let clients decide which calls need confirmation.
    let local = json!({"readOnlyHint": true, "openWorldHint": false});
    json!({"tools": [
        {
            "name": "fingerprint",
            "description": "Build an explicit, interpretable JSON style fingerprint from a corpus. Calls a language model and can take minutes.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": true},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "documents": documents,
                    "text": {"type": "string", "description": "A single-document corpus."},
                    "title": {"type": "string", "description": "Title for `text`."},
                    "profile_id": {"type": "string"},
                    "author_name": {"type": "string"},
                    "fiction": {"type": "boolean", "description": "Treat quotations as the author's dialogue (true) or as quoted sources (false); detected when omitted."},
                    "excerpt_words": {"type": "integer", "minimum": 200, "description": "Approximate word budget for the excerpts shown to the model; default 1200."},
                    "store": {"type": "boolean", "description": "Save the fingerprint and return its GUID."},
                    "allow_scaffold": {"type": "boolean", "description": "Return a measurements-only fingerprint if the model fails, instead of an error."}
                }
            }
        },
        {
            "name": "apply",
            "description": "Rewrite Markdown to match a fingerprint while preserving meaning. Code, quotations, citations, math and HTML are protected. Calls a language model and can take minutes. The result's `checks` say how many sentence pairs to compare with the source, which banned words are left, which habits of the draft are gone and how many passages were left alone; `deviations` holds the details to review.",
            "annotations": {"readOnlyHint": true, "openWorldHint": true},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "markdown": {"type": "string"},
                    "fingerprint": fingerprint,
                    "guid": guid,
                    "fiction": {"type": "boolean", "description": "Rewrite quoted dialogue (true) or preserve quotations verbatim (false); detected when omitted."},
                    "person": {"type": "string", "enum": ["first", "second", "third"], "description": "Force the narrative voice."},
                    "author_name": {"type": "string", "description": "Name to use occasionally when `person` is third."},
                    "max_retries": {"type": "integer", "minimum": 0, "description": "Extra rewrite attempts per chunk after the first."},
                    "perplexity": {"type": "string", "enum": ["default", "low", "medium", "high", "extreme"], "description": "Bounded variation preset."},
                    "roster_enabled": {"type": "boolean", "description": "Override server default rotation for this call; false uses only the base model."},
                    "roster": {"type": "array", "items": {"type": "string", "minLength": 1}, "description": "Ordered model IDs from get_roster; a nonempty list enables rotation for this call."},
                    "roster_seed": {"type": "integer", "minimum": 0, "description": "Shuffle each complete roster cycle reproducibly; omit for round robin. Zero is a valid deterministic seed."},
                    "variance_seed": {"type": "integer", "minimum": 0, "description": "Seed for bounded variation; zero requests fresh randomness."},
                    "tunables": {"type": "object", "description": "Changes to the embedded tunables; settings left out keep their defaults."},
                    "humanizer_rules": {"type": "array", "items": {"type": "object"}, "description": "Rules from parse_humanizer_guidelines."},
                    "debug": debug
                },
                "required": ["markdown"]
            }
        },
        {
            "name": "get_roster",
            "description": "Discover the configured model roster and its default activation policy without exposing provider connections or credentials.",
            "annotations": local,
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        },
        {
            "name": "get_token_usage",
            "description": "Tokens that language models have used for this server so far, as the providers reported them: in total, by model and by day (UTC). `cached_input_tokens` are part of `input_tokens`.",
            "annotations": local,
            "inputSchema": {
                "type": "object",
                "properties": {"days": {"type": "integer", "minimum": 1, "description": "Count only the last days, today included; 1 means today. Everything since the tally began when omitted."}}
            }
        },
        {
            "name": "parse_humanizer_guidelines",
            "description": "Parse supplied humanizer guidelines into structured rules.",
            "annotations": {"readOnlyHint": true, "openWorldHint": true},
            "inputSchema": {"type": "object", "properties": {"raw_guidelines": {"type": "string"}, "debug": debug}, "required": ["raw_guidelines"]}
        },
        {
            "name": "rate",
            "description": "Score how well a text matches a fingerprint (compliance plus calibrated probability).",
            "annotations": local,
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "fingerprint": fingerprint, "guid": guid},
                "required": ["text"]
            }
        },
        {
            "name": "similarity",
            "description": "Compare two fingerprints using interpretable component metrics.",
            "annotations": local,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "fingerprint_a": fingerprint,
                    "fingerprint_b": fingerprint,
                    "guid_a": guid,
                    "guid_b": guid
                }
            }
        },
        {
            "name": "refresh_profile",
            "description": "Add or update the author profile of an existing fingerprint from the author's corpus: how the author's measurements vary, and how common words compare with other writers. Runs locally in seconds, without a language model. Scores then use the author's own calibration.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "documents": documents,
                    "text": {"type": "string", "description": "A single-document corpus."},
                    "fingerprint": fingerprint,
                    "guid": guid,
                    "fiction": {"type": "boolean", "description": "Treat quotations as the author's dialogue (true) or as quoted sources (false); detected when omitted."},
                    "store": {"type": "boolean", "description": "Save the result as a new fingerprint and return its GUID; the original stays unchanged."}
                }
            }
        },
        {
            "name": "get_fingerprint",
            "description": "Fetch a stored fingerprint by GUID.",
            "annotations": local,
            "inputSchema": {
                "type": "object",
                "properties": {"guid": {"type": "string"}},
                "required": ["guid"]
            }
        }
    ]})
}

/// True when the catalogue contains a tool called `name`.
fn is_known_tool(name: &str) -> bool {
    tool_definitions()["tools"]
        .as_array()
        .is_some_and(|tools| tools.iter().any(|tool| tool["name"] == name))
}

/// Execute one tool call that nobody can cancel or observe.
#[cfg(test)]
pub fn call_tool(name: &str, args: &Value, config: &LlmConfig) -> Result<Value, String> {
    call_tool_controlled(name, args, config, &RunControl::default())
}

/// Execute one MCP tool call.
fn call_tool_controlled(
    name: &str,
    args: &Value,
    config: &LlmConfig,
    control: &RunControl,
) -> Result<Value, String> {
    match name {
        "fingerprint" => {
            let documents = documents_from(args)?;
            let options = FingerprintOptions {
                profile_id: arg_name(args, "profile_id")?.unwrap_or_else(|| "profile".to_string()),
                author_name: arg_name(args, "author_name")?.unwrap_or_else(|| "author".to_string()),
                fiction: arg_bool(args, "fiction")?,
                excerpt_words: arg_u64(args, "excerpt_words")?.unwrap_or(1200) as usize,
                allow_scaffold: arg_bool(args, "allow_scaffold")?.unwrap_or(false),
                control: control.clone(),
            };
            // Checked before synthesis: a typo must not cost a completed run.
            let should_store = arg_bool(args, "store")?.unwrap_or(false);
            let fingerprint = build_fingerprint(&documents, &options, config)?;
            let guid = if should_store {
                let dir = resolve_store_dir();
                let meta = json!({
                    "profile_id": options.profile_id,
                    "author_name": options.author_name,
                    "document_count": documents.len()
                });
                Some(store::save(&dir, &fingerprint, &meta)?)
            } else {
                None
            };
            let mut result = json!({
                "document_count": documents.len(),
                "schema_warnings": crate::validate::validate(&fingerprint)
            });
            result["fingerprint"] = fingerprint;
            if let Some(guid) = guid {
                result["guid"] = json!(guid);
            }
            Ok(result)
        }
        "apply" => {
            let markdown = arg_str(args, "markdown")?.ok_or("`markdown` is required")?;
            let fingerprint = fingerprint_from(args, "fingerprint", "guid")?;
            let options = ApplyOptions {
                fiction: arg_bool(args, "fiction")?,
                person: person_from(arg_name(args, "person")?)?,
                author_name: arg_name(args, "author_name")?,
                max_retries: arg_u64(args, "max_retries")?
                    .map(|count| u32::try_from(count).map_err(|_| "`max_retries` is too large"))
                    .transpose()?,
                perplexity: arg_name(args, "perplexity")?,
                roster: typed(args, "roster", "an array of model strings", |value| {
                    value.as_array()?.iter().map(|model| model.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>()
                })?
                .unwrap_or_default(),
                roster_enabled: arg_bool(args, "roster_enabled")?,
                roster_seed: arg_u64(args, "roster_seed")?,
                variance_seed: arg_u64(args, "variance_seed")?,
                tunables: arg_object(args, "tunables")?,
                humanizer_rules: typed(args, "humanizer_rules", "an array of objects", |value| {
                    value.as_array().filter(|items| items.iter().all(Value::is_object)).cloned()
                })?
                .unwrap_or_default(),
                debug: arg_bool(args, "debug")?.unwrap_or(false),
                control: control.clone(),
            };
            apply_fingerprint(&fingerprint, &markdown, config, &options)
        }
        "get_roster" => {
            if !args.as_object().is_some_and(|value| value.is_empty()) {
                return Err("get_roster does not accept arguments".into());
            }
            let configured: Vec<&str> = config.providers.iter().map(|p| p.model.as_str()).collect();
            let mut available = vec![config.model.as_str()];
            for model in &configured {
                if !available.contains(model) {
                    available.push(model);
                }
            }
            Ok(json!({
                "base_model": config.model,
                "roster_enabled": config.default_roster_enabled(),
                "roster": configured,
                "available_models": available
            }))
        }
        "get_token_usage" => crate::usage::summary(arg_u64(args, "days")?),
        "parse_humanizer_guidelines" => {
            let raw = arg_name(args, "raw_guidelines")?.ok_or("raw_guidelines is required")?;
            config.require_ready()?;
            let debug = arg_bool(args, "debug")?.unwrap_or(false);
            let system = crate::resources::prompt("humanizer_parse", "system").ok_or("missing guideline system prompt")?;
            let mut user = crate::resources::prompt_group("humanizer_parse").and_then(|g| g.get("user")).cloned().ok_or("missing guideline user prompt")?;
            user["raw_guidelines"] = json!(raw);
            let messages = [crate::llm::Message::system(system), crate::llm::Message::user(user.to_string())];
            // Callers fall back to a local parser, so a slow or failing parse
            // should end quickly instead of retrying.
            let mut parser_config = config.clone();
            parser_config.max_tokens = config.max_tokens.min(4096);
            parser_config.timeout_seconds = config.timeout_seconds.min(120);
            parser_config.max_retries = 0;
            if config.base_url.contains(":11434/") {
                parser_config.think = Some(false);
                parser_config.response_format = Some(json!({
                    "type": "json_schema",
                    "json_schema": {"name": "humanizer_rules", "strict": true, "schema": {
                        "type": "object", "additionalProperties": false,
                        "properties": {
                            "rules": {"type": "array", "items": {
                                "type": "object", "additionalProperties": false,
                                "properties": {
                                    "title": {"type": "string"},
                                    "problem": {"type": ["string", "null"]},
                                    "words_to_watch": {"type": "array", "items": {"type": "string"}},
                                    "category": {"type": ["string", "null"]}
                                },
                                "required": ["title", "problem", "words_to_watch", "category"]
                            }},
                            "notes": {"type": "array", "items": {"type": "string"}}
                        },
                        "required": ["rules", "notes"]
                    }}
                }));
            }
            let mut budget = crate::llm::RetryBudget::controlled(0, control.clone());
            let completion = crate::llm::chat_completions_budgeted(&parser_config, &messages, Some(0.0), &mut budget)?;
            if debug { eprintln!("[MCP LLM] {}", completion.content); }
            let parsed = crate::json_repair::parse_json_lenient(&completion.content).ok_or("invalid guideline JSON")?;
            let rules = parsed.as_array().or_else(|| parsed.get("rules").and_then(Value::as_array)).ok_or("missing guideline rules array")?;
            Ok(json!({"rules": rules}))
        }
        "rate" => {
            let input = arg_str(args, "text")?.ok_or("`text` is required")?;
            let fingerprint = fingerprint_from(args, "fingerprint", "guid")?;
            let mut compliance = compute_style_compliance(&fingerprint, &input);
            let probability = style_match_probability(&mut compliance, text::estimate_tokens(&input) as u64);
            let mut result = json!({
                "style_match_probability": probability,
                "compliance": compliance
            });
            // With nothing to compare, the reference scoring returns a perfect match.
            if !fingerprint["measurements"].as_object().is_some_and(|map| !map.is_empty()) {
                result["warning"] = json!("The fingerprint contains no measurements, so this score is not meaningful.");
            }
            Ok(result)
        }
        "similarity" => {
            let a = fingerprint_from(args, "fingerprint_a", "guid_a")?;
            let b = fingerprint_from(args, "fingerprint_b", "guid_b")?;
            compute_fingerprint_similarity(&a, &b, None)
        }
        "refresh_profile" => {
            let documents = documents_from(args)?;
            let mut fingerprint = fingerprint_from(args, "fingerprint", "guid")?;
            let should_store = arg_bool(args, "store")?.unwrap_or(false);
            let mut result = crate::fingerprint::refresh_profile(&mut fingerprint, &documents, arg_bool(args, "fiction")?)?;
            if should_store {
                let meta = json!({"profile_id": fingerprint["profile_id"], "document_count": documents.len()});
                result["guid"] = json!(store::save(&resolve_store_dir(), &fingerprint, &meta)?);
            }
            result["fingerprint"] = fingerprint;
            Ok(result)
        }
        "get_fingerprint" => {
            let guid = arg_str(args, "guid")?.ok_or("`guid` is required")?;
            store::load(&resolve_store_dir(), &guid)
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

/// Construct a JSON-RPC protocol error, distinct from an MCP tool execution error.
pub fn error_response(id: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// True when any request in `message` calls a tool that may run for minutes.
pub fn calls_llm_tool(message: &Value) -> bool {
    let requests = message.as_array().map_or(std::slice::from_ref(message), Vec::as_slice);
    requests.iter().any(|request| {
        request["method"] == "tools/call"
            && request["params"]["name"]
                .as_str()
                .is_some_and(|name| LLM_TOOLS.contains(&name))
    })
}

/// Handle a single request or a JSON-RPC batch. Returns `None` when nothing in
/// the message expects an answer. `controls` holds one handle per request.
pub fn handle_message(message: &Value, config: &LlmConfig, controls: &[RunControl]) -> Option<Value> {
    let control = |index: usize| controls.get(index).cloned().unwrap_or_default();
    match message.as_array().filter(|batch| !batch.is_empty()) {
        Some(batch) => {
            let responses: Vec<Value> = batch
                .iter()
                .enumerate()
                .filter_map(|(index, request)| handle_request_controlled(request, config, &control(index)))
                .collect();
            // A batch of notifications has nothing to answer.
            if responses.is_empty() {
                None
            } else {
                Some(Value::Array(responses))
            }
        }
        None => handle_request_controlled(message, config, &control(0)),
    }
}

/// Handle one JSON-RPC request that nobody can cancel or observe.
#[cfg(test)]
pub fn handle_request(request: &Value, config: &LlmConfig) -> Option<Value> {
    handle_request_controlled(request, config, &RunControl::default())
}

/// Handle one JSON-RPC request. Returns `None` for notifications and for
/// requests that were cancelled, which must not be answered.
fn handle_request_controlled(request: &Value, config: &LlmConfig, control: &RunControl) -> Option<Value> {
    let method = request.get("method").and_then(Value::as_str);
    let id = request.get("id").cloned();
    if !request.is_object()
        || request.get("jsonrpc").and_then(Value::as_str) != Some("2.0")
        || method.is_none()
        || id
            .as_ref()
            .is_some_and(|v| !v.is_string() && !v.is_number() && !v.is_null())
    {
        return Some(error_response(&Value::Null, -32600, "invalid request"));
    }
    let method = method.unwrap();
    // Valid notifications do not receive a JSON-RPC response.
    let id = id?;
    let empty = json!({});
    let params = request.get("params").unwrap_or(&empty);
    if !params.is_object() {
        return Some(error_response(&id, -32602, "params must be an object"));
    }

    let outcome: Result<Value, (i64, String)> = match method {
        "initialize" => {
            let version = match params.get("protocolVersion").and_then(Value::as_str) {
                None => PROTOCOL_VERSION,
                Some(version) => SUPPORTED_PROTOCOLS
                    .iter()
                    .find(|supported| **supported == version)
                    .or(SUPPORTED_PROTOCOLS.last())
                    .unwrap_or(&PROTOCOL_VERSION),
            };
            Ok(json!({
                "protocolVersion": version,
                "serverInfo": {"name": SERVER_NAME, "version": env!("CARGO_PKG_VERSION")},
                "capabilities": {"tools": {"listChanged": false}},
                "instructions": match config.require_all_ready() {
                    Ok(()) => INSTRUCTIONS.to_string(),
                    Err(problem) => format!(
                        "SETUP NEEDED, tell the user: {problem} Until then `fingerprint`, `apply` and `parse_humanizer_guidelines` fail; the other tools work.\n\n{INSTRUCTIONS}"
                    ),
                }
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(tool_definitions()),
        "tools/call" => {
            let Some(name) = params
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return Some(error_response(&id, -32602, "tool name is required"));
            };
            let arguments = params.get("arguments").unwrap_or(&empty);
            if !arguments.is_object() {
                return Some(error_response(
                    &id,
                    -32602,
                    "tool arguments must be an object",
                ));
            }
            if !is_known_tool(name) {
                return Some(error_response(&id, -32602, &format!("unknown tool: {name}")));
            }
            // A defect in one tool must not take down the server or its worker.
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                call_tool_controlled(name, arguments, config, control)
            }));
            if control.is_cancelled() {
                return None;
            }
            let Ok(outcome) = outcome else {
                return Some(error_response(&id, -32603, "internal error while running the tool; see the server log"));
            };
            // Application failures are reported within the MCP result envelope.
            match outcome {
                Ok(value) => Ok(json!({
                "content": [{"type": "text", "text": value.to_string()}],
                                   "structuredContent": value,
                                   "isError": false
                               })),
                Err(message) => Ok(json!({
                    "content": [{"type": "text", "text": message}],
                    "isError": true
                })),
            }
        }
        other => Err((-32601, format!("method not found: {other}"))),
    };

    Some(match outcome {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err((code, message)) => error_response(&id, code, &message),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roster_discovery_and_request_validation() {
        let mut cfg = LlmConfig { model: "base".into(), roster_enabled: Some(false), ..Default::default() };
        cfg.providers = vec![LlmConfig { model: "alternate".into(), api_key: "private-key".into(), base_url: "private-endpoint".into(), extra_headers: vec![("X-Test".into(), "private-header".into())], ..Default::default() }];
        let request = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_roster","arguments":{}}});
        let response = handle_request(&request, &cfg).unwrap();
        assert_eq!(response["result"]["isError"], false);
        assert_eq!(response["result"]["structuredContent"], json!({"base_model":"base","roster_enabled":false,"roster":["alternate"],"available_models":["base","alternate"]}));
        assert!(!response.to_string().contains("private-"));
        assert!(tool_definitions()["tools"].as_array().unwrap().iter().any(|tool| tool["name"] == "get_roster"));
        for invalid in [json!({"roster_enabled":"yes"}), json!({"roster_seed":-1}), json!({"roster":[{"base_url":"untrusted"}]}), json!({"roster_enabled":false,"roster":["alternate"]}), json!({"roster":["unknown"]})] {
            let mut args = json!({"markdown":"Sample text.","fingerprint":{}});
            args.as_object_mut().unwrap().extend(invalid.as_object().unwrap().clone());
            assert!(call_tool("apply", &args, &cfg).is_err());
        }
        assert!(call_tool("get_roster", &json!({"api_key":"ignored"}), &cfg).is_err());
    }

    #[test]
    fn roster_selection_changes_between_mcp_apply_calls() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::time::Duration;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let server = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(15);
            let mut models = Vec::new();
            for _ in 0..6 {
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
                let mut bytes = vec![0; length];
                reader.read_exact(&mut bytes).unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                models.push(body["model"].as_str().unwrap().to_string());
                let content = json!({"final_markdown":"Sample rewritten text.","deviations":[]}).to_string();
                let output = json!({"choices":[{"message":{"content":content}}]}).to_string();
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", output.len(), output).unwrap();
            }
            models
        });
        let mut cfg = LlmConfig { model:"base".into(), base_url:format!("http://{address}"), max_retries:0, timeout_seconds:5, roster_enabled:Some(false), ..Default::default() };
        cfg.providers = ["a", "b"].iter().map(|model| LlmConfig { model:(*model).into(), ..cfg.clone() }).collect();
        let mut args = json!({"markdown":format!("{}\n\n{}", "alpha ".repeat(400), "beta ".repeat(400)),"fingerprint":{},"fiction":false,"max_retries":0});
        for (id, expected, enabled) in [(1,json!(["base","base"]),false),(2,json!(["b","a"]),true),(3,json!(["base","base"]),false)] {
            if id == 2 { args["roster"] = json!(["b","a"]); }
            if id == 3 { args.as_object_mut().unwrap().remove("roster"); }
            let response = handle_request(&json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"apply","arguments":args}}), &cfg).unwrap();
            assert_eq!(response["result"]["isError"], false, "{response}");
            let result = &response["result"]["structuredContent"];
            assert_eq!(result["roster_enabled"], enabled);
            assert_eq!(result["chunk_models"], expected);
        }
        assert_eq!(server.join().unwrap(), ["base","base","b","a","base","base"]);
    }

    #[test]
    fn initialize_negotiates_supported_revision() {
        let cfg = LlmConfig::default();
        for version in SUPPORTED_PROTOCOLS {
            let req = json!({"jsonrpc":"2.0", "id":1, "method":"initialize", "params":{"protocolVersion":version}});
            assert_eq!(
                handle_request(&req, &cfg).unwrap()["result"]["protocolVersion"],
                *version
            );
        }
    }

    #[test]
    fn clients_are_told_when_the_settings_are_not_filled_in() {
        let cfg = LlmConfig { setup_problem: Some(crate::settings::message(&["model is missing".into()], None)), ..Default::default() };
        let call = |method: &str, params: Value| {
            handle_request(&json!({"jsonrpc":"2.0", "id":1, "method":method, "params":params}), &cfg).unwrap()
        };
        let text = call("initialize", json!({}))["result"]["instructions"].as_str().unwrap().to_string();
        assert!(text.starts_with("SETUP NEEDED") && text.contains("model is missing") && text.ends_with(INSTRUCTIONS));
        for (name, arguments) in [
            ("fingerprint", json!({"text": "Some words to profile."})),
            ("apply", json!({"fingerprint": {"profile_id": "p"}, "markdown": "Some words."})),
            ("parse_humanizer_guidelines", json!({"raw_guidelines": "Be brief."})),
        ] {
            let reply = call("tools/call", json!({"name": name, "arguments": arguments}));
            assert_eq!(reply["result"]["isError"], true, "{name}: {reply}");
            assert!(reply.to_string().contains("config.llm.private.json"), "{name}: {reply}");
        }
        // Local tools do not need a model.
        assert_ne!(call("tools/call", json!({"name": "get_roster", "arguments": {}}))["result"]["isError"], true);
    }

    #[test]
    fn initialize_offers_the_newest_revision_for_unknown_ones() {
        let cfg = LlmConfig::default();
        let negotiate = |params: Value| {
            let request = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":params});
            handle_request(&request, &cfg).unwrap()["result"]["protocolVersion"].clone()
        };
        assert_eq!(negotiate(json!({"protocolVersion":"2099-01-01"})), "2025-11-25");
        assert_eq!(negotiate(json!({})), "2024-11-05");
    }

    #[test]
    fn mistyped_arguments_are_rejected_by_name() {
        let cfg = LlmConfig::default();
        let apply = json!({"markdown":"Text.","fingerprint":{}});
        let build = json!({"text":"Text."});
        for (tool, base, key, value) in [
            ("apply", &apply, "person", json!("fourth")),
            ("apply", &apply, "fiction", json!("false")),
            ("apply", &apply, "max_retries", json!(-1)),
            ("apply", &apply, "max_retries", json!(u64::MAX)),
            ("apply", &apply, "variance_seed", json!("7")),
            ("apply", &apply, "tunables", json!([])),
            ("apply", &apply, "debug", json!(1)),
            ("apply", &apply, "fingerprint", json!("not an object")),
            ("fingerprint", &build, "documents", json!("text")),
            ("fingerprint", &build, "store", json!("yes")),
            ("fingerprint", &build, "excerpt_words", json!(1.5)),
        ] {
            let mut args = base.clone();
            args[key] = value;
            let error = call_tool(tool, &args, &cfg).unwrap_err();
            assert!(error.contains(&format!("`{key}`")), "{key}: {error}");
        }
        // Wrappers pass null for options the user left out.
        let args = json!({"text":"Some text.","fingerprint":{},"guid":null});
        assert!(call_tool("rate", &args, &cfg).unwrap()["warning"].is_string());
    }

    #[test]
    fn unknown_tools_and_batches_follow_the_protocol() {
        let cfg = LlmConfig::default();
        let call = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"nope","arguments":{}}});
        assert_eq!(handle_request(&call, &cfg).unwrap()["error"]["code"], -32602);
        let batch = json!([
            {"jsonrpc":"2.0","id":1,"method":"ping"},
            {"jsonrpc":"2.0","method":"notifications/initialized"},
            {"jsonrpc":"2.0","id":2,"method":"missing"}
        ]);
        let responses = handle_message(&batch, &cfg, &[]).unwrap();
        assert_eq!(responses.as_array().unwrap().len(), 2);
        assert_eq!(responses[1]["error"]["code"], -32601);
        let silent = json!([{"jsonrpc":"2.0","method":"notifications/initialized"}]);
        assert!(handle_message(&silent, &cfg, &[]).is_none());
        assert_eq!(handle_message(&json!([]), &cfg, &[]).unwrap()["error"]["code"], -32600);
        // Every tool that needs a model is routed to the background worker.
        for tool in LLM_TOOLS {
            assert!(is_known_tool(tool));
            assert!(calls_llm_tool(&json!([{"method":"tools/call","params":{"name":tool}}])));
        }
        assert!(!calls_llm_tool(&json!({"method":"tools/call","params":{"name":"rate"}})));
    }

    #[test]
    fn protocol_errors_and_notifications() {
        let cfg = LlmConfig::default();
        assert_eq!(
            handle_request(&json!([]), &cfg).unwrap()["error"]["code"],
            -32600
        );
        assert_eq!(handle_request(&json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"rate","arguments":[]}}), &cfg).unwrap()["error"]["code"], -32602);
        assert!(handle_request(
            &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            &cfg
        )
        .is_none());
        assert_eq!(
            handle_request(&json!({"jsonrpc":"2.0","id":"a","method":"missing"}), &cfg).unwrap()
                ["error"]["code"],
            -32601
        );
    }
}
