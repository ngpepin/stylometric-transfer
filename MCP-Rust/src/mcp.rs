//! MCP server: JSON-RPC 2.0 over stdio or a minimal HTTP listener.
//!
//! Exposes the stylometric pipeline as MCP tools. Fully self-contained: prompts,
//! tunables, spelling rules, and word lists are embedded from `resources/`.

use crate::apply::{apply_fingerprint, ApplyOptions, PersonOverride};
use crate::fingerprint::{build_fingerprint, Document, FingerprintOptions};
use crate::llm::LlmConfig;
use crate::scoring::{
    calibrated_style_match_probability, compute_fingerprint_similarity, compute_style_compliance,
};
use crate::store;
use crate::text;
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

/// Hard cap on an HTTP request (headers + body) so a bogus Content-Length
/// cannot grow the buffer without bound.
const MAX_HTTP_REQUEST: usize = 8 * 1024 * 1024;
/// Per-read/per-write timeout so a stalled client cannot block a worker.
const HTTP_IO_TIMEOUT: Duration = Duration::from_secs(30);

/// MCP protocol revision implemented by this server.
pub const PROTOCOL_VERSION: &str = "2024-11-05";
/// Revisions accepted during initialization; other requests receive the default revision.
const SUPPORTED_PROTOCOLS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];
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

/// Extract an owned string from optional JSON tool arguments.
fn arg_str(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(Value::as_str).map(str::to_string)
}

/// Extract an optional Boolean without coercing other JSON types.
fn arg_bool(args: &Value, key: &str) -> Option<bool> {
    args.get(key).and_then(Value::as_bool)
}

/// Collect documents from `documents[]` or a single `text` string.
fn documents_from(args: &Value) -> Result<Vec<Document>, String> {
    if let Some(items) = args.get("documents").and_then(Value::as_array) {
        let mut docs = Vec::new();
        for (index, item) in items.iter().enumerate() {
            let text = item
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("documents[{index}].text is required"))?;
            let title = item.get("title").and_then(Value::as_str).unwrap_or("");
            docs.push(Document {
                title: title.to_string(),
                text: text.to_string(),
            });
        }
        if !docs.is_empty() {
            return Ok(docs);
        }
    }
    let text = arg_str(args, "text").ok_or("provide either `documents` or `text`")?;
    let title = arg_str(args, "title").unwrap_or_else(|| "corpus".to_string());
    Ok(vec![Document { title, text }])
}

/// Load a fingerprint supplied inline or referenced by GUID.
fn fingerprint_from(args: &Value) -> Result<Value, String> {
    if let Some(value) = args.get("fingerprint") {
        if value.is_object() {
            return Ok(value.clone());
        }
    }
    let guid = arg_str(args, "guid").ok_or("provide either `fingerprint` or `guid`")?;
    store::load(&resolve_store_dir(), &guid)
}

/// Map a person override string to its enum value.
fn person_from(value: Option<String>) -> Option<PersonOverride> {
    match value.as_deref() {
        Some("first") | Some("1st") | Some("1st-person") => Some(PersonOverride::First),
        Some("second") | Some("2nd") | Some("2nd-person") => Some(PersonOverride::Second),
        Some("third") | Some("3rd") | Some("3rd-person") => Some(PersonOverride::Third),
        _ => None,
    }
}

/// Tool catalogue returned by `tools/list`.
pub fn tool_definitions() -> Value {
    json!({"tools": [
              {
                  "name": "fingerprint",
                  "description": "Build an explicit, interpretable JSON style fingerprint from a corpus.",
                  "inputSchema": {
                      "type": "object",
                      "properties": {
                          "documents": {
                              "type": "array",
                              "items": {
                                  "type": "object",
                                  "properties": {"title": {"type": "string"}, "text": {"type": "string"}},
                                  "required": ["text"]
                              }
                          },
                          "text": {"type": "string"},
                          "title": {"type": "string"},
                          "profile_id": {"type": "string"},
                          "author_name": {"type": "string"},
                          "fiction": {"type": "boolean"},
                          "excerpt_words": {"type": "integer", "minimum": 200},
                          "store": {"type": "boolean"},
                          "allow_scaffold": {"type": "boolean"}
                      }
                  }
              },
              {
                  "name": "apply",
                  "description": "Rewrite Markdown to match a fingerprint while preserving meaning.",
                  "inputSchema": {
                      "type": "object",
                      "properties": {
                          "markdown": {"type": "string"},
                          "fingerprint": {"type": "object"},
                          "guid": {"type": "string"},
                          "fiction": {"type": "boolean"},
                          "person": {"type": "string", "enum": ["first", "second", "third"]},
                          "author_name": {"type": "string"},
                          "max_retries": {"type": "integer", "minimum": 0}
       ,"perplexity": {"type": "string", "enum": ["default", "low", "medium", "high", "extreme"]},
       "roster": {"type": "array", "items": {"type": "string"}},
    "roster_seed": {"type": "integer", "minimum": 0},
    "variance_seed": {"type": "integer", "minimum": 0},
                        "tunables": {"type": "object"},
                        "humanizer_rules": {"type": "array", "items": {"type": "object"}},
                        "debug": {"type": "boolean"}
                      },
                      "required": ["markdown"]
                  }
              },
              {
                  "name": "parse_humanizer_guidelines",
                  "description": "Parse supplied humanizer guidelines into structured rules.",
                  "inputSchema": {"type": "object", "properties": {"raw_guidelines": {"type": "string"}, "debug": {"type": "boolean"}}, "required": ["raw_guidelines"]}
              },
              {
                  "name": "rate",
                  "description": "Score how well a text matches a fingerprint (compliance plus calibrated probability).",
                  "inputSchema": {
                      "type": "object",
                      "properties": {
                          "text": {"type": "string"},
                          "fingerprint": {"type": "object"},
                          "guid": {"type": "string"}
                      },
                      "required": ["text"]
                  }
              },
              {
                  "name": "similarity",
                  "description": "Compare two fingerprints using interpretable component metrics.",
                  "inputSchema": {
                      "type": "object",
                      "properties": {
                          "fingerprint_a": {"type": "object"},
                          "fingerprint_b": {"type": "object"},
                          "guid_a": {"type": "string"},
                          "guid_b": {"type": "string"}
                      }
                  }
              },
              {
                  "name": "get_fingerprint",
                  "description": "Fetch a stored fingerprint by GUID.",
                  "inputSchema": {
                      "type": "object",
                      "properties": {"guid": {"type": "string"}},
                      "required": ["guid"]
                  }
              }
          ]})
}

/// Execute one MCP tool call.
pub fn call_tool(name: &str, args: &Value, config: &LlmConfig) -> Result<Value, String> {
    match name {
        "fingerprint" => {
            let documents = documents_from(args)?;
            let options = FingerprintOptions {
                profile_id: arg_str(args, "profile_id").unwrap_or_else(|| "profile".to_string()),
                author_name: arg_str(args, "author_name").unwrap_or_else(|| "author".to_string()),
                fiction: arg_bool(args, "fiction"),
                excerpt_words: args
                    .get("excerpt_words")
                    .and_then(Value::as_u64)
                    .unwrap_or(1200) as usize,
                allow_scaffold: arg_bool(args, "allow_scaffold").unwrap_or(false),
            };
            let fingerprint = build_fingerprint(&documents, &options, config)?;
            let guid = if arg_bool(args, "store").unwrap_or(false) {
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
            let mut result = json!({"document_count": documents.len()});
            result["fingerprint"] = fingerprint;
            if let Some(guid) = guid {
                result["guid"] = json!(guid);
            }
            Ok(result)
        }
        "apply" => {
            let markdown = arg_str(args, "markdown").ok_or("`markdown` is required")?;
            let fingerprint = fingerprint_from(args)?;
            let options = ApplyOptions {
                fiction: arg_bool(args, "fiction"),
                person: person_from(arg_str(args, "person")),
                author_name: arg_str(args, "author_name"),
                max_retries: args
                    .get("max_retries")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32),
                perplexity: arg_str(args, "perplexity"),
                roster: match args.get("roster") {
                    None => Vec::new(),
                    Some(value) => value
                        .as_array()
                        .ok_or("roster must be an array")?
                        .iter()
                        .map(|v| {
                            v.as_str()
                                .map(str::to_owned)
                                .ok_or("roster entries must be model strings")
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                },
                roster_seed: args.get("roster_seed").and_then(Value::as_u64),
                variance_seed: args.get("variance_seed").and_then(Value::as_u64),
                tunables: args.get("tunables").cloned(),
                humanizer_rules: match args.get("humanizer_rules") { None => Vec::new(), Some(value) => value.as_array().filter(|items| items.iter().all(Value::is_object)).ok_or("humanizer_rules must be an array of objects")?.clone() },
                debug: arg_bool(args, "debug").unwrap_or(false),
            };
            apply_fingerprint(&fingerprint, &markdown, config, &options)
        }
        "parse_humanizer_guidelines" => {
            let raw = arg_str(args, "raw_guidelines").ok_or("raw_guidelines is required")?;
            let system = crate::resources::prompt("humanizer_parse", "system").ok_or("missing guideline system prompt")?;
            let mut user = crate::resources::prompt_group("humanizer_parse").and_then(|g| g.get("user")).cloned().ok_or("missing guideline user prompt")?;
            user["raw_guidelines"] = json!(raw);
            let messages = [crate::llm::Message::system(system), crate::llm::Message::user(user.to_string())];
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
 "properties": {"rules": {"type": "array", "items": {
 "type": "object", "additionalProperties": false,
 "properties": {
 "title": {"type": "string"},
 "problem": {"type": ["string", "null"]},
 "words_to_watch": {"type": "array", "items": {"type": "string"}},
 "category": {"type": ["string", "null"]}
 }, "required": ["title", "problem", "words_to_watch", "category"]
 }}, "notes": {"type": "array", "items": {"type": "string"}}},
 "required": ["rules", "notes"]
 }}
 }));
 }
 let completion = crate::llm::chat_completions(&parser_config, &messages, Some(0.0))?;
            if arg_bool(args, "debug") == Some(true) { eprintln!("[MCP LLM] {}", completion.content); }
            let parsed = crate::llm::parse_json_lenient(&completion.content).ok_or("invalid guideline JSON")?;
            let rules = parsed.as_array().or_else(|| parsed.get("rules").and_then(Value::as_array)).ok_or("missing guideline rules array")?;
            Ok(json!({"rules": rules}))
        }
        "rate" => {
            let input = arg_str(args, "text").ok_or("`text` is required")?;
            let fingerprint = fingerprint_from(args)?;
            let compliance = compute_style_compliance(&fingerprint, &input);
            let score = compliance
                .get("score")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let probability = calibrated_style_match_probability(
                score,
                text::estimate_tokens(&input) as u64,
                0.75,
                0.12,
                250,
            );
            Ok(json!({
                "style_match_probability": probability,
                "compliance": compliance
            }))
        }
        "similarity" => {
            let a = match args.get("fingerprint_a") {
                Some(value) => value.clone(),
                None => {
                    let guid =
                        arg_str(args, "guid_a").ok_or("provide `fingerprint_a` or `guid_a`")?;
                    store::load(&resolve_store_dir(), &guid)?
                }
            };
            let b = match args.get("fingerprint_b") {
                Some(value) => value.clone(),
                None => {
                    let guid =
                        arg_str(args, "guid_b").ok_or("provide `fingerprint_b` or `guid_b`")?;
                    store::load(&resolve_store_dir(), &guid)?
                }
            };
            compute_fingerprint_similarity(&a, &b, None)
        }
        "get_fingerprint" => {
            let guid = arg_str(args, "guid").ok_or("`guid` is required")?;
            store::load(&resolve_store_dir(), &guid)
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

/// Construct a JSON-RPC protocol error, distinct from an MCP tool execution error.
fn error_response(id: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// Handle one JSON-RPC request. Returns `None` for notifications.
pub fn handle_request(request: &Value, config: &LlmConfig) -> Option<Value> {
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
    if id.is_none() {
        return None;
    }
    let id = id.unwrap();
    let empty = json!({});
    let params = request.get("params").unwrap_or(&empty);
    if !params.is_object() {
        return Some(error_response(&id, -32602, "params must be an object"));
    }

    let outcome: Result<Value, (i64, String)> = match method {
        "initialize" => Ok(json!({
        "protocolVersion": params.get("protocolVersion").and_then(Value::as_str)
        .filter(|version| SUPPORTED_PROTOCOLS.contains(version)).unwrap_or(PROTOCOL_VERSION),
                   "serverInfo": {"name": SERVER_NAME, "version": env!("CARGO_PKG_VERSION")},
                   "capabilities": {"tools": {"listChanged": false}}
               })),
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
            // Application failures are reported within the MCP result envelope.
            match call_tool(name, arguments, config) {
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

/// Serve newline-delimited JSON-RPC over stdin/stdout until EOF.
pub fn serve_stdio(config: &LlmConfig) -> Result<(), String> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("stdin error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(request) => handle_request(&request, config),
            Err(e) => Some(error_response(
                &Value::Null,
                -32700,
                &format!("parse error: {e}"),
            )),
        };
        if let Some(response) = response {
            writeln!(stdout, "{response}").map_err(|e| format!("stdout error: {e}"))?;
            stdout.flush().map_err(|e| format!("stdout error: {e}"))?;
        }
    }
    Ok(())
}

/// Locate the byte immediately following the HTTP header terminator.
fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|pos| pos + 4)
}

/// Retrieve a header value using a case-insensitive field-name comparison.
fn header_value(head: &str, name: &str) -> Option<String> {
    for line in head.lines() {
        if let Some((key, value)) = line.split_once(':') {
            if key.trim().eq_ignore_ascii_case(name) {
                return Some(value.trim().to_string());
            }
        }
    }
    None
}

/// Read with an absolute deadline, preventing slow trickles from extending the request indefinitely.
fn read_http_chunk(stream: &mut TcpStream, chunk: &mut [u8], deadline: std::time::Instant) -> Result<usize, String> {
    let remaining = deadline.checked_duration_since(std::time::Instant::now())
        .filter(|duration| !duration.is_zero())
        .ok_or("HTTP request deadline exceeded")?;
    stream.set_read_timeout(Some(remaining)).map_err(|e| e.to_string())?;
    stream.read(chunk).map_err(|e| e.to_string())
}

/// Read one Content-Length-delimited request and return a JSON-RPC response.
fn handle_http_connection(stream: &mut TcpStream, config: &LlmConfig) -> Result<(), String> {
    stream
        .set_read_timeout(Some(HTTP_IO_TIMEOUT))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(HTTP_IO_TIMEOUT))
        .map_err(|e| e.to_string())?;
    let deadline = std::time::Instant::now() + HTTP_IO_TIMEOUT;
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buffer) {
            break pos;
        }
        let read = read_http_chunk(stream, &mut chunk, deadline)?;
        if read == 0 {
            return if buffer.is_empty() { Ok(()) } else { Err("incomplete HTTP request headers".into()) };
        }
        buffer.extend_from_slice(&chunk[..read]);
        // Enforce the cap in the header loop as well as the body loop.
        if buffer.len() > MAX_HTTP_REQUEST {
            return Err("request too large".to_string());
        }
    };
    let head = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let length: usize = header_value(&head, "Content-Length")
        .ok_or("missing Content-Length")?
        .parse()
        .map_err(|_| "invalid Content-Length")?;
    // Reject an oversized declared body before reading any of it.
    if length > MAX_HTTP_REQUEST || header_end.saturating_add(length) > MAX_HTTP_REQUEST {
        return Err("request too large".to_string());
    }
    while buffer.len() < header_end + length {
        let read = read_http_chunk(stream, &mut chunk, deadline)?;
        if read == 0 {
            return Err("incomplete HTTP request body".into());
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.len() > MAX_HTTP_REQUEST {
            return Err("request too large".to_string());
        }
    }
    let end = (header_end + length).min(buffer.len());
    let body = &buffer[header_end..end];

    let payload = match serde_json::from_slice::<Value>(body) {
        Ok(request) => match handle_request(&request, config) {
            Some(response) => response.to_string(),
            None => "{}".to_string(),
        },
        Err(e) => error_response(&Value::Null, -32700, &format!("parse error: {e}")).to_string(),
    };
    let reply = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream
        .write_all(reply.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod http_robustness_tests {
    use super::*;

    fn exchange(request: &[u8]) -> Result<(), String> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(address).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        client.write_all(request).unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        handle_http_connection(&mut server, &LlmConfig::default())
    }

    #[test]
    fn rejects_truncated_headers_and_body() {
        assert!(exchange(b"POST / HTTP/1.1\r\n").unwrap_err().contains("incomplete"));
        assert!(exchange(b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\n{}").unwrap_err().contains("incomplete"));
    }

    #[test]
    fn rejects_oversized_and_invalid_lengths() {
        assert!(exchange(b"POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n").unwrap_err().contains("too large"));
        assert!(exchange(b"POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n").is_err());
        assert!(exchange(b"POST / HTTP/1.1\r\n\r\n").is_err());
    }

    #[test]
    fn expired_deadline_does_not_wait_for_client() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let mut buffer = [0u8; 8];
        assert!(read_http_chunk(&mut server, &mut buffer, std::time::Instant::now()).unwrap_err().contains("deadline"));
    }
}

/// Serve JSON-RPC over a minimal HTTP/1.1 listener (one request per connection).
pub fn serve_http(bind: &str, config: &LlmConfig) -> Result<(), String> {
    let listener = TcpListener::bind(bind).map_err(|e| format!("cannot bind {bind}: {e}"))?;
    println!("{SERVER_NAME} listening on http://{bind}");
    // Bound both concurrent workers and queued connections. Backpressure is
    // applied to the listener when the queue fills rather than spawning
    // an unlimited number of threads.
    const WORKERS: usize = 8;
    let (sender, receiver) = std::sync::mpsc::sync_channel::<TcpStream>(WORKERS * 2);
    let receiver = std::sync::Arc::new(std::sync::Mutex::new(receiver));
    for _ in 0..WORKERS {
        let receiver = receiver.clone();
        let config = config.clone();
        std::thread::spawn(move || loop {
            let stream = {
                let queue = receiver.lock().unwrap_or_else(|e| e.into_inner());
                queue.recv()
            };
            let Ok(mut stream) = stream else { break };
            if let Err(e) = handle_http_connection(&mut stream, &config) {
                eprintln!("request error: {e}");
            }
        });
    }
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => sender.send(stream).map_err(|_| "HTTP workers stopped")?,
            Err(e) => eprintln!("connection error: {e}"),
        }
    }
    Ok(())
}
