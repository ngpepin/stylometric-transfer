//! Local HTTP mock exercises the actual OpenAI-compatible transport.
use crate::{apply, fingerprint, llm};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;

#[test]
// Exercise the real HTTP client and verify that citation masks survive the rewrite.
fn mocked_rewrite_preserves_protected_content() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(&mut stream);
        let mut length = 0;
        loop {
            let mut line = String::new();
            assert!(reader.read_line(&mut line).unwrap() > 0);
            if line.trim().is_empty() {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse::<usize>().unwrap();
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        let request: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(request["model"], "mock-model");
        assert_eq!(request["temperature"], json!(0.4));
        assert_eq!(request["max_tokens"], 1234);
        assert!(request["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("[[CITATION_0]]"));
        let output = json!({"model":"mock-resolved-model","choices":[{"message":{"content":json!({"final_markdown":"A finding [[CITATION_0]].", "deviations":[]}).to_string()}}],"usage":{"total_tokens":10}}).to_string();
        write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",output.len(),output).unwrap();
    });
    let config = llm::LlmConfig {
        base_url: format!("{}{}{}", "http:", "//", address),
        model: "mock-model".into(),
        temperature: 0.4,
        max_tokens: 1234,
        api_key: "fixture-secret".into(),
        max_retries: 0,
        timeout_seconds: 5,
        ..Default::default()
    };
    let options = apply::ApplyOptions {
        max_retries: Some(0),
        fiction: Some(false),
        ..Default::default()
    };
    let result = apply::apply_fingerprint(&json!({}), "A finding [1].", &config, &options).unwrap();
    server.join().unwrap();
    assert_eq!(result["final_markdown"], "A finding [1].");
    assert_eq!(result["chunk_models"], json!(["mock-model"]));
    assert_eq!(result["llm_usage"][0]["total_tokens"], 10);
    let report = result["deviations"].as_array().unwrap().iter().find(|d| d["rule_or_field"] == "llm_provenance").unwrap();
    let call = &report["calls"][0];
    assert_eq!(call["model"], "mock-model");
    assert_eq!(call["response_model"], "mock-resolved-model");
    assert_eq!(call["temperature"], json!(0.4));
    assert_eq!(call["max_tokens"], 1234);
    assert_eq!(call["max_prompt_tokens"], config.max_prompt_tokens);
    assert_eq!(call["chunk_index"], 1);
    assert_eq!(call["usage"]["total_tokens"], 10);
    assert_eq!(call["status"], "validated");
    assert!(!report.to_string().contains("fixture-secret"));
}

#[test]
// Force the explicit scaffold path with an insufficient prompt budget.
fn scaffold_is_schema_valid() {
    let config = llm::LlmConfig {
        max_prompt_tokens: 1,
        max_retries: 0,
        ..Default::default()
    };
    let documents = [fingerprint::Document {
        title: "fixture".into(),
        text: "A clear and ordinary sentence.".into(),
    }];
    let options = fingerprint::FingerprintOptions {
        allow_scaffold: true,
        ..Default::default()
    };
    let result = fingerprint::build_fingerprint(&documents, &options, &config).unwrap();
    let errors = crate::validate::validate(&result);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
// Compare lexical ranking and spelling consolidation against the Python reference fixture.
fn python_rare_word_reference() {
    let m=crate::measurements::compute_measurements("Quizzical observers notice colour, color, amber, azure, ardent, zealous, placid, patient, xxiii and chairmanchairman. London watches. Placid gardens flourish.");
    let rare = m["lexical_signals"]["rare_words"].as_array().unwrap();
    assert_eq!(
        rare.iter()
            .map(|v| v["word"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec![
            "color",
            "watches",
            "zealous",
            "ardent",
            "amber",
            "flourish",
            "observers",
            "patient",
            "azure",
            "gardens",
            "notice",
            "placid",
            "quizzical",
            "london"
        ]
    );
    assert_eq!(rare[0]["count"], 2);
    let absent = m["lexical_avoidance"]["rare_words"].as_array().unwrap();
    assert_eq!(
        absent
            .iter()
            .take(5)
            .map(|v| v["word"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["have", "not", "from", "all", "his"]
    );
}

#[test]
// Verify complete ordered excerpt coverage and exactly one fewer merge than synthesis calls.
fn mocked_multibatch_merge() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let server = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let (mut synth, mut merges) = (0, 0);
        let mut seen = Vec::new();
        loop {
            let (mut stream, _) = match listener.accept() {
                Ok(s) => s,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if std::time::Instant::now() > deadline {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }
                Err(e) => panic!("{e}"),
            };
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut length = 0;
            loop {
                let mut line = String::new();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                if line.trim().is_empty() {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = v.trim().parse::<usize>().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let req: Value = serde_json::from_slice(&body).unwrap();
            let prompt = req["messages"][1]["content"].as_str().unwrap();
            let output = if let Ok(merge) = serde_json::from_str::<Value>(prompt) {
                merges += 1;
                assert_eq!(merge["measurements"], json!({"fixture":true}));
                assert!(merge["fingerprint_a"].get("measurements").is_none());
                assert!(merge["fingerprint_b"].get("measurements").is_none());
                json!({"merged":merges})
            } else {
                synth += 1;
                let excerpt = prompt
                    .split("EXCERPTS:\n")
                    .nth(1)
                    .unwrap()
                    .split("\n\nSCHEMA_HINT:")
                    .next()
                    .unwrap();
                seen.extend(excerpt.split_whitespace().map(str::to_owned));
                json!({"partial":synth,"measurements":{"wrong":true}})
            };
            let body = json!({"choices":[{"message":{"content":output.to_string()}}]}).to_string();
            write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",body.len(),body).unwrap();
            if seen.len() == 6000 && merges + 1 == synth {
                break;
            }
        }
        (synth, merges, seen)
    });
    let config = llm::LlmConfig {
        base_url: format!("{}{}{}", "http:", "//", address),
        max_prompt_tokens: 4000,
        max_retries: 0,
        timeout_seconds: 5,
        ..Default::default()
    };
    let words: Vec<_> = (0..6000).map(|i| format!("word{i:05}")).collect();
    let result = fingerprint::synthesize_batches(
        &Default::default(),
        &[],
        &json!({"fixture":true}),
        &[words.join(" ")],
        false,
        &config,
    )
    .unwrap();
    let (synth, merges, seen) = server.join().unwrap();
    assert!(synth > 1);
    assert_eq!(merges, synth - 1);
    assert_eq!(seen, words);
    assert_eq!(result["merged"], merges);
}

#[test]
// Check inherited defaults, provider-specific overrides and header merging.
fn provider_roster_inherits_and_overrides() {
    let path = std::env::temp_dir().join(format!("roster-{}.json", uuid::Uuid::new_v4()));
    std::fs::write(&path,json!({"roster":["model-a",{"model":"model-b","base_url":"provider-b","api_key":"fixture-key","max_tokens":123,"extra_headers":{"X-Test":"override"}},{"model":"model-c","think":null,"reasoning_effort":""},{"model":"model-d","think":false,"reasoning_effort":"low"}]}).to_string()).unwrap();
    let mut base = llm::LlmConfig {
        extra_headers: vec![
            ("X-Test".into(), "base".into()),
            ("X-Other".into(), "keep".into()),
        ],
        think: Some(true),
        reasoning_effort: Some("xhigh".into()),
        ..Default::default()
    };
    base.providers = base.load_roster(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let entries = base.model_roster(&[]).unwrap();
    assert_eq!(entries.len(), 4);
    assert_eq!(entries[0].base_url, base.base_url);
    assert_eq!(entries[1].base_url, "provider-b");
    assert_eq!(entries[1].api_key, "fixture-key");
    assert_eq!(entries[1].max_tokens, 123);
    assert!(entries[1]
        .extra_headers
        .contains(&("X-Other".into(), "keep".into())));
    assert!(entries[1]
        .extra_headers
        .contains(&("X-Test".into(), "override".into())));
    // Missing or blank think/reasoning_effort overrides inherit the base config.
    for entry in &entries[..3] {
        assert_eq!(entry.think, Some(true));
        assert_eq!(entry.reasoning_effort, Some("xhigh".into()));
    }
    assert_eq!(entries[2].model, "model-c");
    assert_eq!(entries[3].think, Some(false));
    assert_eq!(entries[3].reasoning_effort, Some("low".into()));
    assert_eq!(
        base.model_roster(&["model-b".into()]).unwrap()[0].base_url,
        "provider-b"
    );
    assert!(base.model_roster(&["unconfigured-model".into()]).is_err());
    assert!(base.model_roster(&[base.model.clone()]).is_ok());
    assert!(base.default_roster_enabled());
    let (enabled, selected) = base.resolve_apply_roster(Some(false), &[], None).unwrap();
    assert!(!enabled);
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].model, base.model);
    base.roster_enabled = Some(false);
    assert!(!base.default_roster_enabled());
    assert_eq!(base.resolve_apply_roster(Some(true), &[], None).unwrap().1.len(), 4);
    assert_eq!(base.resolve_apply_roster(None, &["model-b".into(), "model-a".into()], Some(0)).unwrap().1.iter().map(|p| p.model.as_str()).collect::<Vec<_>>(), vec!["model-b", "model-a"]);
    assert!(!base.resolve_apply_roster(None, &[], None).unwrap().0);
    assert!(llm::LlmConfig::default().resolve_apply_roster(Some(true), &[], None).is_err());
    assert!(llm::LlmConfig::parse(r#"{"roster_enabled":"false"}"#).is_err());
}

#[test]
// The program that loads a model belongs to one address and is not used for another.
fn roster_entries_inherit_the_local_server_of_their_address_only() {
    let base = llm::LlmConfig::parse(&json!({
        "base_url": "http://127.0.0.1:18080/v1", "api_key": "", "model": "local",
        "local_server": {"command": ["llama-server"], "min_free_vram_mib": 9000},
    }).to_string()).unwrap();
    let path = std::env::temp_dir().join(format!("roster-{}.json", uuid::Uuid::new_v4()));
    std::fs::write(&path, json!([
        "same-server",
        {"model": "elsewhere", "base_url": "https://api.example.com/v1"},
        {"model": "claude", "provider": "claude_code"},
        {"model": "other-port", "base_url": "http://127.0.0.1:18081/v1", "local_server": {"command": ["other"], "min_free_vram_mib": 1}},
    ]).to_string()).unwrap();
    let entries = base.load_roster(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let commands: Vec<_> = entries.iter().map(|entry| entry.local_server.as_ref().map(|server| server.command[0].as_str())).collect();
    assert_eq!(commands, [Some("llama-server"), None, None, Some("other")]);
}

#[test]
#[ignore = "requires configured live LLM endpoint"]
// Opt-in integration test; schema diagnostics are reported but not asserted here.
fn live_llm_workflow() {
    let path = std::env::var("LLM_SMOKE_CONFIG").expect("LLM_SMOKE_CONFIG required");
    let mut cfg = llm::LlmConfig::load(std::path::Path::new(&path)).unwrap();
    cfg.max_retries = 0;
    cfg.timeout_seconds = std::env::var("LLM_SMOKE_TIMEOUT_SECONDS")
        .map(|value| {
            value
                .parse::<u64>()
                .expect("LLM_SMOKE_TIMEOUT_SECONDS must be a positive integer")
        })
        .unwrap_or_else(|_| cfg.timeout_seconds.max(1200));
    assert!(cfg.timeout_seconds > 0);
    println!("Live LLM request timeout: {} seconds", cfg.timeout_seconds);
    cfg.think = Some(false);
    let completion = llm::chat_completions(
        &cfg,
        &[llm::Message::user("Reply with OK only.")],
        Some(0.0),
    )
    .unwrap();
    assert!(!completion.content.trim().is_empty());
    println!("Live transport passed");
    let docs=[fingerprint::Document{title:"Synthetic observations".into(),text:"Rain fell overnight. By morning the garden was wet, but the paths were clear. We counted three birds near the fence. The air was cool; the sky was bright. Later, the clouds returned and the wind stirred the leaves.".into()}];
    let fp = fingerprint::build_fingerprint(
        &docs,
        &fingerprint::FingerprintOptions {
            fiction: Some(false),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    assert!(fp["measurements"].is_object());
    assert!(fp["targets"].is_object());
    println!("Live fingerprint synthesis passed");
    let result = apply::apply_fingerprint(
        &fp,
        "The garden received rain overnight. Three birds were observed near the fence [1].",
        &cfg,
        &apply::ApplyOptions {
            max_retries: Some(0),
            fiction: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(result["final_markdown"].as_str().unwrap().contains("[1]"));
    assert!(result["compliance"]["score"].is_number());
    println!(
        "Live fingerprint and rewrite succeeded; schema errors: {:?}",
        crate::validate::validate(&fp)
    );
}

#[test]
fn mocked_large_document_respects_prompt_budget() {
 use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
 use std::time::Duration;
 let listener = TcpListener::bind("127.0.0.1:0").unwrap();
 let address = listener.local_addr().unwrap();
 listener.set_nonblocking(true).unwrap();
 let stop = Arc::new(AtomicBool::new(false));
 let worker_stop = stop.clone();
 let server = std::thread::spawn(move || {
 let mut calls = 0;
 while !worker_stop.load(Ordering::Relaxed) {
 let (mut stream, _) = match listener.accept() {
 Ok(connection) => connection,
 Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
 std::thread::sleep(Duration::from_millis(5));
 continue;
 }
 Err(error) => panic!("{error}"),
 };
 stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
 let mut reader = BufReader::new(&mut stream);
 let mut length = 0;
 loop {
 let mut line = String::new();
 assert!(reader.read_line(&mut line).unwrap() > 0);
 if line.trim().is_empty() { break; }
 if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
 length = value.trim().parse::<usize>().unwrap();
 }
 }
 let mut body = vec![0; length];
 reader.read_exact(&mut body).unwrap();
 let request: Value = serde_json::from_slice(&body).unwrap();
 let messages = request["messages"].as_array().unwrap();
 assert!(crate::text::estimate_tokens_for_messages(messages.iter().map(|m| m["content"].as_str().unwrap())) <= 24000);
 let source = messages[1]["content"].as_str().unwrap().split_once("TEXT_TO_REWRITE:\n").unwrap().1;
 let source = source.split("\nCONTROLLER_OVERLAY:").next().unwrap().split("\n\nVARIATION_PROFILE").next().unwrap();
 let output = json!({"choices":[{"message":{"content":json!({"final_markdown":source,"deviations":[]}).to_string()}}]}).to_string();
 write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",output.len(),output).unwrap();
 calls += 1;
 }
 calls
 });
 let config = llm::LlmConfig {
 base_url: format!("http://{address}"), model: "mock-model".into(),
 max_prompt_tokens: 24000, max_tokens: 24000, max_retries: 0,
 timeout_seconds: 5, ..Default::default()
 };
 let fingerprint = json!({"derived_instructions": {"fixture": "style guidance ".repeat(4200)}});
 let mut tunables = crate::resources::tunables().clone();
 tunables["chunking"]["max_input_tokens"] = json!(10000);
 tunables["humanizer_variance"]["enabled"] = json!(false);
 tunables["humanization_controller"]["enabled"] = json!(false);
 let options = apply::ApplyOptions { max_retries: Some(0), fiction: Some(false), tunables: Some(tunables), ..Default::default() };
 let paragraph = "Evidence supports this finding. The measurements remain consistent across repeated observations. ".repeat(25);
 let markdown = (0..100).map(|i| format!("Section {i}. {paragraph} [1].")).collect::<Vec<_>>().join("\n\n");
 let result = apply::apply_fingerprint(&fingerprint, &markdown, &config, &options);
 stop.store(true, Ordering::Relaxed);
 let calls = server.join().unwrap();
 let result = result.unwrap();
 assert!(calls > 6);
 assert_eq!(result["chunks"].as_u64().unwrap() as usize, calls);
 assert!(!result["deviations"].as_array().unwrap().iter().any(|d| d["rule_or_field"] == "apply.chunk"));
 let final_text = result["final_markdown"].as_str().unwrap();
 assert_eq!(final_text.matches("[1]").count(), 100);
 assert_eq!(final_text.split_whitespace().collect::<Vec<_>>(), markdown.split_whitespace().collect::<Vec<_>>());
}

/// Run a rewrite against a stand-in for the model and return the result and the prompts it got.
fn run_with_model(
    fingerprint: &Value,
    markdown: &str,
    tunables: Value,
    options: apply::ApplyOptions,
    answer: impl Fn(usize, &str) -> Value + Send + 'static,
) -> (Value, Vec<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut prompts: Vec<String> = Vec::new();
        loop {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut length = 0;
            loop {
                let mut line = String::new();
                // A connection without a request ends the test.
                if reader.read_line(&mut line).unwrap() == 0 {
                    return prompts;
                }
                if line.trim().is_empty() {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse::<usize>().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let request: Value = serde_json::from_slice(&body).unwrap();
            let prompt = request["messages"][1]["content"].as_str().unwrap().to_string();
            let content = answer(prompts.len(), &prompt).to_string();
            prompts.push(prompt);
            let output = json!({"choices": [{"message": {"content": content}}]}).to_string();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", output.len(), output).unwrap();
        }
    });
    let config = llm::LlmConfig {
        base_url: format!("http://{address}"),
        model: "mock-model".into(),
        max_retries: 0,
        max_prompt_tokens: 60000,
        max_tokens: 60000,
        timeout_seconds: 5,
        ..Default::default()
    };
    let options = apply::ApplyOptions { fiction: Some(false), tunables: Some(tunables), ..options };
    let result = apply::apply_fingerprint(fingerprint, markdown, &config, &options);
    drop(std::net::TcpStream::connect(address).unwrap());
    (result.unwrap(), server.join().unwrap())
}

fn rewritten(markdown: impl Into<String>) -> Value {
    json!({"final_markdown": markdown.into(), "deviations": [{"rule_or_field": "meaning_check", "reason": "claimed by the model"}]})
}

/// The text that a prompt asks to rewrite.
fn source_of(prompt: &str) -> String {
    let source = prompt.split_once("TEXT_TO_REWRITE:\n").unwrap().1;
    source.split("\nCONTROLLER_OVERLAY:").next().unwrap().split("\n\nVARIATION_PROFILE").next().unwrap().to_string()
}

fn notes<'a>(result: &'a Value, rule: &str) -> Vec<&'a Value> {
    result["deviations"].as_array().unwrap().iter().filter(|note| note["rule_or_field"] == rule).collect()
}

fn no_retry() -> apply::ApplyOptions {
    apply::ApplyOptions { max_retries: Some(0), ..Default::default() }
}

#[test]
fn attempt_that_keeps_the_meaning_wins() {
    let source = "The archive holds 40 letters, and some of them may be genuine. Nobody has read the last page yet.";
    let wrong = source.replace("40", "400").replace("may be", "are");
    let fingerprint = json!({"measurements": crate::measurements::compute_measurements(&"A short one; then, at last, a longer sentence came! ".repeat(9))});
    let tunables = json!({"style_retry": {"threshold": 1.0}, "humanizer_variance": {"enabled": false}});
    let once = || apply::ApplyOptions { max_retries: Some(1), ..Default::default() };
    let kinds = |list: &Value| -> Vec<String> { list.as_array().unwrap().iter().map(|c| c["kind"].as_str().unwrap().to_string()).collect() };

    let (good, bad) = (source.replace("The archive holds", "In the archive are"), wrong.clone());
    let (result, prompts) =
        run_with_model(&fingerprint, source, tunables.clone(), once(), move |call, _| rewritten(if call == 0 { &good } else { &bad }));
    assert_eq!(prompts.len(), 2);
    assert!(result["final_markdown"].as_str().unwrap().contains("40 letters"));
    // A model cannot fill in the server's own report.
    assert!(notes(&result, "meaning_check").is_empty());
    assert_eq!(result["checks"]["sentences_to_compare"], 0);

    let bad = wrong.clone();
    let (result, prompts) = run_with_model(&fingerprint, source, tunables.clone(), once(), move |_, _| rewritten(&bad));
    assert!(prompts[1].contains("\"meaning_check\":[{\"detail\":\"lost: 40; new: 400\""), "{}", prompts[1]);
    assert_eq!(kinds(&notes(&result, "meaning_check")[0]["changes"]), ["number", "certainty"]);
    assert_eq!(result["checks"]["sentences_to_compare"], 2);

    let off = json!({"rewrite_checks": {"meaning": false}});
    let (result, _) = run_with_model(&fingerprint, source, off, no_retry(), move |_, _| rewritten(&wrong));
    assert!(notes(&result, "meaning_check").is_empty() && result["checks"]["sentences_to_compare"].is_null());
}

#[test]
fn banned_words_are_corrected_once_and_reported() {
    let source = "The archive holds 40 letters. The clerk looks at each page with care.";
    let rewrite = "The archive holds a trove of 40 letters. The clerk delves into each page with care.";
    let fingerprint = json!({"lexicon": {"avoid_words": ["delves", "trove"]}});
    let answer = move |_: usize, prompt: &str| {
        if !prompt.contains("all_banned_terms\":[") {
            return rewritten(rewrite);
        }
        json!({"sentences": [{"id": 1, "sentence": "The archive holds 41 letters."}, {"id": 2, "sentence": "The clerk looks into each page with care."}]})
    };
    let quiet = json!({"humanizer_variance": {"enabled": false}});
    let (result, prompts) = run_with_model(&fingerprint, source, quiet.clone(), no_retry(), answer);
    assert_eq!(prompts.len(), 2);
    // The first correction changes a number, so it is not used.
    assert_eq!(result["final_markdown"], rewrite.replace("delves", "looks"));
    let note = notes(&result, "lexicon.avoid_words")[0];
    assert_eq!((&note["found"], &note["sentences_corrected"]), (&json!(["delves", "trove"]), &json!(1)));
    assert_eq!((&note["remaining"][0]["terms"], &result["checks"]["banned_words_left"]), (&json!(["trove"]), &json!(["trove"])));
    let calls = notes(&result, "llm_provenance")[0]["calls"].as_array().unwrap();
    assert_eq!(calls.iter().map(|call| call["purpose"].as_str().unwrap()).collect::<Vec<_>>(), ["rewrite", "banned_word_repair"]);

    let mut off = quiet;
    off["rewrite_checks"] = json!({"repair_banned_words": false});
    let (result, prompts) = run_with_model(&fingerprint, source, off, no_retry(), answer);
    assert_eq!((&result["final_markdown"], prompts.len()), (&json!(rewrite), 1));
}

#[test]
fn passages_that_clearly_fit_are_left_alone() {
    let fixture: Value = serde_json::from_str(include_str!("../testdata/style_profile.json")).unwrap();
    let corpus = fixture["corpus"].as_str().unwrap();
    let mut fingerprint = json!({"measurements": crate::measurements::compute_measurements(corpus)});
    crate::style_profile::add_to(&mut fingerprint, corpus);
    let story = corpus.split("\n\n# ").next().unwrap().trim();
    let plain = "The council met on Tuesday. It voted on the roof. The vote passed. ".repeat(12);
    let document = format!("{story}\n\n## Minutes\n\n{}\n", plain.trim());
    let answer = |_: usize, prompt: &str| rewritten(source_of(prompt).replace("council", "board"));
    let mut tunables = json!({"humanizer_variance": {"enabled": false}, "humanizer_mandatory": {"force_local_spelling_rules": "none"}});
    let (result, prompts) = run_with_model(&fingerprint, &document, tunables.clone(), no_retry(), answer);
    assert_eq!(result["checks"]["passages_kept"], 0);
    assert!(prompts[0].contains("COUNT_GOALS"));

    tunables["keep_fitting"] = json!({"min_corpus_segments": 2, "min_words": 200, "min_probability": 0.5, "max_spreads_away": 9});
    tunables["count_goals"] = json!({"enabled": false});
    let (result, prompts) = run_with_model(&fingerprint, &document, tunables.clone(), no_retry(), answer);
    let kept = notes(&result, "kept_passages")[0]["passages"].as_array().unwrap();
    assert!(!kept.is_empty());
    assert_eq!(result["checks"]["passages_kept"].as_u64().unwrap() as usize, kept.len());
    assert_eq!(result["final_markdown"], document.replace("council", "board"));
    let first = story.lines().find(|line| line.len() > 300).unwrap();
    let sources: String = prompts.iter().map(|prompt| source_of(prompt)).collect();
    assert!(!sources.contains(&first[..200]));
    assert!(prompts.iter().any(|prompt| prompt.contains("KEPT_PASSAGES")) && !prompts[0].contains("COUNT_GOALS"));
    // Kept passages are the author's prose, so they count in the final score.
    let measured = result["compliance"]["output_measurements"]["totals"]["total_words_est"].as_u64().unwrap();
    assert!(measured as usize > crate::text::word_count(&plain) + 400, "{measured}");

    let third = apply::ApplyOptions { person: Some(apply::PersonOverride::Third), ..no_retry() };
    let (result, _) = run_with_model(&fingerprint, &document, tunables, third, answer);
    assert_eq!(result["checks"]["passages_kept"], 0);
}
