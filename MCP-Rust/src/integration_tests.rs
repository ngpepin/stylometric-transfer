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
