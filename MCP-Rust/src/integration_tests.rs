//! Local HTTP mock exercises the actual OpenAI-compatible transport.
use crate::{apply, fingerprint, llm};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;

#[test]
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
        assert!(request["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("[[CITATION_0]]"));
        let output = json!({"choices":[{"message":{"content":json!({"final_markdown":"A finding [[CITATION_0]].", "deviations":[]}).to_string()}}],"usage":{"total_tokens":10}}).to_string();
        write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",output.len(),output).unwrap();
    });
    let config = llm::LlmConfig {
        base_url: format!("{}{}{}", "http:", "//", address),
        model: "mock-model".into(),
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
}

#[test]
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
