//! Prepares the LLM connection defaults that are compiled into the binary.
//!
//! `resources/config.llm.json` is a tracked template. The person building the
//! server puts their own values in `resources/config.llm.private.json`, which
//! overrides it and is not tracked by git. That file may contain a working API
//! key, which must never end up inside an executable that can be copied
//! elsewhere, so credentials are removed here.

use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

const TEMPLATE: &str = "resources/config.llm.json";
const PRIVATE: &str = "resources/config.llm.private.json";

fn read(path: &str) -> Map<String, Value> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    match serde_json::from_str(&raw) {
        Ok(Value::Object(fields)) => fields,
        Ok(_) => panic!("{path} must contain a JSON object"),
        Err(e) => panic!("invalid JSON in {path}: {e}"),
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // The folder, so that creating the private file is noticed as well.
    println!("cargo:rerun-if-changed=resources");
    let mut fields = read(TEMPLATE);
    if Path::new(PRIVATE).exists() {
        fields.extend(read(PRIVATE));
    }
    if fields.get("provider").and_then(Value::as_str) == Some("claude_code") {
        fields.remove("api_key");
        fields.remove("base_url");
    } else if fields.get("api_key").and_then(Value::as_str) != Some("") {
        // A removed key has to be supplied again, and the program says so.
        fields.insert("api_key".into(), "YOUR_KEY_HERE".into());
    }
    // Custom headers usually carry credentials, a roster path is meaningless away
    // from the file that names it, and the commands are paths on this machine, possibly with a key among the arguments.
    for key in ["extra_headers", "roster_file", "claude_command", "local_server", "_comment"] {
        fields.remove(key);
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    std::fs::write(out.join("config.llm.json"), Value::Object(fields).to_string())
        .expect("cannot write the embedded config");
}
