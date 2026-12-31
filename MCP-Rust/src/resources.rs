//! Self-contained embedded resources.
//!
//! Every configuration artifact this server needs is compiled into the binary
//! from `MCP-Rust/resources/`. Nothing is read from the Python implementation at
//! runtime: the data files live in this crate and are embedded with
//! `include_str!`, so the binary is fully standalone.

use once_cell::sync::Lazy;
use serde_json::{json, Value};
use std::collections::HashMap;

/// Bundled default LLM connection config.
///
/// `build.rs` writes it from the tracked template `resources/config.llm.json`
/// with the builder's own `config.llm.private.json` on top, and always removes
/// the credentials. A real key comes from a settings file read at run time.
pub const LLM_CONFIG_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/config.llm.json"));
/// The tracked settings template, which holds placeholders only.
pub const LLM_TEMPLATE_JSON: &str = include_str!("../resources/config.llm.json");

/// Bundled prompt templates (`resources/prompts.json`).
pub const PROMPTS_JSON: &str = include_str!("../resources/prompts.json");
/// Bundled fingerprint schema used by the standalone structural validator.
pub const FINGERPRINT_SCHEMA_JSON: &str =
    include_str!("../resources/style_fingerprint_schema.json");
/// Bundled runtime tunables (`resources/config.tunables.json`).
pub const TUNABLES_JSON: &str = include_str!("../resources/config.tunables.json");
/// Bundled locale spelling rules (`resources/config.local_spelling_rules.json`).
pub const SPELLING_RULES_JSON: &str = include_str!("../resources/config.local_spelling_rules.json");
/// What author profiles compare (`resources/config.style_metrics.json`).
pub const STYLE_METRICS_JSON: &str = include_str!("../resources/config.style_metrics.json");
/// Statistics of the reference writers (`resources/config.style_reference.json`).
pub const STYLE_REFERENCE_JSON: &str = include_str!("../resources/config.style_reference.json");
/// Word lists for the checks after a rewrite (`resources/config.rewrite_checks.json`).
pub const REWRITE_CHECKS_JSON: &str = include_str!("../resources/config.rewrite_checks.json");
/// Bundled emoji-to-text table (`resources/emoji-substitutions.json`).
pub const EMOJI_SUBSTITUTIONS_JSON: &str = include_str!("../resources/emoji-substitutions.json");
/// Bundled global avoid list, one entry per line (`resources/config.avoid.txt`).
pub const AVOID_TXT: &str = include_str!("../resources/config.avoid.txt");
/// Bundled common-word list, one entry per line (`resources/config.common_words.txt`).
pub const COMMON_WORDS_TXT: &str = include_str!("../resources/config.common_words.txt");
/// Bundled entity blacklist, one entry per line (`resources/config.entity_blacklist.txt`).
pub const ENTITY_BLACKLIST_TXT: &str = include_str!("../resources/config.entity_blacklist.txt");

/// Parsed prompts, loaded once.
pub static PROMPTS: Lazy<Value> =
    Lazy::new(|| serde_json::from_str(PROMPTS_JSON).expect("embedded prompts.json is valid JSON"));

/// Parsed tunables, loaded once.
pub static TUNABLES: Lazy<Value> = Lazy::new(|| {
    serde_json::from_str(TUNABLES_JSON).expect("embedded config.tunables.json is valid JSON")
});

/// Parsed locale spelling rules, loaded once.
pub static SPELLING_RULES: Lazy<Value> = Lazy::new(|| {
    serde_json::from_str(SPELLING_RULES_JSON)
        .expect("embedded config.local_spelling_rules.json is valid JSON")
});

/// Text equivalents for single-character emoji; an empty value means "remove".
pub fn emoji_substitutions() -> &'static HashMap<char, String> {
    static TABLE: Lazy<HashMap<char, String>> = Lazy::new(|| {
        let table: Value = serde_json::from_str(EMOJI_SUBSTITUTIONS_JSON)
            .expect("embedded emoji-substitutions.json is valid JSON");
        table
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(emoji, entry)| {
                let mut chars = emoji.chars().filter(|c| *c != '\u{FE0F}');
                let symbol = chars.next().filter(|_| chars.next().is_none())?;
                Some((symbol, entry["replacement"].as_str()?.to_string()))
            })
            .collect()
    });
    &TABLE
}

/// Parse every embedded resource eagerly so a malformed build artifact fails
/// fast at startup rather than panicking on the first tool call.
pub fn prewarm() -> Result<(), String> {
    // Validate raw JSON before accessing Lazy values, whose initializers expect
    // valid embedded data. This reports malformed resources without panicking.
    for (name, raw) in [
        ("prompts.json", PROMPTS_JSON),
        ("config.tunables.json", TUNABLES_JSON),
        ("config.local_spelling_rules.json", SPELLING_RULES_JSON),
        ("config.llm.json", LLM_CONFIG_JSON),
        ("emoji-substitutions.json", EMOJI_SUBSTITUTIONS_JSON),
    ] {
        let parsed: Value =
            serde_json::from_str(raw).map_err(|e| format!("embedded {name} is invalid: {e}"))?;
        if !parsed.is_object() {
            return Err(format!("embedded {name} must be a JSON object"));
        }
    }
    if !PROMPTS.is_object() {
        return Err("embedded prompts.json must be a JSON object".into());
    }
    if !TUNABLES.is_object() {
        return Err("embedded config.tunables.json must be a JSON object".into());
    }
    if !SPELLING_RULES.is_object() {
        return Err("embedded config.local_spelling_rules.json must be a JSON object".into());
    }
    let schema: Value = serde_json::from_str(FINGERPRINT_SCHEMA_JSON)
        .map_err(|e| format!("embedded style_fingerprint_schema.json is invalid: {e}"))?;
    if !schema.is_object() {
        return Err("embedded fingerprint schema must be a JSON object".into());
    }
    crate::style_profile::check_resources()?;
    crate::rewrite_checks::check_resources()
}

/// Return a prompt group (`fingerprint`, `apply`, `repair_json`, ...) by name.
pub fn prompt_group(name: &str) -> Option<&'static Value> {
    PROMPTS.get(name)
}

/// Return a single prompt template field, e.g. `prompt("apply", "system")`.
pub fn prompt(group: &str, field: &str) -> Option<&'static str> {
    PROMPTS.get(group)?.get(field)?.as_str()
}

/// Return the embedded tunables document.
pub fn tunables() -> &'static Value {
    &TUNABLES
}

/// Overlay caller-supplied tunables on the embedded document.
///
/// Objects merge key by key, so a caller can change one threshold without
/// losing every other default. Any other value replaces the embedded one.
pub fn merge_tunables(overrides: Option<&Value>) -> Result<Value, String> {
    fn overlay(base: &mut Value, changes: &Value) {
        match (base, changes) {
            (Value::Object(base), Value::Object(changes)) => {
                for (key, value) in changes {
                    overlay(base.entry(key.clone()).or_insert(Value::Null), value);
                }
            }
            (base, changes) => *base = changes.clone(),
        }
    }
    let mut merged = TUNABLES.clone();
    match overrides {
        Some(changes) if !changes.is_object() => Err("tunables must be a JSON object".into()),
        Some(changes) => {
            overlay(&mut merged, changes);
            Ok(merged)
        }
        None => Ok(merged),
    }
}

/// Return a nested tunables value by key path.
pub fn tunable(path: &[&str]) -> Option<&'static Value> {
    let mut cur = &*TUNABLES;
    for key in path {
        cur = cur.get(*key)?;
    }
    Some(cur)
}

/// Read a numeric tunable with a fallback.
pub fn tunable_f64(path: &[&str], default: f64) -> f64 {
    tunable(path).and_then(Value::as_f64).unwrap_or(default)
}

/// Read an integer tunable with a fallback.
pub fn tunable_u64(path: &[&str], default: u64) -> u64 {
    tunable(path).and_then(Value::as_u64).unwrap_or(default)
}

/// Split a one-entry-per-line list into trimmed non-empty lines.
fn lines(text: &str) -> Vec<String> {
    text.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.to_string())
        .collect()
}

/// Embedded global avoid list (literal entries, no normalization).
pub fn avoid_entries() -> Vec<String> {
    lines(AVOID_TXT)
}

/// Embedded common-word list (`word` or `word <zipf>`).
///
/// Used by measurements for lexical-avoidance signals.
pub fn common_words() -> Vec<String> {
    lines(COMMON_WORDS_TXT)
}

/// Embedded entity blacklist entries.
///
/// Used by measurements for proper-name suppression.
pub fn entity_blacklist() -> Vec<String> {
    lines(ENTITY_BLACKLIST_TXT)
}

/// Embedded avoid list as a JSON array (handy for prompt injection).
pub fn avoid_json() -> Value {
    json!(avoid_entries())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_config_never_contains_credentials() {
        let config: Value = serde_json::from_str(LLM_CONFIG_JSON).unwrap();
        // Deliberately not `assert_eq!`: a failure must not print the key.
        let key = config.get("api_key").and_then(Value::as_str).unwrap_or_default();
        assert!(key.is_empty() || key == "YOUR_KEY_HERE", "the embedded api_key is a real key");
        assert!(config.get("extra_headers").is_none() && config.get("claude_command").is_none());
        assert!(crate::llm::validate_config(&crate::llm::LlmConfig::embedded_default()).is_ok());
    }

    #[test]
    fn settings_template_asks_for_the_user_values() {
        let template: Value = serde_json::from_str(LLM_TEMPLATE_JSON).unwrap();
        assert_eq!(
            crate::settings::connection_problems(&template),
            ["api_key still holds the template text", "model still holds the template text"]
        );
    }

    #[test]
    fn partial_tunables_keep_the_other_defaults() {
        let merged = merge_tunables(Some(
            &json!({"style_retry": {"threshold": 0.9}, "extra": 1}),
        ))
        .unwrap();
        assert_eq!(merged["style_retry"]["threshold"], 0.9);
        assert_eq!(
            merged["style_retry"]["max_retries"],
            tunables()["style_retry"]["max_retries"]
        );
        assert_eq!(merged["chunking"], tunables()["chunking"]);
        assert_eq!(merged["extra"], 1);
        assert_eq!(&merge_tunables(None).unwrap(), tunables());
        assert!(merge_tunables(Some(&json!([]))).is_err());
    }
}
