//! Finds, reads and checks the LLM settings files.
//!
//! `X.json` is a tracked template and `X.private.json` beside it holds the
//! user's own values, which override it key by key. `common.py` implements the
//! same rules for the Python tools, so change both together.

use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::Value;
use std::path::{Path, PathBuf};

pub const CONFIG_FILENAME: &str = "config.llm.json";
/// Start of every message about settings the user still has to fill in.
pub const NOT_CONFIGURED: &str = "The LLM settings are not set up yet";
const ROSTER_NOT_CONFIGURED: &str = "The model roster is not set up yet";

/// Text that a template leaves for the user to replace.
static PLACEHOLDER: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"(?i)^<.*>$|^\$\{?\w+\}?$|^(?:sk-)?(?:x{3,}|\.{3,}|\*{3,}|todo|fixme|placeholder)$",
        r"|(?:^|[/.@-])your[_-]|(?:replace|change)[_ -]?(?:me|this)\b|^(?:your|insert|enter|replace) .+|[_ -]here$",
    ))
    .expect("valid placeholder pattern")
});

/// Name the private file that overrides a settings file.
pub fn private_path(path: &Path) -> Option<PathBuf> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".json")?;
    (!stem.ends_with(".private")).then(|| path.with_file_name(format!("{stem}.private.json")))
}

/// Tell whether a private file overrides this settings file.
pub fn has_private(path: &Path) -> bool {
    private_path(path).is_some_and(|private| private.exists())
}

fn read_file(path: &Path) -> Result<Value, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read config {}: {e}", path.display()))?;
    // serde_json reports a position only for syntax errors, never the contents.
    serde_json::from_str(&raw).map_err(|e| format!("invalid config JSON {}: {e}", path.display()))
}

/// Read settings, with `X.private.json` overriding `X.json` key by key.
pub fn read(path: &Path) -> Result<Value, String> {
    // Naming the private file itself still loads the template beneath it.
    let shared = path
        .file_name()
        .and_then(|name| name.to_str()?.strip_suffix(".private.json"))
        .map(|stem| path.with_file_name(format!("{stem}.json")))
        .filter(|shared| shared.exists() && path.exists());
    let path = shared.as_deref().unwrap_or(path);
    let Some(private) = private_path(path).filter(|private| private.exists()) else {
        return read_file(path);
    };
    let over = read_file(&private)?;
    if !path.exists() {
        return Ok(over);
    }
    match (read_file(path)?, over) {
        (Value::Object(mut base), Value::Object(over)) => {
            base.extend(over);
            Ok(Value::Object(base))
        }
        (_, over) => Ok(over),
    }
}

/// Tell whether a setting still holds template text.
pub fn is_placeholder(value: &str) -> bool {
    PLACEHOLDER.is_match(value.trim())
}

/// List what is missing from the settings that a provider needs.
pub fn connection_problems(settings: &Value) -> Vec<String> {
    let provider = settings["provider"].as_str().unwrap_or_default().trim().to_ascii_lowercase();
    let keys: &[&str] = match provider.as_str() {
        "" | "openai_compatible" => &["api_key", "base_url", "model"],
        "claude_code" => &["model", "claude_command"],
        // Rejected with its own message when the settings are parsed.
        _ => return Vec::new(),
    };
    let mut problems = Vec::new();
    for key in keys {
        // A server without authentication is configured with a blank key.
        let may_be_blank =
            *key == "claude_command" || (*key == "api_key" && settings.get(key).is_some());
        let problem = match settings.get(key) {
            None | Some(Value::Null) if may_be_blank => continue,
            None | Some(Value::Null) => "is missing",
            Some(Value::String(text)) if text.is_empty() && may_be_blank => continue,
            Some(Value::String(text)) if text.is_empty() => "is missing",
            Some(Value::String(text)) if text.trim().is_empty() => "is blank",
            Some(Value::String(text)) if is_placeholder(text) => "still holds the template text",
            Some(Value::String(text)) if *key == "base_url" => {
                let text = text.trim();
                let host = text.strip_prefix("http://").or_else(|| text.strip_prefix("https://"));
                if host.is_some_and(|host| !host.is_empty() && !host.starts_with('/')) {
                    continue;
                }
                "must start with http:// or https://"
            }
            Some(Value::String(_)) => continue,
            Some(_) => "must be text",
        };
        problems.push(format!("{key} {problem}"));
    }
    problems
}

/// Explain how to fill in the LLM settings. Never includes a setting's value.
///
/// Files are named without their folder because MCP clients see this text.
pub fn message(problems: &[String], path: Option<&Path>) -> String {
    let place = match path {
        None => format!(
            "a file named config.llm.private.json in the folder the server starts in, or in a file passed with --config ({CONFIG_FILENAME} shows the format)"
        ),
        Some(path) => own_file(path),
    };
    format!(
        "{NOT_CONFIGURED}: {}. Put your own values in {place}, then restart the server. \
         For an OpenAI-compatible service: {{\"api_key\": \"...\", \"base_url\": \"https://.../v1\", \"model\": \"...\"}}, \
         with \"api_key\": \"\" if the server needs none. To use a Claude plan through Claude Code, without a key: \
         {{\"provider\": \"claude_code\", \"model\": \"claude-opus-5-6\"}}.",
        problems.join("; ")
    )
}

/// Explain how to fill in a model roster.
pub fn roster_message(problems: &[String], path: &Path) -> String {
    format!(
        "{ROSTER_NOT_CONFIGURED}: {}. Put your own \"roster\" list in {}, then restart the server. \
         Entries inherit whatever they leave out from the main LLM settings.",
        problems.join("; "),
        own_file(path)
    )
}

/// Name the file that the user should edit.
fn own_file(path: &Path) -> String {
    let name = |path: &Path| path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let file = name(path);
    // Only the tracked templates must stay as they are; any other file is the user's own.
    match private_path(path) {
        Some(private) if file == CONFIG_FILENAME || file == "config.llm.roster.json" => {
            format!("{}, which goes next to {file} and overrides it", name(&private))
        }
        _ => file,
    }
}

/// Tell whether an error means that the user has to fill in settings first.
pub fn is_setup_error(error: &str) -> bool {
    error.starts_with(NOT_CONFIGURED) || error.starts_with(ROSTER_NOT_CONFIGURED)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::LlmConfig;
    use serde_json::json;

    struct Folder(PathBuf);
    impl Folder {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("stylometric-settings-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn write(&self, name: &str, value: &Value) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, value.to_string()).unwrap();
            path
        }
    }
    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn naming_the_private_file_keeps_the_template() {
        let folder = Folder::new();
        let private = folder.write("c.private.json", &json!({"model": "mine"}));
        assert_eq!(read(&private).unwrap(), json!({"model": "mine"}));
        folder.write("c.json", &json!({"model": "YOUR_MODEL_HERE", "max_prompt_tokens": 9}));
        assert_eq!(read(&private).unwrap(), json!({"model": "mine", "max_prompt_tokens": 9}));
    }

    fn template() -> Value {
        serde_json::from_str(crate::resources::LLM_TEMPLATE_JSON).unwrap()
    }

    #[test]
    fn private_file_overrides_the_template_key_by_key() {
        let folder = Folder::new();
        let path = folder.write("config.llm.json", &template());
        folder.write("config.llm.private.json", &json!({"api_key": "k", "model": "mine"}));
        let cfg = LlmConfig::load(&path).unwrap();
        assert!(cfg.require_ready().is_ok());
        assert_eq!((cfg.model.as_str(), cfg.max_tokens), ("mine", 20000));
        assert!(cfg.api_key == "k");
    }

    #[test]
    fn private_file_works_alone_and_when_named_directly() {
        let folder = Folder::new();
        let private = folder.write("config.llm.private.json", &json!({"provider": "claude_code", "model": "claude-opus-5-6"}));
        for path in [folder.0.join("config.llm.json"), private] {
            assert_eq!(LlmConfig::load(&path).unwrap().model, "claude-opus-5-6");
        }
    }

    #[test]
    fn unfilled_settings_are_named_without_showing_values() {
        let folder = Folder::new();
        let path = folder.write("config.llm.json", &template());
        let error = LlmConfig::load(&path).unwrap().require_ready().unwrap_err();
        for part in ["api_key still holds", "model still holds", "config.llm.private.json", "claude_code"] {
            assert!(error.contains(part), "{part}");
        }
        assert!(is_setup_error(&error) && !error.contains("YOUR_KEY_HERE"));
        folder.write("config.llm.private.json", &json!({"api_key": "sk-secret"}));
        let error = LlmConfig::load(&path).unwrap().require_ready().unwrap_err();
        assert!(!error.contains("sk-secret") && !error.contains("api_key still"));
    }

    #[test]
    fn recognises_template_text_only() {
        for text in [
            "YOUR_KEY_HERE", "your-api-key", "<key>", "REPLACE_ME", "change-me", "sk-xxxx", "sk-...", "$OPENAI_API_KEY",
            "${KEY}", "TODO", "https://YOUR_HOST/v1", "https://your-resource.openai.azure.com/v1", "Insert key here",
        ] {
            assert!(is_placeholder(text), "{text}");
        }
        for text in [
            "", "ollama", "sk-proj-Ab12", "gpt-4o-mini", "claude-opus-5-6", "http://localhost:11434/v1",
            "aisingapore/Gemma-SEA-LION-v4-27B-IT", "atmosphere", "https://api.yourcompany.com/v1", "none",
        ] {
            assert!(!is_placeholder(text), "{text}");
        }
    }

    #[test]
    fn missing_and_mistyped_values_are_reported() {
        for (settings, expected) in [
            (json!({"base_url": "http://x/v1", "model": "m"}), vec!["api_key is missing"]),
            (json!({"api_key": 5, "base_url": "localhost:9", "model": ""}),
             vec!["api_key must be text", "base_url must start with http:// or https://", "model is missing"]),
            (json!({"api_key": "", "base_url": "http://x/v1", "model": "m"}), vec![]),
            (json!({"provider": "claude_code", "api_key": "YOUR_KEY_HERE"}), vec!["model is missing"]),
        ] {
            assert_eq!(connection_problems(&settings), expected);
        }
    }

    #[test]
    fn private_roster_replaces_the_template_roster() {
        let folder = Folder::new();
        let path = folder.write("config.llm.roster.json", &json!({"roster": [{"api_key": "YOUR_KEY_HERE", "model": "a"}]}));
        let base = LlmConfig::default();
        let error = base.load_roster(&path).unwrap()[0].require_ready().unwrap_err();
        assert!(error.contains("entry 1: api_key still") && error.contains("config.llm.roster.private.json"));
        folder.write("config.llm.roster.private.json", &json!({"roster": [{"model": "one"}]}));
        let roster = base.load_roster(&path).unwrap();
        assert!(roster.len() == 1 && roster[0].model == "one" && roster[0].require_ready().is_ok());
    }
}
