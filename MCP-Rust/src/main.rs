//! `stylometric-mcp` — stylometric profiling and author-conditioned style
//! transfer, exposed over MCP.
//!
//! This crate is a self-contained Rust implementation: prompts, tunables,
//! spelling rules, and word lists are embedded from `MCP-Rust/resources/`, and
//! nothing is read from the Python implementation at runtime.

mod apply;
mod filters;
mod fingerprint;
mod headings;
#[cfg(test)]
mod integration_tests;
mod llm;
mod mcp;
mod measurements;
mod postprocess;
mod resources;
mod scoring;
mod spelling;
mod store;
mod text;
mod validate;
mod variance;

use std::path::PathBuf;

const USAGE: &str = "\
stylometric-mcp — stylometric profiling and author-conditioned style transfer

USAGE:
  stylometric-mcp serve [--config PATH]        MCP server over stdio (default)
  stylometric-mcp http [--bind ADDR] [--config PATH]
  stylometric-mcp tools                        Print the MCP tool catalogue
  stylometric-mcp fingerprint --input FILE [--title T] [--profile-id ID]
                             [--author-name N] [--fiction|--non-fiction]
                             [--out FILE] [--store] [--scaffold]
                             [--excerpt-words N] [--max-prompt-tokens N]
  stylometric-mcp apply --fingerprint FILE --input FILE [--out FILE]
                        [--1st-person|--2nd-person|--3rd-person]
 [--author-name N] [--perplexity LEVEL]
 [--roster-model MODEL ...] [--roster-seed N]
                        [--variance-seed N] [--max-prompt-tokens N]
 stylometric-mcp validate --fingerprint FILE
 stylometric-mcp --help | --version

CONFIG:
  --config PATH selects an LLM connection file. When omitted, a local
  ./config.llm.json is used if present, otherwise the config compiled into
  the binary (a copy of config.llm.json with an empty api_key) applies.
  All style data (prompts, tunables, spelling rules, word lists) is embedded
  in the binary; nothing is read from the Python tree at runtime.
";

/// Advance the argument cursor and require a value after the current flag.
fn next_value(args: &[String], index: &mut usize) -> Result<String, String> {
    *index += 1;
    args.get(*index)
        .filter(|value| !value.starts_with('-'))
        .cloned()
        .ok_or_else(|| "missing value for flag".to_string())
}

/// Detect a standalone command-line switch.
fn flag_present(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

/// Load LLM connection config (explicit `--config`, else `./config.llm.json`).
fn load_config(args: &[String]) -> Result<llm::LlmConfig, String> {
    let mut path: Option<PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--config" || args[index] == "-c" {
            path = Some(PathBuf::from(next_value(args, &mut index)?));
        }
        index += 1;
    }
    match path {
        Some(path) => llm::LlmConfig::load(&path),
        None => {
            // A local `./config.llm.json` still wins (so operators can drop a
            // key next to the binary), otherwise fall back to the config that
            // is compiled into the binary itself.
            let local = PathBuf::from("config.llm.json");
            if local.exists() {
                llm::LlmConfig::load(&local)
            } else {
                Ok(llm::LlmConfig::embedded_default())
            }
        }
    }
}

/// Resolve input and optional output paths, then read the UTF-8 input document.
fn read_input(args: &[String]) -> Result<(String, Option<PathBuf>), String> {
    let mut input: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--input" | "-i" => input = Some(PathBuf::from(next_value(args, &mut index)?)),
            "--out" | "-o" => out = Some(PathBuf::from(next_value(args, &mut index)?)),
            _ => {}
        }
        index += 1;
    }
    let path = input.ok_or("--input is required")?;
    let content = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok((content, out))
}

/// Write the requested artifact to a file or standard output.
fn write_output(out: Option<PathBuf>, content: &str) -> Result<(), String> {
    match out {
        Some(path) => std::fs::write(&path, content)
            .map_err(|e| format!("cannot write {}: {e}", path.display())),
        None => {
            println!("{content}");
            Ok(())
        }
    }
}

/// Translate CLI profiling arguments into the shared fingerprint pipeline.
fn run_fingerprint(args: &[String], config: &llm::LlmConfig) -> Result<(), String> {
    let (body, out) = read_input(args)?;
    let mut title = "corpus".to_string();
    let mut profile_id = "profile".to_string();
    let mut author_name = "author".to_string();
    let mut should_store = false;
    let mut excerpt_words = 1200usize;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--title" => title = next_value(args, &mut index)?,
            "--profile-id" => profile_id = next_value(args, &mut index)?,
            "--author-name" => author_name = next_value(args, &mut index)?,
            "--store" => should_store = true,
            "--excerpt-words" => {
                excerpt_words = next_value(args, &mut index)?.parse::<usize>().map_err(|_| "invalid excerpt word count")?;
                if excerpt_words == 0 { return Err("excerpt word count must be positive".into()); }
            }
            _ => {}
        }
        index += 1;
    }
    let fiction = if flag_present(args, "--fiction") {
        Some(true)
    } else if flag_present(args, "--non-fiction") {
        Some(false)
    } else {
        None
    };
    let documents = vec![fingerprint::Document { title, text: body }];
    let options = fingerprint::FingerprintOptions {
        profile_id,
        author_name,
        fiction,
        excerpt_words,
        allow_scaffold: flag_present(args, "--scaffold"),
    };
    let value = fingerprint::build_fingerprint(&documents, &options, config)?;
    if should_store {
        let dir = mcp::resolve_store_dir();
        let meta = serde_json::json!({
            "profile_id": options.profile_id,
            "author_name": options.author_name
        });
        let guid = store::save(&dir, &value, &meta)?;
        eprintln!("stored fingerprint as {guid}");
    }
    write_output(
        out,
        &serde_json::to_string_pretty(&value).unwrap_or_default(),
    )
}

/// Load a fingerprint and translate CLI rewrite options into the shared apply pipeline.
fn run_apply(args: &[String], config: &llm::LlmConfig) -> Result<(), String> {
    let (markdown, out) = read_input(args)?;
    let mut fingerprint_path: Option<PathBuf> = None;
    let mut person: Option<apply::PersonOverride> = None;
    let mut author_name: Option<String> = None;
    let mut perplexity = None;
    let mut roster = Vec::new();
    let mut roster_seed = None;
    let mut variance_seed = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--fingerprint" | "-f" => {
                let mut path = next_value(args, &mut index)?;
                if !path.ends_with(".json") {
                    path.push_str(".json");
                }
                fingerprint_path = Some(PathBuf::from(path));
            }
            "--1st-person" => person = Some(apply::PersonOverride::First),
            "--2nd-person" => person = Some(apply::PersonOverride::Second),
            "--3rd-person" => person = Some(apply::PersonOverride::Third),
            "--perplexity" => perplexity = Some(next_value(args, &mut index)?),
            "--roster-model" => roster.push(next_value(args, &mut index)?),
            "--variance-seed" => {
                variance_seed = Some(
                    next_value(args, &mut index)?
                        .parse::<u64>()
                        .map_err(|_| "invalid variance seed")?,
                )
            }
            "--roster-seed" => {
                roster_seed = Some(
                    next_value(args, &mut index)?
                        .parse::<u64>()
                        .map_err(|_| "invalid roster seed")?,
                )
            }
            "--author-name" => author_name = Some(next_value(args, &mut index)?),
            _ => {}
        }
        index += 1;
    }
    let path = fingerprint_path.ok_or("--fingerprint is required")?;
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let fingerprint: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid fingerprint JSON: {e}"))?;
    let options = apply::ApplyOptions {
        fiction: None,
        person,
        author_name,
        max_retries: None,
        perplexity,
        roster,
        roster_seed,
        variance_seed,
    ..Default::default()
    };
    let result = apply::apply_fingerprint(&fingerprint, &markdown, config, &options)?;
    let rendered = result
        .get("final_markdown")
        .and_then(|value| value.as_str())
        .unwrap_or("")
        .to_string();
    if let Some(path) = out.as_ref() {
        let mut report = result["deviations"].as_array().cloned().unwrap_or_default();
        if let Some(changes) = result["postprocess_changes"].as_array() {
            report.extend(changes.iter().cloned());
        }
        report.push(serde_json::json!({"rule_or_field": "mcp_compliance", "compliance": result["compliance"], "style_match_probability": result["style_match_probability"], "chunks": result["chunks"], "chunk_models": result["chunk_models"], "llm_usage": result["llm_usage"]}));
        let mut report_path = path.as_os_str().to_os_string();
        report_path.push(".deviations.json");
        let report_path = PathBuf::from(report_path);
        let body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(&report_path, body).map_err(|e| format!("cannot write {}: {e}", report_path.display()))?;
    }
    write_output(out, &rendered)?;
    if let Some(score) = result
        .get("compliance")
        .and_then(|value| value.get("score"))
        .and_then(|value| value.as_f64())
    {
        eprintln!("style compliance: {score:.3}");
    }
    Ok(())
}

/// Validate command-specific flags before reading files or invoking providers.
fn validate_cli_args(command: &str, args: &[String]) -> Result<(), String> {
    let (values, switches): (&[&str], &[&str]) = match command {
        "serve" | "stdio" => (&["--config", "-c"], &[]),
        "http" => (&["--config", "-c", "--bind"], &[]),
        "tools" => (&[], &[]),
        "validate" => (&["--fingerprint", "-f"], &[]),
        "fingerprint" => (&["--config", "-c", "--input", "-i", "--out", "-o", "--title", "--profile-id", "--author-name", "--excerpt-words", "--max-prompt-tokens"], &["--fiction", "--non-fiction", "--store", "--scaffold"]),
        "apply" => (&["--config", "-c", "--input", "-i", "--out", "-o", "--fingerprint", "-f", "--author-name", "--perplexity", "--roster-model", "--variance-seed", "--roster-seed", "--max-prompt-tokens"], &["--1st-person", "--2nd-person", "--3rd-person"]),
        _ => return Err(format!("unknown command: {command}")),
    };
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        if values.contains(&flag) {
            next_value(args, &mut index)?;
        } else if !switches.contains(&flag) {
            return Err(format!("unknown argument for {command}: {flag}"));
        }
        index += 1;
    }
    if flag_present(args, "--fiction") && flag_present(args, "--non-fiction") {
        return Err("conflicting fiction switches".into());
    }
    if ["--1st-person", "--2nd-person", "--3rd-person"].iter().filter(|flag| flag_present(args, flag)).count() > 1 {
        return Err("conflicting narrative voice switches".into());
    }
    Ok(())
}

/// Dispatch CLI commands and propagate errors to the process entry point.
fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing command (try --help)".to_string());
    }
    match args[0].as_str() {
        "--help" | "-h" | "help" => {
            print!("{USAGE}");
            return Ok(());
        }
        "--version" | "-V" => {
            println!("{} {}", mcp::SERVER_NAME, env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        _ => {}
    }
    validate_cli_args(&args[0], &args[1..])?;
    // Schema validation is local and does not require an LLM configuration.
    if args[0] == "validate" {
        let index = args
            .iter()
            .position(|a| a == "--fingerprint" || a == "-f")
            .ok_or("--fingerprint is required")?;
        let path = args.get(index + 1).ok_or("missing fingerprint path")?;
        let raw = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        let value: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("invalid JSON: {e}"))?;
        let errors = validate::validate(&value);
        println!(
            "{}",
            serde_json::json!({"valid":errors.is_empty(),"errors":errors})
        );
        return if errors.is_empty() {
            Ok(())
        } else {
            Err("fingerprint validation failed".into())
        };
    }
    let mut config = load_config(&args[1..])?;
    let mut index = 1;
    while index < args.len() {
        if args[index] == "--max-prompt-tokens" {
            config.max_prompt_tokens = next_value(args, &mut index)?.parse::<u64>().map_err(|_| "invalid prompt token budget")?;
            for provider in &mut config.providers {
                provider.max_prompt_tokens = config.max_prompt_tokens;
            }
        }
        index += 1;
    }
    // Validate connection config at startup so a bad tunable fails fast.
    llm::validate_config(&config)?;
    match args[0].as_str() {
        "serve" | "stdio" => mcp::serve_stdio(&config),
        "http" => {
            let mut bind = "127.0.0.1:8765".to_string();
            let mut index = 1;
            while index < args.len() {
                if args[index] == "--bind" {
                    bind = next_value(args, &mut index)?;
                }
                index += 1;
            }
            mcp::serve_http(&bind, &config)
        }
        "tools" => {
            println!(
                "{}",
                serde_json::to_string_pretty(&mcp::tool_definitions()).unwrap_or_default()
            );
            Ok(())
        }
        "fingerprint" => run_fingerprint(&args[1..], &config),
        "apply" => run_apply(&args[1..], &config),
        other => Err(format!("unknown command: {other}")),
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn rejects_unknown_missing_and_conflicting_flags() {
        assert!(validate_cli_args("apply", &args(&["--typo"])).is_err());
        assert!(validate_cli_args("fingerprint", &args(&["--input", "--store"])).is_err());
        assert!(validate_cli_args("fingerprint", &args(&["--fiction", "--non-fiction"])).is_err());
        assert!(validate_cli_args("apply", &args(&["--1st-person", "--3rd-person"])).is_err());
        assert!(validate_cli_args("fingerprint", &args(&["--input", "document.md", "--excerpt-words", "500", "--max-prompt-tokens", "12000"])).is_ok());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // Fail fast on a malformed embedded resource instead of panicking mid-run.
    if let Err(message) = resources::prewarm() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
    if let Err(message) = run(&args) {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
