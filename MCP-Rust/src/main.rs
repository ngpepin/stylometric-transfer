//! `stylometric-mcp` — stylometric profiling and author-conditioned style
//! transfer, exposed over MCP.
//!
//! This crate is a self-contained Rust implementation: prompts, tunables,
//! spelling rules, and word lists are embedded from `MCP-Rust/resources/`, and
//! nothing is read from the Python implementation at runtime.

mod apply;
mod chunking;
mod claude_code;
mod control;
mod filters;
mod fingerprint;
mod headings;
#[cfg(test)]
mod integration_tests;
mod json_repair;
mod limits;
mod llm;
mod local_model;
mod mcp;
mod measurements;
mod postprocess;
mod protect;
mod resources;
mod rewrite_checks;
mod scoring;
mod settings;
mod spelling;
mod store;
mod style_profile;
mod text;
mod transport;
mod usage;
mod validate;
mod variance;

use std::path::PathBuf;

const USAGE: &str = "\
stylometric-mcp — stylometric profiling and author-conditioned style transfer

USAGE:
  stylometric-mcp serve [--config PATH]        MCP server over stdio (default)
  stylometric-mcp http [--bind ADDR] [--idle-exit SECONDS] [--config PATH]
                        With a socket passed by systemd, --bind is not used.
                        --idle-exit ends the server when it has nothing to do
                        (Linux); ./install-service.sh sets up both
  stylometric-mcp tools                        Print the MCP tool catalogue
  stylometric-mcp fingerprint --input FILE [--title T] [--profile-id ID]
                             [--author-name N] [--fiction|--non-fiction]
                             [--out FILE] [--store] [--scaffold]
                             [--excerpt-words N] [--max-prompt-tokens N]
  stylometric-mcp apply --fingerprint FILE --input FILE [--out FILE]
                        [--1st-person|--2nd-person|--3rd-person]
                        [--fiction|--non-fiction]
 [--author-name N] [--perplexity LEVEL]
 [--roster|--no-roster] [--roster-model MODEL ...] [--roster-seed N]
                        [--variance-seed N] [--max-prompt-tokens N]
  stylometric-mcp refresh-profile --fingerprint FILE --input CORPUS [--out FILE]
                        [--fiction|--non-fiction]
                        Add or update the author profile; no language model
 stylometric-mcp validate --fingerprint FILE
 stylometric-mcp --help | --version

CONFIG:
  Put your LLM settings in config.llm.private.json. It overrides the template
  config.llm.json beside it, and the same goes for any NAME.private.json beside
  a NAME.json passed with --config PATH. Without --config, the files in the
  current folder are used if you filled them in, otherwise the settings compiled
  into the binary (the build machine's, without credentials).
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

/// Load LLM settings: explicit `--config`, else the current folder, else the built-in ones.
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
            let local = PathBuf::from(settings::CONFIG_FILENAME);
            let embedded = llm::LlmConfig::embedded_default();
            if !settings::has_private(&local) {
                if !local.exists() {
                    return Ok(embedded);
                }
                // The template in a source checkout is not a choice the user made.
                let untouched = settings::read(&local).ok()
                    == serde_json::from_str(resources::LLM_TEMPLATE_JSON).ok();
                if untouched && embedded.require_ready().is_ok() {
                    eprintln!("note: ./{} is the unfilled template; using the settings built into this program", settings::CONFIG_FILENAME);
                    return Ok(embedded);
                }
            }
            llm::LlmConfig::load(&local)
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
        Some(path) => write_file(&path, content),
        None => {
            println!("{content}");
            Ok(())
        }
    }
}

/// Write a file, creating its folder first so that a finished result is not lost.
fn write_file(path: &std::path::Path, content: &str) -> Result<(), String> {
    path.parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(path, content))
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Read the shared `--fiction` / `--non-fiction` switches; `None` auto-detects.
fn fiction_flag(args: &[String]) -> Option<bool> {
    if flag_present(args, "--fiction") {
        Some(true)
    } else if flag_present(args, "--non-fiction") {
        Some(false)
    } else {
        None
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
    let fiction = fiction_flag(args);
    let documents = vec![fingerprint::Document { title, text: body }];
    let options = fingerprint::FingerprintOptions {
        profile_id,
        author_name,
        fiction,
        excerpt_words,
        allow_scaffold: flag_present(args, "--scaffold"),
        ..Default::default()
    };
    let value = fingerprint::build_fingerprint(&documents, &options, config)?;
    for problem in validate::validate(&value) {
        eprintln!("warning: fingerprint schema: {problem}");
    }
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

/// Add the author profile to an existing fingerprint from its corpus.
fn run_refresh_profile(args: &[String]) -> Result<(), String> {
    let (body, out) = read_input(args)?;
    let position = args.iter().position(|a| a == "--fingerprint" || a == "-f").ok_or("--fingerprint is required")?;
    let path = &args[position + 1];
    let raw = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut value: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid fingerprint JSON: {e}"))?;
    let documents = [fingerprint::Document { title: "corpus".into(), text: body }];
    let report = fingerprint::refresh_profile(&mut value, &documents, fiction_flag(args))?;
    if let Some(note) = report["note"].as_str() {
        eprintln!("note: {note}");
    }
    for target in report["edited_targets"].as_array().into_iter().flatten().filter_map(|t| t.as_str()) {
        eprintln!("note: targets.{target} excludes the author's measured average; rewrites are scored against that range");
    }
    write_output(out, &serde_json::to_string_pretty(&value).unwrap_or_default())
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
        fiction: fiction_flag(args),
        person,
        author_name,
        max_retries: None,
        perplexity,
        roster,
        roster_enabled: if flag_present(args, "--roster") { Some(true) } else if flag_present(args, "--no-roster") { Some(false) } else { None },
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
        write_file(&report_path, &body)?;
    }
    write_output(out, &rendered)?;
    if let Some(score) = result
        .get("compliance")
        .and_then(|value| value.get("score"))
        .and_then(|value| value.as_f64())
    {
        let typical = &result["compliance"]["typical_scores"];
        match (typical["author"].as_f64(), typical["other_writers"].as_f64()) {
            (Some(author), Some(others)) => {
                eprintln!("style compliance: {score:.3} (author's own text {author:.3}, other writers {others:.3})")
            }
            _ => eprintln!("style compliance: {score:.3}"),
        }
    }
    Ok(())
}

/// Validate command-specific flags before reading files or invoking providers.
fn validate_cli_args(command: &str, args: &[String]) -> Result<(), String> {
    let (values, switches): (&[&str], &[&str]) = match command {
        "serve" | "stdio" => (&["--config", "-c"], &[]),
        "http" => (&["--config", "-c", "--bind", "--idle-exit"], &[]),
        "tools" => (&[], &[]),
        "validate" => (&["--fingerprint", "-f"], &[]),
        "refresh-profile" => (&["--fingerprint", "-f", "--input", "-i", "--out", "-o"], &["--fiction", "--non-fiction"]),
        "fingerprint" => (&["--config", "-c", "--input", "-i", "--out", "-o", "--title", "--profile-id", "--author-name", "--excerpt-words", "--max-prompt-tokens"], &["--fiction", "--non-fiction", "--store", "--scaffold"]),
        "apply" => (&["--config", "-c", "--input", "-i", "--out", "-o", "--fingerprint", "-f", "--author-name", "--perplexity", "--roster-model", "--variance-seed", "--roster-seed", "--max-prompt-tokens"], &["--1st-person", "--2nd-person", "--3rd-person", "--fiction", "--non-fiction", "--roster", "--no-roster"]),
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
    if flag_present(args, "--no-roster") && ["--roster", "--roster-model", "--roster-seed"].iter().any(|flag| flag_present(args, flag)) {
        return Err("--no-roster conflicts with roster options".into());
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
    // Neither the catalogue, schema validation nor profiles require an LLM configuration.
    if args[0] == "tools" {
        println!("{}", serde_json::to_string_pretty(&mcp::tool_definitions()).unwrap_or_default());
        return Ok(());
    }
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
    if args[0] == "refresh-profile" {
        return run_refresh_profile(&args[1..]);
    }
    // Taken first: it removes the variables that announce the socket.
    let inherited = if args[0] == "http" { transport::inherited_listener()? } else { None };
    let loaded = load_config(&args[1..]).and_then(|config| llm::validate_config(&config).map(|()| config));
    let mut config = match loaded {
        // systemd would start a server that ends at once again and again, and then
        // close the port. Clients learn what is wrong instead.
        Err(problem) if inherited.is_some() => {
            llm::LlmConfig { setup_problem: Some(format!("The LLM settings cannot be used: {problem}.")), ..Default::default() }
        }
        loaded => loaded?,
    };
    let mut index = 1;
    while index < args.len() {
        if args[index] == "--max-prompt-tokens" {
            config.max_prompt_tokens = next_value(args, &mut index)?.parse::<u64>().map_err(|_| "invalid prompt token budget")?;
            config.auto_prompt = false;
            for provider in &mut config.providers {
                provider.max_prompt_tokens = config.max_prompt_tokens;
                provider.auto_prompt = false;
            }
        }
        index += 1;
    }
    // Validate connection config at startup so a bad tunable fails fast.
    llm::validate_config(&config)?;
    if matches!(args[0].as_str(), "serve" | "stdio" | "http") {
        // The server still starts: local tools work, and clients are told what to do.
        if let Err(problem) = config.require_all_ready() {
            eprintln!("warning: fingerprint, apply and parse_humanizer_guidelines will not work yet. {problem}");
        }
    }
    match args[0].as_str() {
        "serve" | "stdio" => transport::serve_stdio(&config),
        "http" => {
            let mut bind = "127.0.0.1:8765".to_string();
            let mut idle_exit = None;
            let mut index = 1;
            while index < args.len() {
                if args[index] == "--bind" {
                    bind = next_value(args, &mut index)?;
                } else if args[index] == "--idle-exit" {
                    let seconds = next_value(args, &mut index)?.parse::<u64>().ok().filter(|seconds| *seconds > 0);
                    idle_exit = Some(std::time::Duration::from_secs(seconds.ok_or("--idle-exit needs a number of seconds")?));
                }
                index += 1;
            }
            let listener = match inherited {
                Some(listener) => listener,
                None => std::net::TcpListener::bind(&bind).map_err(|e| format!("cannot bind {bind}: {e}"))?,
            };
            transport::serve_http(listener, idle_exit, &config)
        }
        "fingerprint" => run_fingerprint(&args[1..], &config),
        "apply" => run_apply(&args[1..], &config),
        other => Err(format!("unknown command: {other}")),
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn output_folder_is_created() {
        let root = std::env::temp_dir().join(format!("stylometric-out-{}", uuid::Uuid::new_v4()));
        write_output(Some(root.join("new/out.md")), "text").unwrap();
        assert_eq!(std::fs::read_to_string(root.join("new/out.md")).unwrap(), "text");
        std::fs::remove_dir_all(root).unwrap();
        // A bare file name has an empty parent.
        assert!(std::path::Path::new("out.md").parent().map_or(Ok(()), std::fs::create_dir_all).is_ok());
    }

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn rejects_unknown_missing_and_conflicting_flags() {
        assert!(validate_cli_args("apply", &args(&["--typo"])).is_err());
        assert!(validate_cli_args("fingerprint", &args(&["--input", "--store"])).is_err());
        assert!(validate_cli_args("fingerprint", &args(&["--fiction", "--non-fiction"])).is_err());
        assert!(validate_cli_args("apply", &args(&["--1st-person", "--3rd-person"])).is_err());
        assert!(validate_cli_args("apply", &args(&["--no-roster", "--roster-seed", "5"])).is_err());
        assert!(validate_cli_args("apply", &args(&["--roster", "--roster-model", "a"])).is_ok());
        assert!(validate_cli_args("apply", &args(&["--non-fiction"])).is_ok());
        assert!(validate_cli_args("apply", &args(&["--fiction", "--non-fiction"])).is_err());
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
    let result = run(&args);
    // A model that this program loaded must not stay in memory after it.
    local_model::shutdown();
    if let Err(message) = result {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
