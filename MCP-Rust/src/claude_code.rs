//! Model requests through the operator's own Claude Code sign-in (`claude -p`).
//!
//! Selected with `"provider": "claude_code"` in the LLM configuration. The
//! `claude` command does the signing in; the server never reads a credential.
//! `claude_code_llm.py` implements the same behaviour for the Python tools.

use crate::control::RunControl;
use crate::limits::Limits;
use crate::llm::{Completion, LlmConfig, Message, OUTPUT_TRUNCATED, PROMPT_TOO_LARGE, TIMED_OUT};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Prefix of failures that last until the operator does something: the command
/// is missing or signed out, the plan's limit is used up, the model is unknown.
pub const UNAVAILABLE: &str = "Claude Code is unavailable";
/// Prefix of the error raised when the model declines a request.
pub const REFUSED: &str = "Claude declined the request";

pub const EFFORT_LEVELS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

/// These would send requests somewhere other than the signed-in plan, or override
/// the configured effort. `claude -p` always prefers an API key found in the
/// environment, which would be billed to an API account.
const REMOVED_ENV: [&str; 7] = [
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_SIMPLE",
    "CLAUDE_CODE_EFFORT_LEVEL",
    "CLAUDE_CODE_RETRY_WATCHDOG",
    "MAX_THINKING_TOKENS",
];
/// Switches for Bedrock, Vertex, Foundry and similar.
const REMOVED_ENV_PREFIX: &str = "CLAUDE_CODE_USE_";

static PLAN_LIMIT: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(r"(?i)hit your .*\b(?:limit|budget)|spend limit|usage credits|credit balance")
        .unwrap()
});

/// Reject settings that the command would silently ignore.
pub fn validate(cfg: &LlmConfig) -> Result<(), String> {
    if cfg.model.trim().is_empty() {
        return Err("model is required with provider claude_code".into());
    }
    if let (true, Some(effort)) = (cfg.think != Some(false), &cfg.reasoning_effort) {
        if !EFFORT_LEVELS.contains(&effort.as_str()) {
            return Err(format!(
                "reasoning_effort {effort:?} is not available with Claude Code: use one of {}",
                EFFORT_LEVELS.join(", ")
            ));
        }
    }
    let command = expand_home(&cfg.claude_command);
    if command.components().count() > 1 && !command.is_absolute() {
        return Err("claude_command must be a command name or an absolute path".into());
    }
    Ok(())
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

pub(crate) fn expand_home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), home()) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(path),
    }
}

fn command(cfg: &LlmConfig, program: &Path, system: &Path) -> Command {
    let mut command = Command::new(program);
    command
        .args(["-p", "--output-format", "json", "--model", &cfg.model])
        .args([
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
        ])
        .args(["--disable-slash-commands", "--no-session-persistence"])
        .arg("--system-prompt-file")
        .arg(system);
    // Some models always think; the lowest effort is then the closest setting.
    let effort = if cfg.think == Some(false) {
        Some("low")
    } else {
        cfg.reasoning_effort.as_deref()
    };
    if let Some(effort) = effort {
        command.args(["--effort", effort]);
    }
    for (name, _) in std::env::vars_os() {
        let removed = name.to_str().is_some_and(|name| {
            REMOVED_ENV.contains(&name) || name.starts_with(REMOVED_ENV_PREFIX)
        });
        if removed {
            command.env_remove(name);
        }
    }
    if cfg.think == Some(false) {
        command.env("MAX_THINKING_TOKENS", "0");
    }
    command
        // `@path` in a document must stay text instead of pulling in a local file.
        .env("CLAUDE_CODE_DISABLE_ATTACHMENTS", "1")
        .env("CLAUDE_CODE_DISABLE_CLAUDE_MDS", "1")
        .env("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1")
        // Retries follow the server's own retry budget and backoff.
        .env("CLAUDE_CODE_MAX_RETRIES", "0")
        .env("CLAUDE_CODE_MAX_OUTPUT_TOKENS", cfg.max_tokens.to_string())
        // Nothing in the operator's folders is relevant to the request.
        .current_dir(std::path::MAIN_SEPARATOR_STR)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

/// A private file holding the system prompt; removed when dropped. A fingerprint
/// can exceed the length limit of one command argument, and arguments are visible
/// to other users of the machine.
struct SystemPrompt(PathBuf);

impl SystemPrompt {
    fn write(text: &str) -> std::io::Result<Self> {
        let path =
            std::env::temp_dir().join(format!("stylometric-mcp-{}.txt", uuid::Uuid::new_v4()));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.open(&path)?;
        let prompt = Self(path);
        file.write_all(text.as_bytes())?;
        Ok(prompt)
    }
}

impl Drop for SystemPrompt {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Start the command. Without an explicit `claude_command`, the usual install
/// location is tried too: programs started from a desktop menu often lack it on
/// their `PATH`.
fn spawn(cfg: &LlmConfig, system: &Path) -> Result<Child, String> {
    let explicit = !cfg.claude_command.is_empty();
    let mut candidates = vec![if explicit {
        expand_home(&cfg.claude_command)
    } else {
        PathBuf::from("claude")
    }];
    if !explicit {
        candidates.extend(home().map(|home| home.join(".local/bin/claude")));
    }
    for program in &candidates {
        match command(cfg, program, system).spawn() {
            Ok(child) => return Ok(child),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                eprintln!("[MCP provider] Cannot start {}: {error}", program.display());
                return Err(format!(
                    "{UNAVAILABLE}: the command could not be started: {error}"
                ));
            }
        }
    }
    eprintln!("[MCP provider] Claude Code command not found; tried {candidates:?}");
    Err(format!("{UNAVAILABLE}: command not found; install Claude Code or set claude_command to its full path"))
}

/// Collect a pipe on its own thread, so that neither side can block the other.
fn collect(mut pipe: impl Read + Send + 'static) -> mpsc::Receiver<String> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = pipe.read_to_end(&mut bytes);
        let _ = sender.send(String::from_utf8_lossy(&bytes).into_owned());
    });
    receiver
}

/// Send one request. Stops the command on cancellation and at the timeout.
pub fn request(
    cfg: &LlmConfig,
    messages: &[Message],
    control: &RunControl,
) -> Result<Completion, String> {
    let join = |system: bool| {
        let parts = messages.iter().filter(|m| (m.role == "system") == system);
        parts
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n")
    };
    // Kept until the command has finished.
    let system = SystemPrompt::write(&join(true))
        .map_err(|error| format!("{UNAVAILABLE}: cannot write a temporary file: {error}"))?;
    let mut child = spawn(cfg, &system.0)?;
    let (stdin, stdout, stderr) = (child.stdin.take(), child.stdout.take(), child.stderr.take());
    let prompt = join(false);
    std::thread::spawn(move || {
        // A command that stops early closes the pipe; its own message explains why.
        let _ = stdin.map(|mut stdin| stdin.write_all(prompt.as_bytes()));
    });
    let stdout = collect(stdout.expect("stdout is piped"));
    let stderr = collect(stderr.expect("stderr is piped"));
    let deadline = Instant::now() + Duration::from_secs(cfg.timeout_seconds);
    let status = loop {
        let timed_out = || {
            format!("{TIMED_OUT}={}", cfg.timeout_seconds)
        };
        let stop = control
            .check()
            .err()
            .or_else(|| (Instant::now() >= deadline).then(timed_out));
        if let Some(reason) = stop {
            let _ = child.kill();
            let _ = child.wait();
            return Err(reason);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(error) => return Err(format!("cannot wait for Claude Code: {error}")),
        }
    };
    let text = |pipe: mpsc::Receiver<String>| {
        pipe.recv_timeout(Duration::from_secs(5))
            .unwrap_or_default()
    };
    let stdout = text(stdout);
    // Before any check: an unusable answer used tokens as well.
    if let Ok(data) = serde_json::from_str::<Value>(&stdout) {
        crate::usage::record(cfg, main_model(&data).as_deref(), &token_counts(&data));
        if let Some(model) = main_model(&data) {
            let limit = |name: &str| data["modelUsage"][&model][name].as_u64().filter(|n| *n > 0);
            let limits = Limits { context: limit("contextWindow"), output: limit("maxOutputTokens") };
            if limits != Limits::default() {
                crate::limits::learn(cfg, limits);
            }
        }
    }
    parse_result(&stdout, &text(stderr), status.code(), cfg.max_tokens)
}

/// The command's token counts, in the form that other providers use.
fn token_counts(data: &Value) -> Value {
    let count = |key: &str| data["usage"][key].as_u64().unwrap_or(0);
    let prompt = count("input_tokens")
        + count("cache_creation_input_tokens")
        + count("cache_read_input_tokens");
    let completion = count("output_tokens");
    json!({
        "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": count("cache_read_input_tokens")}
    })
}

/// The model that wrote the answer; the command may use a small one for side tasks.
fn main_model(data: &Value) -> Option<String> {
    data["modelUsage"]
        .as_object()?
        .iter()
        .max_by_key(|(_, usage)| usage["outputTokens"].as_u64())
        .map(|(name, _)| name.clone())
}

/// Turn the command's JSON result into a completion.
fn parse_result(
    stdout: &str,
    stderr: &str,
    exit_code: Option<i32>,
    max_tokens: u64,
) -> Result<Completion, String> {
    let failed = exit_code != Some(0);
    // Errors reach MCP clients, which have no business knowing the home folder.
    let brief = |text: &str| {
        let text = home().map_or_else(
            || text.to_string(),
            |home| text.replace(&*home.to_string_lossy(), "~"),
        );
        text.trim().chars().take(500).collect::<String>()
    };
    let Some(data) = serde_json::from_str::<Value>(stdout)
        .ok()
        .filter(Value::is_object)
    else {
        let detail = [stderr, stdout]
            .into_iter()
            .map(brief)
            .find(|text| !text.is_empty());
        let detail = detail.unwrap_or_else(|| "no output".into());
        // Rejected options and similar start-up errors do not go away by themselves.
        return Err(if failed {
            format!("{UNAVAILABLE}: {detail}")
        } else {
            format!("Claude Code returned no result: {detail}")
        });
    };
    let text = data["result"].as_str().unwrap_or_default();
    if failed || data["is_error"] == true {
        let detail = brief(text);
        let status = data["api_error_status"].as_u64();
        return Err(if data["stop_reason"] == "refusal" {
            format!("{REFUSED}: {detail}")
        } else if data["terminal_reason"] == "prompt_too_long" {
            format!("{PROMPT_TOO_LARGE}: {detail}")
        } else if text.contains("output token maximum") {
            format!("{OUTPUT_TRUNCATED}={max_tokens}: {detail}")
        } else if PLAN_LIMIT.is_match(text)
            || text.contains("/login")
            || status
                .is_some_and(|status| (400..500).contains(&status) && !matches!(status, 408 | 429))
        {
            format!("{UNAVAILABLE}: {detail}")
        } else {
            format!("Claude Code failed: {detail}")
        });
    }
    match data["num_turns"].as_u64() {
        Some(0) => {
            return Err(format!(
                "{UNAVAILABLE}: the prompt was treated as a command and did not reach the model"
            ))
        }
        // After a cut-off answer the command asks for the rest and returns only the last part.
        Some(turns) if turns > 1 => {
            return Err(format!(
                "{OUTPUT_TRUNCATED}={max_tokens}: only the end of the answer was returned"
            ))
        }
        _ => {}
    }
    if text.trim().is_empty() {
        return Err("Claude Code returned an empty answer".into());
    }
    Ok(Completion {
        content: text.to_string(),
        usage: Some(token_counts(&data)),
        model: main_model(&data),
        truncated: false,
    })
}

#[cfg(all(test, unix))]
pub mod tests {
    use super::*;
    use crate::llm::{chat_completions, is_permanent_error, Provider};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// A stand-in `claude` that records its input and prints prepared answers.
    pub struct FakeClaude {
        pub dir: PathBuf,
    }

    const SCRIPT: &str = r#"#!/bin/sh
d=$(dirname "$0")
n=$(( $(cat "$d/count" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$d/count"
cat > "$d/stdin.$n"
while [ $# -gt 0 ]; do
  if [ "$1" = --system-prompt-file ]; then cp "$2" "$d/system.$n"; ls -l "$2" > "$d/mode.$n"; echo "$2" > "$d/path.$n"; fi
  printf '<%s>\n' "$1" >> "$d/args.$n"
  shift
done
{ env; echo "cwd=$(pwd)"; } > "$d/env.$n"
if [ -f "$d/slow" ]; then sleep 30; fi
f="$d/answer.$n"; [ -f "$f" ] || f="$d/answer.last"
cat "$f"
if grep -q '"is_error":true' "$f"; then exit 1; fi
"#;

    impl FakeClaude {
        pub fn new(answers: &[Value]) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("stylometric-fake-claude-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&dir).unwrap();
            for (index, answer) in answers.iter().enumerate() {
                let mut full = json!({"is_error": false, "num_turns": 1, "result": "ok"});
                full.as_object_mut()
                    .unwrap()
                    .extend(answer.as_object().unwrap().clone());
                for name in [format!("answer.{}", index + 1), "answer.last".into()] {
                    std::fs::write(dir.join(name), full.to_string()).unwrap();
                }
            }
            // Written by another process: a test thread that forks while this one
            // holds the script open for writing would make it "text file busy".
            let mut shell = Command::new("sh")
                .args(["-c", "cat > \"$0\" && chmod +x \"$0\""])
                .arg(dir.join("claude"))
                .stdin(Stdio::piped())
                .spawn()
                .unwrap();
            shell
                .stdin
                .take()
                .unwrap()
                .write_all(SCRIPT.as_bytes())
                .unwrap();
            assert!(shell.wait().unwrap().success());
            Self { dir }
        }

        pub fn config(&self) -> LlmConfig {
            LlmConfig {
                provider: Provider::ClaudeCode,
                claude_command: self.dir.join("claude").to_string_lossy().into_owned(),
                model: "claude-test".into(),
                max_tokens: 700,
                max_retries: 0,
                timeout_seconds: 20,
                backoff_base_seconds: 0.0,
                backoff_max_seconds: 0.0,
                ..Default::default()
            }
        }

        pub fn read(&self, name: &str) -> String {
            std::fs::read_to_string(self.dir.join(name)).unwrap_or_default()
        }

        pub fn calls(&self) -> usize {
            self.read("count").trim().parse().unwrap_or(0)
        }
    }

    impl Drop for FakeClaude {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn messages() -> [Message; 2] {
        [
            Message::system("System text"),
            Message::user("/tmp @notes.txt é"),
        ]
    }

    #[test]
    fn request_uses_the_login_and_nothing_from_the_machine() {
        let fake = FakeClaude::new(&[json!({
            "result": "Réponse",
            "usage": {"input_tokens": 3, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 5, "output_tokens": 6},
            "modelUsage": {"claude-helper": {"outputTokens": 1}, "claude-test-1": {"outputTokens": 6}}
        })]);
        let mut cfg = fake.config();
        cfg.reasoning_effort = Some("high".into());
        let answer = chat_completions(&cfg, &messages(), Some(0.0)).unwrap();
        assert_eq!(answer.content, "Réponse");
        assert_eq!(answer.model.as_deref(), Some("claude-test-1"));
        assert_eq!(
            answer.usage,
            Some(
                json!({"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18, "prompt_tokens_details": {"cached_tokens": 4}})
            )
        );
        assert_eq!(fake.read("stdin.1"), "/tmp @notes.txt é");
        assert_eq!(fake.read("system.1"), "System text");
        assert!(fake.read("mode.1").starts_with("-rw-------"));
        assert!(!Path::new(fake.read("path.1").trim()).exists());
        let args = fake.read("args.1");
        for expected in [
            "<--model>\n<claude-test>",
            "<--effort>\n<high>",
            "<--tools>\n<>",
            "<--setting-sources>\n<>",
            "<--strict-mcp-config>",
        ] {
            assert!(args.contains(expected), "{expected} missing from {args}");
        }
        let env = fake.read("env.1");
        for expected in [
            "CLAUDE_CODE_DISABLE_ATTACHMENTS=1",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS=700",
            "CLAUDE_CODE_MAX_RETRIES=0",
            "cwd=/",
        ] {
            assert!(
                env.lines().any(|line| line == expected),
                "{expected} missing"
            );
        }
    }

    #[test]
    fn variables_that_redirect_or_bill_elsewhere_are_removed() {
        // Inspect the prepared command: changing this process's environment would
        // affect tests on other threads.
        let cfg = LlmConfig {
            provider: Provider::ClaudeCode,
            think: Some(false),
            reasoning_effort: Some("max".into()),
            ..Default::default()
        };
        let prepared = command(&cfg, Path::new("claude"), Path::new("s"));
        for (name, value) in prepared.get_envs() {
            let name = name.to_str().unwrap();
            let removed = REMOVED_ENV.contains(&name) || name.starts_with(REMOVED_ENV_PREFIX);
            assert_eq!(
                value.is_none(),
                removed && name != "MAX_THINKING_TOKENS",
                "{name}"
            );
        }
        // Thinking switched off must not be re-enabled by an inherited effort level.
        let args: Vec<_> = prepared
            .get_args()
            .map(|arg| arg.to_str().unwrap())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["--effort", "low"]));
        assert!(prepared
            .get_envs()
            .any(|(name, value)| name == "MAX_THINKING_TOKENS" && value.is_some_and(|v| v == "0")));
    }

    #[test]
    fn only_temporary_failures_are_repeated() {
        let failed = |text: &str, more: Value| {
            let mut answer = json!({"is_error": true, "result": text});
            answer
                .as_object_mut()
                .unwrap()
                .extend(more.as_object().unwrap().clone());
            answer
        };
        for (answer, calls, prefix) in [
            (
                failed(
                    "API Error: 529 Overloaded",
                    json!({"api_error_status": 529}),
                ),
                3,
                "LLM call failed after 3 attempts",
            ),
            (
                failed(
                    "API Error: Request rejected (429)",
                    json!({"api_error_status": 429}),
                ),
                3,
                "LLM call failed after 3 attempts",
            ),
            (
                json!({"result": " "}),
                3,
                "LLM call failed after 3 attempts",
            ),
            (
                failed(
                    "You've hit your session limit · resets 3:45pm",
                    json!({"api_error_status": 429}),
                ),
                1,
                UNAVAILABLE,
            ),
            (
                failed("Not logged in · Please run /login", json!({})),
                1,
                UNAVAILABLE,
            ),
            (
                failed(
                    "There's an issue with the selected model",
                    json!({"api_error_status": 404}),
                ),
                1,
                UNAVAILABLE,
            ),
            (
                json!({"num_turns": 0, "result": "/x isn't available"}),
                1,
                UNAVAILABLE,
            ),
            // A success report, but only the last part of an answer that was cut off.
            (
                json!({"num_turns": 2, "result": "second half"}),
                1,
                OUTPUT_TRUNCATED,
            ),
            (
                failed("exceeded the 700 output token maximum", json!({})),
                1,
                OUTPUT_TRUNCATED,
            ),
            (
                failed(
                    "Prompt is too long",
                    json!({"api_error_status": 400, "terminal_reason": "prompt_too_long"}),
                ),
                1,
                PROMPT_TOO_LARGE,
            ),
            (
                failed("can't help with this", json!({"stop_reason": "refusal"})),
                1,
                REFUSED,
            ),
        ] {
            let fake = FakeClaude::new(&[answer.clone()]);
            let cfg = LlmConfig {
                max_retries: 2,
                ..fake.config()
            };
            let error = chat_completions(&cfg, &messages(), None).unwrap_err();
            assert!(error.starts_with(prefix), "{answer}: {error}");
            assert_eq!(fake.calls(), calls, "{answer}");
            assert_eq!(is_permanent_error(&error), calls == 1, "{error}");
        }
    }

    #[test]
    fn output_that_is_not_json_is_explained_without_the_home_folder() {
        let home = home().unwrap();
        let detail = format!("error: cannot read {}/x", home.display());
        let error = parse_result("", &detail, Some(1), 1).unwrap_err();
        assert_eq!(error, format!("{UNAVAILABLE}: error: cannot read ~/x"));
        assert!(!is_permanent_error(
            &parse_result("", "", Some(0), 1).unwrap_err()
        ));
        assert!(parse_result("", "", None, 1)
            .unwrap_err()
            .contains("no output"));
    }

    #[test]
    fn missing_command_is_explained_without_its_path() {
        let cfg = LlmConfig {
            provider: Provider::ClaudeCode,
            claude_command: "/nowhere/claude".into(),
            max_retries: 3,
            ..Default::default()
        };
        let error = chat_completions(&cfg, &messages(), None).unwrap_err();
        assert!(
            error.starts_with(UNAVAILABLE) && error.contains("claude_command"),
            "{error}"
        );
        assert!(!error.contains("nowhere"));
    }

    #[test]
    fn timeout_and_cancellation_stop_the_command() {
        let fake = FakeClaude::new(&[json!({})]);
        std::fs::write(fake.dir.join("slow"), "").unwrap();
        let cfg = LlmConfig {
            timeout_seconds: 1,
            ..fake.config()
        };
        let started = Instant::now();
        assert!(request(&cfg, &messages(), &RunControl::default())
            .unwrap_err()
            .contains("timeout_seconds=1"));
        let flag = Arc::new(AtomicBool::new(false));
        let control = RunControl::new(flag.clone(), None);
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            flag.store(true, Ordering::Relaxed);
        });
        let error = request(&fake.config(), &messages(), &control).unwrap_err();
        assert_eq!(error, crate::control::CANCELLED);
        canceller.join().unwrap();
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn system_prompt_is_the_same_for_every_chunk() {
        let good = json!({"result": json!({"final_markdown": "Some passage here.", "deviations": []}).to_string()});
        let fake = FakeClaude::new(&[good]);
        let range = |low: f64, high: f64| json!({"count": 9, "p25": low, "p50": low, "p75": high});
        let fingerprint = json!({
            "lexicon": {"avoid_words": ["utilise"]},
            "targets": {"sentence": {"length_words_mean": [10, 20]}},
            "measurements": {"humanization_baseline": {"metrics": {"sentence_length_mean": range(10.0, 30.0)}}}
        });
        let source = format!(
            "First paragraph here.\n\n{}\n",
            "Second paragraph. ".repeat(400).trim()
        );
        let options = crate::apply::ApplyOptions {
            max_retries: Some(1),
            fiction: Some(false),
            variance_seed: Some(3),
            ..Default::default()
        };
        let cfg = LlmConfig {
            max_prompt_tokens: 6000,
            ..fake.config()
        };
        crate::apply::apply_fingerprint(&fingerprint, &source, &cfg, &options).unwrap();
        assert!(fake.calls() > 2);
        let system = fake.read("system.1");
        assert!(system.contains("utilise") && !system.contains("length_words_mean"));
        for call in 1..=fake.calls() {
            assert_eq!(fake.read(&format!("system.{call}")), system);
            let prompt = fake.read(&format!("stdin.{call}"));
            assert!(
                prompt.starts_with("FINGERPRINT.targets:\n{")
                    && prompt.contains("length_words_mean")
            );
            assert!(prompt.contains("TEXT_TO_REWRITE:") && !prompt.contains("utilise"));
        }
    }

    #[test]
    fn usage_limit_keeps_finished_chunks_and_ends_a_run_without_any() {
        let good = json!({"result": json!({"final_markdown": "First passage here.", "deviations": []}).to_string()});
        let limit = json!({"is_error": true, "result": "You've hit your session limit · resets 3pm", "api_error_status": 429});
        let source = format!(
            "First paragraph here.\n\n{}\n",
            "Second paragraph. ".repeat(400).trim()
        );
        let run = |fake: &FakeClaude| {
            let options = crate::apply::ApplyOptions {
                max_retries: Some(2),
                fiction: Some(false),
                ..Default::default()
            };
            let cfg = LlmConfig {
                max_prompt_tokens: 6000,
                max_retries: 2,
                ..fake.config()
            };
            crate::apply::apply_fingerprint(&json!({}), &source, &cfg, &options)
        };
        let fake = FakeClaude::new(&[good, limit.clone()]);
        let result = run(&fake).unwrap();
        let chunks = result["chunks"].as_u64().unwrap() as usize;
        assert!(chunks > 1);
        let markdown = result["final_markdown"].as_str().unwrap();
        assert!(
            markdown.starts_with("First passage here.") && markdown.contains("Second paragraph."),
            "{markdown:.80}"
        );
        let deviations = result["deviations"].as_array().unwrap();
        let kept = deviations
            .iter()
            .filter(|d| d["rule_or_field"] == "apply.chunk")
            .collect::<Vec<_>>();
        assert_eq!(kept.len(), chunks - 1);
        assert!(kept[0]["reason"]
            .as_str()
            .unwrap()
            .contains("hit your session limit"));
        let call = &deviations.last().unwrap()["calls"][0];
        assert_eq!(
            (&call["provider"], &call["temperature"]),
            (&json!("claude_code"), &Value::Null)
        );

        let fake = FakeClaude::new(&[limit]);
        assert!(run(&fake).unwrap_err().contains("hit your session limit"));
        assert_eq!(fake.calls(), chunks);
    }

    #[test]
    fn configuration_is_checked_and_roster_entries_choose_a_provider() {
        let parse = |extra: &str| {
            let cfg = LlmConfig::parse(&format!(
                r#"{{"provider":"claude_code","model":"claude-a"{extra}}}"#
            ))?;
            crate::llm::validate_config(&cfg).map(|()| cfg)
        };
        assert_eq!(parse("").unwrap().provider, Provider::ClaudeCode);
        assert!(parse(r#","reasoning_effort":"none""#)
            .unwrap_err()
            .contains("reasoning_effort"));
        assert!(parse(r#","claude_command":"bin/claude""#)
            .unwrap_err()
            .contains("claude_command"));
        assert!(LlmConfig::parse(r#"{"provider":"claude"}"#)
            .unwrap_err()
            .contains("unknown provider"));
        assert!(LlmConfig::parse(r#"{"provider":"claude_code"}"#)
            .unwrap_err()
            .contains("model"));

        let path =
            std::env::temp_dir().join(format!("stylometric-roster-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(&path, r#"["claude-b",{"model":"local","base_url":"http://localhost:1/v1"},{"provider":"claude_code","model":"claude-c"}]"#).unwrap();
        let base = parse(r#","claude_command":"/opt/claude""#).unwrap();
        let providers = base
            .load_roster(&path)
            .unwrap()
            .iter()
            .map(|e| (e.provider, e.claude_command.clone()))
            .collect::<Vec<_>>();
        let claude = (Provider::ClaudeCode, "/opt/claude".to_string());
        assert_eq!(
            providers,
            [
                claude.clone(),
                (Provider::OpenAiCompatible, "/opt/claude".into()),
                claude
            ]
        );
        let over_http = LlmConfig {
            model: "m".into(),
            ..Default::default()
        }
        .load_roster(&path)
        .unwrap();
        assert_eq!(over_http[0].provider, Provider::OpenAiCompatible);
        assert_eq!(over_http[2].provider, Provider::ClaudeCode);
        std::fs::remove_file(path).unwrap();
    }
}
