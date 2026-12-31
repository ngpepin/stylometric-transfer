//! A running tally of the tokens that language models used.
//!
//! Every answer that a provider reports tokens for adds one line to a local file.
//! The on-demand service, private stdio servers and the command line share it, and
//! it outlives them. A line holds the time, the provider type, the model name and
//! the counts: no text, address or credential.

use crate::llm::LlmConfig;
use chrono::{DateTime, Days, NaiveDate, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Names the file; an empty value turns the tally off.
const FILE_VARIABLE: &str = "STYLOMETRIC_MCP_USAGE_FILE";

/// One model answer.
#[derive(Debug, Serialize, Deserialize)]
struct Entry {
    /// RFC 3339, in UTC.
    time: String,
    provider: String,
    model: String,
    #[serde(flatten)]
    tokens: Tokens,
}

/// Token counts as the provider reported them. `cached` is part of `input`.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
struct Tokens {
    #[serde(rename = "input_tokens")]
    input: u64,
    #[serde(rename = "cached_input_tokens", default)]
    cached: u64,
    #[serde(rename = "output_tokens")]
    output: u64,
}

impl Tokens {
    /// Read an OpenAI-compatible `usage` object; `None` if it holds no counts.
    fn read(usage: &Value) -> Option<Self> {
        let count = |value: &Value| value.as_u64();
        let (input, output) = (count(&usage["prompt_tokens"]), count(&usage["completion_tokens"]));
        if input.unwrap_or(0) + output.unwrap_or(0) == 0 {
            return None;
        }
        Some(Self {
            input: input.unwrap_or(0),
            cached: count(&usage["prompt_tokens_details"]["cached_tokens"]).unwrap_or(0),
            output: output.unwrap_or(0),
        })
    }
}

#[derive(Default)]
struct Sum {
    answers: u64,
    tokens: Tokens,
}

impl Sum {
    fn add(&mut self, tokens: &Tokens) {
        self.answers += 1;
        self.tokens.input += tokens.input;
        self.tokens.cached += tokens.cached;
        self.tokens.output += tokens.output;
    }

    fn to_json(&self) -> Value {
        let mut value = json!(self.tokens);
        value["total_tokens"] = json!(self.tokens.input + self.tokens.output);
        value["answers"] = json!(self.answers);
        value
    }
}

/// Where the tally is kept, or `None` when it is turned off.
fn tally_file() -> Option<PathBuf> {
    // Tests use made-up counts, which must not reach the user's tally.
    if cfg!(test) {
        return None;
    }
    let folder = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    if std::env::var_os(FILE_VARIABLE).is_some() {
        return folder(FILE_VARIABLE);
    }
    let data = if cfg!(windows) {
        folder("LOCALAPPDATA")
    } else {
        folder("XDG_DATA_HOME").or_else(|| folder("HOME").map(|home| home.join(".local/share")))
    };
    data.map(|data| data.join("stylometric-mcp").join("token_usage.jsonl"))
}

/// Add a provider's answer to the tally. A problem here never fails the request.
pub fn record(cfg: &LlmConfig, model: Option<&str>, usage: &Value) {
    let (Some(path), Some(tokens)) = (tally_file(), Tokens::read(usage)) else { return };
    let entry = Entry {
        time: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
        provider: cfg.provider.name().into(),
        model: model.unwrap_or(&cfg.model).into(),
        tokens,
    };
    if let Err(error) = append(&path, &entry) {
        eprintln!("warning: cannot add to the token tally {}: {error}", path.display());
    }
}

fn append(path: &Path, entry: &Entry) -> std::io::Result<()> {
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let mut line = serde_json::to_string(entry)?;
    line.push('\n');
    // One write in append mode: lines of servers that run side by side do not mix.
    std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(line.as_bytes())
}

/// Days listed one by one; the totals always cover the whole period.
const DAYS_LISTED: usize = 31;

/// Sum the tally by model and by day, for the last `days` days or since its start.
pub fn summary(days: Option<u64>) -> Result<Value, String> {
    match tally_file() {
        Some(path) => summarize(&path, days, Utc::now().date_naive()),
        None => Err(format!("no token tally is kept: {FILE_VARIABLE} is empty, or the home folder is unknown")),
    }
}

fn summarize(path: &Path, days: Option<u64>, today: NaiveDate) -> Result<Value, String> {
    let from = match days {
        Some(0) => return Err("`days` must be 1 or more".into()),
        // More days than the calendar has means the whole tally.
        Some(days) => today.checked_sub_days(Days::new(days - 1)),
        None => None,
    };
    let mut first: Option<DateTime<Utc>> = None;
    let mut total = Sum::default();
    let mut models: BTreeMap<(String, String), Sum> = BTreeMap::new();
    let mut by_day: BTreeMap<NaiveDate, Sum> = BTreeMap::new();
    let mut unreadable = 0u64;
    let file = match std::fs::File::open(path) {
        Ok(file) => Some(file),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(format!("cannot read the token tally: {error}")),
    };
    for line in file.into_iter().flat_map(|file| BufReader::new(file).lines()) {
        let line = line.map_err(|error| format!("cannot read the token tally: {error}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let read = || {
            let entry: Entry = serde_json::from_str(&line).ok()?;
            let time: DateTime<Utc> = entry.time.parse().ok()?;
            Some((entry, time))
        };
        let Some((entry, time)) = read() else {
            unreadable += 1;
            continue;
        };
        let day = time.date_naive();
        if from.is_some_and(|from| day < from) {
            continue;
        }
        first = Some(first.map_or(time, |first| first.min(time)));
        total.add(&entry.tokens);
        by_day.entry(day).or_default().add(&entry.tokens);
        models.entry((entry.provider, entry.model)).or_default().add(&entry.tokens);
    }
    let mut models: Vec<_> = models.into_iter().collect();
    models.sort_by_key(|(_, sum)| std::cmp::Reverse(sum.tokens.input + sum.tokens.output));
    let labelled = |sum: Sum, labels: Value| {
        let mut value = sum.to_json();
        value.as_object_mut().into_iter().for_each(|map| map.extend(labels.as_object().cloned().unwrap_or_default()));
        value
    };
    let mut result = json!({
        "first_answer": first.map(|time| time.to_rfc3339_opts(SecondsFormat::Secs, true)),
        "total": total.to_json(),
        "models": models.into_iter().map(|((provider, model), sum)| labelled(sum, json!({"provider": provider, "model": model}))).collect::<Vec<_>>(),
        "days": by_day.into_iter().rev().take(DAYS_LISTED).map(|(day, sum)| labelled(sum, json!({"date": day.to_string()}))).collect::<Vec<_>>(),
    });
    if unreadable > 0 {
        result["unreadable_lines"] = json!(unreadable);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(time: &str, provider: &str, model: &str, input: u64, cached: u64, output: u64) -> Entry {
        Entry { time: time.into(), provider: provider.into(), model: model.into(), tokens: Tokens { input, cached, output } }
    }

    #[test]
    fn reads_the_counts_that_providers_report() {
        let usage = json!({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "prompt_tokens_details": {"cached_tokens": 60}});
        assert_eq!(Tokens::read(&usage), Some(Tokens { input: 100, cached: 60, output: 20 }));
        assert_eq!(Tokens::read(&json!({"prompt_tokens": 7})), Some(Tokens { input: 7, cached: 0, output: 0 }));
        for nothing in [json!(null), json!({}), json!({"prompt_tokens": 0, "completion_tokens": 0}), json!({"prompt_tokens": "7"})] {
            assert_eq!(Tokens::read(&nothing), None, "{nothing}");
        }
    }

    #[test]
    fn sums_by_model_and_day() {
        let folder = std::env::temp_dir().join(format!("stylometric-usage-{}", uuid::Uuid::new_v4()));
        let path = folder.join("deeper").join("token_usage.jsonl");
        let today: NaiveDate = "2026-12-31".parse().unwrap();
        assert_eq!(summarize(&path, None, today).unwrap()["total"]["answers"], 0);
        for entry in [
            entry("2026-12-01T10:00:00Z", "claude_code", "large", 1000, 400, 100),
            entry("2026-12-30T23:59:59Z", "openai_compatible", "small", 10, 0, 5),
            entry("2026-12-31T00:00:00Z", "claude_code", "large", 2000, 0, 200),
        ] {
            append(&path, &entry).unwrap();
        }
        std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(b"half a li\n\n").unwrap();

        let all = summarize(&path, None, today).unwrap();
        assert_eq!(all["total"], json!({"answers": 3, "input_tokens": 3010, "cached_input_tokens": 400, "output_tokens": 305, "total_tokens": 3315}));
        assert_eq!(all["first_answer"], "2026-12-01T10:00:00Z");
        assert_eq!(all["models"][0]["model"], "large");
        assert_eq!(all["models"][0]["total_tokens"], 3300);
        assert_eq!(all["models"][1]["provider"], "openai_compatible");
        assert_eq!(all["days"][0]["date"], "2026-12-31");
        assert_eq!(all["unreadable_lines"], 1);

        assert_eq!(summarize(&path, Some(1), today).unwrap()["total"]["input_tokens"], 2000);
        assert_eq!(summarize(&path, Some(2), today).unwrap()["total"]["answers"], 2);
        assert_eq!(summarize(&path, Some(u64::MAX), today).unwrap()["total"]["answers"], 3);
        assert!(summarize(&path, Some(0), today).is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
