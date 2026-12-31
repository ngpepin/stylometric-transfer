//! Tolerant parsing of JSON written by language models.
//!
//! Follows the order the project requires: strict parse, then deterministic
//! repair of the mistakes models commonly make. Callers may fall back to an LLM
//! repair request when this returns `None`.

use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::Value;

/// String fields in which models tend to emit Markdown quotes without escaping.
const STRING_FIELDS: &[&str] = &[
    "final_markdown",
    "chunk_summary",
    "reason",
    "rule_or_field",
    "replacement",
    "note",
];
const STRING_ARRAY_FIELDS: &[&str] = &["notes"];

static KEY_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"(?:[^"\\]|\\.)*"\s*:"#).unwrap());

/// Parse a model answer; `truncated` says that it reached the output limit.
///
/// A cut-off answer counts only if its JSON is complete. Repairing it would turn
/// the fragment into a shorter text that looks finished.
pub fn parse_answer(content: &str, truncated: bool) -> Option<Value> {
    if !truncated {
        return parse_json_lenient(content);
    }
    let answer = strip_reasoning(content.trim());
    serde_json::from_str(answer)
        .ok()
        .or_else(|| serde_json::from_str(fenced_block(answer)?).ok())
}

/// Parse model output into JSON, tolerating reasoning text, code fences,
/// surrounding prose, raw control characters and unescaped quotes.
pub fn parse_json_lenient(content: &str) -> Option<Value> {
    let trimmed = content.trim();
    if let Ok(value) = serde_json::from_str(trimmed) {
        return Some(value);
    }
    let answer = strip_reasoning(trimmed);
    let mut candidates = vec![answer];
    candidates.extend(fenced_block(answer));
    if let (Some(start), Some(end)) = (answer.find('{'), answer.rfind('}')) {
        if start < end {
            candidates.push(&answer[start..=end]);
        }
    }
    // Prefer any candidate that is valid as written over a repaired one.
    candidates
        .iter()
        .find_map(|candidate| serde_json::from_str(candidate).ok())
        .or_else(|| {
            candidates
                .iter()
                .filter(|candidate| candidate.starts_with('{'))
                .find_map(|candidate| repair(candidate))
        })
}

/// Drop a leading reasoning trace that a server did not separate from the answer.
fn strip_reasoning(text: &str) -> &str {
    const CLOSE: &str = "</think>";
    match text.rfind(CLOSE) {
        // Leave the tag alone when it can only be part of the JSON payload.
        Some(end) if !text.starts_with(['{', '[', '`']) => text[end + CLOSE.len()..].trim(),
        _ => text,
    }
}

fn fenced_block(text: &str) -> Option<&str> {
    let after = &text[text.find("```")? + 3..];
    let after = after.strip_prefix("json").unwrap_or(after);
    // The payload may itself contain fences, so the last one closes the block.
    Some(after[..after.rfind("```")?].trim())
}

fn repair(text: &str) -> Option<Value> {
    if let Ok(value) = serde_json::from_str(&escape_string_contents(text)) {
        return Some(value);
    }
    let mut repaired = text.to_string();
    for field in STRING_FIELDS {
        repaired = escape_field_quotes(&repaired, field)?;
    }
    for field in STRING_ARRAY_FIELDS {
        repaired = escape_array_quotes(&repaired, field)?;
    }
    serde_json::from_str(&escape_string_contents(&repaired)).ok()
}

/// Escape raw control characters and stray backslashes inside JSON strings.
fn escape_string_contents(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut chars = text.chars().peekable();
    let mut in_string = false;
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                in_string = !in_string;
                out.push(ch);
            }
            '\\' if in_string => match chars.peek().copied() {
                Some('u') => {
                    let hex = chars.clone().skip(1).take(4);
                    let valid =
                        hex.clone().count() == 4 && hex.clone().all(|c| c.is_ascii_hexdigit());
                    out.push_str(if valid { "\\" } else { "\\\\" });
                }
                Some(next) if "\"\\/bfnrt".contains(next) => {
                    chars.next();
                    out.push(ch);
                    out.push(next);
                }
                // `\(`, `\_` and similar are Markdown or LaTeX, not JSON escapes.
                _ => out.push_str("\\\\"),
            },
            '\n' if in_string => out.push_str("\\n"),
            '\r' if in_string => out.push_str("\\r"),
            '\t' if in_string => out.push_str("\\t"),
            c if in_string && c.is_control() && (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// True when the text after a quote shows that the quote ended a field value:
/// the object or array closes, or a comma introduces another key.
fn ends_field(rest: &str) -> bool {
    let rest = rest.trim_start();
    if rest.is_empty() || rest.starts_with(['}', ']']) {
        return true;
    }
    let Some(next) = rest.strip_prefix(',').map(str::trim_start) else {
        return false;
    };
    next.is_empty() || next.starts_with(['}', ']']) || KEY_RE.is_match(next)
}

/// Copy one string value to `out`, escaping quotes that do not terminate it.
/// Returns the offset after the closing quote, or `None` if there is none.
fn copy_value(text: &str, start: usize, out: &mut String, ends: fn(&str) -> bool) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut from = start;
    let mut index = start;
    while index < bytes.len() {
        match bytes[index] {
            // Skip the escaped character; continuation bytes are never `"` or `\`.
            b'\\' => index += 2,
            b'"' => {
                out.push_str(&text[from..index]);
                if ends(&text[index + 1..]) {
                    out.push('"');
                    return Some(index + 1);
                }
                out.push_str("\\\"");
                index += 1;
                from = index;
            }
            _ => index += 1,
        }
    }
    None
}

/// Escape stray quotes in every value of `field`; `None` if a value is cut off.
fn escape_field_quotes(text: &str, field: &str) -> Option<String> {
    let pattern = Regex::new(&format!(r#""{field}"\s*:\s*""#)).ok()?;
    let mut out = String::with_capacity(text.len() + 16);
    let mut position = 0usize;
    while let Some(found) = pattern.find_at(text, position) {
        out.push_str(&text[position..found.end()]);
        position = copy_value(text, found.end(), &mut out, ends_field)?;
    }
    out.push_str(&text[position..]);
    Some(out)
}

/// Escape stray quotes in the items of every string array called `field`.
fn escape_array_quotes(text: &str, field: &str) -> Option<String> {
    let pattern = Regex::new(&format!(r#""{field}"\s*:\s*\["#)).ok()?;
    let ends_item = |rest: &str| {
        let rest = rest.trim_start();
        rest.is_empty() || rest.starts_with([',', ']'])
    };
    let mut out = String::with_capacity(text.len() + 16);
    let mut position = 0usize;
    while let Some(found) = pattern.find_at(text, position) {
        out.push_str(&text[position..found.end()]);
        position = found.end();
        while let Some(ch) = text[position..].chars().next() {
            position += ch.len_utf8();
            out.push(ch);
            match ch {
                ']' => break,
                '"' => position = copy_value(text, position, &mut out, ends_item)?,
                _ => {}
            }
        }
    }
    out.push_str(&text[position..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn markdown(content: &str) -> Option<String> {
        parse_json_lenient(content)?["final_markdown"]
            .as_str()
            .map(str::to_string)
    }

    #[test]
    fn accepts_plain_fenced_and_reasoned_output() {
        let object = r#"{"final_markdown":"Text."}"#;
        for content in [
            object.to_string(),
            format!("```json\n{object}\n```"),
            format!("Here it is:\n{object}\nDone."),
            format!("<think>I might write {{\"a\": 1}} first.</think>\n{object}"),
            format!("leftover reasoning {{x}}</think>{object}"),
        ] {
            assert_eq!(markdown(&content).as_deref(), Some("Text."), "{content}");
        }
        let tagged = r#"{"final_markdown":"The </think> tag."}"#;
        assert_eq!(markdown(tagged).as_deref(), Some("The </think> tag."));
    }

    #[test]
    fn repairs_unescaped_quotes_and_control_characters() {
        let content = "{\"final_markdown\": \"She said \"hello, there\" twice.\nNew line\twith tab.\", \"deviations\": [{\"rule_or_field\": \"x\", \"reason\": \"kept \"as is\" here\"}], \"self_check\": {\"notes\": [\"a \"b\" c\", \"d\"]}}";
        let value = parse_json_lenient(content).unwrap();
        assert_eq!(
            value["final_markdown"],
            "She said \"hello, there\" twice.\nNew line\twith tab."
        );
        assert_eq!(value["deviations"][0]["reason"], "kept \"as is\" here");
        assert_eq!(value["self_check"]["notes"][0], "a \"b\" c");
    }

    #[test]
    fn repairs_invalid_escapes_without_touching_valid_ones() {
        let content = r#"{"final_markdown": "A \_literal\_ \(x\) \u00e9 \\ \n \unit"}"#;
        assert_eq!(
            markdown(content).unwrap(),
            "A \\_literal\\_ \\(x\\) é \\ \n \\unit"
        );
    }

    #[test]
    fn truncated_output_is_not_accepted() {
        assert!(parse_json_lenient(r#"{"final_markdown": "The text stops"#).is_none());
        assert!(parse_json_lenient(r#"{"final_markdown": "He said "stop" and then"#).is_none());
        assert!(parse_json_lenient("not json at all").is_none());
    }

    #[test]
    fn payload_containing_code_fences_survives() {
        let content = "```json\n{\"final_markdown\":\"Run:\\n```sh\\nls\\n```\\nDone.\"}\n```";
        assert_eq!(markdown(content).unwrap(), "Run:\n```sh\nls\n```\nDone.");
    }

    #[test]
    fn cut_off_answers_are_not_repaired() {
        let fragment = r#"{"final_markdown": "The map {"a": "b"} is used and then many"#;
        assert!(parse_answer(fragment, true).is_none());
        let complete = r#"{"final_markdown": "Done."}"#;
        assert_eq!(
            parse_answer(complete, true).unwrap()["final_markdown"],
            "Done."
        );
        let fenced = format!("```json\n{complete}\n```");
        assert_eq!(
            parse_answer(&fenced, true).unwrap()["final_markdown"],
            "Done."
        );
    }
}
