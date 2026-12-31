//! Deterministic post-processing: mandatory humanizer rules that must not
//! depend on the model (em dashes, quote normalization, heading casing).

use crate::headings;
use crate::spelling::{enforce_local_spelling, SpellingRules};
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::Value;
use std::collections::BTreeMap;

/// Mandatory humanizer settings resolved from `config.tunables.json`.
#[derive(Debug, Clone)]
pub struct HumanizerMandatory {
    pub avoid_em_dashes: bool,
    pub emoji_policy: String,
    pub normalize_double_quotes: bool,
    pub normalize_single_quotes: bool,
    pub heading_case_normalization: String,
    pub heading_case_by_level: BTreeMap<usize, String>,
    pub preserve_proper_name_case: bool,
    pub sanitize_heading_qualifiers: bool,
    pub heading_qualifier_allowlist: Vec<String>,
    pub force_local_spelling_rules: String,
    pub force_local_spelling_llm: String,
}

impl Default for HumanizerMandatory {
    fn default() -> Self {
        Self {
            avoid_em_dashes: true,
            emoji_policy: "remove".to_string(),
            normalize_double_quotes: true,
            normalize_single_quotes: true,
            heading_case_normalization: "automatic".to_string(),
            heading_case_by_level: BTreeMap::new(),
            preserve_proper_name_case: true,
            sanitize_heading_qualifiers: false,
            heading_qualifier_allowlist: Vec::new(),
            force_local_spelling_rules: "none".to_string(),
            force_local_spelling_llm: "none".to_string(),
        }
    }
}

pub const EM_DASH: char = '\u{2014}';

#[cfg(test)]
mod regression_tests {
    use super::*;
    #[test]
    fn normalizes_typographic_quotes() {
        assert_eq!(
            enforce_straight_double_quotes("“text”"),
            ("\"text\"".into(), 2)
        );
        assert_eq!(enforce_straight_single_quotes("don’t"), ("don't".into(), 1));
    }
    #[test]
    fn replaces_prose_em_dash() {
        let (text, count) = enforce_no_em_dashes("one—two");
        assert_eq!(count, 1);
        assert!(!text.contains(EM_DASH));
    }
    #[test]
    fn em_dash_replacement_fits_its_context() {
        for (source, expected) in [
            ("one — two", "one, two"),
            ("one—two—three", "one, two, three"),
            ("from 1914—1918", "from 1914-1918"),
            ("| a | — |", "| a | - |"),
            (
                "## Cache design — why it matters",
                "## Cache design: why it matters",
            ),
            ("— A. Writer", "\u{2013} A. Writer"),
            ("\"Wait—\" he said", "\"Wait,\" he said"),
            ("  - item — detail\nnext", "  - item, detail\nnext"),
            ("- — none\n1. — foo", "- \u{2013} none\n1. \u{2013} foo"),
            ("# — Title", "# \u{2013} Title"),
            ("- [ ] — open", "- [ ] \u{2013} open"),
            (
                "See [a — b](https://e.org/A—B) — or https://e.org/C—D now",
                "See [a, b](https://e.org/A—B), or https://e.org/C—D now",
            ),
        ] {
            assert_eq!(enforce_no_em_dashes(source).0, expected, "{source}");
        }
    }
    #[test]
    fn emoji_policy_substitutes_or_removes_without_leaving_gaps() {
        for (source, policy, expected) in [
            ("Done ✅ today", "replace", "Done [OK] today"),
            ("# 🚀 Launch", "replace", "# Launch"),
            ("Ship it 🎉 now", "remove", "Ship it now"),
            ("Ship it 🎉\nnow", "remove", "Ship it\nnow"),
            ("Flags 🇨🇦 and 👩🏽‍💻 vanish", "remove", "Flags and vanish"),
            // Plain text symbols carry meaning in tables and task lists.
            ("| ✓ | ☐ | → |", "replace", "| ✓ | ☐ | → |"),
            ("Keep 🎉", "none", "Keep 🎉"),
            // A joiner without a second emoji must not take the next character.
            ("Odd 🎉\u{200d}\nnext", "remove", "Odd\nnext"),
            ("Odd 🎉\u{200d}[[QUOTE_0]]", "remove", "Odd [[QUOTE_0]]"),
            ("Ship 👩\u{200d}⚕ it", "remove", "Ship it"),
        ] {
            assert_eq!(enforce_emoji_policy(source, policy).0, expected, "{source}");
        }
    }
}

/// Markup that may stand in front of the first word of a line.
static LINE_MARKUP_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^\s*(?:(?:[-*+]|\d+[.)]|#{1,6}|>|\[[ xX]\])(?:\s+|$))*$").unwrap());

/// True when `before` ends inside a URL or a link destination.
fn inside_link_target(before: &str) -> bool {
    let word = before.rsplit(char::is_whitespace).next().unwrap_or(before);
    ["](", "://"]
        .iter()
        .filter_map(|marker| word.rfind(marker).map(|at| &word[at + marker.len()..]))
        .any(|target| !target.contains([')', '>']))
}

/// Replace em dashes with the punctuation that fits their position.
///
/// Prose takes a comma, headings a colon, numeric ranges and table cells a
/// hyphen, and the start of a line or list item an en dash. Link targets are
/// left alone. Code and quotations are masked before this pass runs.
pub fn enforce_no_em_dashes(text: &str) -> (String, usize) {
    if !text.contains(EM_DASH) {
        return (text.to_string(), 0);
    }
    let mut changes = 0usize;
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (body, newline) = match line.strip_suffix('\n') {
            Some(body) => (body, "\n"),
            None => (line, ""),
        };
        let heading = body.trim_start().starts_with('#');
        let mut rest = body;
        let line_start = out.len();
        while let Some(position) = rest.find(EM_DASH) {
            let before = &rest[..position];
            let run = rest[position..]
                .chars()
                .take_while(|c| *c == EM_DASH)
                .count();
            let after = &rest[position + run * EM_DASH.len_utf8()..];
            if inside_link_target(&body[..body.len() - rest.len() + position]) {
                out.push_str(&rest[..rest.len() - after.len()]);
                rest = after;
                continue;
            }
            changes += run;
            let next = after.trim_start().chars().next();
            out.push_str(before);
            let previous = Some(&out[line_start..])
                .filter(|start| !LINE_MARKUP_RE.is_match(start))
                .and_then(|start| start.trim_end().chars().next_back());
            let kept = out.trim_end_matches([' ', '\t']).len().max(line_start);
            rest = after.trim_start_matches([' ', '\t']);
            match (previous, next) {
                // Attribution or dialogue line: a hyphen would start a list.
                (None, Some(_)) => out.push_str("\u{2013} "),
                (None, None) => out.push('\u{2013}'),
                (Some('|'), _) | (_, Some('|')) => {
                    out.push('-');
                    rest = after;
                }
                (Some(a), Some(b)) if a.is_ascii_digit() && b.is_ascii_digit() => {
                    out.truncate(kept);
                    out.push('-');
                }
                (Some(_), Some(b)) => {
                    out.truncate(kept);
                    out.push(if heading { ':' } else { ',' });
                    if !matches!(
                        b,
                        '"' | '\'' | '\u{201d}' | '\u{2019}' | ')' | ']' | '.' | '!' | '?'
                    ) || rest.starts_with("[[")
                    {
                        out.push(' ');
                    }
                }
                (Some(_), None) => {
                    out.truncate(kept);
                    out.push(',');
                }
            }
        }
        out.push_str(rest);
        out.push_str(newline);
    }
    (out, changes)
}

/// Convert curly double quotes to straight quotes.
pub fn enforce_straight_double_quotes(text: &str) -> (String, usize) {
    let mut changes = 0usize;
    let out: String = text
        .chars()
        .map(|c| match c {
            '\u{201c}' | '\u{201d}' | '\u{201e}' | '\u{201f}' => {
                changes += 1;
                '"'
            }
            other => other,
        })
        .collect();
    (out, changes)
}

/// Convert curly single quotes/apostrophes to straight equivalents.
pub fn enforce_straight_single_quotes(text: &str) -> (String, usize) {
    let mut changes = 0usize;
    let out: String = text
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}' => {
                changes += 1;
                '\''
            }
            other => other,
        })
        .collect();
    (out, changes)
}

/// Pictographs in the symbol blocks that render as emoji without a selector.
///
/// Other characters there (check marks, ballot boxes, stars, arrows) are
/// ordinary text symbols and often the only content of a table cell.
const EMOJI_PRESENTATION: &[u32] = &[
    0x2614, 0x2615, 0x267F, 0x2693, 0x26A1, 0x26AA, 0x26AB, 0x26BD, 0x26BE, 0x26C4, 0x26C5, 0x26CE,
    0x26D4, 0x26EA, 0x26F2, 0x26F3, 0x26F5, 0x26FA, 0x26FD, 0x2705, 0x270A, 0x270B, 0x2728, 0x274C,
    0x274E, 0x2753, 0x2754, 0x2755, 0x2757, 0x2795, 0x2796, 0x2797, 0x27B0, 0x27BF,
];
/// Characters that a zero-width joiner can attach to an emoji.
fn is_joinable(ch: char) -> bool {
    matches!(ch as u32, 0x2190..=0x2BFF | 0x1F000..=0x1FAFF)
}

const VARIATION_SELECTOR: char = '\u{FE0F}';
const ZERO_WIDTH_JOINER: char = '\u{200D}';

fn is_emoji(ch: char, next: Option<char>) -> bool {
    let code = ch as u32;
    match code {
        0x1F1E6..=0x1F1FF | 0x1F300..=0x1FAFF | 0x2648..=0x2653 => true,
        0x2600..=0x27BF => next == Some(VARIATION_SELECTOR) || EMOJI_PRESENTATION.contains(&code),
        _ => false,
    }
}

/// Remove emoji, or under `replace` substitute the configured text equivalent.
///
/// Emoji without an equivalent are removed under both policies, together with
/// the space that would otherwise be left doubled or trailing.
pub fn enforce_emoji_policy(text: &str, policy: &str) -> (String, usize) {
    if policy != "remove" && policy != "replace" {
        return (text.to_string(), 0);
    }
    let substitutions = crate::resources::emoji_substitutions();
    let chars: Vec<char> = text.chars().collect();
    let mut changes = 0usize;
    let mut out = String::with_capacity(text.len());
    let mut index = 0usize;
    while index < chars.len() {
        let ch = chars[index];
        let substitute = (policy == "replace")
            .then(|| substitutions.get(&ch))
            .flatten();
        if substitute.is_none() && !is_emoji(ch, chars.get(index + 1).copied()) {
            // A stray selector has no meaning without the emoji it modified.
            if ch != VARIATION_SELECTOR {
                out.push(ch);
            }
            index += 1;
            continue;
        }
        changes += 1;
        index += 1;
        // Consume the rest of the cluster: flags, skin tones and joined emoji.
        while let Some(&follower) = chars.get(index) {
            let joined = chars[index - 1] == ZERO_WIDTH_JOINER && is_joinable(follower);
            let flag = (0x1F1E6..=0x1F1FF).contains(&(ch as u32))
                && chars[index - 1] == ch
                && (0x1F1E6..=0x1F1FF).contains(&(follower as u32));
            if follower == VARIATION_SELECTOR
                || follower == ZERO_WIDTH_JOINER
                || (0x1F3FB..=0x1F3FF).contains(&(follower as u32))
                || joined
                || flag
            {
                index += 1;
            } else {
                break;
            }
        }
        match substitute.filter(|value| !value.is_empty()) {
            Some(value) => out.push_str(value),
            None => {
                let gap_before = out.is_empty() || out.ends_with([' ', '\n']);
                match chars.get(index) {
                    Some(' ') if gap_before => index += 1,
                    Some('\n') | None => out.truncate(out.trim_end_matches(' ').len()),
                    _ => {}
                }
            }
        }
    }
    (out, changes)
}

/// Normalize a configured locale, treating unsupported names as disabled.
fn normalize_locale(value: &Value) -> String {
    let mode = value.as_str().unwrap_or("").trim().to_lowercase();
    match mode.as_str() {
        "none" | "canadian" | "british" | "australian" | "us" => mode,
        _ => "none".to_string(),
    }
}

/// Resolve heading-case aliases and fill unspecified levels with policy defaults.
fn parse_by_level(raw: Option<&Value>) -> BTreeMap<usize, String> {
    let mut out = BTreeMap::new();
    let defaults: [(usize, &str); 8] = [
        (1, "title-case"),
        (2, "sentence-case"),
        (3, "identical"),
        (4, "automatic"),
        (5, "caps"),
        (6, "lower"),
        (7, "automatic"),
        (8, "automatic"),
    ];
    let allowed = [
        "automatic",
        "identical",
        "unchanged",
        "title-case",
        "sentence-case",
        "caps",
        "lower",
    ];
    let mut configured: BTreeMap<usize, String> = BTreeMap::new();
    if let Some(map) = raw.and_then(Value::as_object) {
        for (key, value) in map {
            let k = key.trim().to_lowercase();
            let k = k.strip_prefix('h').unwrap_or(&k).to_string();
            let level: usize = match k.parse() {
                Ok(n) if (1..=8).contains(&n) => n,
                _ => continue,
            };
            let mut v = value.as_str().unwrap_or("").trim().to_lowercase();
            v = match v.as_str() {
                "upper" | "uppercase" => "caps".to_string(),
                "title" => "title-case".to_string(),
                "sentence" => "sentence-case".to_string(),
                other => other.to_string(),
            };
            if allowed.contains(&v.as_str()) {
                configured.insert(level, v);
            }
        }
    }
    for (level, default) in defaults {
        out.insert(
            level,
            configured
                .get(&level)
                .cloned()
                .unwrap_or_else(|| default.to_string()),
        );
    }
    out
}

/// Let the author's measured habits override the general writing rules.
///
/// Turns off the em-dash ban for an author who uses em dashes, and returns the
/// titles of supplied rules that it removed because the author does the opposite.
pub fn respect_author_habits(fingerprint: &Value, tunables: &mut Value, rules: &mut Vec<Value>) -> Vec<String> {
    if tunables["humanizer_mandatory"]["respect_author_habits"].as_bool() == Some(false) {
        return Vec::new();
    }
    let measured = &fingerprint["measurements"];
    let rate = |section: &str, name: &str| measured[section][name].as_f64();
    let conflicts = &tunables["humanizer_conflicts"];
    let limit = |name: &str, default: f64| conflicts[name].as_f64().unwrap_or(default);
    let dashes = measured["punctuation"]["rates_per_1000w"]["em_dashes"]
        .as_f64()
        .is_some_and(|found| found > 0.0 && found >= limit("em_dash_keep_rate", 0.5));
    let hedges = rate("stance_signals", "hedge_rate").is_some_and(|found| found >= limit("hedge_keep_rate", 1.0));
    let impersonal = rate("stance_signals", "first_person_rate")
        .is_some_and(|found| found < limit("first_person_keep_rate", 0.5));
    let contractions = rate("orthography_signals", "contractions_rate");
    let contracts = contractions.is_some_and(|found| found >= limit("contractions_avoid_threshold", 2.0));
    let spells_out = contractions.is_some_and(|found| found < limit("contractions_use_threshold", 0.5));
    let favourites = crate::style_profile::usable_profile(fingerprint)
        .map(|profile| crate::style_profile::word_habits(&profile, usize::MAX)["uses_more_than_most_writers"].clone())
        .unwrap_or_default();

    let mut removed = Vec::new();
    rules.retain(|rule| {
        let title = rule["title"].as_str().unwrap_or("").to_lowercase();
        let watched: Vec<String> = rule["words_to_watch"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|word| word.as_str().map(str::to_lowercase))
            .collect();
        let about = |topic: &str| title.contains(topic) || watched.iter().any(|word| word.contains(topic));
        let conflict = (dashes && about("em dash"))
            || (hedges && about("hedging"))
            || (impersonal && (title.contains("use \"i\"") || title.contains("first person")))
            || (contracts && about("contraction") && title.contains("avoid"))
            || (spells_out && about("contraction") && title.contains("use"))
            || watched.iter().flat_map(|word| word.split(['/', ',']).flat_map(|part| part.split(" or "))).any(|word| {
                favourites.as_array().is_some_and(|list| list.iter().any(|known| known == word.trim()))
            });
        if conflict {
            removed.push(rule["title"].as_str().unwrap_or("untitled rule").to_string());
        }
        !conflict
    });
    if dashes {
        tunables["humanizer_mandatory"]["avoid_em_dashes"] = serde_json::json!(false);
    }
    removed
}

/// Resolve mandatory humanizer settings from a tunables document.
pub fn load_mandatory(tunables: &Value) -> HumanizerMandatory {
    let mandatory = tunables.get("humanizer_mandatory");
    let mandatory = match mandatory {
        Some(v) if v.is_object() => v,
        _ => return HumanizerMandatory::default(),
    };
    let mut conf = HumanizerMandatory::default();
    conf.avoid_em_dashes = mandatory
        .get("avoid_em_dashes")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    conf.emoji_policy = mandatory
        .get("emoji_policy")
        .and_then(Value::as_str)
        .unwrap_or("none")
        .to_string();
    conf.normalize_double_quotes = mandatory
        .get("normalize_double_quotes")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    conf.normalize_single_quotes = mandatory
        .get("normalize_single_quotes")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut mode = mandatory
        .get("heading_case_normalization")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    // Retain compatibility with the older Boolean heading-case setting.
    if mode.is_empty() {
        mode = match mandatory
            .get("allow_heading_case_changes")
            .and_then(Value::as_bool)
        {
            Some(true) => "automatic".to_string(),
            Some(false) => "identical".to_string(),
            None => String::new(),
        };
    }
    if !matches!(mode.as_str(), "automatic" | "identical" | "by-level") {
        mode = "by-level".to_string();
    }
    conf.heading_case_normalization = mode;
    conf.heading_case_by_level = parse_by_level(mandatory.get("heading_case_by_level"));
    conf.preserve_proper_name_case = mandatory
        .get("preserve_proper_name_case")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    match mandatory.get("sanitize_heading_qualifiers") {
        Some(Value::Object(obj)) => {
            conf.sanitize_heading_qualifiers =
                obj.get("enabled").and_then(Value::as_bool).unwrap_or(true);
            conf.heading_qualifier_allowlist = obj
                .get("allowlist")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
        }
        Some(other) => {
            conf.sanitize_heading_qualifiers = other.as_bool().unwrap_or(false);
        }
        None => {}
    }
    // Separate model and deterministic spelling settings inherit the legacy value.
    let legacy = mandatory
        .get("force_local_spelling")
        .map(normalize_locale)
        .unwrap_or_else(|| "none".to_string());
    conf.force_local_spelling_llm = match mandatory.get("force_local_spelling_LLM") {
        Some(v) => normalize_locale(v),
        None => legacy.clone(),
    };
    conf.force_local_spelling_rules = match mandatory.get("force_local_spelling_rules") {
        Some(v) => normalize_locale(v),
        None => legacy,
    };
    conf
}
/// One deterministic post-processing edit, recorded for the deviations report.
#[derive(Debug, Clone)]
pub struct PostprocessChange {
    pub rule_or_field: String,
    pub reason: String,
    pub count: usize,
}

/// Result of the deterministic humanizer pass.
#[derive(Debug, Clone)]
pub struct PostprocessResult {
    pub text: String,
    pub changes: Vec<PostprocessChange>,
}

/// Compile valid non-empty heading exceptions as case-insensitive patterns.
fn compile_allowlist(patterns: &[String]) -> Vec<Regex> {
    patterns
        .iter()
        .filter(|p| !p.trim().is_empty())
        .filter_map(|p| Regex::new(&format!("(?i){}", p)).ok())
        .collect()
}

/// Apply the mandatory humanizer rules in the same order as
/// `apply_fingerprint.py`, returning the rewritten text plus change records.
///
/// Both inputs must still be masked: these rules edit everything they see.
pub fn apply_mandatory_humanizer(
    source_markdown: &str,
    rewritten_markdown: &str,
    conf: &HumanizerMandatory,
    spelling_rules: &SpellingRules,
) -> PostprocessResult {
    let mut text = rewritten_markdown.to_string();
    // Record actual edits so the final report can identify which rules affected the text.
    let mut changes: Vec<PostprocessChange> = Vec::new();

    if conf.avoid_em_dashes {
        let (next, removed) = enforce_no_em_dashes(&text);
        text = next;
        if removed > 0 {
            changes.push(PostprocessChange {
                rule_or_field: "punctuation.em_dashes".to_string(),
                reason: "Em dashes removed to satisfy humanizer_mandatory constraint.".to_string(),
                count: removed,
            });
        }
    }

    if !conf.emoji_policy.is_empty() && conf.emoji_policy != "none" {
        let (next, removed) = enforce_emoji_policy(&text, &conf.emoji_policy);
        text = next;
        if removed > 0 {
            changes.push(PostprocessChange {
                rule_or_field: "emoji_policy".to_string(),
                reason: format!("Applied emoji policy '{}'.", conf.emoji_policy),
                count: removed,
            });
        }
    }

    if conf.normalize_double_quotes {
        let (next, replaced) = enforce_straight_double_quotes(&text);
        text = next;
        if replaced > 0 {
            changes.push(PostprocessChange {
                rule_or_field: "punctuation.double_quotes".to_string(),
                reason: "Curly double quotes normalized to straight quotes (humanizer_mandatory)."
                    .to_string(),
                count: replaced,
            });
        }
    }

    if conf.normalize_single_quotes {
        let (next, replaced) = enforce_straight_single_quotes(&text);
        text = next;
        if replaced > 0 {
            changes.push(PostprocessChange {
                rule_or_field: "punctuation.single_quotes".to_string(),
                reason: "Curly single quotes normalized to straight quotes (humanizer_mandatory)."
                    .to_string(),
                count: replaced,
            });
        }
    }

    if conf.sanitize_heading_qualifiers {
        let allowlist = compile_allowlist(&conf.heading_qualifier_allowlist);
        let (next, sanitized) = headings::enforce_heading_qualifiers(&text, &allowlist);
        text = next;
        if sanitized > 0 {
            changes.push(PostprocessChange {
                rule_or_field: "structure.heading_qualifiers".to_string(),
                reason: "Heading qualifiers removed when safe (humanizer_mandatory).".to_string(),
                count: sanitized,
            });
        }
    }

    if conf.force_local_spelling_rules != "none" {
        let (next, replacements) =
            enforce_local_spelling(&text, &conf.force_local_spelling_rules, spelling_rules);
        text = next;
        if replacements > 0 {
            changes.push(PostprocessChange {
                rule_or_field: "orthography.local_spelling".to_string(),
                reason: format!(
                    "Enforced {} spelling via deterministic rules regardless of fingerprint.",
                    conf.force_local_spelling_rules
                ),
                count: replacements,
            });
        }
    }

    if headings::heading_case_is_deterministic(
        &conf.heading_case_normalization,
        &conf.heading_case_by_level,
    ) {
        let (next, edits) = headings::enforce_heading_case_normalization_from_source(
            source_markdown,
            &text,
            &conf.heading_case_normalization,
            &conf.heading_case_by_level,
            conf.preserve_proper_name_case,
        );
        text = next;
        if edits > 0 {
            changes.push(PostprocessChange {
                rule_or_field: "structure.heading_case".to_string(),
                reason: format!(
                    "Applied heading case normalization mode '{}' (humanizer_mandatory).",
                    conf.heading_case_normalization
                ),
                count: edits,
            });
        }
    }

    PostprocessResult { text, changes }
}
