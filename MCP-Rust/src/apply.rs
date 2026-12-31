//! Rewrite orchestration: mask -> measure -> LLM -> repair -> post-process -> score.
//!
//! Ports the rewrite loop of `apply_fingerprint.py` without depending on the
//! Python tree. All prompts come from the embedded `resources/prompts.json`,
//! and every deterministic rule reads the embedded tunables/spelling data.

use crate::chunking::{self, Chunk};
use crate::control::RunControl;
use crate::filters::{self, QuoteMode};
use crate::json_repair::parse_answer;
use crate::llm::{self, chat_completions_budgeted, LlmConfig, Message, RetryBudget};
use crate::measurements::compute_measurements;
use crate::postprocess::{apply_mandatory_humanizer, load_mandatory, respect_author_habits, PostprocessChange};
use crate::protect::{self, Masks};
use crate::resources;
use crate::rewrite_checks::{self, banned_uses};
use crate::scoring::{
    compute_style_compliance, has_correctable_deltas, style_match_probability, style_retry_feedback,
};
use crate::spelling::SpellingRules;
use crate::style_profile::{self, Profile};
use crate::text;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Narrative voice overrides (`--1st-person` / `--2nd-person` / `--3rd-person`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersonOverride {
    First,
    Second,
    Third,
}

impl PersonOverride {
    /// Human-readable label used in prompts and reports.
    pub fn label(self) -> &'static str {
        match self {
            PersonOverride::First => "first-person",
            PersonOverride::Second => "second-person",
            PersonOverride::Third => "third-person",
        }
    }
}

/// Options controlling a rewrite run.
#[derive(Debug, Clone, Default)]
pub struct ApplyOptions {
    /// Force fiction / non-fiction handling; `None` auto-detects.
    pub fiction: Option<bool>,
    /// Force narrative voice regardless of the fingerprint.
    pub person: Option<PersonOverride>,
    /// Author name used with `Third` person prompts.
    pub author_name: Option<String>,
    /// Extra style-loop retries after the first attempt.
    pub max_retries: Option<u32>,
    /// Variation preset; defaults to the embedded perplexity_level.
    pub perplexity: Option<String>,
    /// Optional model identifiers, rotated by chunk.
    pub roster: Vec<String>,
    /// Per-call override of the server's default rotation policy.
    pub roster_enabled: Option<bool>,
    /// Seeded shuffle of each full roster cycle, or round robin when absent.
    pub roster_seed: Option<u64>,
    /// Override the controller and micro-variation seed; zero selects a fresh run seed.
    pub variance_seed: Option<u64>,
    /// Changes to the embedded tunables; omitted settings keep their defaults.
    pub tunables: Option<Value>,
    pub humanizer_rules: Vec<Value>,
    pub debug: bool,
    /// Cancellation and progress reporting for the caller.
    pub control: RunControl,
}

/// Allocate model indices in complete roster cycles, optionally shuffled with a reproducible seed.
fn roster_indices(size: usize, count: usize, seed: Option<u64>) -> Vec<usize> {
    if size == 0 {
        return Vec::new();
    }
    let mut rng = seed.map(crate::variance::PythonRandom::new);
    let mut result = Vec::with_capacity(count);
    while result.len() < count {
        let mut cycle: Vec<usize> = (0..size).collect();
        if let Some(rng) = &mut rng {
            rng.shuffle(&mut cycle);
        }
        result.extend(cycle);
    }
    result.truncate(count);
    result
}

/// Deviation names the server itself reports; a model may not claim them.
const RESERVED_DEVIATIONS: &[&str] =
    &["llm_provenance", "apply.chunk", "skip_llm", "meaning_check", "kept_passages", "removed_habits"];

/// Where the controller sets a target for one chunk, whole-number goals follow it.
/// The factors turn its units into those of the metric.
const OVERLAY_COUNTS: [(&str, &str, f64); 4] = [
    ("comma_density_per_100w", "punctuation.commas", 10.0),
    ("punctuation_semicolons_per_1000w", "punctuation.semicolons", 1.0),
    ("punctuation_colons_per_1000w", "punctuation.colons", 1.0),
    ("punctuation_em_dashes_per_1000w", "punctuation.em_dashes", 1.0),
];

/// Say in whole numbers what a passage should have more or less of.
fn count_goals(fingerprint: &Value, profile: Option<&Profile>, voice: &str, overruled: &[&str], overlay: &Value) -> Vec<Value> {
    let Some(profile) = profile else { return Vec::new() };
    let ranges: BTreeMap<&str, (f64, f64)> = OVERLAY_COUNTS
        .iter()
        .filter_map(|(adjusted, name, factor)| {
            let target = &overlay["metrics"][*adjusted]["target"];
            Some((*name, (target[0].as_f64()? * factor, target[1].as_f64()? * factor)))
        })
        .collect();
    style_profile::count_goals(fingerprint, profile, voice, overruled, &ranges)
}

/// A passage that clearly reads like the author already and is therefore left alone.
struct KeptPassage {
    token: String,
    text: String,
    starts: String,
    ends: String,
    report: Value,
}

/// Build the request that replaces banned words sentence by sentence.
fn banned_words_prompt(uses: &[rewrite_checks::BannedUse], terms: &[String], fingerprint: &Value) -> Option<Vec<Message>> {
    let mut user = resources::prompt_group("banned_words")?["user"].clone();
    user["sentences"] = uses
        .iter()
        .enumerate()
        .map(|(index, found)| json!({"id": index + 1, "sentence": found.sentence, "banned_terms": found.terms}))
        .collect();
    user["all_banned_terms"] = json!(terms);
    if let Some(words) = fingerprint["lexicon"]["preferred_words"].as_array().filter(|words| !words.is_empty()) {
        user["words_this_author_prefers"] = json!(words);
    }
    Some(vec![Message::system(resources::prompt("banned_words", "system")?), Message::user(user.to_string())])
}

/// Read the corrected sentences from an answer, by their number.
fn corrected_sentences(answer: &Value) -> BTreeMap<usize, String> {
    answer["sentences"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|item| Some((item["id"].as_u64()? as usize, item["sentence"].as_str()?.to_string())))
        .collect()
}

/// Why an attempt produced no usable rewrite.
struct AttemptError {
    message: String,
    /// The model answered but the answer was rejected, so telling it why can help.
    rejected: bool,
}

/// Reduce masked text to the author's own prose, which is what fingerprints measure.
fn author_voice(masked: &str, masks: &Masks, mode: QuoteMode) -> String {
    filters::filter_author_voice(&masks.strip(masked), mode)
}

/// Start the provenance entry of one model call.
fn call_record(config: &LlmConfig, temperature: Value, chunk_index: usize, depth: u64, purpose: &str) -> Value {
    json!({
        "provider": config.provider.name(), "model": config.model,
        "temperature": temperature,
        "max_tokens": config.max_tokens, "max_prompt_tokens": config.max_prompt_tokens,
        "timeout_seconds": config.timeout_seconds, "max_retries": config.max_retries,
        "think": config.think, "reasoning_effort": config.reasoning_effort,
        "chunk_index": chunk_index, "recovery_depth": depth,
        "purpose": purpose, "status": "attempted"
    })
}

/// Validate a parsed rewrite and return its Markdown in canonical placeholder form.
fn accept_rewrite(value: &Value, chunk: &str, masks: &Masks) -> Result<String, String> {
    let markdown = extract_markdown(value)?;
    if markdown.trim().is_empty() && !chunk.trim().is_empty() {
        return Err("LLM returned an empty rewrite for non-empty input".to_string());
    }
    let markdown = masks.normalize(chunk, &markdown);
    // Reject damaged protected content before scoring or accepting.
    masks.validate(chunk, &markdown)?;
    let mut markdown = protect::isolate_blocks(chunk, &markdown);
    // Models trim their answers, which would move a nested item out of its list.
    let indent = &chunk[..chunk.len() - chunk.trim_start_matches([' ', '\t']).len()];
    if !markdown.starts_with([' ', '\t']) {
        markdown.insert_str(0, indent);
    }
    Ok(markdown)
}

/// Add the clean-up of kept passages to that of the rest of the document.
fn merged_changes(applied: &[PostprocessChange], kept: &[PostprocessChange]) -> Vec<PostprocessChange> {
    let mut merged = applied.to_vec();
    for change in kept {
        match merged.iter_mut().find(|other| other.rule_or_field == change.rule_or_field) {
            Some(same) => same.count += change.count,
            None => merged.push(change.clone()),
        }
    }
    merged
}

/// Report how much the document grew or shrank, so lost content is visible.
fn count_changes(source: &str, output: &str) -> Vec<Value> {
    let entry = |rule: &str, unit: &str, before: usize, after: usize| {
        let percent = (after as f64 - before as f64) / before.max(1) as f64 * 100.0;
        json!({
            "rule_or_field": rule,
            format!("input_{unit}"): before,
            format!("output_{unit}"): after,
            "percent_change": percent,
        })
    };
    vec![
        entry("line_count_change", "lines", source.lines().count(), output.lines().count()),
        entry("word_count_change", "words", text::word_count(source), text::word_count(output)),
        entry(
            "paragraph_count_change",
            "paragraphs",
            text::split_paragraphs(source).len(),
            text::split_paragraphs(output).len(),
        ),
    ]
}

/// Build the rewrite prompt for one chunk.
///
/// Claude Code caches the system prompt between requests, so for that provider
/// everything that stays the same for a whole document goes there.
fn build_apply_prompt(
    fingerprint: &Value,
    measurements: &Value,
    chunk: &str,
    options: &ApplyOptions,
    provider: llm::Provider,
) -> Vec<Message> {
    let system = resources::prompt("apply", "system").unwrap_or(
        "You rewrite text to match an explicit style fingerprint while preserving meaning.",
    );
    static TEMPLATE: once_cell::sync::Lazy<String> = once_cell::sync::Lazy::new(|| {
        resources::prompt_group("apply")
            .and_then(|group| group.get("user"))
            .map(Value::to_string)
            .unwrap_or_default()
    });
    let template = TEMPLATE.as_str();
    // Preserve style-bearing fields while omitting audit-only snapshots.
    // The full fingerprint remains available to deterministic scoring.
    let mut prompt_fingerprint = fingerprint.clone();
    if let Some(extraction) = prompt_fingerprint.pointer_mut("/metadata/extraction").and_then(Value::as_object_mut) {
        extraction.remove("tunables_snapshot");
    }
    let cached = provider == llm::Provider::ClaudeCode;
    // The controller overlay adjusts this section for every chunk.
    let targets = if cached { prompt_fingerprint.as_object_mut().and_then(|fp| fp.remove("targets")) } else { None };
    let fingerprint_text = prompt_fingerprint.to_string();
    let measurements_text = measurements.to_string();

    let mut voice = String::new();
    if let Some(person) = options.person {
        voice.push_str(&format!("\nVOICE_OVERRIDE: {}", person.label()));
        if person == PersonOverride::Third {
            if let Some(name) = &options.author_name {
                voice.push_str(&format!("\nAUTHOR_NAME: {name}"));
            }
        }
    }

       if !options.humanizer_rules.is_empty() {
        voice.push_str(&format!("\nHUMANIZER_GUIDELINES (subordinate to meaning and fingerprint constraints): {}", json!(options.humanizer_rules)));
    }
    let mandatory = load_mandatory(options.tunables.as_ref().unwrap_or_else(|| resources::tunables()));
    if mandatory.force_local_spelling_llm != "none" {
        voice.push_str(&format!("\nSPELLING_LOCALE: {}. Apply this locale to mutable prose only; preserve quotations and protected content.", mandatory.force_local_spelling_llm));
    }

    // Everything so far is identical for every chunk of the document.
    let document_wide = if cached { std::mem::take(&mut voice) } else { String::new() };
    if chunk.contains("[[") {
        voice.push_str("\nPROTECTED_PLACEHOLDERS: Every token of the form [[NAME_NUMBER]] stands for content you cannot see, such as code, a quotation, a citation, math or HTML. Copy each one exactly once, unchanged and in its place. Never invent, merge, translate or drop one.");
    }

 // Assemble the JSON template and runtime inputs explicitly.
    let mut user = String::with_capacity(template.len() + fingerprint_text.len() + chunk.len() + 256);
    user.push_str(template);
    user.push_str("\n\nFINGERPRINT:\n");
    user.push_str(&fingerprint_text);
    let mut system = system.to_string();
    if cached {
        system.push_str("\n\n");
        system.push_str(&std::mem::take(&mut user));
        system.push_str(&document_wide);
        if let Some(targets) = targets {
            system.push_str("\n\nThe fingerprint's \"targets\" section comes with each text.");
            user.push_str(&format!("FINGERPRINT.targets:\n{targets}"));
        }
    }
    user.push_str("\n\nINPUT_MEASUREMENTS:\n");
    user.push_str(&measurements_text);
    user.push_str(&voice);
    user.push_str("\n\nTEXT_TO_REWRITE:\n");
    user.push_str(chunk);
    vec![Message::system(system), Message::user(user)]
}

/// Extract `final_markdown` from a parsed rewrite response.
fn extract_markdown(value: &Value) -> Result<String, String> {
    value
        .get("final_markdown")
        .and_then(Value::as_str)
        .map(|s| s.to_string())
        .ok_or_else(|| "LLM rewrite response is missing a string final_markdown field".to_string())
}

/// Rewrite `markdown` to match `fingerprint`.
///
/// Returns the rewritten Markdown plus a report containing deviations, the
/// deterministic post-processing changes, compliance score, and calibrated
/// style-match probability.
pub fn apply_fingerprint(
    fingerprint: &Value,
    markdown: &str,
    config: &LlmConfig,
    options: &ApplyOptions,
) -> Result<Value, String> {
    if !fingerprint.is_object() {
        return Err("fingerprint must be a JSON object".to_string());
    }

    // Complete partial tunables once, so every later stage sees the same policy.
    let given = options.tunables.as_ref().map(|tunables| &tunables["style_retry"]);
    let mut tunables = resources::merge_tunables(options.tunables.as_ref())?;
    // A threshold that the caller chose for this call wins over the calibrated one.
    let calibrated = tunables["style_retry"]["use_calibrated_threshold"].as_bool() != Some(false)
        && given.is_none_or(|retry| retry["threshold"].is_null() || retry["use_calibrated_threshold"] == json!(true));
    let mut humanizer_rules = options.humanizer_rules.clone();
    let skipped_rules = respect_author_habits(fingerprint, &mut tunables, &mut humanizer_rules);
    let options = &ApplyOptions { tunables: Some(tunables), humanizer_rules, ..options.clone() };
    let mut scored_fingerprint = fingerprint.clone();
    if options.person.is_some() {
        // Do not mark a rewrite down for the pronouns it was asked to change.
        crate::style_profile::ignore_person(&mut scored_fingerprint);
    }
    let fingerprint = &scored_fingerprint;
    let tunables = options.tunables.as_ref().expect("tunables were just resolved");
    let tunable = |path: &[&str]| path.iter().try_fold(tunables, |value, key| value.get(*key));
    let tunable_u64 = |path: &[&str], default: u64| tunable(path).and_then(Value::as_u64).unwrap_or(default);
    let tunable_f64 = |path: &[&str], default: f64| tunable(path).and_then(Value::as_f64).unwrap_or(default);
    let enabled = |section: &str, key: &str| tunables[section][key].as_bool() != Some(false);

 // Preserve quoted material in non-fiction while allowing fictional dialogue to be rewritten.
    let preserve_quotes = !options.fiction.unwrap_or_else(|| {
        filters::detect_fiction(
            markdown,
            tunable_u64(&["fiction_detection", "quote_span_min"], 6) as usize,
            tunable_f64(&["fiction_detection", "quoted_ratio_min"], 0.03),
            tunable_f64(&["fiction_detection", "quote_para_ratio_min"], 0.2),
            tunable_f64(&["fiction_detection", "quoted_ratio_force"], 0.08),
        )
    });
    let quote_mode = if preserve_quotes { QuoteMode::NonFiction } else { QuoteMode::Fiction };
    let (whole, mut masks) = protect::mask_document(markdown, preserve_quotes);
    let mandatory = load_mandatory(tunables);
    let spelling_rules = SpellingRules::from_json(&resources::SPELLING_RULES);
    let author = style_profile::usable_profile(fingerprint);
    let banned = if enabled("rewrite_checks", "banned_words") { rewrite_checks::banned_terms(fingerprint) } else { Vec::new() };
    let mut kept: Vec<KeptPassage> = Vec::new();
    let mut kept_changes = Vec::new();
    let mut masked = String::new();
    if let Some(profile) = author.as_ref().filter(|_| enabled("keep_fitting", "enabled") && options.person.is_none()) {
        let bar = style_profile::Bar::deserialize(&tunables["keep_fitting"]).map_err(|e| format!("tunables.keep_fitting: {e}"))?;
        let mut from = 0usize;
        for (start, end) in rewrite_checks::prose_passages(&whole, bar.min_words) {
            let passage = whole[start..end].trim_end();
            let prose = author_voice(passage, &masks, quote_mode);
            let Some(mut report) = style_profile::already_fits(fingerprint, profile, &prose, &bar) else { continue };
            // The rest of the document gets local spelling and straight quotes, so this passage does too.
            let processed = apply_mandatory_humanizer(passage, passage, &mandatory, &spelling_rules);
            let must_change = !banned_uses(passage, &banned).is_empty()
                || processed.changes.iter().any(|c| matches!(c.rule_or_field.as_str(), "punctuation.em_dashes" | "emoji_policy"));
            if must_change || masks.validate(passage, &processed.text).is_err() {
                continue;
            }
            let words: Vec<&str> = prose.split_whitespace().collect();
            let excerpt = |words: &[&str]| words.join(" ");
            report["words"] = json!(text::word_count(&prose));
            report["starts"] = json!(excerpt(&words[..words.len().min(40)]));
            let token = masks.keep(&processed.text);
            masked.push_str(&whole[from..start]);
            masked.push_str(&token);
            from = start + passage.len();
            kept.push(KeptPassage {
                token,
                text: processed.text,
                starts: excerpt(&words[..words.len().min(40)]),
                ends: excerpt(&words[words.len().saturating_sub(40)..]),
                report,
            });
            kept_changes.extend(processed.changes);
        }
        masked.push_str(&whole[from..]);
    } else {
        masked.push_str(&whole);
    }
    let masks = masks;
    let voice = |text: &str| author_voice(text, &masks, quote_mode);
    eprintln!("[MCP apply] Protected {} regions; quotation preservation: {}", masks.len(), preserve_quotes);
       let level = options
        .perplexity
        .as_deref()
        .or_else(|| tunable(&["perplexity_level"]).and_then(Value::as_str))
        .unwrap_or("default");
    let profile = tunable(&["perplexity_profiles", level])
        .ok_or_else(|| format!("unknown perplexity preset: {level}"))?;
 let multiplier = profile["llm"]["temperature_multiplier"]
        .as_f64()
        .unwrap_or(1.0);
    let min_chunks = profile["chunking"]["min_chunks_when_perturbing"]
        .as_u64()
        .unwrap_or(1) as usize;
    let estimate = text::estimate_tokens(&masked);
    let (roster_enabled, roster) = config.resolve_apply_roster(
        options.roster_enabled, &options.roster, options.roster_seed,
    )?;
    config.require_ready()?;
    roster.iter().try_for_each(LlmConfig::require_ready)?;
    let roster: Vec<LlmConfig> = roster.iter().map(|provider| crate::limits::resolve(provider, estimate, &options.control)).collect();
    // Taking turns needs a chunk for every model.
    let min_chunks = if roster_enabled { min_chunks.max(roster.len()) } else { min_chunks };
       let controller = &tunables["humanization_controller"];
    let variance = &tunables["humanizer_variance"];
    let variance_seed = options.variance_seed.map(|seed| {
        if seed == 0 {
            rand::random::<u64>()
        } else {
            seed
        }
    });
    let provider_limit = roster.iter().map(|provider| provider.max_prompt_tokens).min().unwrap_or(config.max_prompt_tokens) as usize;
    // Reserve space for the fingerprint, instructions, measurements and dynamic context.
    let (planning_fp, planning_overlay) = crate::variance::overlay(fingerprint, controller, &profile["humanization_controller"], 1, variance_seed);
 let sample = build_apply_prompt(&planning_fp, &compute_measurements(&voice(&masked)), "", options, config.provider);
    let overhead = text::estimate_tokens_for_messages(sample.iter().map(|m| m.content.as_str()))
        .saturating_add(text::estimate_tokens(&profile.to_string()))
 .saturating_add(text::estimate_tokens(&planning_overlay.to_string()));
    let reserve = (provider_limit / 10).max(256);
    let available = provider_limit.saturating_sub(overhead).saturating_sub(reserve);
    eprintln!("[MCP apply] Prompt limit: {}; estimated overhead: {}; dynamic reserve: {}; available source budget: {}", provider_limit, overhead, reserve, available);
    // The model's limits decide how much is rewritten in one go, up to a whole document.
    let speed = tunable_u64(&["chunking", "min_tokens_per_second"], 25);
    let budget = roster.iter().fold(available, |budget, provider| {
        // With its reasoning and the JSON around it, an answer took 1.6 times the
        // estimated tokens of its source; a longer chunk would be cut off.
        let output = (provider.max_tokens / 2) as usize;
        // Prompt and answer share the context.
        let shared = provider.context.map_or(usize::MAX, |context| (context as usize).saturating_sub(overhead + reserve) / 3);
        // A model of this speed finishes the answer before the request times out.
        let in_time = (provider.timeout_seconds.saturating_mul(speed) as usize).max(1000);
        budget.min(output).min(shared).min(in_time)
    });
    // An operator's cap is made smaller for authors whose sentences vary a lot.
    let cap = profile["chunking"]["max_input_tokens"].as_u64().or_else(|| tunable(&["chunking", "max_input_tokens"]).and_then(Value::as_u64)).filter(|cap| *cap > 0);
    let budget = cap.map_or(budget, |cap| {
        let factor = crate::variance::factor(fingerprint, &tunables["chunking"]["variance_aware"]);
        budget.min((cap as f64 * factor) as usize)
    }).max(1);
    let perturbing = controller["enabled"].as_bool() == Some(true)
        || variance["enabled"].as_bool() == Some(true);
    let budget = if (perturbing || roster_enabled) && min_chunks > 1 {
        budget.min(estimate.div_ceil(min_chunks).max(200))
    } else {
        budget
    };
    // If the static prompt alone cannot fit, no subdivision can repair it.
    let minimum = build_apply_prompt(&planning_fp, &compute_measurements(""), "", options, config.provider);
    let minimum_tokens = text::estimate_tokens_for_messages(minimum.iter().map(|m| m.content.as_str()))
 .saturating_add(text::estimate_tokens(&profile.to_string()));
    if minimum_tokens >= provider_limit {
        return Err(format!("Fingerprint and rewrite instructions require approximately {minimum_tokens} tokens, exceeding the available prompt budget of {provider_limit}; increase max_prompt_tokens or reduce fingerprint overhead"));
    }
    let budget = if available == 0 {
        // The conservative reserve may exceed remaining space. Start with a
        // practical cap and let exact assembled-prompt checks subdivide it.
        cap.map_or(usize::MAX, |cap| cap as usize).min(provider_limit.saturating_sub(minimum_tokens)).max(1)
    } else { budget };
    let chunks = chunking::split(&masked, budget);
    eprintln!("[MCP apply] Prepared {} chunks; input estimate: {} tokens; chunk budget: {}; perplexity: {}", chunks.len(), estimate, budget, level);
    let indices = roster_indices(roster.len(), chunks.len(), options.roster_seed);
    let summary_enabled = tunable(&["chunking", "chunk_summary", "enabled"])
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let summary_words =
        tunable_u64(&["chunking", "chunk_summary", "summary_words"], 50) as usize;
    let mut summary = String::new();
    let mut model_trace = Vec::new();
    let mut usage_trace = Vec::new();
    let mut provenance = Vec::new();

       let retries = if tunable(&["style_retry", "enabled"]).and_then(Value::as_bool) == Some(false) { 0 } else { options
        .max_retries
        .unwrap_or_else(|| tunable_u64(&["style_retry", "max_retries"], 1) as u32) };

    // One shared pool of additional attempts across the entire rewrite. Every
    // chunk still receives an initial attempt even after retries are exhausted.
    let mut retry_budget = RetryBudget::controlled(config.max_retries.saturating_add(retries), options.control.clone());
    let mut rewritten = String::new();
    let mut deviations: Vec<Value> = Vec::new();
    if !skipped_rules.is_empty() {
        deviations.push(json!({
            "rule_or_field": "humanizer_rules",
            "reason": "These rules were not applied because the author measurably does the opposite.",
            "rules": skipped_rules,
        }));
    }
    if !kept.is_empty() {
        eprintln!("[MCP apply] Keeping {} passages that already read like the author", kept.len());
        deviations.push(json!({
            "rule_or_field": "kept_passages",
            "reason": "These passages already read like the author, so they were not sent to be rewritten.",
            "passages": kept.iter().map(|passage| &passage.report).collect::<Vec<_>>(),
        }));
    }
    let check_meaning = enabled("rewrite_checks", "meaning");
    let whole_numbers = enabled("count_goals", "enabled");
    let mut changes_found = 0usize;
    let mut banned_left = std::collections::BTreeSet::new();

    // Keep each chunk on its assigned model, including all retries for that chunk.
    let max_depth = tunable_u64(&["chunking", "recovery_split_max_depth"], 2);
    let min_chars = tunable_u64(&["chunking", "recovery_split_min_chars"], 800) as usize;
    let fixed_threshold = tunable_f64(&["style_retry", "threshold"], 0.59);
    // Asking for em dashes that post-processing then removes wastes a retry.
    let mut overruled = Vec::new();
    if mandatory.avoid_em_dashes {
        overruled.push("punctuation.em_dashes");
    }
    if !preserve_quotes {
        overruled.extend(crate::scoring::content_bound_metrics(options.person.is_some()));
    }
    let mut rewritten_chunks = 0usize;
    let mut last_failure = None;
    let mut work: std::collections::VecDeque<(Chunk, usize, u64)> = chunks.into_iter().zip(indices).map(|(chunk, model)| (chunk, model, 0)).collect();
    let mut total_chunks = work.len();
    let mut index = 0usize;
    while let Some((owned_chunk, model_index, depth)) = work.pop_front() {
        options.control.check()?;
        options.control.report(index as u64, total_chunks as u64, &format!("Rewriting chunk {} of {total_chunks}", index + 1));
        let chunk = &owned_chunk.text;
        let config = &roster[model_index];
        let chunk_voice = voice(chunk);
        if chunk_voice.trim().is_empty() {
            // Nothing here is the author's prose, so there is nothing to restyle.
            deviations.push(json!({
                "rule_or_field": "skip_llm",
                "reason": "Chunk contains no author-voice content; preserved verbatim.",
                "chunk_index": index + 1
            }));
            model_trace.push(Value::Null);
            chunking::append(&mut rewritten, &owned_chunk.separator, chunk);
            index += 1;
            continue;
        }
        model_trace.push(json!(config.model));
        eprintln!("[MCP apply] Chunk {}/{}: measuring {} words; model {}", index + 1, total_chunks, text::word_count(chunk), config.model);
        let measurements = compute_measurements(&chunk_voice);
        let (chunk_fp, mut overlay) = crate::variance::overlay(
            fingerprint,
            controller,
            &profile["humanization_controller"],
            index + 1,
            variance_seed,
        );
        if mandatory.avoid_em_dashes {
            if let Some(metrics) = overlay["metrics"].as_object_mut() {
                metrics.remove("punctuation_em_dashes_per_1000w");
            }
        }
        let mut feedback = Value::Null;
        // Guidance about the previous attempt: why it was rejected or scored low.
        let mut correction: Option<String> = None;
        let mut previous_score: Option<(String, f64, f64, Value, usize)> = None;
        // Notes for this chunk that a retry with its own feedback no longer needs.
        let mut goals = if whole_numbers { count_goals(fingerprint, author.as_ref(), &chunk_voice, &overruled, &overlay) } else { Vec::new() };
        let excerpts: Vec<Value> = kept
            .iter()
            .filter(|passage| chunk.contains(&passage.token))
            .map(|passage| json!({"placeholder": passage.token, "starts": passage.starts, "ends": passage.ends}))
            .collect();
        let mut attempt = 0u32;
        let mut best_text = chunk.clone();
        let mut best_score = -1.0_f64;
        let mut best_changes = usize::MAX;
        let mut best_deviations = Vec::new();
        let mut chunk_error: Option<String> = None;
        let mut unusable = false;
        // A chunk this large can be split when it exceeds a size limit.
        let splittable = depth < max_depth && chunk.len() >= min_chars;
        // Serialize invariant chunk data once, not once per style retry.
        let base_messages = build_apply_prompt(&chunk_fp, &measurements, chunk, options, config.provider);
        loop {
            if attempt > 0 && !retry_budget.take() { break; }
            let mut messages = base_messages.clone();
            eprintln!("[MCP apply] Chunk {}/{}: rewrite attempt {}/{}", index + 1, total_chunks, attempt + 1, retries.saturating_add(1));
            if !overlay.is_null() {
                messages[1]
                    .content
                    .push_str(&format!("\nCONTROLLER_OVERLAY:\n{overlay}"));
            }
            if !feedback.is_null() {
                messages[1]
                    .content
                    .push_str(&format!("\nCONTROLLER_FEEDBACK:\n{feedback}"));
            }
            messages[1].content.push_str(&format!(
                "\n\nVARIATION_PROFILE (meaning preservation takes precedence): {}",
                profile
            ));
            if summary_enabled && !summary.is_empty() {
                messages[1].content.push_str(&format!("\n\nPREVIOUS_CHUNK_CONTEXT (context only; do not repeat or add these facts to this chunk):\n{summary}"));
            }
            let note = |name: &str, entries: &[Value]| (!entries.is_empty()).then(|| format!("\n\n{name}:\n{}", json!(entries)));
            for guidance in [note("KEPT_PASSAGES (kept_passages)", &excerpts), note("COUNT_GOALS (count_goals)", &goals), correction.clone()].into_iter().flatten() {
                let used = text::estimate_tokens_for_messages(messages.iter().map(|m| m.content.as_str()));
                // Guidance is optional: never let it push a prompt over the limit.
                if (used + text::estimate_tokens(&guidance) + 1) as u64 <= config.max_prompt_tokens {
                    messages[1].content.push_str(&guidance);
                }
            }
            // Any failure for this attempt (transport, unparseable JSON, missing
            // markdown, damaged placeholders) is recoverable: record it, count the
            // attempt, and retry or fall back rather than aborting the whole run.
            let mut repairs: Vec<Value> = Vec::new();
            let mut call = call_record(config, config.recorded_temperature(config.scaled_temperature(multiplier)), index + 1, depth, "rewrite");
            let mut validated = false;
            let outcome: Result<(Value, String), AttemptError> = (|| {
                let failed = |message| AttemptError { message, rejected: false };
                let rejected = |message| AttemptError { message, rejected: true };
                let completion = chat_completions_budgeted(
                    config,
                    &messages,
                    Some(config.scaled_temperature(multiplier)),
                    &mut retry_budget,
                )
                .map_err(failed)?;
                if options.debug { eprintln!("[MCP LLM] {}", completion.content); }
                eprintln!("[MCP apply] Provider response received; validating rewrite and protected content");
                call["status"] = json!("response_received");
                call["usage"] = json!(completion.usage);
                call["response_model"] = json!(completion.model);
                usage_trace.extend(completion.usage);
                if let Some(value) = parse_answer(&completion.content, completion.truncated) {
                    let markdown = accept_rewrite(&value, chunk, &masks).map_err(rejected)?;
                    validated = true;
                    return Ok((value, markdown));
                }
                if completion.truncated {
                    return Err(failed(format!("{}={} before the rewrite was complete", llm::OUTPUT_TRUNCATED, config.max_tokens)));
                }
                // Repairing the syntax is cheaper than rewriting again, but only
                // when the answer plainly contains a rewrite. It costs one retry.
                let invalid = || rejected("LLM returned invalid rewrite JSON".to_string());
                if !completion.content.contains("\"final_markdown\"") || !retry_budget.take() {
                    return Err(invalid());
                }
                eprintln!("[MCP apply] Chunk {}/{}: requesting JSON repair", index + 1, total_chunks);
                let mut repair_call = call.clone();
                repair_call["purpose"] = json!("json_repair");
                repair_call["temperature"] = config.recorded_temperature(0.0);
                repair_call["status"] = json!("attempted");
                if let Some(record) = repair_call.as_object_mut() {
                    record.remove("usage");
                    record.remove("response_model");
                }
                let repaired = chat_completions_budgeted(config, &llm::repair_messages(&completion.content), Some(0.0), &mut retry_budget);
                let result = repaired.map_err(|_| invalid()).and_then(|repair| {
                    repair_call["status"] = json!("response_received");
                    repair_call["usage"] = json!(repair.usage);
                    repair_call["response_model"] = json!(repair.model);
                    usage_trace.extend(repair.usage);
                    let value = parse_answer(&repair.content, repair.truncated).ok_or_else(invalid)?;
                    let markdown = accept_rewrite(&value, chunk, &masks).map_err(rejected)?;
                    repair_call["status"] = json!("validated");
                    Ok((value, markdown))
                });
                repairs.push(repair_call);
                result
            })();
            if validated { call["status"] = json!("validated"); }
            provenance.push(call);
            provenance.append(&mut repairs);
            let (value, mut candidate) = match outcome {
                Ok(pair) => pair,
                Err(AttemptError { message, rejected }) => {
                    options.control.check()?;
                    if message.starts_with(crate::local_model::UNAVAILABLE)
                        && !provenance.iter().any(|call| call["status"] == "validated")
                    {
                        // Nothing is rewritten yet, and every chunk would fail the same way.
                        return Err(message);
                    }
                    // A small chunk that was cut off fell victim to a long reasoning
                    // trace, which varies between attempts.
                    let permanent = llm::is_permanent_error(&message)
                        && (splittable || !message.starts_with(llm::OUTPUT_TRUNCATED));
                    eprintln!("[MCP apply] Chunk {}/{}: attempt failed ({}): {}", index + 1, total_chunks, if permanent { "permanent error" } else { "retryable error" }, message);
                    unusable = rejected;
                    if rejected {
                        let mut note = format!("\n\nPREVIOUS_ATTEMPT_REJECTED: {message}. Return one valid JSON object with a string final_markdown field.");
                        let tokens = masks.tokens_in(chunk);
                        if !tokens.is_empty() {
                            note.push_str(&format!(" final_markdown must contain each of these placeholders exactly once: {}", tokens.join(" ")));
                        }
                        correction = Some(note);
                    }
                    chunk_error = Some(message);
                    if permanent { break; }
                    attempt += 1;
                    if attempt > retries {
                        break;
                    }
                    continue;
                }
            };
            let mut variance_ops = Vec::new();
            if variance["enabled"].as_bool() == Some(true) {
                let seed = variance_seed
                    .or_else(|| variance["seed"].as_u64())
                    .unwrap_or(0)
                    .wrapping_add(index as u64 + 1);
                let rate = profile["humanizer_variance"]["max_ops_per_1000w"]
                    .as_f64()
                    .or_else(|| variance["max_ops_per_1000w"].as_f64())
                    .unwrap_or(0.0);
                let (perturbed, operations) =
                    crate::variance::perturb(&candidate, seed, rate, &variance["allowed_ops"]);
                // A perturbation that damages a placeholder is recoverable: discard the
                // ops and fall back to the unperturbed candidate instead of aborting.
                if masks.validate(chunk, &perturbed).is_ok() {
                    candidate = perturbed;
                    variance_ops = operations;
                }
            }
            // Controller feedback goes along with a style retry; it never causes one.
            feedback = if controller["feedback_enabled"].as_bool() == Some(true)
                && u64::from(attempt) < controller["max_feedback_retries"].as_u64().unwrap_or(3)
            {
                crate::variance::feedback(&overlay, &voice(&candidate), controller)
            } else {
                Value::Null
            };
            // An unchanged rewrite keeps its score, and its feedback stays valid.
            let (score, threshold, style_feedback, changes) = match previous_score.take() {
                Some((previous, score, threshold, feedback, changes)) if previous == candidate => (score, threshold, feedback, changes),
                _ => {
                    let candidate_voice = voice(&candidate);
                    let changes = if check_meaning { rewrite_checks::meaning_changes(&chunk_voice, &candidate_voice) } else { Vec::new() };
                    let compliance = compute_style_compliance(fingerprint, &candidate_voice);
                    let threshold = compliance["threshold"].as_f64().filter(|_| calibrated).unwrap_or(fixed_threshold);
                    let score = compliance["score"].as_f64().unwrap_or(0.0);
                    let feedback = if score < threshold && has_correctable_deltas(&compliance, &overruled) {
                        let mut feedback = style_retry_feedback(fingerprint, &compliance, &candidate_voice, threshold, &overruled);
                        if !changes.is_empty() {
                            feedback["meaning_check"] = json!(rewrite_checks::meaning_feedback(&changes));
                        }
                        let goals = if whole_numbers { count_goals(fingerprint, author.as_ref(), &candidate_voice, &overruled, &overlay) } else { Vec::new() };
                        if !goals.is_empty() {
                            feedback["count_goals"] = json!(goals);
                        }
                        feedback
                    } else {
                        Value::Null
                    };
                    (score, threshold, feedback, changes.len())
                }
            };
            previous_score = Some((candidate.clone(), score, threshold, style_feedback.clone(), changes));
            let satisfied = style_feedback.is_null();
            correction = (!style_feedback.is_null()).then(|| format!("\n\nSTYLE_FEEDBACK (style_feedback):\n{style_feedback}"));
            if correction.is_some() {
                // The feedback holds goals counted in the rewrite itself.
                goals.clear();
            }
            eprintln!("[MCP apply] Chunk {}/{}: compliance {:.3}; target {:.3}; sentences to compare {}; variance edits {}", index + 1, total_chunks, score, threshold, changes, variance_ops.len());
            // Meaning comes before style: the attempt with fewer possible changes of meaning wins.
            if best_score < 0.0 || changes < best_changes || (changes == best_changes && score > best_score) {
                best_score = score;
                best_changes = changes;
                best_text = candidate;
                best_deviations = value
                    .get("deviations")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter(|item| {
                        item.is_object()
                            && !item["rule_or_field"].as_str().is_some_and(|name| RESERVED_DEVIATIONS.contains(&name))
                    })
                    .cloned()
                    .collect();
                for op in variance_ops {
                    best_deviations.push(json!({"rule_or_field":"tunables.humanizer_variance","reason":"Bounded deterministic variation","operation":op}));
                }
            }
            attempt += 1;
            if satisfied || attempt > retries {
                break;
            }
        }
        // What exceeds a limit fits once the chunk is smaller. Unusable answers are also
        // less likely then, and one no longer leaves a whole document as it was.
        let too_large = unusable || chunk_error.as_deref().is_some_and(|error| {
            [llm::PROMPT_TOO_LARGE, llm::OUTPUT_TRUNCATED, llm::TIMED_OUT].iter().any(|kind| error.starts_with(kind))
        });
        if best_score < 0.0 && splittable && too_large {
            let target = (text::estimate_tokens(chunk) / 2).max(1);
            let mut parts = chunking::split(chunk, target);
            if parts.len() > 1 && parts.iter().all(|part| part.text.len() < chunk.len()) {
                let joined = chunking::join(&parts);
                // Never discard or reorder source words during recovery.
                if masks.validate(chunk, &joined).is_err()
                    || !chunk.split_whitespace().eq(joined.split_whitespace())
                {
                    eprintln!("[MCP apply] Recovery split rejected: source content changed");
                } else {
                    eprintln!("[MCP apply] Chunk {}: no usable rewrite; splitting into {} smaller chunks (depth {})", index + 1, parts.len(), depth + 1);
                    total_chunks += parts.len() - 1;
                    model_trace.pop();
                    parts[0].separator.insert_str(0, &owned_chunk.separator);
                    for part in parts.into_iter().rev() {
                        work.push_front((part, model_index, depth + 1));
                    }
                    continue;
                }
            }
        }
        // If every attempt failed, keep the original chunk (already `best_text`) and
        // record the deviation instead of discarding previously completed chunks.
        if best_score < 0.0 {
            let error = chunk_error.unwrap_or_else(|| "no attempt succeeded".to_string());
            deviations.push(json!({
                "rule_or_field": "apply.chunk",
                "reason": format!("chunk {} could not be rewritten; original text preserved: {error}", index + 1),
                "chunk_index": index + 1
            }));
            last_failure = Some(error);
        } else {
            rewritten_chunks += 1;
        }
        // Replace banned words in the chosen rewrite, then report what is left to look at.
        let uses = banned_uses(&best_text, &banned);
        if !uses.is_empty() {
            // Headings are reported only, because their wording is the document's structure.
            let repairable: Vec<_> = uses.iter().filter(|found| !found.sentence.starts_with('#')).cloned().collect();
            let wanted = !repairable.is_empty() && best_text != *chunk && enabled("rewrite_checks", "repair_banned_words");
            let mut replaced = Vec::new();
            if let Some(messages) = wanted.then(|| banned_words_prompt(&repairable, &banned, fingerprint)).flatten() {
                options.control.check()?;
                eprintln!("[MCP apply] Chunk {}/{}: replacing banned words in {} sentences", index + 1, total_chunks, repairable.len());
                let mut call = call_record(config, config.recorded_temperature(config.temperature), index + 1, depth, "banned_word_repair");
                let answer = chat_completions_budgeted(config, &messages, None, &mut retry_budget).ok().and_then(|completion| {
                    call["status"] = json!("response_received");
                    call["usage"] = json!(completion.usage);
                    call["response_model"] = json!(completion.model);
                    usage_trace.extend(completion.usage);
                    parse_answer(&completion.content, completion.truncated)
                });
                if let Some(answer) = answer {
                    call["status"] = json!("validated");
                    let (text, numbers) = rewrite_checks::replace_banned(&best_text, &repairable, &corrected_sentences(&answer), &banned);
                    if masks.validate(chunk, &text).is_ok() {
                        (best_text, replaced) = (text, numbers);
                    }
                }
                options.control.check()?;
                provenance.push(call);
            }
            let left = banned_uses(&best_text, &banned);
            banned_left.extend(left.iter().flat_map(|found| found.terms.iter().cloned()));
            let found: std::collections::BTreeSet<&String> = uses.iter().flat_map(|found| &found.terms).collect();
            best_deviations.push(json!({
                "rule_or_field": "lexicon.avoid_words",
                "reason": "Banned words or phrases were found in the rewrite.",
                "found": found,
                "sentences_corrected": replaced.len(),
                "remaining": left.iter().map(|found| json!({"terms": found.terms, "sentence": found.sentence})).collect::<Vec<_>>(),
                "chunk_index": index + 1,
            }));
        }
        let changes = if check_meaning { rewrite_checks::meaning_changes(&chunk_voice, &voice(&best_text)) } else { Vec::new() };
        if !changes.is_empty() {
            changes_found += changes.len();
            best_deviations.push(json!({
                "rule_or_field": "meaning_check",
                "reason": "Compare these sentences with the source. The check is mechanical: a listed pair may still say the same, and an unlisted change is possible.",
                "changes": changes,
                "chunk_index": index + 1,
            }));
        }
        // Carry a bounded excerpt of the rewrite forward as continuity context.
        // Summarising the source chunk would feed the model pre-rewrite text.
        // Placeholders are left out: the next chunk must not reproduce them.
        if summary_enabled {
            summary = masks.strip(&best_text)
                .split_whitespace()
                .rev()
                .take(summary_words)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join(" ");
        }
        deviations.extend(best_deviations);
        eprintln!("[MCP apply] Chunk {}/{} complete: {}", index + 1, total_chunks, if best_score < 0.0 { "original preserved after failure".to_string() } else { format!("best compliance {:.3}", best_score) });
        chunking::append(&mut rewritten, &owned_chunk.separator, &best_text);
        index += 1;
    }
    // Returning the untouched source as a success would hide a total failure.
    if let (0, Some(error)) = (rewritten_chunks, last_failure) {
        return Err(format!("no chunk could be rewritten; last error: {error}"));
    }
    options.control.check()?;
    options.control.report(total_chunks as u64, total_chunks as u64, "Post-processing and scoring");

    // Apply deterministic rules while protected regions are still masked.
    eprintln!("[MCP apply] Applying mandatory post-processing rules");
    let processed = apply_mandatory_humanizer(
        &masked,
        rewritten.trim_end(),
        &mandatory,
        &spelling_rules,
    );
    // The rewrite itself is already validated. If a deterministic rule damaged
    // protected content, drop that pass instead of the whole document.
    let (final_masked, applied) = match masks.validate(&masked, &processed.text) {
        Ok(()) => (processed.text.as_str(), processed.changes.as_slice()),
        Err(error) => {
            eprintln!("[MCP apply] Post-processing discarded: {error}");
            deviations.push(json!({"rule_or_field": "postprocess", "reason": format!("Mandatory post-processing was not applied because it altered protected content: {error}")}));
            (rewritten.trim_end(), &[][..])
        }
    };
    eprintln!("[MCP apply] Restoring {} protected regions; {} post-processing changes", masks.len(), applied.len());
    // Restore protected content before computing the final document-level metrics.
    let mut final_markdown = masks.restore(final_masked);
    if markdown.ends_with('\n') && !final_markdown.ends_with('\n') {
        final_markdown.push('\n');
    }
    deviations.extend(count_changes(markdown, &final_markdown));
    // Masking normalizes line endings; give the caller back the original style.
    if markdown.contains("\r\n") {
        final_markdown = final_markdown.replace("\r\n", "\n").replace('\n', "\r\n");
    }
    eprintln!("[MCP apply] Computing final document compliance and probability");
    // Passages that stayed as they were are the author's prose too.
    let revealed = kept.iter().fold(final_masked.to_string(), |text, passage| text.replace(&passage.token, &passage.text));
    let final_voice = voice(&revealed);
    let mut compliance = compute_style_compliance(fingerprint, &final_voice);
    let probability = style_match_probability(&mut compliance, text::estimate_tokens(&final_voice) as u64);
    let changes: Vec<Value> = merged_changes(applied, &kept_changes)
        .iter()
        .map(|c| json!({"rule_or_field": c.rule_or_field, "reason": c.reason, "count": c.count}))
        .collect();

    let mut habits_removed = Vec::new();
    if enabled("rewrite_checks", "removed_habits") {
        let usual: BTreeMap<&str, f64> = [("first_person", "stance.first_person_rate"), ("questions", "punctuation.questions")]
            .into_iter()
            .filter_map(|(habit, metric)| Some((habit, style_profile::usual(author.as_ref()?, metric)?)))
            .collect();
        let asked_for: &[&str] = if options.person.is_some() { &["first_person"] } else { &[] };
        let rows = rewrite_checks::removed_habits(&voice(&whole), &final_voice, &usual, asked_for);
        habits_removed = rows.iter().filter(|row| row["change"] == "removed").map(|row| row["habit"].clone()).collect();
        if !rows.is_empty() {
            deviations.push(json!({
                "rule_or_field": "removed_habits",
                "reason": "What the draft had and the rewrite clearly has less of. Rates are per 1,000 words; vocabulary width is different words per 100; sentence variety is the spread of sentence lengths divided by their average.",
                "habits": rows,
            }));
        }
    }
    let checks = json!({
        "sentences_to_compare": check_meaning.then_some(changes_found),
        "banned_words_left": banned_left,
        "habits_removed": habits_removed,
        "passages_kept": kept.len(),
    });

    deviations.push(json!({"rule_or_field": "llm_provenance", "perplexity": level, "roster_seed": options.roster_seed, "variance_seed": variance_seed, "calls": provenance}));

    Ok(json!({
       "final_markdown": final_markdown,
              "deviations": deviations,
              "postprocess_changes": changes,
              "checks": checks,
              "compliance": compliance,
              "style_match_probability": probability,
    "chunks": total_chunks,
    "perplexity": level,
    "chunk_models": model_trace,
    "roster_enabled": roster_enabled,
    "llm_usage": usage_trace
          }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fiction_dialogue_remains_editable() {
        let source = "She said, \"This is dialogue.\"";
        let (fiction, _) = protect::mask_document(source, false);
        let (nonfiction, masks) = protect::mask_document(source, true);
        assert_eq!(fiction, source);
        assert!(nonfiction.contains("[[QUOTE_0]]"));
        assert_eq!(masks.restore(&nonfiction), source);
    }

    #[test]
    fn rewrite_requires_markdown_string() {
        assert!(extract_markdown(&json!({})).is_err());
        assert!(extract_markdown(&json!({"final_markdown": 42})).is_err());
        assert_eq!(
            extract_markdown(&json!({"final_markdown": "Valid text."})).unwrap(),
            "Valid text."
        );
    }

    #[test]
    fn rewrite_prompt_includes_embedded_rules() {
        let messages = build_apply_prompt(
            &json!({}),
            &json!({}),
            "Sample text.",
            &ApplyOptions::default(),
            llm::Provider::OpenAiCompatible,
        );
        assert!(messages[1].content.contains("output_format"));
        assert!(messages[1].content.contains("Preserve meaning strictly"));
        assert!(messages[1].content.contains("Sample text."));
    }

    #[test]
    fn compact_prompt_preserves_style_constraints_and_omits_audit_snapshot() {
        let fingerprint = json!({
            "metadata": {"extraction": {"model": "test", "tunables_snapshot": {"audit_marker": "x".repeat(16000)}}},
            "targets": {"sentence": {"length_words_mean": {"target": [10, 20]}}},
            "controls": {"copyright_sensitive": true},
            "lexicon": {"avoid_words": ["example"]}
        });
        let messages = build_apply_prompt(&fingerprint, &json!({}), "Sample text.", &ApplyOptions::default(), llm::Provider::OpenAiCompatible);
        let body = &messages[1].content;
        assert!(!body.contains("audit_marker"));
        assert!(!body.contains("tunables_snapshot"));
        assert!(body.contains("length_words_mean"));
        assert!(body.contains("copyright_sensitive"));
        assert!(body.contains("avoid_words"));
        assert!(fingerprint.pointer("/metadata/extraction/tunables_snapshot").is_some());
        assert!(text::estimate_tokens(body) < text::estimate_tokens(&fingerprint.to_string()));
    }

    #[test]
    fn rewrite_prompt_does_not_double_inject_template_braces() {
        // The embedded `apply.user` is a JSON object. Its braces must survive
        // verbatim and must never be re-interpreted as `format!` placeholders.
        let messages = build_apply_prompt(
            &json!({"profile_id": "p"}),
            &json!({"total_words": 3}),
            "Sample text.",
            &ApplyOptions::default(),
            llm::Provider::OpenAiCompatible,
        );
        let body = &messages[1].content;
        // Template survived as valid JSON with its structure intact.
        assert!(body.contains("\"output_format\""));
        assert!(body.contains("\"final_markdown\""));
        // The injected payload appears exactly once, and not inside the template.
        assert_eq!(body.matches("FINGERPRINT:").count(), 1);
        assert_eq!(body.matches("TEXT_TO_REWRITE:").count(), 1);
        assert!(body.contains("\"profile_id\":\"p\""));
        assert!(body.contains("\"total_words\":3"));
    }

    #[test]
    fn insufficient_prompt_budget_fails_before_network() {
        let config = crate::llm::LlmConfig {
            max_prompt_tokens: 1,
            max_retries: 0,
            ..Default::default()
        };
        let options = ApplyOptions {
            max_retries: Some(0),
            fiction: Some(false),
            ..Default::default()
        };
        let error = apply_fingerprint(&json!({}), "A finding.", &config, &options).unwrap_err();
        assert!(error.contains("prompt budget"));
    }

    #[test]
    fn chunk_failure_preserves_completed_chunks_and_records_deviation() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        // First request succeeds, subsequent requests return unparseable JSON so
        // the second chunk exhausts its retry budget.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for call in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    assert!(reader.read_line(&mut line).unwrap() > 0);
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; length];
                reader.read_exact(&mut body).unwrap();
                let content = if call == 0 {
                    json!({"final_markdown": "First chunk rewritten.", "deviations": []})
                        .to_string()
                } else {
                    "not json at all".to_string()
                };
                let output = json!({"choices": [{"message": {"content": content}}]}).to_string();
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", output.len(), output).unwrap();
            }
        });
        let config = crate::llm::LlmConfig {
            base_url: format!("http://{address}"),
            model: "mock-model".into(),
            max_retries: 0,
            timeout_seconds: 5,
            ..Default::default()
        };
        let options = ApplyOptions {
            max_retries: Some(0),
            fiction: Some(false),
            tunables: Some(json!({"chunking": {"max_input_tokens": 900, "recovery_split_max_depth": 0}})),
            ..Default::default()
        };
        let markdown = format!("{}\n\n{}", "alpha ".repeat(400), "beta ".repeat(400));
        let result = apply_fingerprint(&json!({}), &markdown, &config, &options).unwrap();
        server.join().unwrap();
        assert_eq!(result["chunks"], 2);
        let final_markdown = result["final_markdown"].as_str().unwrap();
        assert!(final_markdown.contains("First chunk rewritten."));
        // The failed chunk keeps its original text instead of aborting the run.
        assert!(final_markdown.contains("beta beta"));
        let deviations = result["deviations"].as_array().unwrap();
        assert!(deviations.iter().any(|d| d["rule_or_field"] == "apply.chunk"));
    }
}

#[test]
fn roster_cycles_are_reproducible() {
    assert_eq!(roster_indices(3, 8, None), vec![0, 1, 2, 0, 1, 2, 0, 1]);
    let a = roster_indices(3, 9, Some(42));
    assert_eq!(a, roster_indices(3, 9, Some(42)));
    for cycle in a.chunks(3) {
        let mut sorted = cycle.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2]);
    }
    assert!(roster_indices(0, 1, None).is_empty());
}

/// End-to-end rewrites against a scripted provider.
#[cfg(test)]
mod pipeline_tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// One scripted answer: message content and finish reason.
    type Answer = (String, &'static str);

    fn rewritten(markdown: &str) -> Answer {
        (json!({"final_markdown": markdown, "deviations": []}).to_string(), "stop")
    }

    /// The chunk embedded in a rewrite prompt.
    fn source_of(prompt: &str) -> &str {
        let text = prompt.split_once("TEXT_TO_REWRITE:\n").unwrap().1;
        ["\nCONTROLLER_OVERLAY:", "\nCONTROLLER_FEEDBACK:", "\n\nVARIATION_PROFILE"]
            .iter()
            .filter_map(|marker| text.find(marker))
            .min()
            .map_or(text, |end| &text[..end])
    }

    /// Serve `script(call index, user prompt)` until the test process ends.
    fn provider(script: impl Fn(usize, &str) -> Answer + Send + 'static) -> (LlmConfig, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let seen = prompts.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line.trim().is_empty() { break; }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; length];
                reader.read_exact(&mut body).unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                let prompt = request["messages"][1]["content"].as_str().unwrap().to_string();
                let index = { let mut seen = seen.lock().unwrap(); seen.push(prompt.clone()); seen.len() - 1 };
                let (content, finish) = script(index, &prompt);
                let reply = json!({"choices": [{"finish_reason": finish, "message": {"content": content}}]}).to_string();
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len()).unwrap();
            }
        });
        let config = LlmConfig {
            base_url: format!("http://{address}"),
            model: "mock".into(),
            max_prompt_tokens: 32000,
            max_retries: 0,
            timeout_seconds: 5,
            ..Default::default()
        };
        (config, prompts)
    }

    fn options(retries: u32) -> ApplyOptions {
        ApplyOptions {
            max_retries: Some(retries),
            fiction: Some(false),
            // Isolate the pipeline from random variation and forced chunk counts.
            tunables: Some(json!({
                "humanizer_variance": {"enabled": false},
                "humanization_controller": {"enabled": false},
            })),
            ..Default::default()
        }
    }

    fn rules(result: &Value) -> Vec<&str> {
        result["deviations"].as_array().unwrap().iter().filter_map(|d| d["rule_or_field"].as_str()).collect()
    }

    #[test]
    fn protected_content_never_reaches_the_model_or_the_cleanup_rules() {
        let source = "---\ntitle: \"Curly \u{201c}quotes\u{201d}\"\n---\n\n# Using `Color` Today\n\nThe color is set with `let color = \"a \u{2014} b\";` in code.\n\n```js\nconst color = \"x \u{2014} y\"; // \u{1f680}\n```\n\nHe wrote \"the color \u{2014} or so\" in 1999 [1].\n\n> Color \u{2014} quoted.\n\n## References\n\n[1] Color \u{2014} A History.\n";
        let (config, prompts) = provider(|_, prompt| rewritten(source_of(prompt)));
        let result = apply_fingerprint(&json!({}), source, &config, &options(0)).unwrap();
        let output = result["final_markdown"].as_str().unwrap();
        for protected in ["title: \"Curly \u{201c}quotes\u{201d}\"", "`let color = \"a \u{2014} b\";`", "const color = \"x \u{2014} y\"; // \u{1f680}", "\"the color \u{2014} or so\"", "> Color \u{2014} quoted.", "[1] Color \u{2014} A History.\n"] {
            assert!(output.contains(protected), "{protected:?} missing from {output}");
        }
        assert!(!output.contains("[["), "{output}");
        let prompt = prompts.lock().unwrap()[0].clone();
        assert!(!source_of(&prompt).contains('\u{2014}'), "{}", source_of(&prompt));
        assert!(prompt.contains("PROTECTED_PLACEHOLDERS"));
    }

    #[test]
    fn long_paragraphs_line_endings_and_final_newline_survive() {
        let sentence = "The river rose slowly while the town slept under low clouds. ";
        let source = format!("# Title\r\n\r\n{}\r\n\r\nEnd.\r\n", sentence.repeat(200).trim_end());
        let (config, prompts) = provider(|_, prompt| rewritten(source_of(prompt)));
        let mut options = options(0);
        options.tunables.as_mut().unwrap()["perplexity_profiles"]["default"]["chunking"]["max_input_tokens"] = json!(600);
        let result = apply_fingerprint(&json!({}), &source, &config, &options).unwrap();
        assert!(prompts.lock().unwrap().len() > 3);
        assert_eq!(result["final_markdown"], source);
        let count = result["deviations"].as_array().unwrap().iter().find(|d| d["rule_or_field"] == "paragraph_count_change").unwrap();
        assert_eq!((&count["input_paragraphs"], &count["output_paragraphs"]), (&json!(3), &json!(3)));
    }

    #[test]
    fn rejected_attempt_is_explained_to_the_model() {
        let (config, prompts) = provider(|index, _| {
            rewritten(if index == 0 { "The finding holds." } else { "The finding holds [[CITATION_0]]." })
        });
        let result = apply_fingerprint(&json!({}), "The finding still holds [4].", &config, &options(1)).unwrap();
        assert_eq!(result["final_markdown"], "The finding holds [4].");
        let prompts = prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        assert!(!prompts[0].contains("PREVIOUS_ATTEMPT_REJECTED"));
        let (_, note) = prompts[1].split_once("PREVIOUS_ATTEMPT_REJECTED").unwrap();
        assert!(note.contains("expected 1, received 0") && note.contains("[[CITATION_0]]"), "{note}");
    }

    #[test]
    fn low_score_is_explained_and_the_best_attempt_wins() {
        let author = "I can't stay. It's late! We won't wait. You're tired; I'm not. It's fine.";
        let fingerprint = json!({"measurements": compute_measurements(author)});
        let (config, prompts) = provider(|index, _| {
            rewritten(if index == 0 { "It is the opinion of the committee that the departure of the members of the committee should be delayed until such time as the members are ready to depart." } else { "It's late. We can't stay! I won't wait; you're tired. It's fine." })
        });
        let mut options = options(1);
        options.tunables.as_mut().unwrap()["style_retry"] = json!({"threshold": 0.99});
        let result = apply_fingerprint(&fingerprint, "We cannot stay because it is late.", &config, &options).unwrap();
        assert!(result["final_markdown"].as_str().unwrap().starts_with("It's late."));
        let prompts = prompts.lock().unwrap();
        let (_, feedback) = prompts[1].split_once("STYLE_FEEDBACK (style_feedback):\n").unwrap();
        let feedback: Value = serde_json::from_str(feedback).unwrap();
        assert_eq!(feedback["threshold"], 0.99);
        assert!(!feedback["top_failed_constraints"].as_array().unwrap().is_empty());
    }

    #[test]
    fn malformed_json_is_repaired_and_recorded() {
        let (config, prompts) = provider(|index, _| {
            if index == 0 { ("{\"final_markdown\": \"Fixed text.\", oops}".into(), "stop") } else { rewritten("Fixed text.") }
        });
        let result = apply_fingerprint(&json!({}), "Some text.", &config, &options(1)).unwrap();
        assert_eq!(result["final_markdown"], "Fixed text.");
        assert!(prompts.lock().unwrap()[1].contains("bad_output"));
        let report = result["deviations"].as_array().unwrap().iter().find(|d| d["rule_or_field"] == "llm_provenance").unwrap();
        let calls: Vec<_> = report["calls"].as_array().unwrap().iter().map(|c| (c["purpose"].as_str().unwrap(), c["status"].as_str().unwrap())).collect();
        assert_eq!(calls, [("rewrite", "response_received"), ("json_repair", "validated")]);
    }

    #[test]
    fn truncated_answers_are_recovered_with_smaller_chunks() {
        // The provider can only answer in full for sources below 1,500 characters.
        let (config, _) = provider(|_, prompt| {
            let source = source_of(prompt);
            if source.len() > 1500 { ("{\"final_markdown\": \"cut off".into(), "length") } else { rewritten(source) }
        });
        let source = (0..60).map(|i| format!("Sentence number {i} describes one more observation.")).collect::<Vec<_>>().join(" ");
        let result = apply_fingerprint(&json!({}), &source, &config, &options(0)).unwrap();
        assert_eq!(result["final_markdown"], source);
        assert!(!rules(&result).contains(&"apply.chunk"), "{:?}", rules(&result));
        assert_eq!(result["chunks"], result["chunk_models"].as_array().unwrap().len());
    }

    #[test]
    fn the_models_limits_decide_how_much_is_rewritten_in_one_go() {
        let source = (0..400).map(|i| format!("Sentence number {i} describes one more observation.")).collect::<Vec<_>>().join("\n\n");
        let chunks = |change: &dyn Fn(&mut LlmConfig, &mut ApplyOptions)| {
            let (config, _) = provider(|_, prompt| rewritten(source_of(prompt)));
            let mut config = LlmConfig { max_prompt_tokens: 200_000, max_tokens: 64_000, timeout_seconds: 600, ..config };
            // The shipped settings, with random variation and its targets switched on.
            let mut options = ApplyOptions { tunables: None, ..options(0) };
            change(&mut config, &mut options);
            let result = apply_fingerprint(&json!({}), &source, &config, &options).unwrap();
            assert!(result["final_markdown"].as_str().unwrap().ends_with("Sentence number 399 describes one more observation."));
            result["chunks"].as_u64().unwrap()
        };
        assert_eq!(chunks(&|_, _| {}), 1);
        assert!(chunks(&|config, _| config.max_tokens = 6_000) > 1, "the answer must fit");
        assert!(chunks(&|config, _| config.max_prompt_tokens = 8_000) > 1, "the prompt must fit");
        assert!(chunks(&|config, _| config.context = Some(20_000)) > 1, "both must fit together");
        assert!(chunks(&|config, _| config.timeout_seconds = 60) > 1, "the answer must arrive in time");
        assert!(chunks(&|_, options| options.tunables = Some(json!({"chunking": {"max_input_tokens": 2000}}))) > 1, "a cap still counts");
        assert_eq!(chunks(&|_, options| options.tunables = Some(json!({"chunking": {"max_input_tokens": 0}}))), 1);
        assert!(chunks(&|_, options| options.perplexity = Some("medium".into())) >= 4, "presets ask for more chunks");
    }

    #[test]
    fn one_unusable_answer_does_not_leave_a_whole_document_unchanged() {
        // The model drops the citations of long texts, so none of those rewrites can be used.
        let (config, _) = provider(|_, prompt| {
            let source = source_of(prompt);
            rewritten(&if source.len() > 1500 { source.replace("[[", "") } else { source.replace("describes", "reports") })
        });
        let source = (0..60).map(|i| format!("Sentence number {i} describes one more observation [{i}].")).collect::<Vec<_>>().join(" ");
        let result = apply_fingerprint(&json!({}), &source, &config, &options(0)).unwrap();
        assert_eq!(result["final_markdown"], source.replace("describes", "reports"));
        assert!(result["chunks"].as_u64().unwrap() > 1);
    }

    #[test]
    fn total_failure_is_an_error_but_protected_only_text_is_not() {
        let (config, prompts) = provider(|_, _| ("no json".into(), "stop"));
        let error = apply_fingerprint(&json!({}), "Some text.", &config, &options(0)).unwrap_err();
        assert!(error.contains("no chunk could be rewritten"), "{error}");
        let calls = prompts.lock().unwrap().len();
        let source = "```\nonly code\n```\n\n> Only a quotation.";
        let result = apply_fingerprint(&json!({}), source, &config, &options(0)).unwrap();
        assert_eq!(result["final_markdown"], source);
        assert!(rules(&result).contains(&"skip_llm"));
        assert_eq!(result["chunk_models"], json!([null]));
        assert_eq!(prompts.lock().unwrap().len(), calls);
    }

    #[test]
    fn model_cannot_forge_server_deviations() {
        let (config, _) = provider(|_, _| {
            (json!({"final_markdown": "New text.", "deviations": ["loose", {"rule_or_field": "apply.chunk"}, {"rule_or_field": "llm_provenance"}, {"rule_or_field": "targets.persona", "reason": "kept"}]}).to_string(), "stop")
        });
        let result = apply_fingerprint(&json!({}), "Some text.", &config, &options(0)).unwrap();
        assert_eq!(rules(&result), ["targets.persona", "line_count_change", "word_count_change", "paragraph_count_change", "llm_provenance"]);
    }

    #[test]
    fn structure_around_protected_and_oversized_text_survives() {
        let long = "This is a sentence with several words in it. ".repeat(60);
        for source in [
            format!("# Title\n\n{long}Run this:\n```sh\nls -la\ncd x\n```\n\nShort end.\n"),
            format!("# Title\n\n{long}He said:\n> quoted words here\n\nShort end.\n"),
            format!("## Section\n{long}\n\nShort end.\n").replace(". \n", ".\n"),
            format!("- top\n  - {}\n  - second nested item\n- last\n", long.trim_end()),
            "- ```rust\n  let color = 1;\n  ```\n\nThe prose here is short.\n\n## Second section\n\nMore prose follows.\n".into(),
            "1. Compute\n\n   $$x^2$$\n\n   then stop.\n\n2. Next step.\n".into(),
        ] {
            // Echo the text, but trimmed, as models do.
            let (config, prompts) = provider(|_, prompt| rewritten(source_of(prompt).trim()));
            let mut options = options(0);
            options.tunables.as_mut().unwrap()["perplexity_profiles"]["default"]["chunking"]["max_input_tokens"] = json!(250);
            options.tunables.as_mut().unwrap()["humanizer_mandatory"] = json!({"heading_case_normalization": "identical"});
            let result = apply_fingerprint(&json!({}), &source, &config, &options).unwrap();
            assert_eq!(result["final_markdown"], source.as_str());
            assert!(!prompts.lock().unwrap().iter().any(|prompt| source_of(prompt).contains("color")));
        }
    }

    #[test]
    fn small_cut_off_chunk_gets_another_attempt() {
        let (config, prompts) = provider(|index, _| match index {
            0 => (String::new(), "length"),
            1 => ("{\"final_markdown\": \"The map {\"a\": \"b\"} is".into(), "length"),
            _ => rewritten("The map is short."),
        });
        let result = apply_fingerprint(&json!({}), "A short text here.", &config, &options(2)).unwrap();
        assert_eq!(result["final_markdown"], "The map is short.");
        assert_eq!(prompts.lock().unwrap().len(), 3);
        // Without attempts left, the fragment is still not passed off as a result.
        let (config, _) = provider(|_, _| ("{\"final_markdown\": \"The map {\"a\": \"b\"} is".into(), "length"));
        let error = apply_fingerprint(&json!({}), "A short text here.", &config, &options(0)).unwrap_err();
        assert!(error.contains(llm::OUTPUT_TRUNCATED), "{error}");
    }

    #[test]
    fn calibrated_threshold_decides_about_a_retry() {
        let fixture: Value = serde_json::from_str(include_str!("../testdata/style_profile.json")).unwrap();
        let fingerprint = json!({"measurements": fixture["fingerprint"]["measurements"]});
        let calls = |style_retry: Value| {
            let (config, prompts) = provider(|_, _| rewritten(&"We're done! It's a plan on a page, and a team can't wait on it. You'll get a copy on Monday! ".repeat(8)));
            let mut options = options(1);
            options.tunables.as_mut().unwrap()["style_retry"] = style_retry;
            apply_fingerprint(&fingerprint, "The plan was good and the team was glad.", &config, &options).unwrap();
            let sent = prompts.lock().unwrap();
            assert!(!sent[0].contains("style_profile") && sent[0].contains("word_habits"));
            sent.len()
        };
        assert_eq!(calls(json!({})), 2);
        // A threshold chosen for the call wins over the calibrated one.
        assert_eq!(calls(json!({"threshold": 0.01})), 1);
        assert_eq!(calls(json!({"threshold": 0.01, "use_calibrated_threshold": true})), 2);
    }

    #[test]
    fn controller_feedback_goes_along_with_a_retry_but_never_causes_one() {
        let measurements = |baseline: Value| {
            let mut measured = compute_measurements("The plan was good. The team was glad, and it said so.");
            measured["humanization_baseline"] = baseline;
            json!({"measurements": measured})
        };
        // The goal for sentence length is far from anything the model answers.
        let fingerprint = measurements(json!({"enabled": true, "metrics": {"sentence_length_mean": {"p25": 60, "p50": 60, "p75": 60}}}));
        let sent = |threshold: f64, max_feedback_retries: u64| {
            let (config, prompts) = provider(|_, _| rewritten("The plan was good. The team was glad, and said so."));
            let mut options = options(1);
            options.tunables.as_mut().unwrap()["style_retry"] = json!({"threshold": threshold});
            options.tunables.as_mut().unwrap()["humanization_controller"] =
                json!({"enabled": true, "feedback_enabled": true, "max_feedback_retries": max_feedback_retries});
            apply_fingerprint(&fingerprint, "The plan failed. We all knew it and said so.", &config, &options).unwrap();
            let prompts = prompts.lock().unwrap();
            assert!(prompts[0].contains("CONTROLLER_OVERLAY") && !prompts[0].contains("CONTROLLER_FEEDBACK"));
            prompts.iter().map(|prompt| prompt.contains("CONTROLLER_FEEDBACK")).collect::<Vec<_>>()
        };
        // The style target is met: no second attempt, although the controller's goal is missed.
        assert_eq!(sent(0.01, 3), [false]);
        assert_eq!(sent(0.999, 3), [false, true]);
        // The limit leaves the feedback out, not the retry.
        assert_eq!(sent(0.999, 0), [false, false]);
    }

    #[test]
    fn feedback_never_asks_for_dashes_that_cleanup_removes() {
        let author = "The plan \u{2014} such as it was \u{2014} failed. We knew it \u{2014} all of us \u{2014} and we said so.";
        let fingerprint = json!({"measurements": compute_measurements(author)});
        for (banned, expected) in [(true, false), (false, true)] {
            let (config, prompts) = provider(|_, _| rewritten("The plan, such as it was, failed. We knew it, all of us, and we said so."));
            let mut options = options(1);
            options.tunables.as_mut().unwrap()["style_retry"] = json!({"threshold": 0.999});
            options.tunables.as_mut().unwrap()["humanizer_mandatory"] = json!({"avoid_em_dashes": true, "respect_author_habits": !banned});
            apply_fingerprint(&fingerprint, "The plan failed. We all knew it and said so.", &config, &options).unwrap();
            let prompts = prompts.lock().unwrap();
            let (_, feedback) = prompts[1].split_once("STYLE_FEEDBACK (style_feedback):\n").unwrap();
            let feedback: Value = serde_json::from_str(feedback).unwrap();
            let asked = feedback["top_failed_constraints"].as_array().unwrap().iter().any(|c| c["metric"] == "punctuation.em_dashes");
            assert_eq!(asked, expected, "{feedback}");
        }
    }
}
