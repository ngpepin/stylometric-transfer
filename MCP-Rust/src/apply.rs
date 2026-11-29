//! Rewrite orchestration: mask -> measure -> LLM -> repair -> post-process -> score.
//!
//! Ports the rewrite loop of `apply_fingerprint.py` without depending on the
//! Python tree. All prompts come from the embedded `resources/prompts.json`,
//! and every deterministic rule reads the embedded tunables/spelling data.

use crate::filters;
use crate::llm::{chat_completions, parse_json_lenient, LlmConfig, Message};
use crate::measurements::compute_measurements;
use crate::postprocess::{apply_mandatory_humanizer, load_mandatory};
use crate::resources;
use crate::scoring::{calibrated_style_match_probability, compute_style_compliance};
use crate::spelling::SpellingRules;
use crate::text;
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
    /// Seeded shuffle of each full roster cycle, or round robin when absent.
    pub roster_seed: Option<u64>,
    /// Override the controller and micro-variation seed; zero selects a fresh run seed.
    pub variance_seed: Option<u64>,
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

/// Collected placeholder mappings from every masking pass.
type Masks = BTreeMap<String, String>;

/// Apply every masking pass and merge the produced placeholder tables.
fn mask_all(markdown: &str, preserve_quotes: bool) -> (String, Masks) {
    let mut masks: Masks = BTreeMap::new();
    let mut current = markdown.to_string();

    let (stripped, images) = filters::strip_base64_images(&current);
    masks.extend(images);
    current = stripped;

    let (stripped, blocks) = filters::mask_non_voice_blocks(&current);
    masks.extend(blocks);
    current = stripped;

    let (stripped, citations) = filters::mask_inline_citations(&current);
    masks.extend(citations);
    current = stripped;

    if preserve_quotes {
        let (stripped, quotes) = filters::mask_quoted_passages(&current);
        masks.extend(quotes);
        current = stripped;
    }

    (current, masks)
}

/// Build the rewrite prompt for one chunk.
fn build_apply_prompt(
    fingerprint: &Value,
    measurements: &Value,
    chunk: &str,
    options: &ApplyOptions,
) -> Vec<Message> {
    let system = resources::prompt("apply", "system").unwrap_or(
        "You rewrite text to match an explicit style fingerprint while preserving meaning.",
    );
    let template = resources::prompt_group("apply")
        .and_then(|group| group.get("user"))
        .map(Value::to_string)
        .unwrap_or_default();
    let fingerprint_text =
        serde_json::to_string_pretty(fingerprint).unwrap_or_else(|_| "{}".to_string());
    let measurements_text =
        serde_json::to_string_pretty(measurements).unwrap_or_else(|_| "{}".to_string());

    let mut voice = String::new();
    if let Some(person) = options.person {
        voice.push_str(&format!("\nVOICE_OVERRIDE: {}", person.label()));
        if person == PersonOverride::Third {
            if let Some(name) = &options.author_name {
                voice.push_str(&format!("\nAUTHOR_NAME: {name}"));
            }
        }
    }

    let user = format!(
        "{template}\n\nFINGERPRINT:\n{fingerprint}\n\nINPUT_MEASUREMENTS:\n{measurements}\n{voice}\n\nTEXT_TO_REWRITE:\n{chunk}",
        template = template,
        fingerprint = fingerprint_text,
        measurements = measurements_text,
        voice = voice,
        chunk = chunk,
    );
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

/// Split text into chunks that stay under the configured token budget.
fn chunk_text(text: &str, max_tokens: usize) -> Vec<String> {
    if text::estimate_tokens(text) <= max_tokens {
        return vec![text.to_string()];
    }
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut units = Vec::new();
    for paragraph in text::split_paragraphs(text) {
        if text::estimate_tokens(&paragraph) <= max_tokens {
            units.push(paragraph);
        } else {
            for sentence in text::split_sentences(&paragraph) {
                if text::estimate_tokens(&sentence) <= max_tokens {
                    units.push(sentence);
                } else {
                    let mut block = String::new();
                    for word in sentence.split_whitespace() {
                        let candidate = if block.is_empty() {
                            word.to_owned()
                        } else {
                            format!("{block} {word}")
                        };
                        if !block.is_empty() && text::estimate_tokens(&candidate) > max_tokens {
                            units.push(std::mem::take(&mut block));
                            block = word.to_owned();
                        } else {
                            block = candidate;
                        }
                    }
                    if !block.is_empty() {
                        units.push(block);
                    }
                }
            }
        }
    }
    for paragraph in units {
        let candidate = if current.is_empty() {
            paragraph.clone()
        } else {
            format!("{current}\n\n{paragraph}")
        };
        if text::estimate_tokens(&candidate) > max_tokens && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            current = paragraph;
        } else {
            current = candidate;
        }
    }
    if !current.trim().is_empty() {
        chunks.push(current);
    }
    if chunks.is_empty() {
        chunks.push(text.to_string());
    }
    chunks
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

    // Preserve quoted material in non-fiction while allowing fictional dialogue to be rewritten.
    let preserve_quotes = !options.fiction.unwrap_or_else(|| {
        filters::detect_fiction(
            markdown,
            resources::tunable_u64(&["fiction_detection", "quote_span_min"], 6) as usize,
            resources::tunable_f64(&["fiction_detection", "quoted_ratio_min"], 0.03),
            resources::tunable_f64(&["fiction_detection", "quote_para_ratio_min"], 0.2),
            resources::tunable_f64(&["fiction_detection", "quoted_ratio_force"], 0.08),
        )
    });
    let (masked, masks) = mask_all(markdown, preserve_quotes);
    let max_tokens = resources::tunable_u64(&["chunking", "max_input_tokens"], 5750) as usize;
    let level = options
        .perplexity
        .as_deref()
        .or_else(|| resources::tunable(&["perplexity_level"]).and_then(Value::as_str))
        .unwrap_or("default");
    let profile = resources::tunable(&["perplexity_profiles", level])
        .ok_or_else(|| format!("unknown perplexity preset: {level}"))?;
    let multiplier = profile["llm"]["temperature_multiplier"]
        .as_f64()
        .unwrap_or(1.0);
    let min_chunks = profile["chunking"]["min_chunks_when_perturbing"]
        .as_u64()
        .unwrap_or(1) as usize;
    let estimate = text::estimate_tokens(&masked);
    let roster = config.model_roster(&options.roster)?;
    let tunables = resources::tunables();
    let controller = &tunables["humanization_controller"];
    let variance = &tunables["humanizer_variance"];
    let variance_seed = options.variance_seed.map(|seed| {
        if seed == 0 {
            rand::random::<u64>()
        } else {
            seed
        }
    });
    // Derive the chunk budget from corpus variability and the selected variation preset.
    let factor = crate::variance::factor(fingerprint, &tunables["chunking"]["variance_aware"]);
    let budget = ((max_tokens as f64 * factor) as usize).max(200);
    let perturbing = controller["enabled"].as_bool() == Some(true)
        || variance["enabled"].as_bool() == Some(true);
    let budget = if perturbing {
        budget.min(estimate.div_ceil(min_chunks.max(1)).max(200))
    } else {
        budget
    };
    let chunks = chunk_text(&masked, budget);
    let indices = roster_indices(roster.len(), chunks.len(), options.roster_seed);
    let summary_enabled = resources::tunable(&["chunking", "chunk_summary", "enabled"])
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let summary_words =
        resources::tunable_u64(&["chunking", "chunk_summary", "summary_words"], 50) as usize;
    let mut summary = String::new();
    let mut model_trace = Vec::new();
    let mut usage_trace = Vec::new();

    let retries = options
        .max_retries
        .unwrap_or_else(|| resources::tunable_u64(&["style_retry", "max_retries"], 1) as u32);

    let mut rewritten = String::new();
    let mut deviations: Vec<Value> = Vec::new();

    // Keep each chunk on its assigned model, including all retries for that chunk.
    for (index, chunk) in chunks.iter().enumerate() {
        let config = &roster[indices[index]];
        model_trace.push(config.model.clone());
        let measurements = compute_measurements(chunk);
        let (chunk_fp, overlay) = crate::variance::overlay(
            fingerprint,
            controller,
            &profile["humanization_controller"],
            index + 1,
            variance_seed,
        );
        let mut feedback = Value::Null;
        let mut attempt = 0u32;
        let mut best_text = chunk.clone();
        let mut best_score = -1.0_f64;
        let mut best_deviations = Vec::new();
        loop {
            let mut messages = build_apply_prompt(&chunk_fp, &measurements, chunk, options);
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
            let completion = chat_completions(
                config,
                &messages,
                Some(config.scaled_temperature(multiplier)),
            )?;
            if let Some(usage) = completion.usage {
                usage_trace.push(usage);
            }
            let value = parse_json_lenient(&completion.content)
                .ok_or_else(|| "LLM returned invalid rewrite JSON".to_string())?;
            let mut candidate = extract_markdown(&value)?;
            if candidate.trim().is_empty() && !chunk.trim().is_empty() {
                return Err("LLM returned an empty rewrite for non-empty input".to_string());
            }
            // Reject damaged protected content before scoring or accepting the candidate.
            validate_placeholders(chunk, &candidate, &masks)?;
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
                (candidate, variance_ops) =
                    crate::variance::perturb(&candidate, seed, rate, &variance["allowed_ops"]);
                validate_placeholders(chunk, &candidate, &masks)?;
            }
            feedback = if controller["feedback_enabled"].as_bool() == Some(true) {
                crate::variance::feedback(&overlay, &candidate, controller)
            } else {
                Value::Null
            };
            let score = compute_style_compliance(&chunk_fp, &candidate)
                .get("score")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            // Retain only the highest-scoring candidate and its associated deviations.
            if score > best_score {
                best_score = score;
                best_text = candidate;
                best_deviations = value
                    .get("deviations")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                for op in variance_ops {
                    best_deviations.push(json!({"rule_or_field":"tunables.humanizer_variance","reason":"Bounded deterministic variation","operation":op}));
                }
            }
            // Controller feedback can request another pass, but cannot extend the retry budget.
            attempt += 1;
            if (score >= resources::tunable_f64(&["style_retry", "threshold"], 0.59)
                && (feedback.is_null()
                    || attempt > controller["max_feedback_retries"].as_u64().unwrap_or(3) as u32))
                || attempt > retries
            {
                break;
            }
        }
        // Carry a bounded excerpt of the original chunk forward as continuity context.
        if summary_enabled {
            summary = chunk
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
        rewritten.push_str(&best_text);
        rewritten.push_str("\n\n");
    }

    // Apply deterministic rules while protected regions are still masked.
    let mandatory = load_mandatory(resources::tunables());
    let spelling_rules = SpellingRules::from_json(&resources::SPELLING_RULES);
    let processed = apply_mandatory_humanizer(
        &masked,
        rewritten.trim_end(),
        &mandatory,
        &spelling_rules,
        preserve_quotes,
    );

    validate_placeholders(&masked, &processed.text, &masks)?;
    // Restore protected content before computing the final document-level metrics.
    let final_markdown = filters::restore_placeholders(&processed.text, &masks);
    let compliance = compute_style_compliance(fingerprint, &final_markdown);
    let probability = calibrated_style_match_probability(
        compliance
            .get("score")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        text::estimate_tokens(&final_markdown) as u64,
        0.75,
        0.12,
        250,
    );
    let changes: Vec<Value> = processed
        .changes
        .iter()
        .map(|c| json!({"rule_or_field": c.rule_or_field, "reason": c.reason, "count": c.count}))
        .collect();

    Ok(json!({
       "final_markdown": final_markdown,
              "deviations": deviations,
              "postprocess_changes": changes,
              "compliance": compliance,
              "style_match_probability": probability,
    "chunks": chunks.len(),
    "perplexity": level,
    "chunk_models": model_trace,
    "llm_usage": usage_trace
          }))
}

/// Reject dropped or duplicated protected content rather than silently losing it.
fn validate_placeholders(source: &str, candidate: &str, masks: &Masks) -> Result<(), String> {
    for key in masks.keys() {
        let expected = source.matches(key.as_str()).count();
        let actual = candidate.matches(key.as_str()).count();
        if expected != actual {
            return Err(format!(
                "protected placeholder {key}: expected {expected}, received {actual}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_missing_or_duplicated_protected_content() {
        let (masked, masks) = mask_all("A finding [1].", true);
        assert!(validate_placeholders(&masked, &masked, &masks).is_ok());
        assert!(validate_placeholders(&masked, "A finding.", &masks).is_err());
        assert!(validate_placeholders(&masked, &format!("{masked} {masked}"), &masks).is_err());
    }

    #[test]
    fn fiction_dialogue_remains_editable() {
        let source = "She said, \"This is dialogue.\"";
        let (fiction, _) = mask_all(source, false);
        let (nonfiction, masks) = mask_all(source, true);
        assert_eq!(fiction, source);
        assert!(nonfiction.contains("[[QUOTE_0]]"));
        assert_eq!(filters::restore_placeholders(&nonfiction, &masks), source);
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
        );
        assert!(messages[1].content.contains("output_format"));
        assert!(messages[1].content.contains("Preserve meaning strictly"));
        assert!(messages[1].content.contains("Sample text."));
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

#[test]
fn splits_oversized_paragraph_without_losing_placeholders() {
    let input = format!(
        "{} [[FROZEN_BLOCK_0]] {}",
        "word ".repeat(1000),
        "word ".repeat(1000)
    );
    let chunks = chunk_text(&input, 128);
    assert!(chunks.len() > 1);
    assert!(chunks.iter().all(|c| text::estimate_tokens(c) <= 128));
    assert_eq!(chunks.join(" ").matches("[[FROZEN_BLOCK_0]]").count(), 1);
    assert_eq!(
        input.split_whitespace().count(),
        chunks.join(" ").split_whitespace().count()
    );
}
