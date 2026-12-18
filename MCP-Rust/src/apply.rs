//! Rewrite orchestration: mask -> measure -> LLM -> repair -> post-process -> score.
//!
//! Ports the rewrite loop of `apply_fingerprint.py` without depending on the
//! Python tree. All prompts come from the embedded `resources/prompts.json`,
//! and every deterministic rule reads the embedded tunables/spelling data.

use crate::filters;
use crate::llm::{chat_completions_budgeted, parse_json_lenient, LlmConfig, Message, RetryBudget};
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
    pub tunables: Option<Value>,
    pub humanizer_rules: Vec<Value>,
    pub debug: bool,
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

 // Assemble the JSON template and runtime inputs explicitly.
    let mut user = String::with_capacity(template.len() + fingerprint_text.len() + chunk.len() + 256);
    user.push_str(template);
    user.push_str("\n\nFINGERPRINT:\n");
    user.push_str(&fingerprint_text);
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

       let tunables = options.tunables.as_ref().unwrap_or_else(|| resources::tunables());
    if !tunables.is_object() { return Err("tunables must be a JSON object".into()); }
    let tunable = |path: &[&str]| path.iter().try_fold(tunables, |value, key| value.get(*key));
    let tunable_u64 = |path: &[&str], default: u64| tunable(path).and_then(Value::as_u64).unwrap_or(default);
    let tunable_f64 = |path: &[&str], default: f64| tunable(path).and_then(Value::as_f64).unwrap_or(default);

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
    let (masked, masks) = mask_all(markdown, preserve_quotes);
    eprintln!("[MCP apply] Protected {} regions; quotation preservation: {}", masks.len(), preserve_quotes);
       let level = options
        .perplexity
        .as_deref()
        .or_else(|| tunable(&["perplexity_level"]).and_then(Value::as_str))
        .unwrap_or("default");
    let profile = tunable(&["perplexity_profiles", level])
        .ok_or_else(|| format!("unknown perplexity preset: {level}"))?;
       let max_tokens = profile["chunking"]["max_input_tokens"].as_u64().unwrap_or_else(|| tunable_u64(&["chunking", "max_input_tokens"], 5750)).min(config.max_prompt_tokens) as usize;
 let multiplier = profile["llm"]["temperature_multiplier"]
        .as_f64()
        .unwrap_or(1.0);
    let min_chunks = profile["chunking"]["min_chunks_when_perturbing"]
        .as_u64()
        .unwrap_or(1) as usize;
    let estimate = text::estimate_tokens(&masked);
    let roster = config.model_roster(&options.roster)?;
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
    let provider_limit = roster.iter().map(|provider| provider.max_prompt_tokens).min().unwrap_or(config.max_prompt_tokens) as usize;
    // Reserve space for the fingerprint, instructions, measurements and dynamic context.
    let (planning_fp, planning_overlay) = crate::variance::overlay(fingerprint, controller, &profile["humanization_controller"], 1, variance_seed);
 let sample = build_apply_prompt(&planning_fp, &compute_measurements(&masked), "", options);
    let overhead = text::estimate_tokens_for_messages(sample.iter().map(|m| m.content.as_str()))
        .saturating_add(text::estimate_tokens(&profile.to_string()))
 .saturating_add(text::estimate_tokens(&planning_overlay.to_string()));
    let reserve = (provider_limit / 10).max(256);
    let available = provider_limit.saturating_sub(overhead).saturating_sub(reserve);
    eprintln!("[MCP apply] Prompt limit: {}; estimated overhead: {}; dynamic reserve: {}; available source budget: {}", provider_limit, overhead, reserve, available);
    let budget = ((max_tokens as f64 * factor) as usize).max(1).min(available.max(1));
    let perturbing = controller["enabled"].as_bool() == Some(true)
        || variance["enabled"].as_bool() == Some(true);
    let budget = if perturbing {
        budget.min(estimate.div_ceil(min_chunks.max(1)).max(200))
    } else {
        budget
    };
    // If the static prompt alone cannot fit, no subdivision can repair it.
    let minimum = build_apply_prompt(&planning_fp, &compute_measurements(""), "", options);
    let minimum_tokens = text::estimate_tokens_for_messages(minimum.iter().map(|m| m.content.as_str()))
 .saturating_add(text::estimate_tokens(&profile.to_string()));
    if minimum_tokens >= provider_limit {
        return Err(format!("Fingerprint and rewrite instructions require approximately {minimum_tokens} tokens, exceeding the available prompt budget of {provider_limit}; increase max_prompt_tokens or reduce fingerprint overhead"));
    }
    let budget = if available == 0 {
        // The conservative reserve may exceed remaining space. Start with a
        // practical cap and let exact assembled-prompt checks subdivide it.
        max_tokens.min(provider_limit.saturating_sub(minimum_tokens)).max(1)
    } else { budget };
    let chunks = chunk_text(&masked, budget);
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
    let mut retry_budget = RetryBudget::new(config.max_retries.saturating_add(retries));
    let mut rewritten = String::new();
    let mut deviations: Vec<Value> = Vec::new();

    // Keep each chunk on its assigned model, including all retries for that chunk.
    let max_depth = tunable_u64(&["chunking", "recovery_split_max_depth"], 2);
    let min_chars = tunable_u64(&["chunking", "recovery_split_min_chars"], 800) as usize;
    let mut work: std::collections::VecDeque<(String, usize, u64)> = chunks.into_iter().zip(indices.into_iter()).map(|(chunk, model)| (chunk, model, 0)).collect();
    let mut total_chunks = work.len();
    let mut index = 0usize;
    while let Some((owned_chunk, model_index, depth)) = work.pop_front() {
        let chunk = &owned_chunk;
        let config = &roster[model_index];
        model_trace.push(config.model.clone());
        eprintln!("[MCP apply] Chunk {}/{}: measuring {} words; model {}", index + 1, total_chunks, text::word_count(chunk), config.model);
        let measurements = compute_measurements(chunk);
        let (chunk_fp, overlay) = crate::variance::overlay(
            fingerprint,
            controller,
            &profile["humanization_controller"],
            index + 1,
            variance_seed,
        );
        let mut feedback = Value::Null;
        let mut previous_score: Option<(String, f64)> = None;
        let mut attempt = 0u32;
        let mut best_text = chunk.clone();
        let mut best_score = -1.0_f64;
        let mut best_deviations = Vec::new();
        let mut chunk_error: Option<String> = None;
        // Serialize invariant chunk data once, not once per style retry.
        let base_messages = build_apply_prompt(&chunk_fp, &measurements, chunk, options);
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
            // Any failure for this attempt (transport, unparseable JSON, missing
            // markdown, damaged placeholders) is recoverable: record it, count the
            // attempt, and retry or fall back rather than aborting the whole run.
            let mut call = json!({
                "model": config.model, "temperature": config.scaled_temperature(multiplier),
                "max_tokens": config.max_tokens, "max_prompt_tokens": config.max_prompt_tokens,
                "timeout_seconds": config.timeout_seconds, "max_retries": config.max_retries,
                "think": config.think, "reasoning_effort": config.reasoning_effort,
                "chunk_index": index + 1, "recovery_depth": depth,
                "purpose": "rewrite", "status": "attempted"
            });
            let outcome: Result<(Value, String), String> =
                match chat_completions_budgeted(
                    config,
                    &messages,
                    Some(config.scaled_temperature(multiplier)),
                    &mut retry_budget,
                ) {
                    Ok(completion) => {
                        if options.debug { eprintln!("[MCP LLM] {}", completion.content); }
                        eprintln!("[MCP apply] Provider response received; validating rewrite and protected content");
                        call["status"] = json!("response_received");
                        call["usage"] = json!(completion.usage);
                        call["response_model"] = json!(completion.model);
                        if let Some(usage) = completion.usage {
                            usage_trace.push(usage);
                        }
                        parse_json_lenient(&completion.content)
                            .ok_or_else(|| "LLM returned invalid rewrite JSON".to_string())
                            .and_then(|value| {
                                let markdown = extract_markdown(&value)?;
                                if markdown.trim().is_empty() && !chunk.trim().is_empty() {
                                    return Err(
                                        "LLM returned an empty rewrite for non-empty input"
                                            .to_string(),
                                    );
                                }
                                // Reject damaged protected content before scoring or accepting.
                                validate_placeholders(chunk, &markdown, &masks)?;
                                Ok((value, markdown))
                            })
                    }
                    Err(error) => Err(error),
                };
            if outcome.is_ok() { call["status"] = json!("validated"); }
            provenance.push(call);
            let (value, mut candidate) = match outcome {
                Ok(pair) => pair,
                Err(error) => {
                    let permanent = error.starts_with("LLM prompt exceeds max_prompt_tokens")
                        || (400..500).filter(|status| *status != 429).any(|status| error.starts_with(&format!("LLM call failed ({status}):")));
                    eprintln!("[MCP apply] Chunk {}/{}: {}", index + 1, total_chunks, error);
                    chunk_error = Some(error);
                    eprintln!("[MCP apply] Chunk {}/{}: attempt failed; {}", index + 1, total_chunks, if permanent { "permanent error" } else { "retryable error" });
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
                if validate_placeholders(chunk, &perturbed, &masks).is_ok() {
                    candidate = perturbed;
                    variance_ops = operations;
                }
            }
            feedback = if controller["feedback_enabled"].as_bool() == Some(true) {
                crate::variance::feedback(&overlay, &candidate, controller)
            } else {
                Value::Null
            };
            let score = match previous_score.as_ref() { Some((previous, score)) if previous == &candidate => *score, _ => { let score = compute_style_compliance(&chunk_fp, &candidate).get("score").and_then(Value::as_f64).unwrap_or(0.0); previous_score = Some((candidate.clone(), score)); score } };
            // Retain only the highest-scoring candidate and its associated deviations.
            eprintln!("[MCP apply] Chunk {}/{}: compliance {:.3}; target {:.3}; variance edits {}", index + 1, total_chunks, score, tunable_f64(&["style_retry", "threshold"], 0.59), variance_ops.len());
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
            if (score >= tunable_f64(&["style_retry", "threshold"], 0.59)
                && (feedback.is_null()
                    || attempt > controller["max_feedback_retries"].as_u64().unwrap_or(3) as u32))
                || attempt > retries
            {
                break;
            }
        }
        // Recover locally rejected prompts without spending another provider retry.
        if best_score < 0.0 && depth < max_depth && chunk.len() >= min_chars
            && chunk_error.as_deref().is_some_and(|error| error.starts_with("LLM prompt exceeds max_prompt_tokens"))
        {
            let target = (text::estimate_tokens(chunk) / 2).max(1);
            let parts = chunk_text(chunk, target);
            if parts.len() > 1 && parts.iter().all(|part| part.len() < chunk.len()) {
                let joined = parts.join("\n\n");
                // Never discard or reorder source words during recovery.
                if validate_placeholders(chunk, &joined, &masks).is_err()
                    || !chunk.split_whitespace().eq(joined.split_whitespace())
                {
                    eprintln!("[MCP apply] Recovery split rejected: source content changed");
                } else {
                    eprintln!("[MCP apply] Chunk {}: oversized prompt; splitting into {} smaller chunks (depth {})", index + 1, parts.len(), depth + 1);
                    total_chunks += parts.len() - 1;
                    model_trace.pop();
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
            if let Some(error) = chunk_error {
                deviations.push(json!({
                    "rule_or_field": "apply.chunk",
                    "reason": format!("chunk {index} could not be rewritten; original text preserved: {error}"),
                    "chunk_index": index
                }));
            }
        }
        // Carry a bounded excerpt of the rewrite forward as continuity context.
        // Summarising the source chunk would feed the model pre-rewrite text.
        if summary_enabled {
            summary = best_text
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
        rewritten.push_str(&best_text);
        rewritten.push_str("\n\n");
        index += 1;
    }

    // Apply deterministic rules while protected regions are still masked.
    eprintln!("[MCP apply] Applying mandatory post-processing rules");
    let mandatory = load_mandatory(tunables);
    let spelling_rules = SpellingRules::from_json(&resources::SPELLING_RULES);
    let processed = apply_mandatory_humanizer(
        &masked,
        rewritten.trim_end(),
        &mandatory,
        &spelling_rules,
        preserve_quotes,
    );

    validate_placeholders(&masked, &processed.text, &masks)?;
    eprintln!("[MCP apply] Restoring {} protected regions; {} post-processing changes", masks.len(), processed.changes.len());
    // Restore protected content before computing the final document-level metrics.
    let final_markdown = filters::restore_placeholders(&processed.text, &masks);
    eprintln!("[MCP apply] Computing final document compliance and probability");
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

    deviations.push(json!({"rule_or_field": "llm_provenance", "perplexity": level, "roster_seed": options.roster_seed, "variance_seed": variance_seed, "calls": provenance}));

    Ok(json!({
       "final_markdown": final_markdown,
              "deviations": deviations,
              "postprocess_changes": changes,
              "compliance": compliance,
              "style_match_probability": probability,
    "chunks": total_chunks,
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

    #[test]
    fn compact_prompt_preserves_style_constraints_and_omits_audit_snapshot() {
        let fingerprint = json!({
            "metadata": {"extraction": {"model": "test", "tunables_snapshot": {"audit_marker": "x".repeat(16000)}}},
            "targets": {"sentence": {"length_words_mean": {"target": [10, 20]}}},
            "controls": {"copyright_sensitive": true},
            "lexicon": {"avoid_words": ["example"]}
        });
        let messages = build_apply_prompt(&fingerprint, &json!({}), "Sample text.", &ApplyOptions::default());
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
