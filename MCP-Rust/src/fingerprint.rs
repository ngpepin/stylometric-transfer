//! Fingerprint construction: corpus -> local measurements -> LLM synthesis.
//!
//! Ports the synthesis half of `fingerprint_style.py` with no dependency on the
//! Python tree. Prompts come from the embedded `resources/prompts.json`.

use crate::filters::{self, QuoteMode};
use crate::llm::{chat_completions_budgeted, parse_json_lenient, LlmConfig, Message, RetryBudget};
use crate::measurements::compute_measurements;
use crate::resources;
use crate::text;
use serde_json::{json, Value};

/// Options controlling a fingerprint run.
#[derive(Debug, Clone)]
pub struct FingerprintOptions {
    pub profile_id: String,
    pub author_name: String,
    /// Force fiction / non-fiction handling; `None` auto-detects.
    pub fiction: Option<bool>,
    /// Approximate word budget for representative excerpts.
    pub excerpt_words: usize,
    /// Fall back to a deterministic scaffold when the LLM fails or returns
    /// unusable JSON. Defaults to `false` so failures surface to the caller.
    pub allow_scaffold: bool,
}

impl Default for FingerprintOptions {
    fn default() -> Self {
        Self {
            profile_id: "profile".to_string(),
            author_name: "author".to_string(),
            fiction: None,
            excerpt_words: 1200,
            allow_scaffold: false,
        }
    }
}

/// A single corpus document.
#[derive(Debug, Clone)]
pub struct Document {
    pub title: String,
    pub text: String,
}

/// Take a deterministic, evenly-spaced sample of sentences.
///
/// Sampling across the whole document avoids over-weighting the opening.
fn representative_excerpt(text: &str, max_words: usize) -> String {
    let sentences = text::split_sentences(text);
    if sentences.is_empty() || max_words == 0 {
        return String::new();
    }
    let counts: Vec<usize> = sentences.iter().map(|s| text::word_count(s)).collect();
    let total: usize = counts.iter().sum();
    if total <= max_words {
        return sentences.join(" ");
    }
    // Distribute the allowance across the document, including its final region.
    // Keep whole sentences and permit at most one sentence of overshoot.
    let mut selected = vec![false; sentences.len()];
    let mut used = 0usize;
    let mut cumulative = 0usize;
    for (index, &count) in counts.iter().enumerate() {
        cumulative += count;
        let target = (cumulative as u128 * max_words as u128 / total as u128) as usize;
        if count > 0 && used < target {
            selected[index] = true;
            used += count;
        }
    }
    sentences.iter().zip(selected)
        .filter_map(|(sentence, keep)| keep.then_some(sentence.as_str()))
        .collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
#[test]
fn representative_excerpt_covers_long_documents() {
    let corpus = (0..1000).map(|i| format!("Sentence number {i} appears here.")).collect::<Vec<_>>().join(" ");
    let excerpt = representative_excerpt(&corpus, 500);
    assert!((500..505).contains(&text::word_count(&excerpt)));
    assert!(excerpt.contains("Sentence number 991 "));
    assert!(excerpt.contains("Sentence number 1 "));
    assert_eq!(representative_excerpt("A short sentence.", 100), "A short sentence.");
    assert!(representative_excerpt(&corpus, 0).is_empty());
}

/// Decide fiction vs non-fiction from tunables thresholds and the corpus.
fn is_fiction(corpus: &str, forced: Option<bool>) -> bool {
    if let Some(value) = forced {
        return value;
    }
    let span = resources::tunable_u64(&["fiction_detection", "quote_span_min"], 6) as usize;
    let ratio = resources::tunable_f64(&["fiction_detection", "quoted_ratio_min"], 0.03);
    let para_ratio = resources::tunable_f64(&["fiction_detection", "quote_para_ratio_min"], 0.2);
    let force_ratio = resources::tunable_f64(&["fiction_detection", "quoted_ratio_force"], 0.08);
    filters::detect_fiction(corpus, span, ratio, para_ratio, force_ratio)
}

/// Compute the corpus-level measurement bundle (author voice only).
pub fn corpus_measurements(documents: &[Document], fiction: bool) -> Value {
    let mut joined = String::new();
    for doc in documents {
        joined.push_str(&doc.text);
        joined.push_str("\n\n");
    }
    let mode = if fiction {
        QuoteMode::Fiction
    } else {
        QuoteMode::NonFiction
    };
    let (without_images, _) = filters::strip_base64_images(&joined);
    let voice = filters::filter_author_voice(&without_images, mode);
    // Store rolling-window statistics alongside the corpus-wide measurements.
    let mut measurements = compute_measurements(&voice);
    measurements["humanization_baseline"] =
        crate::variance::baseline(&voice, &resources::tunables()["humanization_baseline"]);
    measurements
}

/// Build the synthesis prompt from the embedded template.
fn build_fingerprint_prompt(
    options: &FingerprintOptions,
    documents: &[Document],
    measurements: &Value,
    excerpts: &str,
    fiction: bool,
) -> Vec<Message> {
    let system = resources::prompt("fingerprint", "system")
        .unwrap_or("You synthesize explicit, interpretable style fingerprints as JSON.");
    let schema_hint = resources::prompt_group("fingerprint")
        .and_then(|g| g.get("schema_hint").cloned())
        .unwrap_or_else(|| json!({}));
    let schema_text = schema_hint.to_string();
    let user_template = resources::prompt_group("fingerprint")
        .and_then(|group| group.get("user"))
        .map(Value::to_string)
        .unwrap_or_default();

    let titles: Vec<Value> = documents
        .iter()
        .map(|d| json!({"title": d.title, "words_est": text::word_count(&d.text)}))
        .collect();
    let measurements_text = measurements.to_string();

    let user = format!(
        "{template}\n\nPROFILE_ID: {profile}\nAUTHOR_NAME: {author}\nFICTION: {fiction}\n\nDOCUMENTS:\n{docs}\n\nMEASUREMENTS (verbatim, do not alter):\n{measurements}\n\nGLOBAL_AVOID:\n{avoid}\n\nEXCERPTS:\n{excerpts}\n\nSCHEMA_HINT:\n{schema}",
        template = user_template,
        profile = options.profile_id,
        author = options.author_name,
        fiction = if fiction { "true" } else { "false" },
 docs = json!(titles),
        measurements = measurements_text,
        avoid = serde_json::to_string(&resources::avoid_json()).unwrap_or_default(),
        excerpts = excerpts,
        schema = schema_text,
    );
    vec![Message::system(system), Message::user(user)]
}

/// Deterministic fingerprint used when the LLM is unavailable or unusable.
fn scaffold_fingerprint(
    options: &FingerprintOptions,
    documents: &[Document],
    measurements: &Value,
) -> Value {
    let words: usize = documents.iter().map(|d| text::word_count(&d.text)).sum();
    json!({
           "schema_version": "1.0.0",
           "profile_id": options.profile_id,
           "metadata": {
               "author_name": options.author_name,
    "author": {"name": options.author_name, "is_self": false},
    "extraction": {"model": "deterministic-scaffold", "date": chrono::Utc::now().to_rfc3339(), "methods": ["deterministic measurements"], "confidence": "unassessed", "tunables_snapshot": resources::tunables()},
               "generator": "stylometric-mcp (deterministic scaffold)",
               "corpus": {
                   "document_count": documents.len(),
    "sampling": {"method": "full author-voice corpus measurements"},
                   "size": {"words_est": words},
                   "documents": documents
                       .iter()
    .map(|d| json!({"path": d.title, "title": d.title, "size": {"words_est": text::word_count(&d.text)}}))
                       .collect::<Vec<_>>()
               }
           },
           "measurements": measurements,
           "targets": {},
           "lexicon": {
               "preferred_words": [],
               "preferred_phrases": [],
               "avoid_words": resources::avoid_entries()
           },
           "templates": {},
           "controls": {
               "do_not_imitate_living_author": true,
               "copyright_sensitive": true,
               "priority_order": ["meaning", "style", "fluency"]
           },
           "validators": {"weights": {}},
           "derived_instructions": {}
       })
}

/// Build a style fingerprint for `documents`.
///
/// Returns an error on LLM failure unless the caller explicitly enables the
/// deterministic scaffold. Model-generated schema conformance is not guaranteed.
pub fn build_fingerprint(
    documents: &[Document],
    options: &FingerprintOptions,
    config: &LlmConfig,
) -> Result<Value, String> {
    if documents.is_empty() {
        return Err("no documents supplied".to_string());
    }
    let corpus: String = documents
        .iter()
        .map(|d| d.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let fiction = is_fiction(&corpus, options.fiction);
    let mut measurements = corpus_measurements(documents, fiction);
    let mut retry_budget = RetryBudget::new(config.max_retries);
    if let Err(error) = rank_lexical_candidates(&mut measurements, config, &mut retry_budget) {
        if !options.allow_scaffold {
            return Err(error);
        }
        eprintln!("warning: lexical validation failed ({error}); using deterministic candidates");
    }

    // Divide the excerpt allowance across documents rather than favouring the first one.
    let per_doc = (options.excerpt_words.max(200) / documents.len().max(1)).max(1);
    let mut parts: Vec<String> = Vec::new();
    for doc in documents {
        let (without_images, _) = filters::strip_base64_images(&doc.text);
        let mode = if fiction {
            QuoteMode::Fiction
        } else {
            QuoteMode::NonFiction
        };
        let voice = filters::filter_author_voice(&without_images, mode);
        let excerpt = representative_excerpt(&voice, per_doc);
        if !excerpt.is_empty() {
            parts.push(format!("### {}\n{}", doc.title, excerpt));
        }
    }
    let completion =
        match synthesize_batches_budgeted(options, documents, &measurements, &parts, fiction, config, &mut retry_budget) {
            Ok(completion) => completion,
            Err(error) if options.allow_scaffold => {
                eprintln!("warning: LLM call failed ({error}); using deterministic scaffold");
                return Ok(scaffold_fingerprint(options, documents, &measurements));
            }
            Err(error) => return Err(error),
        };
    {
        match Some(completion) {
            Some(mut value) if value.is_object() => {
                if let Some(map) = value.as_object_mut() {
                    let controls = map.entry("controls").or_insert_with(|| json!({}));
                    if !controls.is_object() {
                        *controls = json!({});
                    }
                    controls["do_not_imitate_living_author"] = json!(true);
                    controls["copyright_sensitive"] = json!(true);
                    // Local measurements take precedence over any statistics generated by the model.
                    map.insert("measurements".to_string(), measurements.clone());
                    map.entry("schema_version")
                        .or_insert_with(|| json!("1.0.0"));
                    map.entry("profile_id")
                        .or_insert_with(|| json!(options.profile_id));
                    let metadata = map.entry("metadata").or_insert_with(|| json!({}));
                    if let Some(meta) = metadata.as_object_mut() {
                        meta.entry("author_name")
                            .or_insert_with(|| json!(options.author_name));
                        meta.entry("extraction").or_insert_with(
                            || json!({"tunables_snapshot": resources::tunables().clone()}),
                        );
                    }
                }
                Ok(value)
            }
            _ if options.allow_scaffold => {
                eprintln!(
                    "warning: LLM returned unusable fingerprint JSON; using deterministic scaffold"
                );
                Ok(scaffold_fingerprint(options, documents, &measurements))
            }
            _ => Err(
                "LLM returned output that could not be parsed as a fingerprint JSON object"
                    .to_string(),
            ),
        }
    }
}

/// Partition excerpts by estimated full prompt size, then merge partial profiles.
/// Never silently drop excerpts when the configured budget is insufficient.
#[cfg(test)]
pub(crate) fn synthesize_batches(
    options: &FingerprintOptions,
    documents: &[Document],
    measurements: &Value,
    parts: &[String],
    fiction: bool,
    config: &LlmConfig,
) -> Result<Value, String> {
    let mut retry_budget = RetryBudget::new(config.max_retries);
    synthesize_batches_budgeted(options, documents, measurements, parts, fiction, config, &mut retry_budget)
}

fn synthesize_batches_budgeted(
    options: &FingerprintOptions,
    documents: &[Document],
    measurements: &Value,
    parts: &[String],
    fiction: bool,
    config: &LlmConfig,
    retry_budget: &mut RetryBudget,
) -> Result<Value, String> {
    let budget = config.max_prompt_tokens as usize;
    let prompt = |excerpt: &str| {
        build_fingerprint_prompt(options, documents, measurements, excerpt, fiction)
    };
    let base_tokens = message_tokens(&prompt(""));
    if base_tokens >= budget {
        return Err("Fingerprint prompt metadata and measurements exceed max_prompt_tokens; increase the configured budget".into());
    }
    // Reserve space for the fixed prompt before allocating tokens to excerpts.
    let mut batches = Vec::new();
    let mut current = String::new();
    for part in parts {
        for word in part.split_whitespace() {
            let next = if current.is_empty() {
                word.to_string()
            } else {
                format!("{current} {word}")
            };
            if base_tokens + text::estimate_tokens(&next) + 2 > budget {
                if current.is_empty() {
                    return Err("A fingerprint excerpt token exceeds the prompt budget".into());
                }
                batches.push(std::mem::take(&mut current));
                current = word.to_string();
                if base_tokens + text::estimate_tokens(&current) + 2 > budget {
                    return Err("A fingerprint excerpt token exceeds the prompt budget".into());
                }
            } else {
                current = next;
            }
        }
        current.push_str("\n\n");
    }
    if !current.trim().is_empty() || batches.is_empty() {
        batches.push(current.trim_end().to_string());
    }
    let mut request = |messages: &[Message]| -> Result<Value, String> {
        if message_tokens(messages) > budget {
            return Err("Fingerprint synthesis or merge exceeds max_prompt_tokens".into());
        }
        let completion = chat_completions_budgeted(config, messages, None, retry_budget)
            .map_err(|e| format!("fingerprint synthesis or merge: {e}"))?;
        parse_json_lenient(&completion.content)
            .filter(Value::is_object)
            .ok_or_else(|| "LLM returned invalid fingerprint JSON object".into())
    };
    // Merge partial profiles in corpus order, using one authoritative measurement bundle.
    let mut merged = request(&prompt(&batches[0]))?;
    for batch in batches.iter().skip(1) {
        let mut next = request(&prompt(batch))?;
        merged.as_object_mut().ok_or("invalid merged fingerprint object")?.remove("measurements");
        next.as_object_mut().ok_or("invalid partial fingerprint object")?.remove("measurements");
        let mut user = resources::prompt_group("merge")
            .and_then(|g| g.get("user"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        user["schema_hint"] = resources::prompt_group("fingerprint")
            .and_then(|g| g.get("schema_hint"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        user["measurements"] = measurements.clone();
        user["fingerprint_a"] = merged;
        user["fingerprint_b"] = next;
        let messages = [
            Message::system(
                resources::prompt("merge", "system")
                    .unwrap_or("Merge the two style fingerprints into one JSON object."),
            ),
            Message::user(user.to_string()),
        ];
        merged = request(&messages)?;
    }
    Ok(merged)
}

/// Ask the model to rank lexical candidates and discard unsuitable common phrases.
fn rank_lexical_candidates(measurements: &mut Value, config: &LlmConfig, retry_budget: &mut RetryBudget) -> Result<(), String> {
    let mut phrases = Vec::new();
    for (key, ngram) in [("bigrams_top", 2), ("trigrams_top", 3)] {
        if let Some(items) = measurements["common_phrases"][key].as_array() {
            for item in items {
                phrases.push(json!({"phrase":item["phrase"],"count":item["count"],"ngram":ngram}));
            }
        }
    }
    if phrases.is_empty() || config.max_prompt_tokens < 100 {
        return Ok(());
    }
    let Some(group) = resources::prompt_group("validate_phrases") else {
        return Ok(());
    };
    let mut user = group["user"].clone();
    user["phrases"] = json!(phrases);
    user["rare_word_candidates"] = measurements["lexical_signals"]["rare_words"].clone();
    let messages = [
        Message::system(group["system"].as_str().unwrap_or_default()),
        Message::user(user.to_string()),
    ];
    if message_tokens(&messages) > config.max_prompt_tokens as usize {
        return Err("Lexical validation exceeds prompt budget".into());
    }
    let response = chat_completions_budgeted(config, &messages, None, retry_budget)
        .map_err(|e| format!("lexical validation: {e}"))?;
    let result = parse_json_lenient(&response.content).ok_or("Invalid lexical validation JSON")?;
    if let Some(ranked) = result["ranked_rare_words"].as_array() {
        if let Some(items) = measurements["lexical_signals"]["rare_words"].as_array_mut() {
            let mut ordered = Vec::new();
            for word in ranked.iter().filter_map(Value::as_str) {
                if let Some(index) = items
                    .iter()
                    .position(|item| item["word"].as_str() == Some(word))
                {
                    ordered.push(items.remove(index));
                }
            }
            // Preserve candidates omitted from the model ranking, in their remaining order.
            ordered.append(items);
            *items = ordered;
        }
    }
    for (key, ngram) in [("bigrams_top", 2), ("trigrams_top", 3)] {
        if let Some(items) = measurements["common_phrases"][key].as_array_mut() {
            items.retain(|item| {
                let dropped = result["decisions"].as_array().is_some_and(|decisions| {
                    decisions.iter().any(|d| {
                        d["phrase"] == item["phrase"]
                            && d["ngram"] == ngram
                            && d["decision"] == "drop"
                    })
                });
                let ranked_out = result["ranked_phrases"]
                    .as_array()
                    .filter(|v| !v.is_empty())
                    .is_some_and(|v| {
                        !v.iter()
                            .take((v.len() / 2).max(1))
                            .any(|p| p == &item["phrase"])
                    });
                !dropped && !ranked_out
            });
        }
    }
    Ok(())
}

/// Estimate the full chat prompt size, including message framing.
fn message_tokens(messages: &[Message]) -> usize {
    messages.iter().fold(2usize, |total, message| {
        total.saturating_add(text::estimate_tokens(&message.content)).saturating_add(4)
    })
}
