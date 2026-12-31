//! Fingerprint construction: corpus -> local measurements -> LLM synthesis.
//!
//! Ports the synthesis half of `fingerprint_style.py` with no dependency on the
//! Python tree. Prompts come from the embedded `resources/prompts.json`.

use crate::filters::{self, QuoteMode};
use crate::control::RunControl;
use crate::llm::{chat_json, LlmConfig, Message, RetryBudget};
use crate::measurements::compute_measurements;
use crate::resources;
use crate::style_profile;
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
    /// Cancellation and progress reporting for the caller.
    pub control: RunControl,
}

impl Default for FingerprintOptions {
    fn default() -> Self {
        Self {
            profile_id: "profile".to_string(),
            author_name: "author".to_string(),
            fiction: None,
            excerpt_words: 1200,
            allow_scaffold: false,
            control: RunControl::default(),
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
fn is_fiction(documents: &[Document], forced: Option<bool>) -> bool {
    if let Some(value) = forced {
        return value;
    }
    let texts: Vec<&str> = documents.iter().map(|d| d.text.as_str()).collect();
    let corpus = texts.join("\n\n");
    let span = resources::tunable_u64(&["fiction_detection", "quote_span_min"], 6) as usize;
    let ratio = resources::tunable_f64(&["fiction_detection", "quoted_ratio_min"], 0.03);
    let para_ratio = resources::tunable_f64(&["fiction_detection", "quote_para_ratio_min"], 0.2);
    let force_ratio = resources::tunable_f64(&["fiction_detection", "quoted_ratio_force"], 0.08);
    filters::detect_fiction(&corpus, span, ratio, para_ratio, force_ratio)
}

/// Join the documents and keep only the author's own prose.
fn corpus_voice(documents: &[Document], fiction: bool) -> String {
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
    drop(joined);
    filters::filter_author_voice(&without_images, mode)
}

/// Compute the corpus-level measurement bundle (author voice only).
pub fn corpus_measurements(documents: &[Document], fiction: bool) -> Value {
    let voice = corpus_voice(documents, fiction);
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
                   "size": {"words_est": corpus_words(documents)},
                   "documents": document_records(documents)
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
    let mut fingerprint = synthesize_fingerprint(documents, options, config)?;
    let fiction = is_fiction(documents, options.fiction);
    // Added after synthesis: the model does not need the profile, and its size would cost tokens.
    if let Some(note) = style_profile::add_to(&mut fingerprint, &corpus_voice(documents, fiction)) {
        eprintln!("note: {note}");
    }
    style_profile::reconcile_targets(&mut fingerprint);
    Ok(fingerprint)
}

/// Add or update the author profile of an existing fingerprint, without a model.
pub fn refresh_profile(fingerprint: &mut Value, documents: &[Document], fiction: Option<bool>) -> Result<Value, String> {
    if !fingerprint["measurements"].is_object() {
        return Err("the fingerprint has no measurements".into());
    }
    let voice = corpus_voice(documents, is_fiction(documents, fiction));
    let note = style_profile::add_to(fingerprint, &voice);
    let segments = &fingerprint["measurements"]["style_profile"]["segments"];
    if segments.is_null() {
        return Err(note.unwrap_or_default());
    }
    Ok(json!({"segments": segments, "note": note, "edited_targets": style_profile::edited_targets(fingerprint)}))
}

/// Measure the corpus and let the model write the style sections.
fn synthesize_fingerprint(
    documents: &[Document],
    options: &FingerprintOptions,
    config: &LlmConfig,
) -> Result<Value, String> {
    if documents.is_empty() {
        return Err("no documents supplied".to_string());
    }
    let fiction = is_fiction(documents, options.fiction);
    let mut measurements = corpus_measurements(documents, fiction);
    if measurements["totals"]["total_words_est"].as_u64() == Some(0) {
        // A profile of nothing would match every text.
        return Err("the corpus contains no author-voice prose after code, quotations, citations and references are excluded".to_string());
    }
    if !options.allow_scaffold {
        config.require_ready()?;
    }
    let mut retry_budget = RetryBudget::controlled(config.max_retries, options.control.clone());
    options.control.report(0, 1, "Validating vocabulary and phrases");
    if let Err(error) = rank_lexical_candidates(&mut measurements, config, &mut retry_budget) {
        options.control.check()?;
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
            Err(error) if options.allow_scaffold && !options.control.is_cancelled() => {
                eprintln!("warning: LLM call failed ({error}); using deterministic scaffold");
                return Ok(scaffold_fingerprint(options, documents, &measurements));
            }
            Err(error) => return Err(error),
        };
    // Valid JSON is not enough: without any style section there is no style model.
    if !["targets", "lexicon", "templates", "derived_instructions"]
        .iter()
        .any(|section| completion[*section].is_object())
    {
        let error = "the model's JSON answer contains none of the fingerprint's style sections";
        if !options.allow_scaffold {
            return Err(error.to_string());
        }
        eprintln!("warning: {error}; using deterministic scaffold");
        return Ok(scaffold_fingerprint(options, documents, &measurements));
    }
    Ok(finalize_fingerprint(completion, options, documents, &measurements, config))
}

/// Complete a synthesized fingerprint with facts the server knows for certain.
///
/// Models omit or misshape bookkeeping fields. Provenance, corpus statistics,
/// measurements and safeguards therefore never depend on model output.
fn finalize_fingerprint(
    mut value: Value,
    options: &FingerprintOptions,
    documents: &[Document],
    measurements: &Value,
    config: &LlmConfig,
) -> Value {
    fn object<'a>(parent: &'a mut Value, key: &str) -> &'a mut Value {
        let child = &mut parent[key];
        if !child.is_object() {
            *child = json!({});
        }
        child
    }
    fn default(parent: &mut Value, key: &str, fallback: Value, valid: fn(&Value) -> bool) {
        if !valid(&parent[key]) {
            parent[key] = fallback;
        }
    }
    let nonempty = |value: &Value| value.as_str().is_some_and(|text| !text.trim().is_empty());

    let controls = object(&mut value, "controls");
    controls["do_not_imitate_living_author"] = json!(true);
    controls["copyright_sensitive"] = json!(true);
    // Local measurements take precedence over any statistics generated by the model.
    value["measurements"] = measurements.clone();
    default(&mut value, "schema_version", json!("1.0.0"), nonempty);
    default(&mut value, "profile_id", json!(options.profile_id), nonempty);

    let metadata = object(&mut value, "metadata");
    default(metadata, "author_name", json!(options.author_name), nonempty);
    let author = object(metadata, "author");
    default(author, "name", json!(options.author_name), nonempty);
    default(author, "is_self", json!(false), Value::is_boolean);

    let extraction = object(metadata, "extraction");
    extraction["model"] = json!(config.model);
    extraction["date"] = json!(chrono::Utc::now().to_rfc3339());
    extraction["tunables_snapshot"] = resources::tunables().clone();
    default(extraction, "methods", json!(["hybrid"]), Value::is_array);
    default(extraction, "confidence", json!("medium"), nonempty);

    let corpus = object(metadata, "corpus");
    corpus["document_count"] = json!(documents.len());
    corpus["documents"] = document_records(documents);
    corpus["size"] = json!({"words_est": corpus_words(documents)});
    default(corpus, "sampling", json!({"method": "evenly spaced author-voice excerpts"}), Value::is_object);
    normalize_templates(&mut value);
    value
}

/// Fields of `templates` that hold a list of short descriptions.
const TEMPLATE_LISTS: [&str; 7] = [
    "sentence_openers", "transition_openers", "paragraph_openers", "preferred_transitions",
    "syntactic_patterns", "paragraph_moves", "rhetorical_moves",
];

/// Give the lists in `templates` the form that the schema expects. A model sometimes
/// writes them as named entries, as one entry or as null.
fn normalize_templates(value: &mut Value) {
    let Some(templates) = value.get_mut("templates").and_then(Value::as_object_mut) else { return };
    for field in TEMPLATE_LISTS {
        let Some(list) = templates.get_mut(field) else { continue };
        *list = match list.take() {
            Value::Null => json!([]),
            Value::Array(items) => Value::Array(items),
            Value::Object(entries) if !["name", "move", "pattern"].iter().any(|key| entries.contains_key(*key)) => entries
                .into_iter()
                .map(|(name, item)| match item {
                    Value::String(text) => json!(format!("{name}: {text}")),
                    Value::Object(mut item) => {
                        item.entry("name").or_insert(json!(name));
                        Value::Object(item)
                    }
                    other => json!({"name": name, "description": other}),
                })
                .collect(),
            single => json!([single]),
        };
    }
}

fn corpus_words(documents: &[Document]) -> usize {
    documents.iter().map(|d| text::word_count(&d.text)).sum()
}

/// Per-document corpus metadata in the shape the fingerprint schema requires.
fn document_records(documents: &[Document]) -> Value {
    documents
        .iter()
        .map(|d| json!({"path": d.title, "title": d.title, "size": {"words_est": text::word_count(&d.text)}}))
        .collect()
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
    let config = &crate::limits::resolve(config, 0, &retry_budget.control);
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
    // Same estimate as `text::estimate_tokens`, from a running character count:
    // re-measuring the growing batch for every word would be quadratic.
    let fits = |chars: usize| base_tokens + chars.div_ceil(4).max(1) + 2 <= budget;
    let mut chars = 0usize;
    for part in parts {
        // Keep each title on its own line above the excerpt it introduces.
        for line in part.lines() {
            for (position, word) in line.split_whitespace().enumerate() {
                let separator = match (current.is_empty(), position) {
                    (true, _) => "",
                    (false, 0) if !current.ends_with('\n') => "\n",
                    (false, 0) => "",
                    (false, _) => " ",
                };
                let length = word.chars().count();
                if !fits(chars + separator.len() + length) && !current.is_empty() {
                    batches.push(std::mem::take(&mut current).trim_end().to_string());
                    chars = 0;
                } else {
                    current.push_str(separator);
                    chars += separator.len();
                }
                if !fits(chars + length) {
                    return Err("A fingerprint excerpt token exceeds the prompt budget".into());
                }
                current.push_str(word);
                chars += length;
            }
        }
        if !current.is_empty() {
            current.push_str("\n\n");
            chars += 2;
        }
    }
    if !current.trim().is_empty() || batches.is_empty() {
        batches.push(current.trim_end().to_string());
    }
    let control = options.control.clone();
    let total = batches.len() * 2;
    let mut done = 0usize;
    let mut request = |messages: &[Message], step: &str| -> Result<Value, String> {
        control.check()?;
        done += 1;
        control.report(done as u64, total as u64, step);
        if message_tokens(messages) > budget {
            return Err("Fingerprint synthesis or merge exceeds max_prompt_tokens".into());
        }
        chat_json(config, messages, retry_budget)
            .map_err(|e| format!("fingerprint synthesis or merge: {e}"))
    };
    // Merge partial profiles in corpus order, using one authoritative measurement bundle.
    let mut merged = request(&prompt(&batches[0]), "Synthesizing the fingerprint")?;
    for batch in batches.iter().skip(1) {
        let mut next = request(&prompt(batch), "Synthesizing a partial fingerprint")?;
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
        merged = request(&messages, "Merging partial fingerprints")?;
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
    let result = chat_json(config, &messages, retry_budget)
        .map_err(|e| format!("lexical validation: {e}"))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corpus_without_prose_is_rejected_before_any_request() {
        let documents = [Document {
            title: "code".into(),
            text: "```\nlet x = 1;\n```\n\n> A quotation by somebody else.".into(),
        }];
        let options = FingerprintOptions { fiction: Some(false), ..Default::default() };
        let error = build_fingerprint(&documents, &options, &LlmConfig::default()).unwrap_err();
        assert!(error.contains("no author-voice prose"), "{error}");
    }

    /// The Python version has the same cases.
    #[test]
    fn templates_always_become_lists() {
        for (written, expected) in [
            (json!({"concession": "often", "evidence": "rarely"}), json!(["concession: often", "evidence: rarely"])),
            (json!({"concession": {"frequency": "often"}}), json!([{"name": "concession", "frequency": "often"}])),
            (json!({"concession": ["often", 2]}), json!([{"name": "concession", "description": ["often", 2]}])),
            (json!({"name": "concession", "frequency": "often"}), json!([{"name": "concession", "frequency": "often"}])),
            (json!("concession"), json!(["concession"])),
            (json!(null), json!([])),
            (json!(["concession", {"move": "evidence"}]), json!(["concession", {"move": "evidence"}])),
        ] {
            let mut value = json!({"templates": {"rhetorical_moves": written, "other": {"kept": 1}}});
            normalize_templates(&mut value);
            assert_eq!(value["templates"], json!({"rhetorical_moves": expected, "other": {"kept": 1}}));
            let errors = crate::validate::validate(&value);
            assert!(!errors.iter().any(|error| error.starts_with("$.templates")), "{errors:?}");
        }
        let mut missing = json!({"templates": null});
        normalize_templates(&mut missing);
        assert_eq!(missing, json!({"templates": null}));
    }

    #[test]
    fn misshapen_model_metadata_is_replaced_by_known_facts() {
        let documents = [
            Document { title: "one".into(), text: "Three plain words.".into() },
            Document { title: "two".into(), text: "Two words.".into() },
        ];
        let measurements = corpus_measurements(&documents, false);
        let options = FingerprintOptions { author_name: "Author".into(), ..Default::default() };
        let config = LlmConfig { model: "mock".into(), ..Default::default() };
        for metadata in [json!(null), json!("text"), json!({"corpus": [], "extraction": {"date": "never", "methods": "x"}, "author": {"is_self": "no"}})] {
            let draft = json!({"metadata": metadata, "controls": [], "schema_version": null});
            let value = finalize_fingerprint(draft, &options, &documents, &measurements, &config);
            let metadata = &value["metadata"];
            assert_eq!(metadata["corpus"]["document_count"], 2);
            assert_eq!(metadata["corpus"]["size"]["words_est"], 5);
            assert_eq!(metadata["corpus"]["documents"][1]["path"], "two");
            assert_eq!(metadata["author"], json!({"name": "Author", "is_self": false}));
            assert_eq!(metadata["extraction"]["model"], "mock");
            assert!(metadata["extraction"]["methods"].is_array());
            assert!(metadata["extraction"]["tunables_snapshot"].is_object());
            assert_eq!(value["controls"]["do_not_imitate_living_author"], true);
            let errors = crate::validate::validate(&value);
            assert!(!errors.iter().any(|error| error.contains("metadata")), "{errors:?}");
        }
    }
}
