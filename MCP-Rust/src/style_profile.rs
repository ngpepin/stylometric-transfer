//! How an author's measurements vary, and how a text compares with them.
//!
//! Counterpart of `style_profile.py`; change both together. The profile is plain
//! JSON in `measurements.style_profile`: averages and spreads of each metric,
//! common-word habits next to a group of reference writers, and how the author's
//! own text and the reference writers' text score (calibration).

use crate::measurements::compute_measurements;
use crate::{resources, text};
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

const VERSION: u64 = 2;

/// Section name to a value between 0 and 1.
type Scores = BTreeMap<String, f64>;
type Fold = BTreeMap<usize, Vec<Values>>;

#[derive(Deserialize)]
struct Metric {
    name: String,
    section: String,
    measured: Vec<String>,
    index: Option<usize>,
    target: Option<Vec<String>>,
    /// False for what says how certain, how often or how many: measured, never scored.
    #[serde(default = "scored_by_default")]
    scored: bool,
    /// What a whole-number goal calls this, for metrics that can be counted.
    count: Option<String>,
    /// The number of words that `measured` refers to, or "sentences".
    per: Option<Value>,
}

fn scored_by_default() -> bool {
    true
}

#[derive(Deserialize)]
struct Definitions {
    segment_words: usize,
    lengths: Vec<usize>,
    max_segments: usize,
    folds: usize,
    min_segments: usize,
    cap: f64,
    typical_passages: f64,
    flag_above: f64,
    habit_above: f64,
    person_metrics: Vec<String>,
    person_words: Vec<String>,
    section_weights: Scores,
    weight_names: BTreeMap<String, Vec<String>>,
    metrics: Vec<Metric>,
    free_words: Vec<String>,
    bound_words: Vec<String>,
    /// Measured like the other words, but never scored.
    meaning_words: HashSet<String>,
}

/// One text's compared values, in the order of `metrics` and of `STYLE_WORDS`.
#[derive(Clone, Deserialize)]
struct Values {
    words_total: f64,
    metrics: Vec<f64>,
    words: Vec<f64>,
}

#[derive(Deserialize)]
struct Typical {
    author: Scores,
    author_spread: f64,
}

#[derive(Deserialize)]
struct Reference {
    name: String,
    metric_spread: HashMap<String, f64>,
    words: HashMap<String, (f64, f64)>,
    metric_order: Vec<String>,
    word_order: Vec<String>,
    passages: HashMap<usize, Vec<Values>>,
    typical_scores: HashMap<usize, Typical>,
}

#[derive(Clone, Deserialize, Serialize)]
struct Usual {
    mean: f64,
    spread: f64,
}

#[derive(Clone, Deserialize, Serialize)]
struct Habit {
    author: f64,
    others: f64,
    spread: f64,
    #[serde(rename = "use")]
    usage: String,
}

#[derive(Clone, Deserialize, Serialize)]
struct Calibration {
    segments: usize,
    passages: usize,
    author: Scores,
    author_spread: f64,
    others: Scores,
    others_spread: f64,
}

/// The `measurements.style_profile` block of a fingerprint.
#[derive(Clone, Deserialize, Serialize)]
pub struct Profile {
    version: u64,
    reference: String,
    segment_words: usize,
    segments: usize,
    metrics: BTreeMap<String, Usual>,
    frequent_words: BTreeMap<String, Habit>,
    calibration: BTreeMap<usize, Calibration>,
}

static DEFINITIONS: Lazy<Definitions> = Lazy::new(|| {
    serde_json::from_str(resources::STYLE_METRICS_JSON).expect("embedded config.style_metrics.json is valid")
});
static REFERENCE: Lazy<Reference> = Lazy::new(|| {
    serde_json::from_str(resources::STYLE_REFERENCE_JSON).expect("embedded config.style_reference.json is valid")
});
static STYLE_WORDS: Lazy<Vec<&'static str>> = Lazy::new(|| {
    DEFINITIONS.free_words.iter().chain(&DEFINITIONS.bound_words).map(String::as_str).collect()
});
static FREE_WORDS: Lazy<HashSet<&'static str>> =
    Lazy::new(|| DEFINITIONS.free_words.iter().map(String::as_str).collect());

/// Check at startup that the embedded definitions and reference belong together.
pub fn check_resources() -> Result<(), String> {
    serde_json::from_str::<Definitions>(resources::STYLE_METRICS_JSON)
        .map_err(|e| format!("embedded config.style_metrics.json is invalid: {e}"))?;
    serde_json::from_str::<Reference>(resources::STYLE_REFERENCE_JSON)
        .map_err(|e| format!("embedded config.style_reference.json is invalid: {e}"))?;
    if REFERENCE.word_order != *STYLE_WORDS || !REFERENCE.metric_order.iter().eq(DEFINITIONS.metrics.iter().map(|m| &m.name)) {
        return Err("embedded config.style_reference.json does not match config.style_metrics.json".into());
    }
    Ok(())
}

fn scored_metrics() -> impl Iterator<Item = (usize, &'static Metric)> {
    DEFINITIONS.metrics.iter().enumerate().filter(|(_, metric)| metric.scored)
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() { 0.0 } else { values.iter().sum::<f64>() / values.len() as f64 }
}

fn variance(values: &[f64]) -> f64 {
    let average = mean(values);
    mean(&values.iter().map(|value| (value - average).powi(2)).collect::<Vec<_>>())
}

fn at<'a>(root: &'a Value, path: &[String]) -> &'a Value {
    path.iter().fold(root, |value, key| &value[key.as_str()])
}

/// Measure a text; return the measurements and the compared values.
fn measured_values(input: &str) -> (Value, Values) {
    // The measurements count only straight apostrophes; many texts have curly ones.
    let input = input.replace('\u{2019}', "'");
    let measured = compute_measurements(&input);
    let metrics = DEFINITIONS
        .metrics
        .iter()
        .map(|metric| {
            let value = at(&measured, &metric.measured);
            metric.index.map_or(value, |index| &value[index]).as_f64().filter(|v| v.is_finite()).unwrap_or(0.0)
        })
        .collect();
    let tokens = text::lowered_words(&input);
    let mut counts: HashMap<&str, usize> = STYLE_WORDS.iter().map(|word| (*word, 0)).collect();
    for token in &tokens {
        if let Some(count) = counts.get_mut(token.as_str()) {
            *count += 1;
        }
    }
    let scale = 1000.0 / tokens.len().max(1) as f64;
    let words = STYLE_WORDS.iter().map(|word| counts[word] as f64 * scale).collect();
    (measured, Values { words_total: tokens.len() as f64, metrics, words })
}

/// Split text into paragraphs, cutting very long ones between sentences.
fn pieces(input: &str) -> Vec<(usize, String)> {
    let limit = DEFINITIONS.segment_words;
    let mut found = Vec::new();
    for paragraph in text::split_paragraphs(input) {
        let size = text::word_count(&paragraph);
        if size <= 2 * limit {
            if size > 0 {
                found.push((size, paragraph));
            }
            continue;
        }
        let (mut group, mut count) = (Vec::new(), 0);
        for sentence in text::split_sentences(&paragraph) {
            count += text::word_count(&sentence);
            group.push(sentence);
            if count >= limit {
                found.push((count, group.join(" ")));
                group.clear();
                count = 0;
            }
        }
        if count > 0 {
            found.push((count, group.join(" ")));
        }
    }
    found
}

/// Cut pieces into segments of at least `size` words; a short rest is dropped.
fn segments(pieces: &[(usize, String)], size: usize) -> Vec<String> {
    let mut found = Vec::new();
    let (mut group, mut count) = (Vec::new(), 0);
    for (length, piece) in pieces {
        group.push(piece.as_str());
        count += length;
        if count >= size {
            found.push(group.join("\n\n"));
            group.clear();
            count = 0;
        }
    }
    found
}

fn spaced<T>(items: Vec<T>, limit: usize) -> Vec<T> {
    let total = items.len();
    if total <= limit {
        return items;
    }
    let chosen: HashSet<usize> = (0..limit).map(|index| index * total / limit).collect();
    items.into_iter().enumerate().filter(|(index, _)| chosen.contains(index)).map(|(_, item)| item).collect()
}

/// Measure segments of a corpus, grouped in consecutive parts ("folds").
fn corpus_values(input: &str) -> Vec<Fold> {
    let pieces = pieces(input);
    let total: usize = pieces.iter().map(|(size, _)| size).sum();
    let count = DEFINITIONS.folds.min(total / DEFINITIONS.segment_words).max(1);
    let mut folds: Vec<Vec<(usize, String)>> = vec![Vec::new(); count];
    let mut seen = 0;
    for (size, piece) in pieces {
        folds[(seen * count / total.max(1)).min(count - 1)].push((size, piece));
        seen += size;
    }
    let limit = (DEFINITIONS.max_segments / count).max(1);
    folds
        .iter()
        .map(|fold| {
            DEFINITIONS
                .lengths
                .iter()
                .map(|&length| {
                    let measured = spaced(segments(fold, length), limit).iter().map(|s| measured_values(s).1).collect();
                    (length, measured)
                })
                .collect()
        })
        .collect()
}

/// Summarize the author's segments as averages, spreads and word habits.
fn summarize(segments: &[&Values]) -> (BTreeMap<String, Usual>, BTreeMap<String, Habit>) {
    let (count, prior) = (segments.len() as f64, DEFINITIONS.typical_passages);
    let metrics = DEFINITIONS
        .metrics
        .iter()
        .enumerate()
        .map(|(index, metric)| {
            let observed: Vec<f64> = segments.iter().map(|s| s.metrics[index]).collect();
            // A few segments say little about spread, so the reference writers' spread steadies it.
            let typical = REFERENCE.metric_spread[&metric.name].powi(2);
            let spread = ((count * variance(&observed) + prior * typical) / (count + prior)).sqrt();
            (metric.name.clone(), Usual { mean: mean(&observed), spread: spread.max(1e-4) })
        })
        .collect();
    // The fewer segments there are, the larger a difference must be to count as a habit.
    let needed = DEFINITIONS.habit_above.max(2.0 / count.sqrt());
    let words = STYLE_WORDS
        .iter()
        .enumerate()
        .map(|(index, word)| {
            let (others, spread) = REFERENCE.words[*word];
            let author = mean(&segments.iter().map(|s| s.words[index]).collect::<Vec<_>>());
            let gap = (author - others) / spread;
            let usage = if gap >= needed { "more" } else if gap <= -needed { "less" } else { "typical" };
            (word.to_string(), Habit { author, others, spread, usage: usage.into() })
        })
        .collect();
    (metrics, words)
}

/// Read a target range; a range that excludes the measured average is a person's edit.
fn target_range(targets: &Value, metric: &Metric) -> Option<(f64, f64)> {
    let found = at(targets, metric.target.as_ref()?);
    let (low, high) = (found["min"].as_f64()?, found["max"].as_f64()?);
    (low <= high).then_some((low, high))
}

/// Express one metric's difference in units of the author's own variation.
fn metric_gap(usual: &BTreeMap<String, Usual>, values: &Values, index: usize, targets: &Value) -> Option<f64> {
    let metric = &DEFINITIONS.metrics[index];
    let usual = usual.get(&metric.name)?;
    let goal = match target_range(targets, metric) {
        Some((low, high)) if !(low..=high).contains(&usual.mean) => (low + high) / 2.0,
        _ => usual.mean,
    };
    Some((values.metrics[index] - goal) / (usual.spread * length_factor(values)))
}

/// Shorter texts vary more than the segments that the spread was measured on.
fn length_factor(values: &Values) -> f64 {
    (DEFINITIONS.segment_words as f64 / values.words_total.max(1.0)).max(0.25).sqrt()
}

/// Score each section between 0 and 1. `targets` moves the goal where a person edited it.
fn section_scores(
    metrics: &BTreeMap<String, Usual>,
    words: &BTreeMap<String, Habit>,
    values: &Values,
    targets: &Value,
) -> Scores {
    let cap = DEFINITIONS.cap;
    let mut distances: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (index, metric) in scored_metrics() {
        if let Some(gap) = metric_gap(metrics, values, index, targets) {
            distances.entry(&metric.section).or_default().push(gap.abs().min(cap) / cap);
        }
    }
    let mut scores: Scores = distances.iter().map(|(section, gaps)| (section.to_string(), 1.0 - mean(gaps))).collect();
    let (mut dot, mut own, mut other) = (0.0, 0.0, 0.0);
    for (index, word) in STYLE_WORDS.iter().enumerate() {
        if let Some(habit) = words.get(*word).filter(|_| !DEFINITIONS.meaning_words.contains(*word)) {
            let a = (habit.author - habit.others) / habit.spread;
            let b = (values.words[index] - habit.others) / habit.spread;
            dot += a * b;
            own += a * a;
            other += b * b;
        }
    }
    let length = own.sqrt() * other.sqrt();
    scores.insert("frequent_words".into(), if length > 0.0 { (1.0 + dot / length) / 2.0 } else { 0.5 });
    scores
}

/// Combine the default section weights with those in the fingerprint.
fn section_weights(validators: &Value) -> Scores {
    let mut weights = DEFINITIONS.section_weights.clone();
    let given = ["weights", "scoring_weights"]
        .iter()
        .find_map(|key| validators[*key].as_object().filter(|map| !map.is_empty()));
    let mut stated: BTreeMap<&String, Vec<f64>> = BTreeMap::new();
    for (name, value) in given.into_iter().flatten() {
        let Some(value) = value.as_f64().filter(|v| v.is_finite() && *v >= 0.0) else { continue };
        let lowered = name.to_lowercase();
        for (keyword, sections) in &DEFINITIONS.weight_names {
            if lowered.contains(keyword.as_str()) {
                for section in sections {
                    stated.entry(section).or_default().push(value);
                }
            }
        }
    }
    let average = mean(&stated.values().map(|values| mean(values)).collect::<Vec<_>>());
    if average > 0.0 {
        for (section, values) in stated {
            if let Some(weight) = weights.get_mut(section) {
                *weight *= (mean(&values) / average).min(3.0);
            }
        }
    }
    weights
}

fn combine(scores: &Scores, weights: &Scores) -> f64 {
    let weight = |section: &String| weights.get(section).copied().unwrap_or(0.0);
    let total: f64 = scores.keys().map(weight).sum();
    if total <= 0.0 {
        return mean(&scores.values().copied().collect::<Vec<_>>());
    }
    scores.iter().map(|(section, score)| score * weight(section)).sum::<f64>() / total
}

fn calibration_entry(rows: &[Scores]) -> (Scores, f64) {
    let weights = &DEFINITIONS.section_weights;
    let means = weights
        .keys()
        .map(|section| (section.clone(), mean(&rows.iter().map(|row| row[section]).collect::<Vec<_>>())))
        .collect();
    (means, variance(&rows.iter().map(|row| combine(row, weights)).collect::<Vec<_>>()).sqrt())
}

/// Score the author's unseen segments and the reference writers' passages.
fn calibrate(
    folds: &[Fold],
    metrics: &BTreeMap<String, Usual>,
    words: &BTreeMap<String, Habit>,
) -> BTreeMap<usize, Calibration> {
    let prior = DEFINITIONS.typical_passages;
    let partial: Vec<_> = (0..folds.len())
        .map(|index| {
            let rest: Vec<&Values> = folds
                .iter()
                .enumerate()
                .filter(|(other, _)| *other != index)
                .flat_map(|(_, fold)| &fold[&DEFINITIONS.segment_words])
                .collect();
            (!rest.is_empty()).then(|| summarize(&rest))
        })
        .collect();
    DEFINITIONS
        .lengths
        .iter()
        .map(|length| {
            let typical = &REFERENCE.typical_scores[length];
            let rows: Vec<Scores> = partial
                .iter()
                .zip(folds)
                .filter_map(|(part, fold)| part.as_ref().map(|part| (part, fold)))
                .flat_map(|((metrics, words), fold)| {
                    fold[length].iter().map(move |values| section_scores(metrics, words, values, &Value::Null))
                })
                .collect();
            let (mut author, mut author_spread) = (typical.author.clone(), typical.author_spread);
            if !rows.is_empty() {
                let (means, spread) = calibration_entry(&rows);
                let share = rows.len() as f64 / (rows.len() as f64 + prior);
                for (section, value) in &mut author {
                    *value = share * means[section] + (1.0 - share) * *value;
                }
                author_spread = (share * spread.powi(2) + (1.0 - share) * author_spread.powi(2)).sqrt();
            }
            let passages: Vec<Scores> = REFERENCE.passages[length]
                .iter()
                .map(|values| section_scores(metrics, words, values, &Value::Null))
                .collect();
            let (others, others_spread) = calibration_entry(&passages);
            let entry = Calibration {
                segments: rows.len(),
                passages: passages.len(),
                author,
                author_spread,
                others,
                others_spread,
            };
            (*length, entry)
        })
        .collect()
}

fn round_floats(value: &mut Value) {
    match value {
        Value::Object(map) => map.values_mut().for_each(round_floats),
        Value::Number(number) if number.is_f64() => {
            *value = json!((value.as_f64().unwrap_or(0.0) * 1e5).round() / 1e5);
        }
        _ => {}
    }
}

/// Build the author profile, or `None` when the corpus is too small.
pub fn build_profile(voice: &str) -> Option<Value> {
    let folds = corpus_values(voice);
    let segments: Vec<&Values> = folds.iter().flat_map(|fold| &fold[&DEFINITIONS.segment_words]).collect();
    if segments.len() < DEFINITIONS.min_segments {
        return None;
    }
    let (metrics, frequent_words) = summarize(&segments);
    let calibration = calibrate(&folds, &metrics, &frequent_words);
    let mut profile = json!(Profile {
        version: VERSION,
        reference: REFERENCE.name.clone(),
        segment_words: DEFINITIONS.segment_words,
        segments: segments.len(),
        metrics,
        frequent_words,
        calibration,
    });
    round_floats(&mut profile);
    Some(profile)
}

/// Add the author profile to a fingerprint and return a note for the user, if any.
pub fn add_to(fingerprint: &mut Value, voice: &str) -> Option<String> {
    let Some(profile) = build_profile(voice) else {
        if let Some(measurements) = fingerprint["measurements"].as_object_mut() {
            measurements.remove("style_profile");
        }
        return Some("the corpus is too small for an author profile (about 1,000 words are needed); the original scoring will be used".into());
    };
    let segments = profile["segments"].as_u64().unwrap_or(0);
    fingerprint["measurements"]["style_profile"] = profile;
    (segments < 10).then(|| {
        format!("the author profile rests on {segments} segments of 500 words; 10,000 words or more give a clearer picture")
    })
}

/// Return a fingerprint's profile when this version can read it.
pub fn usable_profile(fingerprint: &Value) -> Option<Profile> {
    let profile = Profile::deserialize(&fingerprint["measurements"]["style_profile"]).ok()?;
    let positive = profile.metrics.values().all(|usual| usual.spread > 0.0)
        && profile.frequent_words.values().all(|habit| habit.spread > 0.0);
    let scored = |scores: &Scores| DEFINITIONS.section_weights.keys().all(|section| scores.contains_key(section));
    let complete = !profile.metrics.is_empty()
        && !profile.frequent_words.is_empty()
        && !profile.calibration.is_empty()
        && profile.calibration.values().all(|entry| scored(&entry.author) && scored(&entry.others));
    (profile.version == VERSION && positive && complete).then_some(profile)
}

/// Leave out what a forced narrative person changes on purpose.
pub fn ignore_person(fingerprint: &mut Value) {
    if let Some(mut profile) = usable_profile(fingerprint) {
        profile.metrics.retain(|name, _| !DEFINITIONS.person_metrics.contains(name));
        profile.frequent_words.retain(|word, _| !DEFINITIONS.person_words.contains(word));
        fingerprint["measurements"]["style_profile"] = json!(profile);
    }
}

/// List the freely chosen words that the author uses unusually often or rarely.
pub fn word_habits(profile: &Profile, limit: usize) -> Value {
    let list = |usage: &str| {
        let mut ranked: Vec<(f64, &String)> = profile
            .frequent_words
            .iter()
            .filter(|(word, habit)| habit.usage == usage && FREE_WORDS.contains(word.as_str()))
            .map(|(word, habit)| ((habit.author - habit.others).abs() / habit.spread, word))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        ranked.into_iter().take(limit).map(|(_, word)| word.clone()).collect::<Vec<_>>()
    };
    json!({"uses_more_than_most_writers": list("more"), "uses_less_than_most_writers": list("less")})
}

struct Limits {
    author: f64,
    others: f64,
    threshold: f64,
    variance: f64,
    threshold_error: f64,
    shortest: f64,
}

/// Find the score that separates the author from other writers at a text length.
fn separation(profile: &Profile, words_total: f64, weights: &Scores) -> Limits {
    let points: Vec<(f64, [f64; 6])> = profile
        .calibration
        .iter()
        .map(|(length, entry)| {
            (*length as f64, [
                combine(&entry.author, weights),
                combine(&entry.others, weights),
                entry.author_spread,
                entry.others_spread,
                entry.segments as f64 + DEFINITIONS.typical_passages,
                entry.passages.max(1) as f64,
            ])
        })
        .collect();
    let (shortest, last) = (points[0].0, points[points.len() - 1]);
    let position = words_total.clamp(shortest, last.0);
    let mut values = last.1;
    for pair in points.windows(2) {
        let ((low, first), (high, second)) = (pair[0], pair[1]);
        if (low..=high).contains(&position) {
            let share = (position / low).ln() / (high / low).ln();
            values = std::array::from_fn(|i| first[i] + share * (second[i] - first[i]));
            break;
        }
    }
    let [author, others, author_spread, others_spread, segments, passages] = values;
    Limits {
        author,
        others,
        threshold: (author + others) / 2.0,
        variance: ((author_spread.powi(2) + others_spread.powi(2)) / 2.0).max(1e-6),
        // How far the threshold itself could be off, given the number of texts behind it.
        threshold_error: (author_spread.powi(2) / segments + others_spread.powi(2) / passages).sqrt() / 2.0,
        shortest,
    }
}

/// Turn a score into the chance that this author, not a reference writer, wrote the text.
fn match_probability(score: f64, words_total: f64, limits: &Limits) -> Value {
    let gap = (limits.author - limits.others).max(0.0);
    let chance = |distance: f64| {
        // Below the shortest calibrated length there is less evidence than the calibration assumes.
        let odds = distance * gap / limits.variance * (words_total / limits.shortest).min(1.0);
        1.0 / (1.0 + (-odds.clamp(-4.6, 4.6)).exp())
    };
    let round4 = |value: f64| (value * 1e4).round() / 1e4;
    let distance = score - limits.threshold;
    let error = 1.645 * limits.threshold_error;
    let probability = chance(distance);
    json!({
        "probability": probability,
        "probability_percent": (probability * 1e4).round() / 100.0,
        "confidence_interval_90": [round4(chance(distance - error)), round4(chance(distance + error))],
        "calibration": {
            "method": "author_and_reference_writers",
            "compliance_score": score,
            "threshold": limits.threshold,
            "typical_author_score": limits.author,
            "typical_score_of_other_writers": limits.others,
            "token_count": words_total as u64,
        },
    })
}

/// Find common words that a text uses clearly more or less than the author would.
fn word_differences(profile: &Profile, values: &Values) -> Option<Value> {
    const LIMIT: usize = 4;
    let mut found: [Vec<(f64, Value)>; 2] = [Vec::new(), Vec::new()];
    for (index, word) in STYLE_WORDS.iter().enumerate() {
        let Some(habit) = profile.frequent_words.get(*word).filter(|_| FREE_WORDS.contains(word)) else { continue };
        let expected = habit.author * values.words_total / 1000.0;
        let actual = values.words[index] * values.words_total / 1000.0;
        let strength = (actual - expected) / expected.max(0.5).sqrt();
        if strength.abs() >= DEFINITIONS.flag_above && (actual - expected).abs() >= 1.5 {
            let entry = json!({"word": word, "expected_count": (expected * 10.0).round() / 10.0, "actual_count": actual.round() as u64});
            found[usize::from(strength > 0.0)].push((strength.abs(), entry));
        }
    }
    let [use_more, use_less] = found.map(|mut items| {
        items.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1["word"].as_str().cmp(&b.1["word"].as_str())));
        items.into_iter().take(LIMIT).map(|(_, entry)| entry).collect::<Vec<_>>()
    });
    (!use_more.is_empty() || !use_less.is_empty()).then(|| json!({"use_more": use_more, "use_less": use_less}))
}

/// Compare a text with a fingerprint's author profile.
pub fn compare(fingerprint: &Value, profile: &Profile, input: &str) -> Value {
    let (measured, values) = measured_values(input);
    let targets = &fingerprint["targets"];
    let sections = section_scores(&profile.metrics, &profile.frequent_words, &values, targets);
    // A forced narrative person leaves a section out; the threshold must leave it out too.
    let mut weights = section_weights(&fingerprint["validators"]);
    weights.retain(|section, _| sections.contains_key(section));
    let limits = separation(profile, values.words_total, &weights);
    // The targets say how a text should read; only the measurements say who wrote it.
    let measured_sections = section_scores(&profile.metrics, &profile.frequent_words, &values, &Value::Null);

    let sum: f64 = weights.values().sum();
    let weight_sum = if sum > 0.0 { sum } else { 1.0 };
    let cap = DEFINITIONS.cap;
    let mut deltas: Vec<Value> = Vec::new();
    for (index, metric) in scored_metrics() {
        let Some(gap) = metric_gap(&profile.metrics, &values, index, targets) else { continue };
        let (actual, span) = (values.metrics[index], target_range(targets, metric));
        if gap.abs() <= DEFINITIONS.flag_above || span.is_some_and(|(low, high)| (low..=high).contains(&actual)) {
            continue;
        }
        let size = scored_metrics().filter(|(_, other)| other.section == metric.section).count() as f64;
        deltas.push(json!({
            "metric": metric.name,
            "diff": weights[&metric.section] * gap.abs().min(cap) / cap / size / weight_sum,
            "actual": actual,
            "target": span.map_or_else(|| json!(profile.metrics[&metric.name].mean), |(low, high)| json!({"min": low, "max": high})),
            "spreads_away": gap,
        }));
    }
    if let Some(mut delta) = word_differences(profile, &values) {
        delta["metric"] = json!("frequent_words");
        delta["diff"] = json!(weights["frequent_words"] * (1.0 - sections["frequent_words"]) / weight_sum);
        deltas.push(delta);
    }
    let diff = |delta: &Value| delta["diff"].as_f64().unwrap_or(0.0);
    deltas.sort_by(|a, b| diff(b).total_cmp(&diff(a)).then_with(|| a["metric"].as_str().cmp(&b["metric"].as_str())));
    json!({
        "score": combine(&sections, &weights),
        "deltas": deltas,
        "method": "style_profile",
        "section_scores": sections,
        "threshold": limits.threshold,
        "typical_scores": {"author": limits.author, "other_writers": limits.others},
        "style_match_probability": match_probability(combine(&measured_sections, &weights), values.words_total, &limits),
        "output_measurements": measured,
    })
}

/// Return the author's average of one metric.
pub fn usual(profile: &Profile, metric: &str) -> Option<f64> {
    profile.metrics.get(metric).map(|usual| usual.mean)
}

/// Say in whole numbers how often a passage should have what can be counted.
///
/// `ranges` holds the goals that the controller varies from chunk to chunk.
pub fn count_goals(
    fingerprint: &Value,
    profile: &Profile,
    input: &str,
    leave_out: &[&str],
    ranges: &BTreeMap<&str, (f64, f64)>,
) -> Vec<Value> {
    const LIMIT: usize = 6;
    let (measured, values) = measured_values(input);
    let whole = |value: f64| (value + 0.5).floor() as i64;
    let mut found: Vec<(f64, &str, Value)> = Vec::new();
    for (index, metric) in DEFINITIONS.metrics.iter().enumerate() {
        let (Some(count), Some(per)) = (&metric.count, &metric.per) else { continue };
        let name = metric.name.as_str();
        let Some(gap) = metric_gap(&profile.metrics, &values, index, &fingerprint["targets"]) else { continue };
        if leave_out.contains(&name) {
            continue;
        }
        let size = match per.as_f64() {
            Some(per) => values.words_total / per,
            None => measured["totals"]["total_sentences_est"].as_f64().unwrap_or(0.0),
        };
        let usual = &profile.metrics[name];
        let spread = usual.spread * length_factor(&values);
        let (mut low, mut high) = (usual.mean - spread, usual.mean + spread);
        if let Some((least, most)) = target_range(&fingerprint["targets"], metric).filter(|(a, b)| !(*a..=*b).contains(&usual.mean)) {
            (low, high) = (least, most);
        }
        (low, high) = ranges.get(name).copied().unwrap_or((low, high));
        let [least, most, now] = [low, high, values.metrics[index]].map(|rate| whole(rate.max(0.0) * size));
        if !(least..=most).contains(&now) {
            found.push((gap.abs(), name, json!({"count": count, "now": now, "min": least, "max": most})));
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    found.into_iter().take(LIMIT).map(|(_, _, goal)| goal).collect()
}

/// How clearly a passage must read like the author before it is left alone.
#[derive(Deserialize)]
pub struct Bar {
    pub min_words: usize,
    min_corpus_segments: usize,
    min_probability: f64,
    max_spreads_away: f64,
}

/// Tell whether a passage clearly reads like the author already.
pub fn already_fits(fingerprint: &Value, profile: &Profile, input: &str, bar: &Bar) -> Option<Value> {
    if text::word_count(input) < bar.min_words || profile.segments < bar.min_corpus_segments {
        return None;
    }
    let result = compare(fingerprint, profile, input);
    let (_, values) = measured_values(input);
    let probability = &result["style_match_probability"];
    let score = result["score"].as_f64()?;
    let needed = result["typical_scores"]["author"].as_f64()?.max(result["threshold"].as_f64()?);
    let farthest = scored_metrics()
        .filter_map(|(index, _)| metric_gap(&profile.metrics, &values, index, &fingerprint["targets"]))
        .fold(0.0_f64, |most, gap| most.max(gap.abs()));
    // Every condition must hold; see "Keeping passages that already fit" in the README for the test behind them.
    let fits = score >= needed
        && probability["confidence_interval_90"][0].as_f64()? >= bar.min_probability
        && farthest <= bar.max_spreads_away;
    let round4 = |value: f64| (value * 1e4).round() / 1e4;
    fits.then(|| json!({"score": round4(score), "probability": round4(probability["probability"].as_f64().unwrap_or(0.0))}))
}

/// List target ranges that exclude the measured average; scoring treats them as edits.
pub fn edited_targets(fingerprint: &Value) -> Vec<String> {
    let Some(profile) = usable_profile(fingerprint) else { return Vec::new() };
    DEFINITIONS
        .metrics
        .iter()
        .filter(|metric| {
            target_range(&fingerprint["targets"], metric)
                .is_some_and(|(low, high)| !(low..=high).contains(&profile.metrics[&metric.name].mean))
        })
        .filter_map(|metric| metric.target.as_ref().map(|path| path.join(".")))
        .collect()
}

/// Widen the ranges a model wrote so that they include the measured averages.
pub fn reconcile_targets(fingerprint: &mut Value) {
    let Some(profile) = usable_profile(fingerprint) else { return };
    for metric in &DEFINITIONS.metrics {
        let usual = (profile.metrics[&metric.name].mean * 1e5).round() / 1e5;
        let Some((low, high)) = target_range(&fingerprint["targets"], metric) else { continue };
        if (low..=high).contains(&usual) {
            continue;
        }
        let range = metric.target.iter().flatten().fold(&mut fingerprint["targets"], |value, key| &mut value[key.as_str()]);
        range["min"] = json!(low.min(usual));
        range["max"] = json!(high.max(usual));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postprocess::respect_author_habits;
    use crate::scoring::{compute_style_compliance, has_correctable_deltas, style_match_probability, style_retry_feedback};

    /// Written by the Python tests, which check the same file.
    static FIXTURE: Lazy<Value> =
        Lazy::new(|| serde_json::from_str(include_str!("../testdata/style_profile.json")).unwrap());

    fn fixture(key: &str) -> &'static str {
        FIXTURE[key].as_str().unwrap()
    }

    fn assert_close(actual: &Value, expected: &Value, path: &str) {
        match (actual, expected) {
            (Value::Object(a), Value::Object(b)) => {
                assert!(a.keys().eq(b.keys()), "{path}: {:?} != {:?}", a.keys(), b.keys());
                b.iter().for_each(|(key, value)| assert_close(&a[key], value, &format!("{path}/{key}")));
            }
            (Value::Array(a), Value::Array(b)) => {
                assert_eq!(a.len(), b.len(), "{path}");
                a.iter().zip(b).enumerate().for_each(|(i, (a, b))| assert_close(a, b, &format!("{path}/{i}")));
            }
            (Value::Number(a), Value::Number(b)) => {
                assert!((a.as_f64().unwrap() - b.as_f64().unwrap()).abs() < 2e-5, "{path}: {a} != {b}");
            }
            _ => assert_eq!(actual, expected, "{path}"),
        }
    }

    #[test]
    fn matches_the_python_version() {
        let expected = &FIXTURE["fingerprint"];
        let mut fingerprint = expected.clone();
        assert!(add_to(&mut fingerprint, fixture("corpus")).unwrap().contains("4 segments"));
        assert_close(&fingerprint, expected, "");
        let mut comparison = compute_style_compliance(expected, fixture("text"));
        comparison.as_object_mut().unwrap().remove("output_measurements");
        assert_close(&comparison, &FIXTURE["comparison"], "");
        let probability = style_match_probability(&mut comparison, 7);
        assert_close(&probability, &FIXTURE["comparison"]["style_match_probability"], "");
        assert!(comparison.get("style_match_probability").is_none());
        let profile = usable_profile(expected).unwrap();
        let ranges = BTreeMap::from([("punctuation.colons", (30.0, 40.0))]);
        let goals = count_goals(expected, &profile, fixture("text"), &["punctuation.em_dashes"], &ranges);
        assert_eq!(json!(goals), FIXTURE["count_goals"]);
        let bar = Bar::deserialize(&FIXTURE["bar"]).unwrap();
        for (input, fit) in [("corpus", "corpus_fits"), ("text", "text_fits")] {
            let found = already_fits(expected, &profile, fixture(input), &bar);
            assert_close(&found.unwrap_or(Value::Null), &FIXTURE[fit], fit);
        }
    }

    #[test]
    fn original_scoring_without_a_readable_profile() {
        let text = fixture("text");
        let mut fingerprint = json!({"measurements": compute_measurements(fixture("corpus"))});
        let before = compute_style_compliance(&fingerprint, text);
        assert!(before["threshold"].is_null());
        assert!(has_correctable_deltas(&before, &[]));
        for (key, value) in [("version", json!(99)), ("metrics", json!({})), ("calibration", json!({"500": {}}))] {
            let mut profile = FIXTURE["fingerprint"]["measurements"]["style_profile"].clone();
            profile[key] = value;
            fingerprint["measurements"]["style_profile"] = profile;
            assert_eq!(compute_style_compliance(&fingerprint, text)["score"], before["score"], "{key}");
        }
        assert!(build_profile(&"A short text. ".repeat(40)).is_none());
    }

    #[test]
    fn edited_target_moves_the_goal_but_not_the_probability() {
        let original = json!({"measurements": FIXTURE["fingerprint"]["measurements"]});
        let mut edited = original.clone();
        edited["targets"] = json!({"punctuation": {"semicolons_per_1000w": {"min": 0, "max": 1}}});
        assert_eq!(edited_targets(&edited), ["punctuation.semicolons_per_1000w"]);
        let text = fixture("text").replacen('.', ";", 6);
        let (before, after) = (compute_style_compliance(&original, &text), compute_style_compliance(&edited, &text));
        assert!(after["score"].as_f64() < before["score"].as_f64());
        assert_eq!(after["style_match_probability"], before["style_match_probability"]);
        let feedback = style_retry_feedback(&edited, &after, &text, 0.9, &[]).to_string();
        assert!(feedback.contains("expected_count") && feedback.contains("only where the meaning stays exactly the same"), "{feedback}");
        // A range that a model wrote is widened when the fingerprint is made.
        reconcile_targets(&mut edited);
        assert!(edited_targets(&edited).is_empty());
    }

    #[test]
    fn model_sees_short_word_lists_only() {
        let (sent, _) = crate::variance::overlay(&FIXTURE["fingerprint"], &json!({}), &json!({}), 1, None);
        let measurements = sent["measurements"].as_object().unwrap();
        assert_eq!(measurements.keys().collect::<Vec<_>>(), ["word_habits"]);
        let listed: Vec<&str> = measurements["word_habits"]
            .as_object().unwrap().values().flat_map(|list| list.as_array().unwrap()).map(|w| w.as_str().unwrap()).collect();
        assert!(!listed.is_empty() && listed.iter().all(|word| FREE_WORDS.contains(word)));
    }

    #[test]
    fn forced_person_is_not_marked_down() {
        let third = "He walked to his door and he said that they would follow him. ".repeat(15);
        let first = "I walked to my door and I said that you would follow me. ".repeat(15);
        let gap = |fp: &Value| {
            let score = |text: &str| compute_style_compliance(fp, text)["score"].as_f64().unwrap();
            (score(&third) - score(&first)).abs()
        };
        let mut fingerprint = json!({"measurements": FIXTURE["fingerprint"]["measurements"]});
        let before = gap(&fingerprint);
        ignore_person(&mut fingerprint);
        assert!(before > 0.01 && gap(&fingerprint) < before / 2.0);
    }

    #[test]
    fn author_habits_override_general_rules() {
        let mut fingerprint = FIXTURE["fingerprint"].clone();
        fingerprint["measurements"]["punctuation"] = json!({"rates_per_1000w": {"em_dashes": 6.0}});
        fingerprint["measurements"]["orthography_signals"] = json!({"contractions_rate": 0.1});
        let favourite = word_habits(&usable_profile(&fingerprint).unwrap(), 1)["uses_more_than_most_writers"][0].clone();
        let rules = vec![
            json!({"title": "Avoid em dashes", "words_to_watch": []}),
            json!({"title": "Use contractions", "words_to_watch": []}),
            json!({"title": "Overused words", "words_to_watch": [format!("delve or {}", favourite.as_str().unwrap())]}),
            json!({"title": "Avoid filler", "words_to_watch": ["basically"]}),
        ];
        for respected in [true, false] {
            let mut tunables = resources::tunables().clone();
            tunables["humanizer_mandatory"]["respect_author_habits"] = json!(respected);
            let mut kept = rules.clone();
            let removed = respect_author_habits(&fingerprint, &mut tunables, &mut kept);
            assert_eq!((removed.len(), kept.len()), if respected { (3, 1) } else { (0, 4) });
            assert_eq!(tunables["humanizer_mandatory"]["avoid_em_dashes"], json!(!respected));
        }
        // Without measured dashes the ban stays.
        let mut tunables = resources::tunables().clone();
        respect_author_habits(&json!({}), &mut tunables, &mut Vec::new());
        assert_eq!(tunables["humanizer_mandatory"]["avoid_em_dashes"], json!(true));
    }

    #[test]
    fn refresh_tool_needs_no_model() {
        let config = crate::llm::LlmConfig::default();
        let original = json!({"profile_id": "p", "measurements": {"x": 1}, "targets": {"sentence": {}}});
        let args = json!({"text": fixture("corpus"), "fingerprint": original, "fiction": true});
        let result = crate::mcp::call_tool("refresh_profile", &args, &config).unwrap();
        assert_eq!((&result["segments"], &result["edited_targets"]), (&json!(4), &json!([])));
        let mut updated = result["fingerprint"].clone();
        let profile = updated["measurements"].as_object_mut().unwrap().remove("style_profile").unwrap();
        assert_close(&profile, &FIXTURE["fingerprint"]["measurements"]["style_profile"], "");
        assert_eq!(updated, original);
        let short = json!({"text": "Too short.", "fingerprint": original});
        assert!(crate::mcp::call_tool("refresh_profile", &short, &config).unwrap_err().contains("too small"));
    }
}
