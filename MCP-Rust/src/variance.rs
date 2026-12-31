//! Corpus-window baselines, chunk target overlays and bounded variation.
use crate::text;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};

/// CPython-compatible MT19937 integer seeding and randbelow for positive seeds.
pub struct PythonRandom {
    state: [u32; 624],
    index: usize,
}
impl PythonRandom {
    /// Initialize MT19937 using the CPython integer-seed expansion algorithm.
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; 624];
        state[0] = 19650218;
        for i in 1..624 {
            state[i] = 1812433253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        // Expand the integer into little-endian 32-bit seed words.
        let keys = [seed as u32, (seed >> 32) as u32];
        let n = if keys[1] == 0 { 1 } else { 2 };
        let (mut i, mut j) = (1, 0);
        for _ in 0..624 {
            state[i] = (state[i] ^ (state[i - 1] ^ (state[i - 1] >> 30)).wrapping_mul(1664525))
                .wrapping_add(keys[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i == 624 {
                state[0] = state[623];
                i = 1;
            }
            if j == n {
                j = 0;
            }
        }
        for _ in 0..623 {
            state[i] = (state[i] ^ (state[i - 1] ^ (state[i - 1] >> 30)).wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
            i += 1;
            if i == 624 {
                state[0] = state[623];
                i = 1;
            }
        }
        state[0] = 0x80000000;
        Self { state, index: 624 }
    }
    /// Refresh the state when exhausted and temper the next 32-bit output.
    fn next(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (y >> 1)
                    ^ if y & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }
    /// Sample uniformly below n using rejection sampling, as in Python randbelow.
    ///
    /// Returns 0 for a degenerate bound instead of panicking: this runs inside
    /// request handling, where a malformed tunable must not abort the server.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let bits = usize::BITS - n.leading_zeros();
        loop {
            // Match CPython getrandbits: consume low-order words first and
            // truncate only the final word. Preserve RNG progression for n=1.
            let v = if bits <= 32 {
                (self.next() >> (32 - bits)) as usize
            } else {
                let low = self.next() as u64;
                let high = (self.next() >> (64 - bits)) as u64;
                (low | (high << 32)) as usize
            };
            if v < n {
                return v;
            }
        }
    }
    /// Perform an in-place Fisher-Yates shuffle with Python-compatible draws.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}
fn stdev(v: &[f64]) -> f64 {
    let m = mean(v);
    if v.is_empty() {
        0.0
    } else {
        (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
    }
}
/// Interpolate a quantile from a non-empty, sorted sample.
fn quantile(v: &[f64], q: f64) -> f64 {
    let i = q * (v.len() - 1) as f64;
    let a = i.floor() as usize;
    let b = i.ceil() as usize;
    v[a] * (1.0 - i.fract()) + v[b] * i.fract()
}
fn number(v: &Value, key: &str, default: f64) -> f64 {
    v[key].as_f64().unwrap_or(default)
}
/// Compute empirical Shannon entropy in bits.
fn entropy<T: Ord>(items: impl IntoIterator<Item = T>) -> f64 {
    let mut counts = BTreeMap::new();
    let mut total = 0.;
    for item in items {
        *counts.entry(item).or_insert(0u64) += 1;
        total += 1.;
    }
    counts
        .values()
        .map(|n| {
            let p = *n as f64 / total;
            -p * p.log2()
        })
        .sum()
}

/// Measure lexical diversity, cadence, repetition and punctuation for a text window.
pub fn observations(input: &str) -> BTreeMap<String, f64> {
    let words = text::lowered_words(input);
    let n = words.len().max(1) as f64;
    let sentences: Vec<f64> = text::split_sentences(input)
        .iter()
        .map(|s| text::word_count(s) as f64)
        .collect();
    let paragraphs: Vec<f64> = text::split_paragraphs(input)
        .iter()
        .map(|p| text::split_sentences(p).len() as f64)
        .collect();
    let sm = mean(&sentences);
    let ss = stdev(&sentences);
    let pm = mean(&paragraphs);
    let ps = stdev(&paragraphs);
    let mut m = BTreeMap::new();
    for (key, val) in [
        ("token_count", words.len() as f64),
        (
            "type_token_ratio",
            words.iter().collect::<HashSet<_>>().len() as f64 / n,
        ),
        (
            "avg_word_length",
            words.iter().map(String::len).sum::<usize>() as f64 / n,
        ),
        ("sentence_length_mean", sm),
        ("sentence_length_stdev", ss),
        ("sentence_burstiness", if sm > 0. { ss / sm } else { 0. }),
        ("paragraph_length_mean", pm),
        ("paragraph_length_stdev", ps),
        ("paragraph_burstiness", if pm > 0. { ps / pm } else { 0. }),
        (
            "one_sentence_paragraph_rate",
            paragraphs.iter().filter(|x| **x == 1.).count() as f64 / paragraphs.len().max(1) as f64,
        ),
    ] {
        m.insert(key.to_string(), val);
    }
    for (key, k) in [("bigram_repeat_rate", 2), ("trigram_repeat_rate", 3)] {
        let total = words.len().saturating_sub(k - 1);
        m.insert(
            key.into(),
            if total > 0 {
                1. - words.windows(k).collect::<HashSet<_>>().len() as f64 / total as f64
            } else {
                0.
            },
        );
    }
    let punct: Vec<char> = input
        .chars()
        .filter(|c| ",;:!?()\"'—".contains(*c))
        .collect();
    m.insert("punctuation_entropy".into(), entropy(punct.iter()));
    m.insert(
        "punctuation_variety".into(),
        punct.iter().collect::<HashSet<_>>().len() as f64,
    );
    for (key, c) in [
        ("commas", ','),
        ("semicolons", ';'),
        ("colons", ':'),
        ("exclamations", '!'),
        ("questions", '?'),
        ("em_dashes", '—'),
    ] {
        m.insert(
            format!("punctuation_{key}_per_1000w"),
            input.matches(c).count() as f64 / n * 1000.,
        );
    }
    m.insert(
        "comma_density_per_100w".into(),
        input.matches(',').count() as f64 / n * 100.,
    );
    let letters: Vec<u8> = input
        .bytes()
        .filter(u8::is_ascii_alphabetic)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    m.insert("char_trigram_entropy".into(), entropy(letters.windows(3)));
    m
}

/// Summarize overlapping paragraph-aligned corpus windows into empirical metric distributions.
pub fn baseline(input: &str, conf: &Value) -> Value {
    if conf["enabled"].as_bool() == Some(false) {
        return json!({"enabled":false,"notes":["Disabled via tunables."]});
    }
    let window = (number(conf, "window_words", 800.) as usize).max(50);
    let stride = (number(conf, "stride_words", 400.) as usize).max(25);
    let min = (number(conf, "min_window_words", 250.) as usize).max(50);
    let max = (number(conf, "max_windows", 200.) as usize).max(10);
    let paras: Vec<_> = text::split_paragraphs(input)
        .into_iter()
        .filter(|p| text::word_count(p) > 0)
        .collect();
    let counts: Vec<_> = paras.iter().map(|p| text::word_count(p)).collect();
    let (mut start, mut used) = (0, 0);
    let mut series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    while start < paras.len() && used < max {
        let (mut end, mut count) = (start, 0);
        while end < paras.len() && count < window {
            count += counts[end];
            end += 1;
        }
        if count < min {
            break;
        }
        for (k, v) in observations(&paras[start..end].join("\n\n")) {
            series.entry(k).or_default().push(v);
        }
        used += 1;
        // Advance by whole paragraphs until the configured word stride is reached.
        let mut adv = 0;
        while start < paras.len() && adv < stride {
            adv += counts[start];
            start += 1;
        }
    }
    let metrics:BTreeMap<_,_>=series.into_iter().map(|(k,mut v)|{v.sort_by(f64::total_cmp);let s=json!({"min":v[0],"max":v[v.len()-1],"mean":mean(&v),"stdev":stdev(&v),"p10":quantile(&v,0.1),"p25":quantile(&v,0.25),"p50":quantile(&v,0.5),"p75":quantile(&v,0.75),"p90":quantile(&v,0.9),"n":v.len()});(k,s)}).collect();
    json!({"enabled":true,"windowing":{"window_words":window,"stride_words":stride,"min_window_words":min,"max_windows":max,"windows_used":used},"metrics":metrics})
}

/// Map controller metric names to the corresponding fingerprint target paths.
const METRICS: [(&str, &str, &str); 7] = [
    ("sentence_length_mean", "sentence", "length_words_mean"),
    ("sentence_length_stdev", "sentence", "length_words_stdev"),
    (
        "one_sentence_paragraph_rate",
        "paragraph",
        "one_sentence_paragraph_rate",
    ),
    (
        "comma_density_per_100w",
        "punctuation",
        "comma_density_per_100w",
    ),
    (
        "punctuation_semicolons_per_1000w",
        "punctuation",
        "semicolons_per_1000w",
    ),
    (
        "punctuation_colons_per_1000w",
        "punctuation",
        "colons_per_1000w",
    ),
    (
        "punctuation_em_dashes_per_1000w",
        "punctuation",
        "em_dashes_per_1000w",
    ),
];
/// Interpolate stored percentile values, falling back to the mean if none are available.
fn baseline_value(stats: &Value, q: f64) -> Option<f64> {
    let points: Vec<_> = [
        ("p10", 0.1),
        ("p25", 0.25),
        ("p50", 0.5),
        ("p75", 0.75),
        ("p90", 0.9),
    ]
    .iter()
    .filter_map(|(k, p)| stats[*k].as_f64().map(|v| (*p, v)))
    .collect();
    if points.is_empty() {
        return stats["mean"].as_f64();
    }
    if q <= points[0].0 {
        return Some(points[0].1);
    }
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if q <= b.0 {
            let t = (q - a.0) / (b.0 - a.0);
            return Some(a.1 * (1. - t) + b.1 * t);
        }
    }
    Some(points.last()?.1)
}

/// Clone the fingerprint and derive bounded, seeded target ranges for one chunk.
pub fn overlay(
    fp: &Value,
    conf: &Value,
    profile: &Value,
    index: usize,
    seed: Option<u64>,
) -> (Value, Value) {
    let mut result = fp.clone();
    let base = &fp["measurements"]["humanization_baseline"];
    // Keep the full corpus baseline in the stored fingerprint, not the rewrite prompt.
    if let Some(m) = result
        .get_mut("measurements")
        .and_then(Value::as_object_mut)
    {
        m.remove("humanization_baseline");
        m.remove("style_profile");
        if let Some(author) = crate::style_profile::usable_profile(fp) {
            m.insert("word_habits".into(), crate::style_profile::word_habits(&author, 12));
        }
    }
    if base["enabled"].as_bool() != Some(true) || conf["enabled"].as_bool() != Some(true) {
        return (result, Value::Null);
    }
    let mut rng = PythonRandom::new(
        seed.unwrap_or_else(|| conf["seed"].as_u64().unwrap_or(0))
            .wrapping_add(index as u64),
    );
    let qs = profile["quantiles"]
        .as_array()
        .or_else(|| conf["quantiles"].as_array());
    let mut quantiles: Vec<f64> = qs
        .map(|v| {
            v.iter()
                .filter_map(Value::as_f64)
                .filter(|q| (0.0..=1.0).contains(q))
                .collect()
        })
        .unwrap_or_else(|| vec![0.25, 0.5, 0.75]);
    if quantiles.is_empty() {
        quantiles.push(0.5);
    }
    let mut metrics = json!({});
    let allowed: Vec<&str> = conf["allowed_metrics"]
        .as_array()
        .filter(|v| !v.is_empty())
        .map(|v| v.iter().filter_map(Value::as_str).collect())
        .unwrap_or_else(|| METRICS.iter().map(|m| m.0).collect());
    for name in allowed {
        let stats = &base["metrics"][name];
        if !stats.is_object() {
            continue;
        }
        let q = quantiles[rng.below(quantiles.len())];
        let Some(v) = baseline_value(stats, q) else {
            continue;
        };
        let mut width = number(conf, "min_width", 0.05)
            .max(v.abs() * number(profile, "range_pct", number(conf, "range_pct", 0.15)));
        let max = number(conf, "max_width", 6.);
        if max > 0. {
            width = width.min(max);
        }
        let (mut low, mut high) = (v - width, v + width);
        if name == "one_sentence_paragraph_rate" {
            low = low.clamp(0., 1.);
            high = high.clamp(0., 1.);
        }
        metrics[name] = json!({"value":v,"target":[low,high],"quantile":q});
        if let Some((_, group, key)) = METRICS.iter().find(|m| m.0 == name) {
            if !result["targets"].is_object() {
                result["targets"] = json!({});
            }
            if !result["targets"][*group].is_object() {
                result["targets"][*group] = json!({});
            }
            if !result["targets"][*group][*key].is_object() {
                result["targets"][*group][*key] = json!({});
            }
            result["targets"][*group][*key]["target"] = json!([low, high]);
        }
    }
    if metrics.as_object().is_some_and(|m| m.is_empty()) {
        (result, Value::Null)
    } else {
        (
            result,
            json!({"source":"humanization_baseline","metrics":metrics}),
        )
    }
}

/// Report directional corrections for observed metrics outside their target ranges.
pub fn feedback(overlay: &Value, input: &str, conf: &Value) -> Value {
    let obs = observations(input);
    let mut deltas = Vec::new();
    if let Some(metrics) = overlay["metrics"].as_object() {
        for (name, spec) in metrics {
            let Some(actual) = obs.get(name) else {
                continue;
            };
            let low = spec["target"][0].as_f64().unwrap_or(0.);
            let high = spec["target"][1].as_f64().unwrap_or(0.);
            let (distance, direction) = if *actual < low {
                (low - actual, "increase")
            } else if *actual > high {
                (actual - high, "decrease")
            } else {
                continue;
            };
            if distance / (high - low).max(1e-6) >= number(conf, "feedback_tolerance", 0.35) {
                deltas.push(json!({"metric":name,"target":[low,high],"actual":actual,"direction":direction}));
            }
        }
    }
    if deltas.is_empty() {
        Value::Null
    } else {
        json!({"notes":"Chunk-level targets vary by design to match within-author variability.","deltas":deltas})
    }
}

/// Scale chunk size according to measured sentence and paragraph variability.
pub fn factor(fp: &Value, conf: &Value) -> f64 {
    let base = &fp["measurements"]["humanization_baseline"];
    if conf["enabled"].as_bool() != Some(true) || base["enabled"].as_bool() != Some(true) {
        return 1.;
    }
    let mut scores = Vec::new();
    for (metric, key, default) in [
        ("sentence_length_stdev", "sentence_stdev_ref", 18.),
        ("paragraph_burstiness", "paragraph_burst_ref", 0.7),
    ] {
        let r = number(conf, key, default);
        if let Some(v) = base["metrics"][metric]["mean"].as_f64() {
            if r > 0. {
                scores.push((v / r).min(2.));
            }
        }
    }
    if scores.is_empty() {
        return 1.;
    }
    let min = number(conf, "min_factor", 0.6).max(0.1);
    let max = number(conf, "max_factor", 1.).max(min);
    (max - (max - min) * (mean(&scores) - 1.).clamp(0., 1.)).max(min)
}

static FILLER_RE: once_cell::sync::Lazy<regex::Regex> =
    once_cell::sync::Lazy::new(|| regex::Regex::new(r"\b(quite|rather|really|very) +").unwrap());

/// Give `replacement` the capitalization of the word it replaces.
fn match_case(original: &str, replacement: &str) -> String {
    if original.chars().next().is_some_and(char::is_uppercase) {
        replacement[..1].to_uppercase() + &replacement[1..]
    } else {
        replacement.to_string()
    }
}

/// True when the filler at `start..end` can go without changing the statement.
///
/// "Not very", "rather than", "would rather", "quite a few" and "a very old"
/// all change meaning or grammar once the filler is gone.
fn is_droppable_filler(text: &str, start: usize, end: usize) -> bool {
    let word_before = text[..start]
        .trim_end()
        .rsplit(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '\u{2019}'))
        .next()
        .unwrap_or("")
        .to_lowercase();
    let directly_after_word = text[..start]
        .trim_end()
        .ends_with(|c: char| c.is_alphanumeric());
    let word_after = text[end..]
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or("")
        .to_lowercase();
    directly_after_word
        && !word_after.is_empty()
        && !matches!(word_after.as_str(), "than" | "a" | "an" | "the" | "some")
        && !matches!(
            word_before.as_str(),
            "a" | "an"
                | "the"
                | "not"
                | "never"
                | "no"
                | "nor"
                | "would"
                | "had"
                | "this"
                | "that"
                | "these"
                | "those"
        )
        && !word_before.ends_with("n't")
        && !word_before.ends_with("n\u{2019}t")
        && !word_before.ends_with("'d")
        && !word_before.ends_with("\u{2019}d")
}

/// Apply permitted seeded micro-edits within the configured per-word operation budget.
///
/// Edits are limited to positions where the substitution keeps the sentence
/// grammatical and its meaning unchanged.
pub fn perturb(input: &str, seed: u64, rate: f64, allowed: &Value) -> (String, Vec<Value>) {
    let mut remaining = (text::word_count(input) as f64 / 1000. * rate).max(0.) as usize;
    let mut output = input.to_string();
    let mut ops = Vec::new();
    let mut rng = PythonRandom::new(seed);
    let enabled = |name: &str| {
        allowed
            .as_array()
            .is_some_and(|v| v.iter().any(|x| x.as_str() == Some(name)))
    };
    if enabled("swap_transition") {
        let initial = remaining;
        // The flag marks terms that are transitions only when a comma follows:
        // "however long it takes" and "in sum total" are not.
        for (term, variants, needs_comma) in [
            ("however", &["yet", "nevertheless", "nonetheless"][..], true),
            ("therefore", &["thus", "hence"][..], false),
            ("moreover", &["furthermore"][..], false),
            ("for example", &["for instance"][..], false),
            ("in sum", &["overall", "in short"][..], true),
        ] {
            if remaining == 0 {
                break;
            }
            let re = regex::Regex::new(&format!(r"(?i)\b{}\b", regex::escape(term))).unwrap();
            let mut positions: Vec<_> = re
                .find_iter(&output)
                .filter(|m| !needs_comma || output[m.end()..].starts_with(','))
                .map(|m| (m.start(), m.end()))
                .collect();
            rng.shuffle(&mut positions);
            let mut edits: Vec<_> = positions
                .into_iter()
                .take(remaining)
                .map(|(a, b)| {
                    // "The plan, yet, failed" is not a sentence.
                    let parenthetical = output[..a].trim_end().ends_with(',');
                    let usable = if parenthetical && variants[0] == "yet" {
                        &variants[1..]
                    } else {
                        variants
                    };
                    let variant = usable[rng.below(usable.len())];
                    (a, b, match_case(&output[a..b], variant))
                })
                .collect();
            remaining -= edits.len();
            // Edit from right to left so earlier byte offsets remain valid.
            edits.sort_by_key(|e| std::cmp::Reverse(e.0));
            for (a, b, v) in edits {
                output.replace_range(a..b, &v);
            }
        }
        if initial > remaining {
            ops.push(json!({"op":"swap_transition","count":initial-remaining}));
        }
    }
    if remaining > 0 && enabled("drop_filler") {
        let mut positions: Vec<_> = FILLER_RE
            .find_iter(&output)
            .map(|m| (m.start(), m.end()))
            .filter(|(a, b)| is_droppable_filler(&output, *a, *b))
            .collect();
        rng.shuffle(&mut positions);
        positions.truncate(remaining);
        positions.sort_by_key(|e| std::cmp::Reverse(e.0));
        for (a, b) in &positions {
            // The match includes the following space, so none is left doubled.
            output.replace_range(*a..*b, "");
        }
        if !positions.is_empty() {
            ops.push(json!({"op":"drop_filler","count":positions.len()}));
        }
    }
    (output, ops)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_random_reference() {
        let mut r = PythonRandom::new(42);
        assert_eq!(
            (0..12).map(|_| r.below(3)).collect::<Vec<_>>(),
            vec![2, 0, 0, 2, 1, 0, 0, 0, 2, 0, 2, 2]
        );
    }
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn python_random_mixed_bounds_reference() {
        let mut r = PythonRandom::new(42);
        assert_eq!(r.below(0), 0);
        let bounds = [1usize, 3, 1, 4294967297, 9223372036854775809, 1, 3];
        let expected = [0usize, 0, 0, 1051802512, 1603738325357503540, 0, 0];
        assert_eq!(bounds.map(|n| r.below(n)), expected);
    }
    #[test]
    fn overlay_and_feedback() {
        let fp = json!({"measurements":{"humanization_baseline":{"enabled":true,"metrics":{"sentence_length_mean":{"p25":10,"p50":20,"p75":30}}}}});
        let conf = json!({"enabled":true,"seed":42,"allowed_metrics":["sentence_length_mean"]});
        let (copy, o) = overlay(&fp, &conf, &json!({}), 0, None);
        assert_eq!(o["metrics"]["sentence_length_mean"]["quantile"], 0.75);
        assert_eq!(
            copy["targets"]["sentence"]["length_words_mean"]["target"],
            json!([25.5, 34.5])
        );
        assert!(copy["measurements"].get("humanization_baseline").is_none());
        assert_eq!(
            feedback(&o, "Short sentence.", &conf)["deltas"][0]["direction"],
            "increase"
        );
    }

    #[test]
    fn perturbation_keeps_grammar_meaning_and_layout() {
        let all = json!(["swap_transition", "drop_filler"]);
        // The rate is high enough to edit every eligible position.
        let edit = |text: &str| perturb(text, 7, 1_000_000.0, &all).0;
        for unchanged in [
            "However long it takes, we wait.",
            "It is not very good, and I would rather go than stay.",
            "They chose tea rather than coffee after quite a few tries.",
            "It is a very old house.",
        ] {
            assert_eq!(edit(unchanged), unchanged);
        }
        assert_eq!(edit("The test was very slow."), "The test was slow.");
        let swapped = edit("However, it works. The plan, however, failed.");
        assert!(!swapped.to_lowercase().contains("however"));
        assert!(swapped.starts_with(['Y', 'N']), "{swapped}");
        assert!(!swapped.contains(", yet,"), "{swapped}");
        let layout = "It ran very fast.\n\n    indented  text\n- item\n    - nested";
        assert_eq!(edit(layout), layout.replace("very ", ""));
    }
}
