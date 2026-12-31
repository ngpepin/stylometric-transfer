//! Interpretable stylometric measurements.
//!
//! Ports `compute_measurements` (input text) and the corpus variant from
//! `fingerprint_style.py`. Everything here is deterministic and explainable:
//! histogram distributions, per-1000-word rates, and token-marker counts.

use crate::text;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};

// Normalize the embedded entity blacklist once for token-boundary matching.
static ENTITY_NAMES: Lazy<HashSet<Vec<String>>> = Lazy::new(|| {
    crate::resources::entity_blacklist()
        .iter()
        .map(|s| entity_tokens(s))
        .filter(|v| !v.is_empty() && (v.len() > 1 || v[0].len() >= 3))
        .collect()
});
static ENTITY_MAX_LEN: Lazy<usize> =
    Lazy::new(|| ENTITY_NAMES.iter().map(Vec::len).max().unwrap_or(1));
// Order the common-word inventory by decreasing frequency for omission analysis.
static COMMON_WORDS: Lazy<Vec<(String, Option<f64>)>> = Lazy::new(|| {
    let mut entries: Vec<_> = crate::resources::common_words()
        .iter()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            Some((
                parts.next()?.to_lowercase(),
                parts.next().and_then(|v| v.parse::<f64>().ok()),
            ))
        })
        .collect();
    entries.sort_by(|a, b| {
        b.1.unwrap_or(f64::NEG_INFINITY)
            .total_cmp(&a.1.unwrap_or(f64::NEG_INFINITY))
    });
    entries
});
static LEXICAL_SPELLING: Lazy<crate::spelling::SpellingRules> =
    Lazy::new(|| crate::spelling::SpellingRules::from_json(&crate::resources::SPELLING_RULES));

fn entity_tokens(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Match complete token sequences rather than arbitrary substrings of words.
fn contains_entity(s: &str) -> bool {
    let tokens = entity_tokens(s);
    (1..=tokens.len().min(*ENTITY_MAX_LEN))
        .any(|n| tokens.windows(n).any(|w| ENTITY_NAMES.contains(w)))
}

/// Derive observed rare-word signals and a separate inventory of absent common words.
fn lexical_signals(original: &[&str], tokens: &[&str], stop: &BTreeSet<&str>) -> (Value, Value) {
    let mut counts = HashMap::<&str, usize>::new();
    let mut caps = HashMap::<&str, usize>::new();
    for t in tokens {
        *counts.entry(t).or_default() += 1;
    }
    for (t, normalized) in original.iter().zip(tokens) {
        if t.chars().next().is_some_and(char::is_uppercase) {
            *caps.entry(normalized).or_default() += 1;
        }
    }
    // Adapt the rarity threshold to corpus size while keeping it tightly bounded.
    let max_count = (tokens.len() / 10000).clamp(2, 5);
    let mut candidates = Vec::new();
    for (&word, &count) in &counts {
        if count > max_count
            || word.len() < 4
            || stop.contains(word)
            || !word.bytes().all(|b| b.is_ascii_alphabetic())
            || ROMAN_RE.is_match(word)
        {
            continue;
        }
        // Exclude likely duplicated-token and OCR-like artifacts.
        let repeated = word.len() >= 8
            && (3..=word.len() / 2).any(|n| {
                word.len() % n == 0
                    && word
                        .as_bytes()
                        .chunks(n)
                        .all(|part| part == &word.as_bytes()[..n])
            });
        let glued =
            word.len() >= 12 && word.chars().take_while(|c| !"aeiouy".contains(*c)).count() >= 5;
        let cap_ratio = *caps.get(word).unwrap_or(&0) as f64 / count as f64;
        if repeated || glued {
            continue;
        }
        // Match the Python reference's stable hash-based tie-breaking convention.
        let hash = md5::compute(word.as_bytes());
        candidates.push((
            word,
            count,
            cap_ratio,
            u32::from_be_bytes(hash.0[..4].try_into().unwrap()),
        ));
    }
    candidates.sort_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)).then(a.3.cmp(&b.3)));
    // Sample across initial letters to avoid concentrating candidates in one lexical bucket.
    let mut buckets = std::collections::BTreeMap::<u8, std::collections::VecDeque<_>>::new();
    for item in candidates {
        buckets
            .entry(item.0.as_bytes()[0])
            .or_default()
            .push_back(item);
    }
    let mut chosen = Vec::new();
    while chosen.len() < 40 && !buckets.is_empty() {
        for bucket in buckets.values_mut() {
            if chosen.len() == 40 {
                break;
            }
            if let Some(item) = bucket.pop_front() {
                chosen.push(item);
            }
        }
        buckets.retain(|_, v| !v.is_empty());
    }
    chosen.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.1.cmp(&b.1)).then(a.3.cmp(&b.3)));
    // Consolidate spelling variants into the US baseline without losing their counts.
    let mut normalized: Vec<(String, usize)> = Vec::new();
    for (word, count, _, _) in chosen
        .into_iter()
        .take(crate::resources::tunable_u64(&["lexical_signals", "rare_words_limit"], 100) as usize)
    {
        let word = crate::spelling::normalize_text_spelling(word, &LEXICAL_SPELLING);
        if let Some(item) = normalized.iter_mut().find(|v| v.0 == word) {
            item.1 += count;
        } else {
            normalized.push((word, count));
        }
    }
    let rare:Vec<Value>=normalized.into_iter().map(|(word,count)| json!({"word":word,"count":count,"rate_per_1000w":rate(count,tokens.len())})).collect();
    // Absent common words are soft avoidance evidence, not categorical prohibitions.
    let absent: Vec<Value> = COMMON_WORDS
        .iter()
        .filter(|(word, _)| {
            word.len() >= 3
                && !stop.contains(word.as_str())
                && !counts.contains_key(word.as_str())
                && word.bytes().all(|b| b.is_ascii_alphabetic())
        })
        .take(
            crate::resources::tunable_u64(&["lexical_avoidance", "rare_words_limit"], 100) as usize,
        )
        .map(|(word, freq)| {
            let mut v = json!({"word":word,"count":0,"rate_per_1000w":0.0});
            if let Some(f) = freq {
                v["zipf_frequency"] = json!(f);
            }
            v
        })
        .collect();
    (
        json!({"rare_words":rare,"rare_word_max_count":max_count,"rare_word_min_length":4}),
        json!(absent),
    )
}

static APPOSITIVE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r",\s+(?:a|an|the|which|who|that)\b").unwrap());
static ROMAN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^[ivxlcdm]+$").unwrap());

/// Sentence-length histogram bins (inclusive lower, optional upper).
pub const SENTENCE_BINS: [(usize, Option<usize>); 5] = [
    (0, Some(9)),
    (10, Some(17)),
    (18, Some(25)),
    (26, Some(40)),
    (41, None),
];
/// Paragraph-length histogram bins (sentences per paragraph).
pub const PARAGRAPH_BINS: [(usize, Option<usize>); 5] = [
    (1, Some(1)),
    (2, Some(3)),
    (4, Some(5)),
    (6, Some(8)),
    (9, None),
];

const SENTENCE_BIN_LABELS: [&str; 5] = ["<10", "10-17", "18-25", "26-40", ">40"];
const PARAGRAPH_BIN_LABELS: [&str; 5] = ["1", "2-3", "4-5", "6-8", ">8"];

fn stop_words() -> BTreeSet<&'static str> {
    [
        "the", "a", "an", "and", "or", "but", "if", "then", "to", "of", "in", "on", "for", "with",
        "as", "is", "are", "was", "were", "be", "been", "it", "that", "this", "these", "those",
        "i", "you", "he", "she", "they", "we", "me", "him", "her", "them", "my", "your", "our",
        "their", "at", "by",
    ]
    .into_iter()
    .collect()
}

/// Heuristic US vs Canadian/British spelling detection (shared with profiling).
pub fn detect_english_spelling_variant(text: &str) -> Value {
    const PAIRS: [(&str, &str); 16] = [
        ("color", "colour"),
        ("favor", "favour"),
        ("honor", "honour"),
        ("labor", "labour"),
        ("neighbor", "neighbour"),
        ("center", "centre"),
        ("theater", "theatre"),
        ("fiber", "fibre"),
        ("liter", "litre"),
        ("meter", "metre"),
        ("check", "cheque"),
        ("defense", "defence"),
        ("offense", "offence"),
        ("license", "licence"),
        ("practice", "practise"),
        ("program", "programme"),
    ];
    let lowered = text.to_lowercase();
    let tokens: Vec<&str> = text::words(&lowered);
    let mut us_hits = 0usize;
    let mut ca_hits = 0usize;
    let mut us_examples: Vec<String> = Vec::new();
    let mut ca_examples: Vec<String> = Vec::new();
    for (us, ca) in PAIRS {
        let u = tokens.iter().filter(|&t| *t == us).count();
        let c = tokens.iter().filter(|&t| *t == ca).count();
        if u > 0 {
            us_hits += u;
            if !us_examples.iter().any(|e| e == us) {
                us_examples.push(us.to_string());
            }
        }
        if c > 0 {
            ca_hits += c;
            if !ca_examples.iter().any(|e| e == ca) {
                ca_examples.push(ca.to_string());
            }
        }
    }
    let total = us_hits + ca_hits;
    if total < 3 {
        return json!({
            "language": "en",
            "variant": "unknown",
            "confidence": "low",
            "us_hits": us_hits,
            "canadian_hits": ca_hits,
            "examples": {"us": us_examples, "canadian": ca_examples},
            "note": "Insufficient evidence to determine spelling variant."
        });
    }
    let variant = if us_hits > ca_hits {
        "us"
    } else if ca_hits > us_hits {
        "canadian"
    } else {
        "unknown"
    };
    let confidence = if total >= 8 && (us_hits as i64 - ca_hits as i64).abs() >= 4 {
        "high"
    } else {
        "medium"
    };
    us_examples.truncate(5);
    ca_examples.truncate(5);
    json!({
        "language": "en",
        "variant": variant,
        "confidence": confidence,
        "us_hits": us_hits,
        "canadian_hits": ca_hits,
        "examples": {"us": us_examples, "canadian": ca_examples},
        "note": "Heuristic based on common US vs Canadian spellings."
    })
}
/// Classic stylometry function-word list (identical to the Python source).
pub const FUNCTION_WORDS: &[&str] = &[
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "if",
    "then",
    "because",
    "so",
    "while",
    "although",
    "though",
    "of",
    "in",
    "on",
    "for",
    "with",
    "as",
    "by",
    "from",
    "to",
    "into",
    "over",
    "under",
    "between",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "it",
    "this",
    "that",
    "these",
    "those",
    "i",
    "we",
    "you",
    "he",
    "she",
    "they",
    "me",
    "us",
    "him",
    "her",
    "them",
    "my",
    "our",
    "your",
    "their",
    "not",
    "no",
    "nor",
    "very",
    "also",
    "even",
    "only",
    "just",
    "rather",
    "however",
    "therefore",
];

pub const HEDGE_TERMS: &[&str] = &[
    "may", "might", "perhaps", "likely", "possibly", "seems", "appears", "suggests", "tends",
];
pub const BOOSTER_TERMS: &[&str] = &[
    "clearly",
    "obviously",
    "certainly",
    "undoubtedly",
    "indeed",
    "surely",
];
pub const DIRECTIVE_TERMS: &[&str] = &["must", "should", "need", "needs", "ought", "required"];
pub const FIRST_PERSON: &[&str] = &["i", "me", "my", "mine", "we", "us", "our", "ours"];
pub const SECOND_PERSON: &[&str] = &["you", "your", "yours"];
pub const THIRD_PERSON: &[&str] = &[
    "he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs",
];

pub const TRANSITION_TERMS: &[&str] = &[
    "however",
    "therefore",
    "moreover",
    "furthermore",
    "nevertheless",
    "nonetheless",
    "for example",
    "for instance",
    "in short",
    "in sum",
    "in practice",
    "in effect",
    "first",
    "second",
    "third",
    "finally",
    "overall",
];

pub const SPECULATIVE_TERMS: &[&str] = &[
    "may", "might", "perhaps", "possibly", "could", "seems", "appears", "suggests", "tends",
];
pub const PROBABILISTIC_TERMS: &[&str] = &[
    "likely", "unlikely", "probable", "probably", "odds", "chance",
];
pub const ASSERTIVE_TERMS: &[&str] = &["clearly", "certainly", "undoubtedly", "indeed", "surely"];

pub const SUBORDINATOR_TERMS: &[&str] = &[
    "because", "although", "though", "while", "if", "when", "since", "unless", "whereas", "after",
    "before", "once", "until",
];

pub const CLAIM_MARKERS: &[&str] = &[
    "we argue",
    "we contend",
    "we propose",
    "this suggests",
    "this shows",
    "this indicates",
    "therefore",
    "thus",
    "hence",
    "overall",
    "in sum",
];
pub const EVIDENCE_MARKERS: &[&str] = &[
    "for example",
    "for instance",
    "according to",
    "data show",
    "evidence",
    "study",
    "report",
    "survey",
    "as shown",
];
pub const COUNTERPOINT_MARKERS: &[&str] = &[
    "however",
    "yet",
    "but",
    "on the other hand",
    "nevertheless",
    "nonetheless",
];
pub const CONCESSION_MARKERS: &[&str] = &[
    "although",
    "though",
    "even though",
    "while",
    "granted",
    "admittedly",
];
pub const SYNTHESIS_MARKERS: &[&str] = &[
    "overall",
    "in sum",
    "in short",
    "on balance",
    "taken together",
    "in conclusion",
];

pub const INTENSIFIER_TERMS: &[&str] = &[
    "very",
    "really",
    "extremely",
    "highly",
    "incredibly",
    "quite",
    "so",
];
pub const EMOTIONAL_ADJECTIVE_TERMS: &[&str] = &[
    "happy",
    "sad",
    "angry",
    "afraid",
    "anxious",
    "excited",
    "terrible",
    "wonderful",
    "awful",
    "lovely",
];
pub const INFORMAL_SLANG_TERMS: &[&str] = &[
    "cool", "awesome", "yeah", "ok", "okay", "stuff", "gonna", "wanna", "kinda", "sorta",
];

/// Count tokens belonging to `terms` (both sides already lowercased).
pub fn count_terms(tokens: &[&str], terms: &[&str]) -> usize {
    if terms.is_empty() {
        return 0;
    }
    let set: BTreeSet<&str> = terms.iter().copied().collect();
    tokens.iter().filter(|t| set.contains(*t)).count()
}

/// True when a lowercased sentence contains any marker substring.
fn sentence_has_marker(sentence: &str, markers: &[&str]) -> bool {
    markers.iter().any(|m| sentence.contains(m))
}

/// Rate helper matching Python's `approx_rate_per_1000_words`.
fn rate(count: usize, total_words: usize) -> f64 {
    text::rate_per_1000w(count, total_words)
}

/// Truncate a distribution of (phrase, count) pairs to a maximum length.
fn top_pairs(counts: &HashMap<String, usize>, limit: usize) -> Vec<(String, usize)> {
    let mut rows: Vec<(String, usize)> = counts
        .iter()
        .filter(|(phrase, c)| **c > 0 && !contains_entity(phrase))
        .map(|(k, c)| (k.clone(), *c))
        .collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    rows.truncate(limit);
    rows
}

/// Emit `[{phrase, count}, ...]` for the top rows.
fn pairs_json(rows: &[(String, usize)]) -> Value {
    Value::Array(
        rows.iter()
            .map(|(p, c)| json!({"phrase": p, "count": c}))
            .collect(),
    )
}

/// Count occurrences of each key inside `text` (used for punctuation counts).
fn punctuation_counts(text: &str) -> Vec<(&'static str, usize)> {
    vec![
        ("commas", text.matches(',').count()),
        ("semicolons", text.matches(';').count()),
        ("colons", text.matches(':').count()),
        ("exclamations", text.matches('!').count()),
        ("questions", text.matches('?').count()),
        ("parentheses_open", text.matches('(').count()),
        ("parentheses_close", text.matches(')').count()),
        ("em_dashes", text.matches('\u{2014}').count()),
        ("en_dashes", text.matches('\u{2013}').count()),
        ("hyphen_dashes", text.matches(" - ").count()),
        ("ellipses_unicode", text.matches('\u{2026}').count()),
        ("ellipses_three_dots", text.matches("...").count()),
        ("quotes_double", text.matches('"').count()),
        ("quotes_single", text.matches('\'').count()),
    ]
}

/// Build per-1000-word rates from a `(name, count)` list.
fn punctuation_rates(counts: &[(&'static str, usize)], total_words: usize) -> Value {
    let mut map = Map::new();
    for (name, count) in counts {
        map.insert((*name).to_string(), json!(rate(*count, total_words)));
    }
    Value::Object(map)
}

/// Compute the interpretable measurement bundle for a single text.
///
/// This is the apply-side profile (`compute_measurements` in
/// `apply_fingerprint.py`): the shape is stable because the LLM prompt and the
/// style-compliance scorer both consume it.
pub fn compute_measurements(text: &str) -> Value {
    let original_tokens = text::words(text);
    // Borrow from one lowercase copy: a string per word would take several times the
    // size of the corpus. ASCII case changes no byte positions, so the words are the same.
    let lowercase = text.to_ascii_lowercase();
    let tokens = text::words(&lowercase);
    let total_words = tokens.len();
    let sentences = text::split_sentences(text);
    let sent_lens: Vec<usize> = sentences.iter().map(|s| text::word_count(s)).collect();
    let sent_hist = text::histogram(&sent_lens, &SENTENCE_BINS);

    let paragraphs = text::split_paragraphs(text);
    let para_lens: Vec<usize> = paragraphs
        .iter()
        .map(|p| text::split_sentences(p).len())
        .collect();
    let para_hist = text::histogram(&para_lens, &PARAGRAPH_BINS);
    let one_sentence = para_lens.iter().filter(|n| **n == 1).count();
    let one_sentence_rate = if para_lens.is_empty() {
        0.0
    } else {
        one_sentence as f64 / para_lens.len() as f64
    };

    let punct_counts = punctuation_counts(text);
    let punct_total: std::collections::HashMap<&str, usize> =
        punct_counts.iter().copied().collect();
    let commas = *punct_total.get("commas").unwrap_or(&0);

    let contraction_count = text::contraction_hits(text);
    let contraction_rate = if total_words == 0 {
        0.0
    } else {
        contraction_count as f64 / total_words as f64
    };
    let lowered = text.to_lowercase();
    let and_total = lowered.matches(" and ").count();
    let comma_and = lowered.matches(", and ").count();
    let oxford_signal = if and_total == 0 {
        0.0
    } else {
        comma_and as f64 / and_total as f64
    };

    // Function-word profile (classic stylometry).
    let mut fw_counts: HashMap<&str, usize> = HashMap::new();
    for fw in FUNCTION_WORDS {
        fw_counts.insert(*fw, 0);
    }
    for token in &tokens {
        if let Some(slot) = fw_counts.get_mut(token) {
            *slot += 1;
        }
    }
    let mut fw_rates = Map::new();
    for fw in FUNCTION_WORDS {
        let count = *fw_counts.get(*fw).unwrap_or(&0);
        fw_rates.insert((*fw).to_string(), json!(rate(count, total_words)));
    }
    let mut fw_rows: Vec<(String, usize)> = FUNCTION_WORDS
        .iter()
        .map(|fw| ((*fw).to_string(), *fw_counts.get(*fw).unwrap_or(&0)))
        .collect();
    fw_rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    fw_rows.truncate(20);
    let fw_top: Vec<Value> = fw_rows
        .iter()
        .map(|(w, c)| json!({"word": w, "count": c}))
        .collect();

    // Stance signals (hedging / boosting / person).
    let hedge_hits = count_terms(&tokens, HEDGE_TERMS);
    let booster_hits = count_terms(&tokens, BOOSTER_TERMS);
    let directive_hits = count_terms(&tokens, DIRECTIVE_TERMS);
    let first_hits = count_terms(&tokens, FIRST_PERSON);
    let second_hits = count_terms(&tokens, SECOND_PERSON);
    let third_hits = count_terms(&tokens, THIRD_PERSON);
    // Sentence openers and discourse-marker positions.
    let stop = stop_words();
    let (lexical, absent_words) = lexical_signals(&original_tokens, &tokens, &stop);
    let mut sent_openers: HashMap<String, usize> = HashMap::new();
    let mut transition_hits: HashMap<String, usize> = HashMap::new();
    let mut transition_start_hits = 0usize;
    let mut transition_mid_hits = 0usize;
    let transition_set: BTreeSet<&str> = TRANSITION_TERMS.iter().copied().collect();
    for sentence in &sentences {
        let ws = text::lowered_words(sentence);
        if ws.len() >= 2 {
            let opener = if ws.len() >= 3 {
                ws[..3].join(" ")
            } else {
                ws[..2].join(" ")
            };
            let stop_hits = opener
                .split_whitespace()
                .filter(|x| stop.contains(*x))
                .count();
            if stop_hits <= 1 {
                *sent_openers.entry(opener).or_insert(0) += 1;
            }
        }
        if ws.is_empty() {
            continue;
        }
        let start_two = ws[..ws.len().min(2)].join(" ");
        let start_three = if ws.len() >= 3 {
            ws[..3].join(" ")
        } else {
            String::new()
        };
        for candidate in [start_three.as_str(), start_two.as_str(), ws[0].as_str()] {
            if !candidate.is_empty() && transition_set.contains(candidate) {
                *transition_hits.entry(candidate.to_string()).or_insert(0) += 1;
                break;
            }
        }
        let start_candidate = if ws.len() >= 3 {
            ws[..3].join(" ")
        } else if ws.len() >= 2 {
            ws[..2].join(" ")
        } else {
            ws[0].clone()
        };
        if transition_set.contains(start_candidate.as_str()) {
            transition_start_hits += 1;
        } else {
            let rest = ws[1..].join(" ");
            if TRANSITION_TERMS.iter().any(|t| rest.contains(t)) {
                transition_mid_hits += 1;
            }
        }
    }

    // Rhetorical moves.
    let lowered_sentences: Vec<String> = sentences.iter().map(|s| s.to_lowercase()).collect();
    let claim_hits = lowered_sentences
        .iter()
        .filter(|s| sentence_has_marker(s, CLAIM_MARKERS))
        .count();
    let evidence_hits = lowered_sentences
        .iter()
        .filter(|s| sentence_has_marker(s, EVIDENCE_MARKERS))
        .count();
    let counter_hits = lowered_sentences
        .iter()
        .filter(|s| sentence_has_marker(s, COUNTERPOINT_MARKERS))
        .count();
    let concession_hits = lowered_sentences
        .iter()
        .filter(|s| sentence_has_marker(s, CONCESSION_MARKERS))
        .count();
    let synthesis_hits = lowered_sentences
        .iter()
        .filter(|s| sentence_has_marker(s, SYNTHESIS_MARKERS))
        .count();

    // Paragraph cadence.
    let mut opening_lens: Vec<usize> = Vec::new();
    let mut closing_lens: Vec<usize> = Vec::new();
    for paragraph in &paragraphs {
        let sents = text::split_sentences(paragraph);
        if sents.is_empty() {
            continue;
        }
        opening_lens.push(text::word_count(&sents[0]));
        closing_lens.push(text::word_count(sents.last().unwrap()));
    }

    // Epistemic and syntax texture.
    let speculative_hits = count_terms(&tokens, SPECULATIVE_TERMS);
    let probabilistic_hits = count_terms(&tokens, PROBABILISTIC_TERMS);
    let assertive_hits = count_terms(&tokens, ASSERTIVE_TERMS);
    let subordinator_hits = count_terms(&tokens, SUBORDINATOR_TERMS);
    let parenthetical_hits = text.matches('(').count() + text.matches(')').count();
    let appositive_hits = APPOSITIVE_RE.find_iter(&lowered).count();

    // Lexical avoidance categories.
    let mut avoidance_rates = Map::new();
    for (name, terms) in [
        ("intensifiers", INTENSIFIER_TERMS),
        ("emotional_adjectives", EMOTIONAL_ADJECTIVE_TERMS),
        ("informal_slang", INFORMAL_SLANG_TERMS),
    ] {
        let hits = count_terms(&tokens, terms);
        avoidance_rates.insert(name.to_string(), json!(rate(hits, total_words)));
    }

    // Self-echo repetition (bigram/trigram recurrence).
    let ngram_stop: BTreeSet<&str> = [
        "the", "a", "an", "and", "or", "but", "if", "then", "to", "of", "in", "on", "for", "with",
        "as",
    ]
    .into_iter()
    .collect();
    let bigram_repeat = repeat_rate(&tokens, 2, &ngram_stop, 3);
    let trigram_repeat = repeat_rate(&tokens, 3, &ngram_stop, 3);

    json!({
           "totals": {
               "total_words_est": total_words,
               "total_sentences_est": sentences.len(),
               "total_paragraphs_est": paragraphs.len()
           },
           "sentence": {
               "length_words": {
                   "histogram_bins": SENTENCE_BIN_LABELS,
                   "histogram_p": sent_hist
               }
           },
           "paragraph": {
               "length_sentences_histogram_bins": PARAGRAPH_BIN_LABELS,
               "length_sentences_histogram_p": para_hist,
               "one_sentence_paragraph_rate": one_sentence_rate
           },
           "punctuation": {
               "counts": Value::Object(
                   punct_counts
                       .iter()
                       .map(|(k, v)| ((*k).to_string(), json!(v)))
                       .collect()
               ),
               "rates_per_1000w": punctuation_rates(&punct_counts, total_words)
           },
           "orthography_signals": {
               "contractions_rate": contraction_rate,
               "oxford_comma_signal": oxford_signal,
               "spelling_variant": detect_english_spelling_variant(text)
           },
           "function_words": {
               "rates_per_1000w": fw_rates,
               "top": fw_top
           },
           "stance_signals": {
               "hedge_rate": rate(hedge_hits, total_words),
               "booster_rate": rate(booster_hits, total_words),
               "directive_rate": rate(directive_hits, total_words),
               "first_person_rate": rate(first_hits, total_words),
               "second_person_rate": rate(second_hits, total_words),
               "third_person_rate": rate(third_hits, total_words)
           },
           "templates_signals": {
               "sentence_openers_top": pairs_json(&top_pairs(&sent_openers, 20)),
               "transition_openers_top": pairs_json(&top_pairs(&transition_hits, 15)),
               "transition_marker_positions": {
                   "start_rate_per_1000w": rate(transition_start_hits, total_words),
                   "mid_rate_per_1000w": rate(transition_mid_hits, total_words)
               }
           },
           "rhetoric_moves": {
               "claim_rate": rate(claim_hits, total_words),
               "evidence_rate": rate(evidence_hits, total_words),
               "counterpoint_rate": rate(counter_hits, total_words),
               "concession_rate": rate(concession_hits, total_words),
               "synthesis_rate": rate(synthesis_hits, total_words),
               "claim_evidence_ratio": claim_hits as f64 / (evidence_hits.max(1)) as f64
           },
           "paragraph_cadence": {
               "opening_sentence_length_mean": text::safe_mean(&opening_lens),
               "opening_sentence_length_stdev": text::safe_stdev(&opening_lens),
               "closing_sentence_length_mean": text::safe_mean(&closing_lens),
               "closing_sentence_length_stdev": text::safe_stdev(&closing_lens)
           },
           "epistemic_profile": {
               "speculative_rate": rate(speculative_hits, total_words),
               "probabilistic_rate": rate(probabilistic_hits, total_words),
               "assertive_rate": rate(assertive_hits, total_words),
               "directive_rate": rate(directive_hits, total_words)
           },
           "syntax_texture": {
               "subordinate_clause_rate": rate(subordinator_hits, total_words),
               "parenthetical_rate": rate(parenthetical_hits, total_words),
               "appositive_rate": rate(appositive_hits, total_words)
           },
    "lexical_signals": lexical,
    "lexical_avoidance": {
    "category_rates_per_1000w": avoidance_rates,
    "rare_words": absent_words
           },
           "repetition": {
               "bigram_repeat_rate": bigram_repeat,
               "trigram_repeat_rate": trigram_repeat,
               "min_repeat_count": 3
           },
           "comma_density_per_100w": if total_words == 0 {
               0.0
           } else {
               (commas as f64 / total_words as f64) * 100.0
           }
       })
}
/// Fraction of eligible n-gram occurrences that recur at least `min_count`
/// times. Borrow token windows directly, avoiding an allocation per n-gram.
fn repeat_rate(tokens: &[&str], n: usize, stop: &BTreeSet<&str>, min_count: usize) -> f64 {
    if n == 0 || tokens.len() < n {
        return 0.0;
    }
    let mut counts: HashMap<&[&str], usize> = HashMap::new();
    let mut total = 0usize;
    for chunk in tokens.windows(n) {
        let stop_hits = chunk.iter().filter(|t| stop.contains(*t)).count();
        if stop_hits >= n.saturating_sub(1) {
            continue;
        }
        *counts.entry(chunk).or_insert(0) += 1;
        total += 1;
    }
    if total == 0 {
        return 0.0;
    }
    let repeated: usize = counts.values().filter(|c| **c >= min_count).sum();
    repeated as f64 / total as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_counts_occurrences_not_unique_phrases() {
        let tokens = text::words("red blue red blue red blue");
        let stop = BTreeSet::new();
        assert_eq!(repeat_rate(&tokens, 2, &stop, 3), 3.0 / 5.0);
        assert_eq!(repeat_rate(&tokens, 3, &stop, 3), 0.0);
        assert_eq!(repeat_rate(&tokens, 0, &stop, 3), 0.0);
        assert_eq!(repeat_rate(&[], 2, &stop, 3), 0.0);
        let stop = BTreeSet::from(["red"]);
        assert_eq!(repeat_rate(&tokens, 2, &stop, 3), 0.0);
    }

    #[test]
    fn measurements_are_deterministic() {
        let input = "We review small tools. However, they need tests.\n\nClear results matter.";
        let first = compute_measurements(input);
        assert_eq!(first, compute_measurements(input));
        assert_eq!(first["totals"]["total_sentences_est"], 3);
        assert_eq!(first["totals"]["total_paragraphs_est"], 2);
    }
}

#[cfg(test)]
mod lexical_regression {
    use super::*;
    #[test]
    fn filters_named_entities_and_roman_numerals() {
        assert!(contains_entity("New York"));
        assert!(!contains_entity("quizzical"));
        let result =
            compute_measurements("A quizzical observer noticed xxiii and chairmanchairman.");
        let words = result["lexical_signals"]["rare_words"].as_array().unwrap();
        assert!(words.iter().any(|v| v["word"] == "quizzical"));
        assert!(!words
            .iter()
            .any(|v| v["word"] == "xxiii" || v["word"] == "chairmanchairman"));
    }
}
