//! Model-free checks of a rewrite against its source.
//!
//! Counterpart of `rewrite_checks.py`; change both together. The checks line up
//! the sentences of both texts and report where a number, a name, a negation, a
//! certainty or a scope differs, which sentences were dropped or added, and which
//! banned words are left. They only report: a flag means "compare these two
//! sentences", not "this is wrong", and no flag is no proof of sameness.

use crate::{resources, text};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

type Words = BTreeSet<String>;

#[derive(Deserialize)]
struct HabitLimits {
    min_words: usize,
    min_count: f64,
    share_left: f64,
    vocabulary_width_lost: f64,
    sentence_variety_left: f64,
}

#[derive(Deserialize)]
struct Lists {
    english_words: HashSet<String>,
    english_share: f64,
    ignored_words: HashSet<String>,
    foreign_share: f64,
    suffixes: Vec<String>,
    numbers: HashMap<String, String>,
    negation: HashSet<String>,
    negation_like: HashSet<String>,
    negation_prefixes: Vec<String>,
    certainty: HashSet<String>,
    certainty_like: HashSet<String>,
    ability_verbs: HashSet<String>,
    scope_strict: HashSet<String>,
    scope: Scope,
    habits: HabitLimits,
}

#[derive(Deserialize)]
struct Scope {
    all: HashSet<String>,
    only: HashSet<String>,
    some: HashSet<String>,
}

static LISTS: Lazy<Lists> = Lazy::new(|| {
    serde_json::from_str(resources::REWRITE_CHECKS_JSON).expect("embedded config.rewrite_checks.json is valid")
});

/// Kinds of change, most serious first.
const KINDS: [&str; 7] = ["number", "name", "negation", "certainty", "scope", "dropped", "added"];
const MIN_CONTENT_WORDS: usize = 3;

fn pattern(source: &str) -> Regex {
    Regex::new(source).expect("valid pattern")
}

static TOKEN_RE: Lazy<Regex> =
    Lazy::new(|| pattern(r"\d+(?:[.,]\d+)*[^\W\d_]*|[^\W\d_][^\W_]*(?:['-][^\W_]+)*"));
static NUMBER_RE: Lazy<Regex> = Lazy::new(|| pattern(r"^\d+(?:[.,]\d+)*"));
static PLACEHOLDER_RE: Lazy<Regex> = Lazy::new(|| pattern(r"\[\[[A-Z][A-Z0-9_]*_\d+\]\]"));
static LINK_RE: Lazy<Regex> = Lazy::new(|| pattern(r"!?\[([^\]]*)\]\([^)]*\)"));
static URL_RE: Lazy<Regex> = Lazy::new(|| pattern(r"https?://\S+"));
static LIST_MARK_RE: Lazy<Regex> = Lazy::new(|| pattern(r"^\s*(?:[-*+]|\d+[.)])\s+"));
static LETTERS_RE: Lazy<Regex> = Lazy::new(|| pattern(r"[^\W\d_]{2}"));
static BLANK_LINES_RE: Lazy<Regex> = Lazy::new(|| pattern(r"\n[^\S\n]*\n\s*"));

/// Check at startup that the embedded word lists are complete.
pub fn check_resources() -> Result<(), String> {
    serde_json::from_str::<Lists>(resources::REWRITE_CHECKS_JSON)
        .map(|_| ())
        .map_err(|e| format!("embedded config.rewrite_checks.json is invalid: {e}"))
}

fn straight(text: &str) -> String {
    text.chars().map(straight_char).collect()
}

fn straight_char(ch: char) -> char {
    match ch {
        '\u{2018}' | '\u{2019}' => '\'',
        '\u{201c}' | '\u{201d}' => '"',
        other => other,
    }
}

/// One sentence, or several taken together, with everything that is compared.
#[derive(Default, Clone)]
struct Sentence {
    text: String,
    content: Words,
    digits: Words,
    number_words: Words,
    words: Words,
    names: Words,
    negated: Words,
    negation_like: Words,
    certainty: Words,
}

impl Sentence {
    fn new(text: String, english: bool) -> Self {
        let tokens: Vec<(&str, usize, usize)> =
            TOKEN_RE.find_iter(&text).map(|found| (found.as_str(), found.start(), found.end())).collect();
        let lowered: Vec<String> = tokens.iter().map(|(token, _, _)| token.to_lowercase()).collect();
        let lists = &*LISTS;
        let mut found = Sentence::default();
        for word in &lowered {
            let first = word.chars().next().unwrap_or(' ');
            if word.chars().count() > 2 && first.is_alphabetic() && !lists.ignored_words.contains(word) {
                found.content.insert(stem(word).to_string());
            }
            if let Some(number) = NUMBER_RE.find(word) {
                found.digits.insert(number.as_str().replace(',', ""));
            } else if english {
                found.number_words.extend(number_words(word));
            }
        }
        // A capital letter after a small letter and a space or comma marks a name.
        for pair in tokens.windows(2).filter(|_| english) {
            let ((before, _, end), (token, start, _)) = (pair[0], pair[1]);
            if capital(token)
                && token.chars().count() > 1
                && !token.starts_with("I'")
                && before.chars().next_back().is_some_and(char::is_lowercase)
                && matches!(&text[end..start], " " | ", ")
            {
                found.names.insert(without_possessive(token).to_string());
            }
        }
        // So does one at the start of a sentence, when a name follows it.
        if tokens.len() > 1
            && capital(tokens[0].0)
            && !lists.ignored_words.contains(&lowered[0])
            && found.names.contains(without_possessive(tokens[1].0))
        {
            found.names.insert(without_possessive(tokens[0].0).to_string());
        }
        found.words = lowered.iter().cloned().collect();
        for (index, word) in lowered.iter().enumerate() {
            let after = lowered.get(index + 1).map_or("", String::as_str);
            // "not only" negates nothing, and "each other" does not mean every one.
            if word == "each" && after == "other" {
                found.words.remove(word);
            }
            if (lists.negation.contains(word) && !(word == "not" && matches!(after, "only" | "just" | "merely")))
                || word.ends_with("n't")
            {
                found.negated.insert(word.clone());
            }
            // "could see" and "could not" are about ability, and "May 2020" is a month.
            let month = after == "of" || NUMBER_RE.is_match(after);
            if lists.certainty.contains(word)
                && !(word == "could" && lists.ability_verbs.contains(after))
                && !(word == "may" && month)
            {
                found.certainty.insert(word.clone());
            }
        }
        found.negation_like = common(&found.words, &lists.negation_like);
        found.text = text;
        found
    }

    fn joined<'a>(sentences: impl Iterator<Item = &'a Sentence>) -> Self {
        let mut all = Sentence::default();
        for sentence in sentences {
            if !all.text.is_empty() {
                all.text.push(' ');
            }
            all.text.push_str(&sentence.text);
            for (into, from) in [
                (&mut all.content, &sentence.content),
                (&mut all.digits, &sentence.digits),
                (&mut all.number_words, &sentence.number_words),
                (&mut all.words, &sentence.words),
                (&mut all.names, &sentence.names),
                (&mut all.negated, &sentence.negated),
                (&mut all.negation_like, &sentence.negation_like),
                (&mut all.certainty, &sentence.certainty),
            ] {
                into.extend(from.iter().cloned());
            }
        }
        all
    }

    fn mentions(&self, name: &str) -> bool {
        self.names.contains(name) || TOKEN_RE.find_iter(&self.text).any(|token| without_possessive(token.as_str()) == name)
    }

    fn numbers(&self) -> Words {
        &self.digits | &self.number_words
    }
}

fn capital(token: &str) -> bool {
    token.chars().next().is_some_and(char::is_uppercase)
}

fn common(words: &Words, list: &HashSet<String>) -> Words {
    words.iter().filter(|word| list.contains(*word)).cloned().collect()
}

fn stem(word: &str) -> &str {
    LISTS
        .suffixes
        .iter()
        .filter_map(|suffix| word.strip_suffix(suffix.as_str()))
        .find(|rest| rest.chars().count() >= 3)
        .unwrap_or(word)
}

fn without_possessive(word: &str) -> &str {
    word.strip_suffix("'s").unwrap_or(word)
}

fn number_words(word: &str) -> Vec<String> {
    let parts: Vec<Option<&String>> = word.split('-').map(|part| LISTS.numbers.get(part)).collect();
    if let [Some(tens), Some(ones)] = parts[..] {
        if tens.len() == 2 && tens.ends_with('0') && ones.len() == 1 {
            return vec![format!("{}{ones}", &tens[..1])];
        }
    }
    parts.into_iter().flatten().cloned().collect()
}

/// Split Markdown prose into sentences, without headings, tables, links and placeholders.
fn sentences(input: &str) -> Vec<String> {
    // A backslash at the end of a line is a line break in Markdown.
    let input = straight(input).replace("\\\n", "\n");
    let input = PLACEHOLDER_RE.replace_all(&input, "");
    let input = LINK_RE.replace_all(&input, "$1");
    let input = URL_RE.replace_all(&input, "");
    let mut found = Vec::new();
    for paragraph in text::split_paragraphs(&input) {
        let mut blocks: Vec<Vec<&str>> = vec![Vec::new()];
        for line in paragraph.lines().filter(|line| !line.trim_start().starts_with(['#', '|'])) {
            let mark = LIST_MARK_RE.find(line).map_or(0, |mark| mark.end());
            if mark > 0 {
                blocks.push(Vec::new());
            }
            blocks.last_mut().expect("never empty").push(&line[mark..]);
        }
        for lines in blocks {
            found.extend(text::split_sentences(&lines.join(" ")).into_iter().filter(|s| LETTERS_RE.is_match(s)));
        }
    }
    found
}

fn is_english(input: &str) -> bool {
    let (mut total, mut known) = (0usize, 0usize);
    for token in TOKEN_RE.find_iter(input) {
        total += 1;
        known += usize::from(LISTS.english_words.contains(&token.as_str().to_lowercase()));
    }
    known as f64 >= LISTS.english_share * total.max(1) as f64
}

/// How many sentences may correspond to how many, and what each choice costs.
const MOVES: [(usize, usize, f64); 8] =
    [(1, 1, 0.0), (1, 2, 0.08), (2, 1, 0.08), (2, 2, 0.16), (1, 3, 0.16), (3, 1, 0.16), (1, 0, 0.62), (0, 1, 0.62)];
const BAND: usize = 25;

type Group = (Vec<usize>, Vec<usize>);

/// Collect the content words of one, two and three sentences in a row.
fn runs(sentences: &[Sentence]) -> Vec<Vec<HashSet<&str>>> {
    (1..=3)
        .map(|size| {
            sentences
                .windows(size)
                .map(|window| window.iter().flat_map(|s| s.content.iter().map(String::as_str)).collect())
                .collect()
        })
        .collect()
}

/// Line up two lists of sentences by the words they share, keeping their order.
#[allow(clippy::needless_range_loop)] // i and j are places in both texts, not only indexes.
fn align(source: &[Sentence], rewrite: &[Sentence]) -> Vec<Group> {
    let (n, m) = (source.len(), rewrite.len());
    let (a_words, b_words) = (runs(source), runs(rewrite));
    let mut cost: HashMap<(usize, usize), f64> = HashMap::from([((0, 0), 0.0)]);
    let mut came: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let band = BAND + n.abs_diff(m);
    for i in 0..=n {
        let centre = i * m / n.max(1);
        for j in centre.saturating_sub(band)..=m.min(centre + band) {
            let Some(&so_far) = cost.get(&(i, j)) else { continue };
            for (x, y, penalty) in MOVES {
                if i + x > n || j + y > m {
                    continue;
                }
                let mut distance = 0.0;
                if x > 0 && y > 0 {
                    let (a, b) = (&a_words[x - 1][i], &b_words[y - 1][j]);
                    if !a.is_empty() || !b.is_empty() {
                        let shared = a.intersection(b).count() as f64;
                        distance = (1.0 - 2.0 * shared / (a.len() + b.len()) as f64) * x.max(y) as f64;
                    }
                }
                let total = so_far + distance + penalty;
                let to = (i + x, j + y);
                if total < cost.get(&to).copied().unwrap_or(f64::INFINITY) - 1e-9 {
                    cost.insert(to, total);
                    came.insert(to, (i, j));
                }
            }
        }
    }
    let mut groups = Vec::new();
    let mut at = (n, m);
    while at != (0, 0) {
        let before = came[&at];
        groups.push(((before.0..at.0).collect(), (before.1..at.1).collect()));
        at = before;
    }
    groups.reverse();
    groups
}

fn foreign(content: &Words, other: &Words) -> bool {
    content.len() >= MIN_CONTENT_WORDS
        && content.intersection(other).count() as f64 <= LISTS.foreign_share * content.len() as f64
}

/// Take a sentence out of its group when the other side says nothing of the kind.
fn separate(groups: Vec<Group>, source: &[Sentence], rewrite: &[Sentence]) -> Vec<Group> {
    let mut found = Vec::new();
    for (left, right) in groups {
        if left.is_empty() || right.is_empty() || left.len() + right.len() == 2 {
            found.push((left, right));
            continue;
        }
        let content = |texts: &[Sentence], side: &[usize]| -> Words {
            side.iter().flat_map(|i| texts[*i].content.iter().cloned()).collect()
        };
        let (a, b) = (content(source, &left), content(rewrite, &right));
        let apart = |texts: &[Sentence], side: &[usize], other: &Words| -> Vec<usize> {
            side.iter().copied().filter(|i| side.len() > 1 && foreign(&texts[*i].content, other)).collect()
        };
        let (mut lost, mut new) = (apart(source, &left, &b), apart(rewrite, &right, &a));
        if lost.len() == left.len() || new.len() == right.len() {
            (lost, new) = (Vec::new(), Vec::new());
        }
        let rest = |side: Vec<usize>, out: &[usize]| side.into_iter().filter(|i| !out.contains(i)).collect();
        found.push((rest(left, &lost), rest(right, &new)));
        found.extend(lost.into_iter().map(|i| (vec![i], Vec::new())));
        found.extend(new.into_iter().map(|j| (Vec::new(), vec![j])));
    }
    found
}

fn list(values: &Words) -> String {
    values.iter().map(String::as_str).collect::<Vec<_>>().join(", ")
}

fn lost_and_new(lost: &Words, new: &Words) -> String {
    [("lost", lost), ("new", new)]
        .iter()
        .filter(|(_, values)| !values.is_empty())
        .map(|(label, values)| format!("{label}: {}", list(values)))
        .collect::<Vec<_>>()
        .join("; ")
}

fn negation_change(a: &Sentence, b: &Sentence) -> Option<String> {
    let softened = |one: &Sentence, other: &Sentence| {
        // "not possible" and "impossible" say the same.
        !other.negated.is_empty()
            || !other.negation_like.is_empty()
            || other.words.iter().any(|word| {
                LISTS.negation_prefixes.iter().any(|prefix| {
                    word.strip_prefix(prefix.as_str())
                        .is_some_and(|rest| rest.chars().count() > 2 && one.content.contains(stem(rest)))
                })
            })
    };
    if !a.negated.is_empty() && !softened(a, b) {
        return Some(format!("lost: {}", list(&a.negated)));
    }
    (!b.negated.is_empty() && !softened(b, a)).then(|| format!("new: {}", list(&b.negated)))
}

/// Report words of one kind that only one side has, unless the other side has a near equivalent.
fn presence_change(a: &Words, b: &Words, a_like: &Words, b_like: &Words) -> Option<String> {
    if !a.is_empty() && b_like.is_empty() {
        return Some(format!("lost: {}", list(a)));
    }
    (!b.is_empty() && a_like.is_empty()).then(|| format!("new: {}", list(b)))
}

fn certainty_change(a: &Sentence, b: &Sentence) -> Option<String> {
    let like = |side: &Sentence| &side.certainty | &common(&side.words, &LISTS.certainty_like);
    presence_change(&a.certainty, &b.certainty, &like(a), &like(b))
}

fn scope_change(a: &Sentence, b: &Sentence) -> Option<String> {
    let changes: Vec<String> = [&LISTS.scope.all, &LISTS.scope.only, &LISTS.scope.some]
        .into_iter()
        .filter_map(|words| {
            let (in_a, in_b) = (common(&a.words, words), common(&b.words, words));
            let strict = |found: &Words| common(found, &LISTS.scope_strict);
            presence_change(&strict(&in_a), &strict(&in_b), &in_a, &in_b)
        })
        .collect();
    (!changes.is_empty()).then(|| changes.join("; "))
}

fn known(name: &str, words: &Words) -> bool {
    let name = name.to_lowercase();
    words.contains(&name) || words.contains(&format!("{name}'s"))
}

/// List the sentences whose meaning may have changed in a rewrite.
pub fn meaning_changes(source: &str, rewrite: &str) -> Vec<Value> {
    let english = is_english(source);
    let read = |input: &str| -> Vec<Sentence> {
        sentences(input).into_iter().map(|sentence| Sentence::new(sentence, english)).collect()
    };
    let (before, after) = (read(source), read(rewrite));
    let all_words = |side: &[Sentence]| -> Words { side.iter().flat_map(|s| s.words.iter().cloned()).collect() };
    let (words_before, words_after) = (all_words(&before), all_words(&after));
    // A word that also occurs in small letters is not a name.
    let mut small: HashSet<&str> = HashSet::new();
    for sentence in before.iter().chain(&after) {
        small.extend(
            TOKEN_RE.find_iter(&sentence.text).map(|t| t.as_str()).filter(|t| t.chars().next().is_some_and(char::is_lowercase)),
        );
    }
    let names: Words = before
        .iter()
        .chain(&after)
        .flat_map(|sentence| sentence.names.iter())
        .filter(|name| !small.contains(name.to_lowercase().as_str()))
        .cloned()
        .collect();
    let mut reported_names = Words::new();
    let mut found = Vec::new();
    for (left, right) in separate(align(&before, &after), &before, &after) {
        let a = Sentence::joined(left.iter().map(|i| &before[*i]));
        let b = Sentence::joined(right.iter().map(|j| &after[*j]));
        let mut report = |kind: &str, detail: String| {
            found.push(json!({"kind": kind, "detail": detail, "source": a.text, "rewrite": b.text}));
        };
        if left.is_empty() || right.is_empty() {
            let (kind, side) = if right.is_empty() { ("dropped", &a) } else { ("added", &b) };
            if side.content.len() >= MIN_CONTENT_WORDS {
                report(kind, String::new());
            }
            continue;
        }
        let (known_a, known_b) = (a.numbers(), b.numbers());
        let (lost, new) = (&known_a - &known_b, &known_b - &known_a);
        // Written-out numbers come and go in idioms; report them only when one replaces another.
        if !lost.is_disjoint(&a.digits) || !new.is_disjoint(&b.digits) || (!lost.is_empty() && !new.is_empty()) {
            report("number", lost_and_new(&lost, &new));
        }
        if !english {
            continue;
        }
        let mentioned = |side: &Sentence| -> Words { names.iter().filter(|name| side.mentions(name)).cloned().collect() };
        let (in_a, in_b) = (mentioned(&a), mentioned(&b));
        let (only_a, only_b) = (&in_a - &in_b, &in_b - &in_a);
        let unknown = |only: &Words, other: &Words, words: &Words| -> Words {
            only.iter().filter(|name| !other.is_empty() || !known(name, words)).cloned().collect()
        };
        let (lost, new) = (unknown(&only_a, &only_b, &words_after), unknown(&only_b, &only_a, &words_before));
        let either = &lost | &new;
        if !either.is_subset(&reported_names) {
            let shared = &words_after & &words_before;
            reported_names.extend(either.into_iter().filter(|name| !known(name, &shared)));
            report("name", lost_and_new(&lost, &new));
        }
        for (kind, change) in
            [("negation", negation_change(&a, &b)), ("certainty", certainty_change(&a, &b)), ("scope", scope_change(&a, &b))]
        {
            if let Some(detail) = change {
                report(kind, detail);
            }
        }
    }
    found
}

/// Give a retry the sentences whose meaning may have changed, most serious kinds first.
pub fn meaning_feedback(changes: &[Value]) -> Vec<Value> {
    let mut ranked: Vec<&Value> = changes.iter().collect();
    ranked.sort_by_key(|change| KINDS.iter().position(|kind| change["kind"] == *kind));
    ranked.into_iter().take(5).cloned().collect()
}

/// A sentence that holds banned words, with its place in the text.
#[derive(Debug, Clone, PartialEq)]
pub struct BannedUse {
    pub start: usize,
    pub end: usize,
    pub sentence: String,
    pub terms: Vec<String>,
}

/// Split Markdown into sentences that can be found and replaced in place.
fn sentence_spans(input: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    let mut at = 0usize;
    while at < input.len() {
        let ch = input[at..].chars().next().expect("inside the text");
        if !ch.is_whitespace() {
            at += ch.len_utf8();
            continue;
        }
        let end = input.len() - input[at..].trim_start().len();
        let gap = &input[at..end];
        let rest = &input[end..];
        let rest = rest.char_indices().nth(8).map_or(rest, |(cut, _)| &rest[..cut]);
        let line_start = input[..at].rfind('\n').map_or(0, |found| found + 1);
        let new_line = gap.contains('\n')
            && (gap.matches('\n').count() > 1
                || rest.starts_with(['#', '|', '>'])
                || LIST_MARK_RE.is_match(rest)
                // A heading ends with its line.
                || input[line_start..at].starts_with('#'));
        let opens = rest.starts_with(|c: char| matches!(c, '"' | '\'' | '(' | '[') || c.is_ascii_uppercase() || c.is_ascii_digit());
        let ends = at > start && input[..at].ends_with(['.', '!', '?']) && opens;
        if new_line || ends || end == input.len() {
            if at > start {
                spans.push((start, at));
            }
            start = end;
        }
        at = end;
    }
    if at > start {
        spans.push((start, at));
    }
    spans
}

/// Lower the case and straighten the quotes, one character for one character.
fn plain(input: &str) -> String {
    input
        .chars()
        .map(straight_char)
        .map(|ch| {
            let mut lowered = ch.to_lowercase();
            match (lowered.next(), lowered.next()) {
                (Some(single), None) => single,
                _ => ch,
            }
        })
        .collect()
}

/// Collect the words and phrases that a fingerprint bans.
pub fn banned_terms(fingerprint: &Value) -> Vec<String> {
    let mut terms = BTreeSet::new();
    for key in ["avoid_words", "avoid_phrases"] {
        let found = &fingerprint["lexicon"][key];
        let single = found.as_str().into_iter();
        for term in single.chain(found.as_array().into_iter().flatten().filter_map(Value::as_str)) {
            if term.chars().any(char::is_alphanumeric) {
                terms.insert(plain(term.trim()));
            }
        }
    }
    terms.into_iter().collect()
}

/// Find banned words and phrases in a text, sentence by sentence.
pub fn banned_uses(input: &str, terms: &[String]) -> Vec<BannedUse> {
    if terms.is_empty() {
        return Vec::new();
    }
    sentence_spans(input)
        .into_iter()
        .filter_map(|(start, end)| {
            let sentence = plain(&input[start..end]);
            let used: Vec<String> = terms.iter().filter(|term| occurs(&sentence, term)).cloned().collect();
            (!used.is_empty()).then(|| BannedUse { start, end, sentence: input[start..end].to_string(), terms: used })
        })
        .collect()
}

fn occurs(input: &str, term: &str) -> bool {
    let word = |ch: Option<char>| ch.is_some_and(char::is_alphanumeric);
    let mut from = 0usize;
    while let Some(found) = input[from..].find(term) {
        let (at, end) = (from + found, from + found + term.len());
        // A whole word: no letter or digit touches a letter or digit at either end.
        let joined_before = word(input[..at].chars().next_back()) && word(term.chars().next());
        let joined_after = word(input[end..].chars().next()) && word(term.chars().next_back());
        if !joined_before && !joined_after {
            return true;
        }
        from = at + input[at..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Put corrected sentences in place of those with banned words; keep any that would do harm.
///
/// `corrected` maps the number of a use, counted from 1, to its new sentence.
pub fn replace_banned(
    input: &str,
    uses: &[BannedUse],
    corrected: &BTreeMap<usize, String>,
    terms: &[String],
) -> (String, Vec<usize>) {
    let placeholders = |text: &str| -> Vec<String> {
        let mut found: Vec<String> = PLACEHOLDER_RE.find_iter(text).map(|m| m.as_str().to_string()).collect();
        found.sort();
        found
    };
    let mut result = input.to_string();
    let mut replaced = Vec::new();
    for (index, usage) in uses.iter().enumerate().rev() {
        let Some(sentence) = corrected.get(&(index + 1)).map(|s| s.trim()) else { continue };
        if sentence.is_empty() || sentence.contains("\n\n") {
            continue;
        }
        let old = usage.sentence.as_str();
        let size = sentence.split_whitespace().count() as f64 / old.split_whitespace().count().max(1) as f64;
        let harmful = !banned_uses(sentence, terms).is_empty()
            || !(0.5..=2.0).contains(&size)
            || placeholders(old) != placeholders(sentence)
            || meaning_changes(old, sentence).iter().any(|change| change["kind"] != "dropped" && change["kind"] != "added");
        if harmful {
            continue;
        }
        result.replace_range(usage.start..usage.end, sentence);
        replaced.push(index + 1);
    }
    replaced.reverse();
    (result, replaced)
}

/// Different words are counted in stretches of this many words.
const WINDOW: usize = 100;
const FIRST_PERSON: [&str; 10] = ["i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"];
const HABITS: [&str; 5] = ["contractions", "first_person", "questions", "vocabulary_width", "sentence_variety"];

/// Measure the habits that rewriting tends to flatten, in the order of `HABITS`.
fn habits(input: &str) -> [f64; 5] {
    let input = straight(input);
    let tokens = text::lowered_words(&input);
    let share = |count: usize| 1000.0 * count as f64 / tokens.len().max(1) as f64;
    let lengths: Vec<f64> = text::split_sentences(&input)
        .iter()
        .map(|sentence| text::word_count(sentence) as f64)
        .filter(|length| *length > 0.0)
        .collect();
    let count = lengths.len().max(1) as f64;
    let average = lengths.iter().sum::<f64>() / count;
    let spread = (lengths.iter().map(|length| (length - average).powi(2)).sum::<f64>() / count).sqrt();
    let windows: Vec<usize> =
        tokens.windows(WINDOW).step_by(10).map(|window| window.iter().collect::<HashSet<_>>().len()).collect();
    let contraction = |token: &&String| ["n't", "'re", "'ve", "'ll", "'d", "'m"].iter().any(|end| token.ends_with(end));
    let first = |token: &&String| {
        FIRST_PERSON.contains(&token.as_str()) || token.starts_with("i'") || token.starts_with("we'")
    };
    [
        share(tokens.iter().filter(contraction).count()),
        share(tokens.iter().filter(first).count()),
        share(input.matches('?').count()),
        windows.iter().sum::<usize>() as f64 / windows.len().max(1) as f64,
        if average > 0.0 { spread / average } else { 0.0 },
    ]
}

/// Compare what the draft had with what the rewrite still has.
///
/// `author` gives the author's own average where it is known.
pub fn removed_habits(source: &str, rewrite: &str, author: &BTreeMap<&str, f64>, asked_for: &[&str]) -> Vec<Value> {
    let limits = &LISTS.habits;
    let total = text::word_count(source);
    if total < limits.min_words {
        return Vec::new();
    }
    let round2 = |value: f64| (value * 100.0).round() / 100.0;
    HABITS
        .iter()
        .zip(habits(source).into_iter().zip(habits(rewrite)))
        .map(|(name, (had, left))| {
            let clear = match *name {
                "vocabulary_width" => had - left >= limits.vocabulary_width_lost,
                "sentence_variety" => left < had * limits.sentence_variety_left,
                _ => had * total as f64 / 1000.0 >= limits.min_count - 1e-9 && left < had * limits.share_left,
            };
            let usual = author.get(name).copied();
            let closer = usual.is_some_and(|usual| (left - usual).abs() < (had - usual).abs());
            let change = match (clear, asked_for.contains(name), closer) {
                (false, _, _) => "kept",
                (_, true, _) => "removed_as_asked",
                (_, _, true) => "removed_as_author_writes",
                _ => "removed",
            };
            let mut row = json!({"habit": name, "draft": round2(had), "rewrite": round2(left), "change": change});
            if let Some(usual) = usual {
                row["author"] = json!(round2(usual));
            }
            row
        })
        .collect()
}

/// Find runs of whole prose paragraphs, each long enough to be judged on its own.
pub fn prose_passages(input: &str, min_words: usize) -> Vec<(usize, usize)> {
    fn close_run(run: &mut Vec<(usize, usize, usize)>, passages: &mut Vec<(usize, usize)>, min_words: usize) {
        let first = passages.len();
        let mut open: Option<(usize, usize)> = None;
        for (begin, end, size) in run.iter() {
            let (start, count) = open.unwrap_or((*begin, 0));
            open = Some((start, count + size));
            if count + size >= min_words {
                passages.push((start, *end));
                open = None;
            }
        }
        if open.is_some() && passages.len() > first {
            // A short rest is judged together with the passage before it.
            if let (Some(last), Some(rest)) = (passages.last_mut(), run.last()) {
                last.1 = rest.1;
            }
        }
        run.clear();
    }

    let mut passages = Vec::new();
    let mut run = Vec::new();
    let mut in_code = false;
    let mut blocks = Vec::new();
    let mut from = 0usize;
    for gap in BLANK_LINES_RE.find_iter(input) {
        blocks.push((from, gap.start()));
        from = gap.end();
    }
    blocks.push((from, input.len()));
    for (begin, end) in blocks {
        let block = &input[begin..end];
        if block.trim().is_empty() {
            continue;
        }
        let fences = block.lines().filter(|line| line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~")).count();
        let special = in_code
            || fences > 0
            || PLACEHOLDER_RE.replace_all(block, "").trim().is_empty()
            || block.lines().any(|line| {
                line.starts_with(['#', '|', '>', '\t'])
                    || line.starts_with("    ")
                    || LIST_MARK_RE.is_match(line)
                    || (!line.trim().is_empty() && line.trim_matches(['=', '-', ' ', '\t']).is_empty())
            });
        in_code ^= fences % 2 == 1;
        if special {
            close_run(&mut run, &mut passages, min_words);
        } else {
            run.push((begin, end, text::word_count(block)));
        }
    }
    close_run(&mut run, &mut passages, min_words);
    passages
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Written by the Python tests, which check the same file.
    static FIXTURE: Lazy<Value> =
        Lazy::new(|| serde_json::from_str(include_str!("../testdata/rewrite_checks.json")).unwrap());

    /// Python counts characters, Rust counts bytes.
    fn characters(input: &str, at: usize) -> usize {
        input[..at].chars().count()
    }

    #[test]
    fn matches_the_python_version() {
        for pair in FIXTURE["pairs"].as_array().unwrap() {
            let found = meaning_changes(pair["source"].as_str().unwrap(), pair["rewrite"].as_str().unwrap());
            assert_eq!(json!(found), pair["changes"]);
        }
        let input = FIXTURE["text"].as_str().unwrap();
        let terms: Vec<String> = serde_json::from_value(FIXTURE["terms"].clone()).unwrap();
        let uses = banned_uses(input, &terms);
        let listed: Vec<Value> = uses
            .iter()
            .map(|u| json!({"start": characters(input, u.start), "end": characters(input, u.end), "sentence": u.sentence, "terms": u.terms}))
            .collect();
        assert_eq!(json!(listed), FIXTURE["uses"]);
        let corrected: BTreeMap<usize, String> = serde_json::from_value(FIXTURE["corrected"].clone()).unwrap();
        assert_eq!(json!(replace_banned(input, &uses, &corrected, &terms)), FIXTURE["replaced"]);
        let passages: Vec<_> =
            prose_passages(input, 120).into_iter().map(|(a, b)| [characters(input, a), characters(input, b)]).collect();
        assert_eq!(json!(passages), FIXTURE["passages"]);
        let draft = FIXTURE["pairs"][2]["rewrite"].as_str().unwrap();
        let rows = removed_habits(input, draft, &BTreeMap::from([("first_person", 10.0)]), &["questions"]);
        for (row, expected) in rows.iter().zip(FIXTURE["habits"].as_array().unwrap()) {
            for key in ["draft", "rewrite", "author"] {
                let gap = row[key].as_f64().unwrap_or(0.0) - expected[key].as_f64().unwrap_or(0.0);
                assert!(gap.abs() < 0.011, "{row} {expected}");
            }
            assert_eq!((&row["habit"], &row["change"]), (&expected["habit"], &expected["change"]));
        }
        assert_eq!(rows.len(), HABITS.len());
    }

    #[test]
    fn banned_words_are_whole_words_in_any_script() {
        let terms = banned_terms(&json!({"lexicon": {"avoid_words": ["Delve", "\u{2014}", "isn\u{2019}t", "Über"], "avoid_phrases": "rich tapestry"}}));
        assert_eq!(terms, ["delve", "isn't", "rich tapestry", "über"]);
        let input = "# Delve\nDelved is fine. The İnn isn\u{2019}t über-long…  \n\n- A Rich Tapestry.";
        let found: Vec<String> = banned_uses(input, &terms).into_iter().map(|u| u.sentence).collect();
        assert_eq!(found, ["# Delve", "The İnn isn\u{2019}t über-long…", "- A Rich Tapestry."]);
    }

    #[test]
    fn unusual_input_is_handled() {
        for input in ["", "  \n\n ", "\u{b9} \u{b2}", "…", "[[QUOTE_1]]", "#", "a\u{300}b — ½ ٣ ٤"] {
            assert!(meaning_changes(input, input).is_empty());
            meaning_changes("The river is wide and it is very old.", input);
            banned_uses(input, &["a".to_string()]);
            prose_passages(input, 1);
        }
    }
}
