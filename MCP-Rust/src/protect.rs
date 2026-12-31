//! Protection of content that must survive a rewrite byte for byte.
//!
//! Every region the model must not edit (code, HTML, math, quotations,
//! citations, references, images) is swapped for a `[[KIND_N]]` placeholder
//! before prompting and swapped back afterwards. The deterministic
//! post-processing passes also run on the masked text, so they cannot reach
//! protected content either.
//!
//! Later passes may swallow earlier placeholders (a quotation can contain a code
//! span), so restoration also expands the placeholders inside restored text.

use crate::filters;
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

static TOKEN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\[\[[A-Z][A-Z0-9_]*_\d+\]\]").unwrap());
/// Placeholder spellings models commonly produce: escaped brackets, stray
/// spaces, changed case, or a separator other than an underscore.
static LOOSE_TOKEN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\\?\[\\?\[\s*([A-Za-z][A-Za-z0-9]*(?:\\?[_ -][A-Za-z0-9]+)*)\s*\\?\]\\?\]")
        .unwrap()
});
static HTML_COMMENT_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?s)<!--.*?-->").unwrap());
static HTML_TAG_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"<[A-Za-z/][^>]*>").unwrap());
static HTML_ENTITY_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"&(?:[A-Za-z][A-Za-z0-9]*|#\d+|#[xX][0-9A-Fa-f]+);").unwrap());
/// Elements whose entire content is data or markup rather than prose.
static HTML_VERBATIM_RES: Lazy<Vec<Regex>> = Lazy::new(|| {
    [
        "script",
        "style",
        "pre",
        "code",
        "svg",
        "math",
        "table",
        "blockquote",
    ]
    .iter()
    .map(|tag| Regex::new(&format!(r"(?is)<{tag}(?:\s[^>]*)?>.*?</{tag}\s*>")).unwrap())
    .collect()
});
static DISPLAY_MATH_RES: Lazy<Vec<Regex>> = Lazy::new(|| {
    [
        r"(?s)\\begin\{[^}]+\}.*?\\end\{[^}]+\}",
        r"(?s)\$\$.+?\$\$",
        r"(?s)\\\[.*?\\\]",
        // A formula between two lines that hold only `$`, as chat exports write it.
        r"(?m)^[ \t]*\$[ \t]*\n(?:[ \t]*[^\s$][^\n$]*\n)+[ \t]*\$[ \t]*$",
    ]
    .iter()
    .map(|pattern| Regex::new(pattern).unwrap())
    .collect()
});
static PAREN_MATH_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?s)\\\(.*?\\\)").unwrap());
static BLANK_LINE_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\n[ \t]*\r?\n").unwrap());
static LINK_DEFINITION_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^ {0,3}\[[^\]^][^\]]*\]:\s*\S+").unwrap());

/// List markers in front of the content of an item, possibly nested.
static LIST_MARKERS_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+)+").unwrap());

/// Placeholder kinds that stand for whole lines rather than inline spans.
const BLOCK_KIND: &str = "FROZEN_BLOCK";

/// Placeholders created for one document and the text each one stands for.
#[derive(Debug, Default, Clone)]
pub struct Masks {
    entries: HashMap<String, String>,
    /// Placeholder-shaped text that already occurs in the document.
    reserved: HashSet<String>,
    counters: HashMap<&'static str, usize>,
}

impl Masks {
    /// Prepare an allocator that cannot collide with text the author wrote.
    fn for_source(source: &str) -> Self {
        Self {
            reserved: TOKEN_RE
                .find_iter(source)
                .map(|found| found.as_str().to_string())
                .collect(),
            ..Self::default()
        }
    }

    /// Record `original` and return the placeholder that now stands for it.
    fn hide(&mut self, kind: &'static str, original: &str) -> String {
        let counter = self.counters.entry(kind).or_insert(0);
        loop {
            let token = format!("[[{kind}_{counter}]]");
            *counter += 1;
            if !self.reserved.contains(&token) {
                self.entries.insert(token.clone(), original.to_string());
                return token;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Hide a passage that is to stay as it is; it may hold other placeholders.
    pub fn keep(&mut self, passage: &str) -> String {
        self.hide(BLOCK_KIND, passage)
    }

    /// Put every protected region back.
    ///
    /// An original can only contain placeholders created before its own, so the
    /// expansion always ends.
    pub fn restore(&self, text: &str) -> String {
        self.replace_known(text, &|original| self.restore(original))
    }

    fn replace_known(&self, text: &str, replacement: &dyn Fn(&str) -> String) -> String {
        TOKEN_RE
            .replace_all(text, |caps: &regex::Captures| {
                match self.entries.get(&caps[0]) {
                    Some(original) => replacement(original),
                    // Placeholder-shaped text that the author wrote.
                    None => caps[0].to_string(),
                }
            })
            .into_owned()
    }

    /// Remove placeholders so that only the author's own words are measured.
    pub fn strip(&self, text: &str) -> String {
        self.replace_known(text, &|_| String::new())
    }

    /// Placeholders occurring in `text`, in document order.
    pub fn tokens_in(&self, text: &str) -> Vec<String> {
        TOKEN_RE
            .find_iter(text)
            .map(|found| found.as_str().to_string())
            .filter(|token| self.entries.contains_key(token))
            .collect()
    }

    /// Repair harmless spelling damage to placeholders expected in `source`.
    ///
    /// `\[\[QUOTE\_0\]\]` or `[[quote 0]]` can only mean `[[QUOTE_0]]`, so
    /// restoring the canonical spelling is safer than spending another request.
    /// Anything that does not name an expected placeholder is left alone, as is
    /// a backslash that the author wrote in front of one.
    pub fn normalize(&self, source: &str, candidate: &str) -> String {
        let expected: HashSet<&str> = TOKEN_RE.find_iter(source).map(|m| m.as_str()).collect();
        if expected.is_empty() {
            return candidate.to_string();
        }
        LOOSE_TOKEN_RE
            .replace_all(candidate, |caps: &regex::Captures| {
                let name = caps[1]
                    .replace('\\', "")
                    .replace([' ', '-'], "_")
                    .to_ascii_uppercase();
                let token = format!("[[{name}]]");
                let as_written = caps[0].ends_with(&token) && source.contains(&caps[0]);
                if expected.contains(token.as_str()) && !as_written {
                    token
                } else {
                    caps[0].to_string()
                }
            })
            .into_owned()
    }

    /// Reject dropped, duplicated or invented placeholders.
    pub fn validate(&self, source: &str, candidate: &str) -> Result<(), String> {
        let expected = token_counts(source);
        let actual = token_counts(candidate);
        for (token, count) in &expected {
            let received = actual.get(token).copied().unwrap_or(0);
            if received != *count {
                return Err(format!(
                    "protected placeholder {token}: expected {count}, received {received}"
                ));
            }
        }
        if let Some((token, count)) = actual
            .iter()
            .find(|(token, _)| !expected.contains_key(*token))
        {
            return Err(format!(
                "protected placeholder {token}: expected 0, received {count}"
            ));
        }
        // Citations may move with their sentence; whole blocks may not.
        let blocks = |text| -> Vec<&str> {
            TOKEN_RE
                .find_iter(text)
                .map(|found| found.as_str())
                .filter(|token| token[2..].starts_with(BLOCK_KIND))
                .collect()
        };
        if blocks(source) != blocks(candidate) {
            return Err("protected blocks were reordered".to_string());
        }
        Ok(())
    }
}

fn token_counts(text: &str) -> BTreeMap<&str, usize> {
    let mut counts = BTreeMap::new();
    for found in TOKEN_RE.find_iter(text) {
        *counts.entry(found.as_str()).or_insert(0) += 1;
    }
    counts
}

/// Run every masking pass over a document.
///
/// Order matters. Fenced code goes first so that nothing inside it is mistaken
/// for a heading, quotation or citation; code spans precede HTML and math so
/// that `a < b` or `$HOME` in code is not parsed as markup.
pub fn mask_document(markdown: &str, preserve_quotes: bool) -> (String, Masks) {
    let mut masks = Masks::for_source(markdown);
    let mut text = markdown.replace("\r\n", "\n");
    text = mask_front_matter(&text, &mut masks);
    text = mask_fenced_code(&text, &mut masks);
    text = mask_regex(&text, &filters::BASE64_IMAGE_RE, "BASE64_IMAGE", &mut masks);
    text = mask_ranges(&text, code_span_ranges(&text), "INLINE_CODE", &mut masks);
    text = mask_regex(&text, &HTML_COMMENT_RE, "HTML_BLOCK", &mut masks);
    for pattern in HTML_VERBATIM_RES.iter() {
        text = mask_regex(&text, pattern, "HTML_BLOCK", &mut masks);
    }
    for pattern in DISPLAY_MATH_RES.iter() {
        text = mask_within_paragraph(&text, pattern, "DISPLAY_MATH", &mut masks);
    }
    text = mask_within_paragraph(&text, &PAREN_MATH_RE, "INLINE_MATH", &mut masks);
    text = mask_ranges(&text, dollar_math_ranges(&text), "INLINE_MATH", &mut masks);
    text = mask_within_paragraph(&text, &HTML_TAG_RE, "HTML_BLOCK", &mut masks);
    text = mask_regex(&text, &HTML_ENTITY_RE, "HTML_ENTITY", &mut masks);
    text = mask_non_voice_lines(&text, &mut masks);
    text = mask_ranges(
        &text,
        filters::inline_citation_ranges(&text),
        "CITATION",
        &mut masks,
    );
    if preserve_quotes {
        text = mask_ranges(&text, quotation_ranges(&text), "QUOTE", &mut masks);
    }
    (text, masks)
}

/// Replace sorted, non-overlapping byte ranges with placeholders.
fn mask_ranges(
    text: &str,
    ranges: Vec<Range<usize>>,
    kind: &'static str,
    masks: &mut Masks,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    for range in ranges {
        if range.start < last {
            continue;
        }
        out.push_str(&text[last..range.start]);
        out.push_str(&masks.hide(kind, &text[range.clone()]));
        last = range.end;
    }
    out.push_str(&text[last..]);
    out
}

fn mask_regex(text: &str, pattern: &Regex, kind: &'static str, masks: &mut Masks) -> String {
    let ranges = pattern.find_iter(text).map(|found| found.range()).collect();
    mask_ranges(text, ranges, kind, masks)
}

/// Mask matches that stay inside one paragraph.
///
/// A delimiter pair straddling a blank line is almost always two unrelated
/// characters, and masking it would freeze all the prose in between.
fn mask_within_paragraph(
    text: &str,
    pattern: &Regex,
    kind: &'static str,
    masks: &mut Masks,
) -> String {
    let ranges = pattern
        .find_iter(text)
        .filter(|found| {
            kind == "DISPLAY_MATH" && found.as_str().starts_with("\\begin")
                || !BLANK_LINE_RE.is_match(found.as_str())
        })
        .map(|found| {
            // Indentation belongs to the list item around the formula.
            let indent = found.len() - found.as_str().trim_start().len();
            found.start() + indent..found.end()
        })
        .collect();
    mask_ranges(text, ranges, kind, masks)
}

/// Protect a leading YAML (`---`) or TOML (`+++`) metadata block.
fn mask_front_matter(text: &str, masks: &mut Masks) -> String {
    let Some(delimiter) = ["---\n", "+++\n"].iter().find(|d| text.starts_with(**d)) else {
        return text.to_string();
    };
    let fence = delimiter.trim_end();
    let mut offset = delimiter.len();
    let mut has_key = false;
    for line in text[offset..].split_inclusive('\n') {
        let content = line.trim_end();
        if content == fence || (fence == "---" && content == "...") {
            // A thematic break followed by prose is not metadata.
            if !has_key {
                break;
            }
            let end = offset + content.len();
            let token = masks.hide(BLOCK_KIND, &text[..end]);
            return format!("{token}{}", &text[end..]);
        }
        if content.is_empty() && !has_key {
            break;
        }
        has_key |= content.contains(':') || content.contains('=');
        offset += line.len();
    }
    text.to_string()
}

/// Return the fence character and length when `line` opens a code fence.
fn fence_opening(line: &str) -> Option<(char, usize)> {
    let trimmed = line.trim_start();
    let marker = trimmed.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let length = trimmed.chars().take_while(|c| *c == marker).count();
    // A backtick in the info string means this is an inline code span.
    if length < 3 || (marker == '`' && trimmed[length..].contains('`')) {
        return None;
    }
    Some((marker, length))
}

/// Protect fenced code blocks, including an unterminated final block.
fn mask_fenced_code(text: &str, masks: &mut Masks) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut index = 0usize;
    while index < lines.len() {
        // Fences inside a blockquote are frozen together with the quotation.
        // A fence may open on the line of a list marker, which stays visible.
        let prefix = LIST_MARKERS_RE
            .find(lines[index])
            .map_or(0, |found| found.end());
        let Some((marker, length)) = fence_opening(&lines[index][prefix..]) else {
            out.push(lines[index].to_string());
            index += 1;
            continue;
        };
        let start = index;
        index += 1;
        while index < lines.len() {
            let line = lines[index].trim();
            index += 1;
            if line.len() >= length && line.chars().all(|c| c == marker) {
                break;
            }
        }
        // Leave trailing blank lines of an unterminated block outside the mask.
        let mut end = index;
        while end > start + 1 && lines[end - 1].trim().is_empty() {
            end -= 1;
        }
        let (markers, _) = lines[start].split_at(prefix);
        let block = lines[start..end].join("\n");
        out.push(format!(
            "{markers}{}",
            masks.hide(BLOCK_KIND, &block[prefix..])
        ));
        out.extend(lines[end..index].iter().map(|line| line.to_string()));
    }
    out.join("\n")
}

/// Freeze blockquotes, reference sections, footnotes and link definitions.
fn mask_non_voice_lines(text: &str, masks: &mut Masks) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut sections = filters::find_reference_sections(&lines)
        .into_iter()
        .peekable();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut index = 0usize;
    while index < lines.len() {
        let start = index;
        if let Some((_, end)) = sections.next_if(|section| section.0 == index) {
            index = end;
            // Keep the blank lines that separate the section from what follows.
            let mut last = end;
            while last > start + 1 && lines[last - 1].trim().is_empty() {
                last -= 1;
            }
            out.push(masks.hide(BLOCK_KIND, &lines[start..last].join("\n")));
            out.extend(lines[last..end].iter().map(|line| line.to_string()));
            continue;
        }
        let line = lines[index];
        if filters::is_blockquote_line(line) {
            while index < lines.len() && filters::is_blockquote_line(lines[index]) {
                index += 1;
            }
        } else if filters::is_footnote_definition(line) {
            index += 1;
            while index < lines.len()
                && (lines[index].starts_with("    ") || lines[index].starts_with('\t'))
            {
                index += 1;
            }
        } else if LINK_DEFINITION_RE.is_match(line) {
            index += 1;
        } else {
            out.push(line.to_string());
            index += 1;
            continue;
        }
        out.push(masks.hide(BLOCK_KIND, &lines[start..index].join("\n")));
    }
    out.join("\n")
}

/// Byte ranges of paragraphs, so that delimiters never pair across a blank line.
fn paragraph_ranges(text: &str) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for gap in BLANK_LINE_RE.find_iter(text) {
        ranges.push(start..gap.start());
        start = gap.end();
    }
    ranges.push(start..text.len());
    ranges
}

/// Locate code spans: a run of backticks closed by a run of the same length.
fn code_span_ranges(text: &str) -> Vec<Range<usize>> {
    let bytes = text.as_bytes();
    let run_length = |from: usize, end: usize| {
        bytes[from..end]
            .iter()
            .take_while(|byte| **byte == b'`')
            .count()
    };
    let mut ranges = Vec::new();
    for paragraph in paragraph_ranges(text) {
        let mut index = paragraph.start;
        while index < paragraph.end {
            if bytes[index] == b'\\' {
                index += 2;
                continue;
            }
            if bytes[index] != b'`' {
                index += 1;
                continue;
            }
            let length = run_length(index, paragraph.end);
            let mut cursor = index + length;
            let mut close = None;
            while cursor < paragraph.end {
                if bytes[cursor] != b'`' {
                    cursor += 1;
                    continue;
                }
                let candidate = run_length(cursor, paragraph.end);
                if candidate == length {
                    close = Some(cursor + candidate);
                    break;
                }
                cursor += candidate;
            }
            match close {
                Some(end) => {
                    ranges.push(index..end);
                    index = end;
                }
                None => index += length,
            }
        }
    }
    ranges
}

/// Locate `$...$` math without mistaking currency amounts for delimiters.
///
/// Uses the Pandoc rule: the opening `$` touches the formula on its right, the
/// closing `$` touches it on its left and is not followed by a digit.
fn dollar_math_ranges(text: &str) -> Vec<Range<usize>> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    for paragraph in paragraph_ranges(text) {
        let mut open: Option<usize> = None;
        let mut index = paragraph.start;
        while index < paragraph.end {
            match bytes[index] {
                b'\\' => {
                    index += 2;
                    continue;
                }
                b'$' => {
                    let before = index
                        .checked_sub(1)
                        .filter(|i| *i >= paragraph.start)
                        .map(|i| bytes[i]);
                    let after = bytes.get(index + 1).filter(|_| index + 1 < paragraph.end);
                    let closes = before.is_some_and(|b| !b.is_ascii_whitespace() && b != b'$')
                        && !after.is_some_and(|b| b.is_ascii_digit() || *b == b'$');
                    let opens = after.is_some_and(|b| !b.is_ascii_whitespace() && *b != b'$');
                    match open {
                        Some(start) if closes => {
                            ranges.push(start..index + 1);
                            open = None;
                        }
                        _ if opens => open = Some(index),
                        _ => {}
                    }
                }
                _ => {}
            }
            index += 1;
        }
    }
    ranges
}

/// Locate multi-word quotations, pairing quotation marks within one paragraph.
///
/// A single stray mark (for example `6"`) would otherwise invert every later
/// pair, freezing the prose and exposing the quotations to rewriting.
fn quotation_ranges(text: &str) -> Vec<Range<usize>> {
    paragraph_ranges(text)
        .into_iter()
        .flat_map(|paragraph| {
            let offset = paragraph.start;
            filters::quote_spans(&text[paragraph])
                .into_iter()
                .filter(|(_, _, inner)| filters::is_multiword_quote(inner))
                .map(move |(start, end, _)| offset + start..offset + end)
        })
        .collect()
}

/// Keep block placeholders on lines of their own, spaced and indented as in the
/// source.
///
/// A code fence restored in the middle of a sentence is no longer a code block,
/// and prose placed directly under a blockquote becomes part of the quotation.
pub fn isolate_blocks(source: &str, candidate: &str) -> String {
    let source_lines: Vec<&str> = source.split('\n').collect();
    // Token -> its indented line, and whether a blank line precedes and follows it.
    let mut blocks: HashMap<&str, (&str, (bool, bool))> = HashMap::new();
    for (index, line) in source_lines.iter().enumerate() {
        let token = line.trim();
        if TOKEN_RE.find(token).is_some_and(|m| m.as_str() == token) {
            let blank = |i: Option<usize>| {
                i.and_then(|i| source_lines.get(i))
                    .is_none_or(|line| line.trim().is_empty())
            };
            let spacing = (blank(index.checked_sub(1)), blank(Some(index + 1)));
            blocks.insert(token, (line.trim_end(), spacing));
        }
    }
    if blocks.is_empty() {
        return candidate.to_string();
    }
    let mut out: Vec<String> = Vec::new();
    let mut separate_next = false;
    let mut push = |line: &str, spacing: Option<(bool, bool)>, out: &mut Vec<String>| {
        let previous_has_text = out.last().is_some_and(|last| !last.trim().is_empty());
        let wants_gap = separate_next || spacing.is_some_and(|(before, _)| before);
        if wants_gap && previous_has_text && !line.trim().is_empty() {
            out.push(String::new());
        }
        out.push(line.to_string());
        separate_next = spacing.is_some_and(|(_, after)| after);
    };
    for line in candidate.split('\n') {
        let mut rest = line;
        let mut split = false;
        while let Some((found, (block_line, spacing))) = TOKEN_RE
            .find_iter(rest)
            .find_map(|found| blocks.get(found.as_str()).map(|block| (found, *block)))
        {
            let before = rest[..found.start()].trim_end();
            if !before.trim().is_empty() {
                push(before, None, &mut out);
            }
            push(block_line, Some(spacing), &mut out);
            rest = rest[found.end()..].trim_start();
            split = true;
        }
        if !split || !rest.trim().is_empty() {
            push(rest, None, &mut out);
        }
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(source: &str) -> (String, Masks) {
        let (masked, masks) = mask_document(source, true);
        assert_eq!(masks.restore(&masked), source, "masked form: {masked}");
        (masked, masks)
    }

    #[test]
    fn code_html_and_math_are_hidden_and_restored() {
        let source = "Intro with `let x = \"a b\";` inline.\n\n```rust\n# References\nlet s = \"one — two\";\n```\n\nMath $a_1 < b$ and \\(x\\) &nbsp; <br> done.\n\n<table><tr><td>cell text</td></tr></table>\n\n$$\nE = mc^2\n$$\n\nLast line.";
        let (masked, _) = roundtrip(source);
        for hidden in ["let", "two", "a_1", "nbsp", "cell", "mc^2", "<br>"] {
            assert!(!masked.contains(hidden), "{hidden} leaked into {masked}");
        }
        assert!(masked.contains("Last line."));
        assert!(masked.contains("Intro with"));
    }

    #[test]
    fn heading_inside_code_does_not_start_a_reference_section() {
        let source = "```sh\n# notes\necho hi\n```\n\nProse that must stay editable.";
        let (masked, _) = roundtrip(source);
        assert!(masked.contains("Prose that must stay editable."));
    }

    #[test]
    fn unterminated_and_nested_fences() {
        let (masked, _) = roundtrip("Before.\n\n````md\n```\ninner\n```\n````\n\nAfter.");
        assert!(masked.contains("After."));
        assert!(!masked.contains("inner"));
        let (masked, _) = roundtrip("Before.\n\n```\nnever closed\n\n");
        assert!(!masked.contains("never closed"));
    }

    #[test]
    fn formulas_between_single_dollar_lines_are_protected() {
        // The lone `=` would otherwise make the line above it a heading.
        let formula = "$\nN_{\\rm useful}\n=\nN_{\\rm stable}.\n$";
        let (masked, _) = roundtrip(&format!("Define\n\n{formula}\n\nwhere all is known.\n\n- Item\n\n  $\n  x\n  $"));
        assert!(masked.contains("Define\n\n[[DISPLAY_MATH_") && masked.ends_with("- Item\n\n  [[DISPLAY_MATH_1]]"), "{masked}");
        let (masked, _) = roundtrip("Lone\n$\nsign.\n\nAnother\n$\nsign.");
        assert!(masked.contains("sign.\n\nAnother"));
    }

    #[test]
    fn currency_is_not_math() {
        let (masked, masks) = roundtrip("It costs $5 today and $10 tomorrow, or $20-$30 later.");
        assert_eq!(masks.len(), 0, "{masked}");
        let (_, masks) = roundtrip("The value $x + 1$ and $5$ are math.");
        assert_eq!(masks.len(), 2);
    }

    #[test]
    fn stray_quotation_mark_stays_local_to_its_paragraph() {
        let source = "The 6\" pipe failed.\n\nShe said \"this is verbatim evidence\" today.";
        let (masked, _) = roundtrip(source);
        assert!(masked.contains("She said [[QUOTE_0]] today."), "{masked}");
        assert!(masked.contains("pipe failed"));
    }

    #[test]
    fn nested_regions_are_fully_restored() {
        let (masked, masks) = roundtrip("> See `code` and \"two words\" [1].\n\nHe said \"use `x y` or $a$ (Smith, 2020)\" once.");
        assert!(masked.contains("He said [[QUOTE_"), "{masked}");
        assert!(masks.len() > 4);
        assert!(!masks.strip(&masked).contains("[["));
    }

    #[test]
    fn literal_placeholder_text_in_the_source_is_not_reused() {
        let source =
            "Tokens look like [[QUOTE_0]] here. He wrote \"two words\" and `[[QUOTE_1]]` too.";
        let (masked, masks) = roundtrip(source);
        assert!(masked.contains("[[QUOTE_0]]"));
        assert!(masks.validate(&masked, &masked).is_ok());
    }

    #[test]
    fn front_matter_is_frozen_but_a_thematic_break_is_not() {
        let (masked, _) = roundtrip("---\ntitle: My Post\ntags: [a]\n---\n\nBody text.");
        assert!(!masked.contains("title"));
        assert!(masked.contains("Body text."));
        let (masked, _) = roundtrip("---\n\nBody: text.\n\n---\n");
        assert!(masked.contains("Body: text."));
    }

    #[test]
    fn validation_rejects_missing_duplicated_and_invented_placeholders() {
        let (masked, masks) = mask_document("A finding [1].", true);
        assert!(masks.validate(&masked, &masked).is_ok());
        assert!(masks.validate(&masked, "A finding.").is_err());
        assert!(masks
            .validate(&masked, &format!("{masked} {masked}"))
            .is_err());
        assert!(masks
            .validate(&masked, &format!("{masked} [[QUOTE_7]]"))
            .is_err());
    }

    #[test]
    fn citations_may_move_but_blocks_may_not() {
        let masks = Masks::default();
        let swap = |kind: &str| {
            masks.validate(
                &format!("a [[{kind}_0]] b [[{kind}_1]]"),
                &format!("b [[{kind}_1]] a [[{kind}_0]]"),
            )
        };
        assert!(swap("CITATION").is_ok());
        assert!(swap("FROZEN_BLOCK").is_err());
    }

    #[test]
    fn damaged_placeholder_spelling_is_repaired() {
        let (masked, masks) = mask_document("A finding [1] and `code`.", true);
        assert_eq!(masked, "A finding [[CITATION_0]] and [[INLINE_CODE_0]].");
        for damaged in [
            "A finding \\[\\[CITATION\\_0\\]\\] and [[inline_code_0]].",
            "A finding [[ CITATION 0 ]] and [[INLINE-CODE-0]].",
        ] {
            assert_eq!(masks.normalize(&masked, damaged), masked);
        }
        assert_eq!(
            masks.normalize(&masked, "See [[Some Page]]."),
            "See [[Some Page]]."
        );
    }

    #[test]
    fn blocks_return_to_their_own_lines() {
        let source = "Intro.\n\n[[FROZEN_BLOCK_0]]\n\nOutro.";
        assert_eq!(
            isolate_blocks(source, "Intro. [[FROZEN_BLOCK_0]] Outro."),
            source
        );
        assert_eq!(
            isolate_blocks(source, "Intro.\n  [[FROZEN_BLOCK_0]]\nOutro."),
            source
        );
        assert_eq!(isolate_blocks(source, source), source);
        // An inline placeholder keeps its place inside the sentence.
        let inline = "Uses [[CITATION_0]] inline.";
        assert_eq!(isolate_blocks(inline, inline), inline);
    }

    #[test]
    fn windows_line_endings_are_normalized() {
        let (masked, masks) = mask_document("Text.\r\n\r\n```\r\ncode\r\n```\r\n\r\nEnd.", true);
        assert!(masked.contains("End."));
        assert_eq!(masks.restore(&masked), "Text.\n\n```\ncode\n```\n\nEnd.");
    }

    #[test]
    fn fences_opened_on_a_list_marker_are_protected() {
        for source in [
            "- ```rust\n  let color = 1;\n  ```\n\nProse one.\n\n## Next\n\nProse two.",
            "1. ```bash\n   ls color\n   ```\n2. Do more.\n\nProse one.\n\nProse two.",
            "- 1. ~~~\n     color\n     ~~~\n\nProse one. Prose two.",
        ] {
            let (masked, _) = roundtrip(source);
            assert!(!masked.contains("color"), "{masked}");
            assert!(
                masked.contains("Prose one") && masked.contains("Prose two"),
                "{masked}"
            );
            assert!(
                masked.starts_with("- ") || masked.starts_with("1. "),
                "{masked}"
            );
        }
    }

    #[test]
    fn isolated_blocks_keep_their_indentation() {
        for source in [
            "1. Compute\n\n   $$x^2$$\n\n   then stop.",
            "1. Open\n\n   <img src=\"a.png\">\n\n2. Next",
        ] {
            let (masked, masks) = roundtrip(source);
            assert_eq!(masks.restore(&isolate_blocks(&masked, &masked)), source);
            // Also when the model moved the block to the margin.
            let dedented = masked.replace("\n   [[", "\n[[");
            assert_ne!(dedented, masked);
            assert_eq!(masks.restore(&isolate_blocks(&masked, &dedented)), source);
        }
    }

    #[test]
    fn escaped_brackets_written_by_the_author_survive() {
        let (masked, masks) = roundtrip("See \\[1] here.");
        assert_eq!(masks.normalize(&masked, &masked), masked);
        // The model's own escaping is still repaired.
        let (masked, masks) = roundtrip("See [1] here.");
        let escaped = masked.replace("[[", "\\[\\[").replace("]]", "\\]\\]");
        assert_eq!(masks.normalize(&masked, &escaped), masked);
    }
}
