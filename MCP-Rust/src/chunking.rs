//! Token-budgeted document splitting that can be undone exactly.
//!
//! Chunks are slices of the document, and each one remembers the whitespace that
//! stood before it. Rejoining therefore cannot glue lines together, lose
//! indentation or add a paragraph break the author never wrote.

use crate::text;
use once_cell::sync::Lazy;
use regex::Regex;
use std::ops::Range;

static BLANK_LINES_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\n[ \t]*(?:\n[ \t]*)+").unwrap());
/// Lines that start an element of their own: list items, table rows, headings,
/// and placeholders for protected blocks.
static ELEMENT_LINE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^\s*(?:[-*+]\s|\d+[.)]\s|\||#{1,6}\s|\[\[)").unwrap());
static HEADING_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^ {0,3}#{1,8}\s").unwrap());

/// A piece of the document and the whitespace between it and its predecessor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub separator: String,
    pub text: String,
}

/// Append `text` to `out` behind its separator.
pub fn append(out: &mut String, separator: &str, text: &str) {
    out.push_str(separator);
    out.push_str(text);
}

/// Rejoin chunks in order.
pub fn join(chunks: &[Chunk]) -> String {
    let mut out = String::new();
    for chunk in chunks {
        append(&mut out, &chunk.separator, &chunk.text);
    }
    out
}

/// Split `document` into chunks of at most `max_tokens` estimated tokens.
///
/// Paragraphs stay whole when they fit. An oversized paragraph is cut before
/// list items, table rows and similar lines, otherwise at sentence ends, and
/// only then between words. A single word longer than the budget is kept intact.
/// Trailing whitespace is dropped from a document that has to be split.
pub fn split(document: &str, max_tokens: usize) -> Vec<Chunk> {
    let fits = |range: Range<usize>| text::estimate_tokens(&document[range]) <= max_tokens;
    let whole = || {
        vec![Chunk {
            separator: String::new(),
            text: document.to_string(),
        }]
    };
    if fits(0..document.len()) {
        return whole();
    }
    let mut units: Vec<Range<usize>> = Vec::new();
    for paragraph in paragraphs(document) {
        if fits(paragraph.clone()) {
            units.push(paragraph);
            continue;
        }
        for element in elements(document, paragraph) {
            push_prose(&mut units, document, element, max_tokens);
        }
    }

    let mut spans: Vec<Range<usize>> = Vec::new();
    let mut pending: Vec<Range<usize>> = Vec::new();
    for unit in units {
        let end = unit.end;
        pending.push(unit);
        if pending.len() > 1 && !fits(pending[0].start..end) {
            let mut cut = pending.len() - 1;
            // A heading stranded at the end of a chunk invites the model to
            // invent the section body, so it travels with the text it introduces.
            while cut > 1
                && ends_with_heading(&document[pending[cut - 1].clone()])
                && fits(pending[cut - 1].start..end)
            {
                cut -= 1;
            }
            spans.push(pending[0].start..pending[cut - 1].end);
            pending.drain(..cut);
        }
    }
    if let (Some(first), Some(last)) = (pending.first(), pending.last()) {
        spans.push(first.start..last.end);
    }
    if spans.is_empty() {
        return whole();
    }
    let mut previous_end = 0usize;
    spans
        .into_iter()
        .map(|span| {
            let separator = document[previous_end..span.start].to_string();
            previous_end = span.end;
            Chunk {
                separator,
                text: document[span].to_string(),
            }
        })
        .collect()
}

fn ends_with_heading(unit: &str) -> bool {
    unit.lines()
        .next_back()
        .is_some_and(|line| HEADING_RE.is_match(line))
}

/// Shrink `range` so that it does not end in whitespace.
fn trim_end(document: &str, range: Range<usize>) -> Range<usize> {
    range.start..range.start + document[range].trim_end().len()
}

/// Paragraphs separated by blank lines, keeping the indentation of each one.
fn paragraphs(document: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for gap in BLANK_LINES_RE.find_iter(document) {
        out.push(start..gap.start());
        // Whitespace after the last newline belongs to the next paragraph.
        start = gap.start() + gap.as_str().rfind('\n').expect("gap contains a newline") + 1;
    }
    out.push(start..document.len());
    out.into_iter()
        .map(|range| trim_end(document, range))
        .filter(|range| !range.is_empty())
        .collect()
}

/// Cut a paragraph before every line that starts an element of its own.
fn elements(document: &str, paragraph: Range<usize>) -> Vec<Range<usize>> {
    let mut starts = vec![paragraph.start];
    let mut offset = paragraph.start;
    for line in document[paragraph.clone()].split_inclusive('\n') {
        if offset > paragraph.start && ELEMENT_LINE_RE.is_match(line) {
            starts.push(offset);
        }
        offset += line.len();
    }
    let ends = starts.iter().skip(1).copied().chain([paragraph.end]);
    starts
        .iter()
        .zip(ends)
        .map(|(start, end)| trim_end(document, *start..end))
        .filter(|range| !range.is_empty())
        .collect()
}

/// Add prose whole, or sentence by sentence, or in runs of words.
fn push_prose(
    units: &mut Vec<Range<usize>>,
    document: &str,
    prose: Range<usize>,
    max_tokens: usize,
) {
    let fits = |range: Range<usize>| text::estimate_tokens(&document[range]) <= max_tokens;
    if fits(prose.clone()) {
        units.push(prose);
        return;
    }
    let source = &document[prose.clone()];
    let words: Vec<Range<usize>> = source
        .split_whitespace()
        .map(|word| {
            let start = prose.start + (word.as_ptr() as usize - source.as_ptr() as usize);
            start..start + word.len()
        })
        .collect();
    let mut first = 0usize;
    // Sentences come back with normalized whitespace; count their words to find
    // them in the document.
    for sentence in text::split_sentences(source) {
        let next = (first + sentence.split_whitespace().count()).min(words.len());
        let Some(last) = words[first..next].last() else {
            continue;
        };
        // Keep the indentation in front of the first word.
        let mut start = if first == 0 {
            prose.start
        } else {
            words[first].start
        };
        if !fits(start..last.end) {
            for index in first + 1..next {
                if !fits(start..words[index].end) {
                    units.push(start..words[index - 1].end);
                    start = words[index].start;
                }
            }
        }
        units.push(start..last.end);
        first = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_oversized_paragraph_without_losing_placeholders() {
        let input = format!(
            "{} [[FROZEN_BLOCK_0]] {}",
            "word ".repeat(1000).trim_end(),
            "word ".repeat(1000).trim_end()
        );
        let chunks = split(&input, 128);
        assert!(chunks.len() > 1);
        assert!(chunks
            .iter()
            .all(|chunk| text::estimate_tokens(&chunk.text) <= 128));
        // One long paragraph must come back as one paragraph.
        assert_eq!(join(&chunks), input);
    }

    #[test]
    fn rejoining_preserves_paragraphs_lists_and_indentation() {
        let list = (0..60)
            .map(|i| format!("- item number {i} has a few words\n  - nested item {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let prose = "This sentence is ordinary. ".repeat(60);
        let input = format!(
            "# Title\n\nShort opening.\n\n{list}\n\n    indented continuation\n\n{}",
            prose.trim_end()
        );
        for budget in [40, 90, 300] {
            let chunks = split(&input, budget);
            assert!(chunks.len() > 1);
            assert_eq!(join(&chunks), input, "budget {budget}");
        }
    }

    #[test]
    fn heading_is_not_left_at_the_end_of_a_chunk() {
        let body = "Plain words fill this paragraph. ".repeat(10);
        let input = format!(
            "{}\n\n## Second section\n\n{}",
            body.trim_end(),
            body.trim_end()
        );
        let chunks = split(&input, 95);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[1].text.starts_with("## Second section"));
        assert_eq!(join(&chunks), input);
    }

    #[test]
    fn small_document_is_returned_untouched() {
        let input = "  Leading space.\n\n\n\nTrailing newline.\n";
        assert_eq!(
            split(input, 1000),
            vec![Chunk {
                separator: String::new(),
                text: input.into()
            }]
        );
    }

    #[test]
    fn oversized_paragraphs_keep_their_lines() {
        let long = "This sentence is rather ordinary. ".repeat(40);
        let long = long.trim_end();
        for input in [
            format!("{long} Run this:\n[[FROZEN_BLOCK_0]]\nAfterwards it is done."),
            format!("## Section\n{long}"),
            format!("Title\n=====\n{long}"),
            format!("1. Item\n\n   {long}\n\n\n\n2. Next"),
            format!("- top\n  - {long}\n    continued\n  - {long}"),
            format!("Hard  break.  \n{long}\nnext line\twith a tab"),
        ] {
            for budget in [1, 40, 200] {
                let chunks = split(&input, budget);
                assert!(chunks.len() > 1);
                assert_eq!(join(&chunks), input, "budget {budget}");
            }
        }
    }

    #[test]
    fn random_documents_rejoin_exactly() {
        use rand::{Rng, SeedableRng};
        const PARTS: &[&str] = &[
            " ",
            "  ",
            "\n",
            "\n\n",
            "\n \n",
            "\t",
            "\u{a0}",
            "\u{2028}",
            "- ",
            "1. ",
            "# ",
            "| ",
            "word",
            "Two words.",
            "é",
            "日本語",
            "! ",
            "? ",
            "\"",
            "'",
            "[[QUOTE_0]]",
            ". A",
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for _ in 0..3000 {
            let length = rng.gen_range(1..50);
            let input: String = (0..length)
                .map(|_| PARTS[rng.gen_range(0..PARTS.len())])
                .collect();
            for budget in [1, 5, 12] {
                let chunks = split(&input, budget);
                if chunks.len() > 1 {
                    assert_eq!(join(&chunks), input.trim_end(), "{input:?} at {budget}");
                }
            }
        }
    }
}
