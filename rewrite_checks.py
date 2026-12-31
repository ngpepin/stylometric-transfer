#!/usr/bin/env python3
# Licensed under the PolyForm Noncommercial License 1.0.0.
# Copyright (c) 2026 Nicolas Pepin (npepin@umiquity.com).
# See LICENSE.md for full license text and terms.
"""Model-free checks of a rewrite against its source.

`meaning_changes` lines up the sentences of both texts and reports where a number, a name,
a negation, a certainty or a scope differs, and which sentences were dropped or added.
`banned_uses` finds words that the fingerprint bans. The checks only report: a flag means
"compare these two sentences", not "this is wrong", and no flag is no proof of sameness.

`config.rewrite_checks.json` holds the word lists. `MCP-Rust/src/rewrite_checks.rs` is the
Rust counterpart; change both together.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

from utils import split_paragraphs, split_sentences

LISTS: Dict[str, Any] = json.loads((Path(__file__).resolve().parent / "config.rewrite_checks.json").read_text(encoding="utf-8"))
KINDS = ("number", "name", "negation", "certainty", "scope", "dropped", "added")
MIN_CONTENT_WORDS = 3

_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*[^\W\d_]*|[^\W\d_][^\W_]*(?:['-][^\W_]+)*")
_PLACEHOLDER_RE = re.compile(r"\[\[[A-Z][A-Z0-9_]*_\d+\]\]")
_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL_RE = re.compile(r"https?://\S+")
_LIST_MARK_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_STRAIGHT = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})


class _Sentence:
    """One sentence with everything that is compared."""

    def __init__(self, text: str, english: bool) -> None:
        self.text = text
        tokens = [(match.group(), match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]
        lowered = [token.lower() for token, _, _ in tokens]
        ignored = LISTS["ignored_words"]
        self.content = {_stem(word) for word in lowered if len(word) > 2 and word[0].isalpha() and word not in ignored}
        self.digits: Set[str] = set()
        self.number_words: Set[str] = set()
        for word in lowered:
            if word[0].isdecimal():
                self.digits.add(re.match(r"\d+(?:[.,]\d+)*", word).group().replace(",", ""))
            elif english:
                self.number_words |= _number_words(word)
        self.words: Set[str] = set(lowered)
        # A capital letter after a small letter and a space or comma marks a name.
        self.names = {
            _without_possessive(token)
            for (before, _, end), (token, start, _) in zip(tokens, tokens[1:])
            if english and token[0].isupper() and len(token) > 1 and not token.startswith("I'")
            and before[-1].islower() and text[end:start] in (" ", ", ")
        }
        # So does one at the start of a sentence, when a name follows it.
        if len(tokens) > 1 and tokens[0][0][0].isupper() and lowered[0] not in ignored and _without_possessive(tokens[1][0]) in self.names:
            self.names.add(_without_possessive(tokens[0][0]))
        followed = list(zip(lowered, lowered[1:] + [""]))
        # "not only" negates nothing, and "each other" does not mean every one.
        self.words -= {word for word, after in followed if word == "each" and after == "other"}
        self.negated = {
            word for word, after in followed
            if (word in LISTS["negation"] and not (word == "not" and after in ("only", "just", "merely"))) or word.endswith("n't")
        }
        self.negation_like = self.words & set(LISTS["negation_like"])
        # "could see" and "could not" are about ability, and "May 2020" is a month.
        self.certainty = {
            word for word, after in followed if word in LISTS["certainty"]
            and not (word == "could" and after in LISTS["ability_verbs"]) and not (word == "may" and (after[:1].isdecimal() or after == "of"))
        }


def _stem(word: str) -> str:
    for suffix in LISTS["suffixes"]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _without_possessive(word: str) -> str:
    return word[:-2] if word.endswith("'s") else word


def _number_words(word: str) -> Set[str]:
    parts = [LISTS["numbers"].get(part) for part in word.split("-")]
    if len(parts) == 2 and all(parts) and len(parts[0]) == 2 and parts[0][1] == "0" and len(parts[1]) == 1:
        return {parts[0][0] + parts[1]}
    return {part for part in parts if part}


# Function: Split Markdown prose into sentences, without headings, tables, links and placeholders.
def _sentences(text: str) -> List[str]:
    # A backslash at the end of a line is a line break in Markdown.
    text = text.translate(_STRAIGHT).replace("\\\n", "\n")
    text = _URL_RE.sub("", _LINK_RE.sub(r"\1", _PLACEHOLDER_RE.sub("", text)))
    found = []
    for paragraph in split_paragraphs(text):
        block: List[str] = []
        blocks = [block]
        for line in paragraph.splitlines():
            if line.lstrip().startswith(("#", "|")):
                continue
            if _LIST_MARK_RE.match(line):
                block = []
                blocks.append(block)
            block.append(_LIST_MARK_RE.sub("", line))
        for lines in blocks:
            found += [sentence for sentence in split_sentences(" ".join(lines)) if re.search(r"[^\W\d_]{2}", sentence)]
    return found


def is_english(text: str) -> bool:
    tokens = [match.group().lower() for match in _TOKEN_RE.finditer(text)]
    common = sum(token in LISTS["english_words"] for token in tokens)
    return common >= LISTS["english_share"] * max(1, len(tokens))


# How many sentences may correspond to how many, and what each choice costs.
_MOVES = ((1, 1, 0.0), (1, 2, 0.08), (2, 1, 0.08), (2, 2, 0.16), (1, 3, 0.16), (3, 1, 0.16), (1, 0, 0.62), (0, 1, 0.62))
_BAND = 25


# Function: Collect the content words of one, two and three sentences in a row.
def _runs(sentences: List[_Sentence]) -> Dict[int, List[Set[str]]]:
    return {
        size: [set().union(*(sentence.content for sentence in sentences[i:i + size])) for i in range(len(sentences) - size + 1)]
        for size in (1, 2, 3)
    }


# Function: Line up two lists of sentences by the words they share, keeping their order.
def _align(source: List[_Sentence], rewrite: List[_Sentence]) -> List[tuple[Sequence[int], Sequence[int]]]:
    n, m = len(source), len(rewrite)
    a_words, b_words = _runs(source), _runs(rewrite)
    cost = {(0, 0): 0.0}
    came: Dict[tuple[int, int], tuple[int, int]] = {}
    band = _BAND + abs(n - m)
    for i in range(n + 1):
        centre = i * m // max(n, 1)
        for j in range(max(0, centre - band), min(m, centre + band) + 1):
            if (i, j) not in cost:
                continue
            for x, y, penalty in _MOVES:
                if i + x > n or j + y > m:
                    continue
                distance = 0.0
                if x and y:
                    a, b = a_words[x][i], b_words[y][j]
                    distance = (1.0 - 2.0 * len(a & b) / (len(a) + len(b)) if a or b else 0.0) * max(x, y)
                total = cost[i, j] + distance + penalty
                if total < cost.get((i + x, j + y), float("inf")) - 1e-9:
                    cost[i + x, j + y] = total
                    came[i + x, j + y] = (i, j)
    groups = []
    at = (n, m)
    while at != (0, 0):
        before = came[at]
        groups.append((range(before[0], at[0]), range(before[1], at[1])))
        at = before
    return groups[::-1]


# Function: Take a sentence out of its group when the other side says nothing of the kind.
def _separate(
    groups: List[tuple[Sequence[int], Sequence[int]]], source: List[_Sentence], rewrite: List[_Sentence]
) -> List[tuple[Sequence[int], Sequence[int]]]:
    found: List[tuple[Sequence[int], Sequence[int]]] = []
    for left, right in groups:
        if not left or not right or len(left) + len(right) == 2:
            found.append((left, right))
            continue
        a, b = (set().union(*(texts[i].content for i in side)) for texts, side in ((source, left), (rewrite, right)))
        lost = [i for i in left if len(left) > 1 and _foreign(source[i].content, b)]
        new = [j for j in right if len(right) > 1 and _foreign(rewrite[j].content, a)]
        if len(lost) == len(left) or len(new) == len(right):
            lost, new = [], []
        found.append(([i for i in left if i not in lost], [j for j in right if j not in new]))
        found += [([i], []) for i in lost] + [([], [j]) for j in new]
    return found


def _foreign(content: Set[str], other: Set[str]) -> bool:
    return len(content) >= MIN_CONTENT_WORDS and len(content & other) <= LISTS["foreign_share"] * len(content)


class _Group:
    """The sentences on one side of an aligned pair, taken together."""

    def __init__(self, sentences: Sequence[_Sentence]) -> None:
        self.text = " ".join(sentence.text for sentence in sentences)
        for field in ("content", "digits", "number_words", "words", "names", "negated", "negation_like", "certainty"):
            setattr(self, field, set().union(*(getattr(sentence, field) for sentence in sentences)))


def _joined(values: Set[str]) -> str:
    return ", ".join(sorted(values))


def _negation_change(a: _Group, b: _Group) -> str | None:
    def softened(one: _Group, other: _Group) -> bool:
        # "not possible" and "impossible" say the same.
        return bool(other.negated or other.negation_like) or any(
            word.startswith(prefix) and _stem(word[len(prefix):]) in one.content
            for word in other.words for prefix in LISTS["negation_prefixes"] if len(word) > len(prefix) + 2
        )

    if a.negated and not softened(a, b):
        return f"lost: {_joined(a.negated)}"
    if b.negated and not softened(b, a):
        return f"new: {_joined(b.negated)}"
    return None


# Function: Report words of one kind that only one side has, unless the other side has a near equivalent.
def _presence_change(a: Set[str], b: Set[str], a_like: Set[str], b_like: Set[str]) -> str | None:
    if a and not b_like:
        return f"lost: {_joined(a)}"
    if b and not a_like:
        return f"new: {_joined(b)}"
    return None


def _certainty_change(a: _Group, b: _Group) -> str | None:
    like = set(LISTS["certainty_like"])
    return _presence_change(a.certainty, b.certainty, a.certainty | a.words & like, b.certainty | b.words & like)


def _scope_change(a: _Group, b: _Group) -> str | None:
    strict = set(LISTS["scope_strict"])
    changes = []
    for words in LISTS["scope"].values():
        in_a, in_b = a.words & set(words), b.words & set(words)
        change = _presence_change(in_a & strict, in_b & strict, in_a, in_b)
        if change:
            changes.append(change)
    return "; ".join(changes) or None


# Function: List the sentences whose meaning may have changed in a rewrite.
def meaning_changes(source: str, rewrite: str) -> List[Dict[str, str]]:
    english = is_english(source)
    before = [_Sentence(sentence, english) for sentence in _sentences(source)]
    after = [_Sentence(sentence, english) for sentence in _sentences(rewrite)]
    words_before = set().union(*(sentence.words for sentence in before))
    words_after = set().union(*(sentence.words for sentence in after))
    # A word that also occurs in small letters is not a name.
    small = {token for sentence in before + after for token in _TOKEN_RE.findall(sentence.text) if token[0].islower()}
    names = {name for sentence in before + after for name in sentence.names if name.lower() not in small}
    digits_before = set().union(*(sentence.digits | sentence.number_words for sentence in before))
    digits_after = set().union(*(sentence.digits | sentence.number_words for sentence in after))
    reported_names: Set[str] = set()
    found: List[Dict[str, str]] = []

    def report(kind: str, detail: str, a: str, b: str) -> None:
        found.append({"kind": kind, "detail": detail, "source": a, "rewrite": b})

    for left, right in _separate(_align(before, after), before, after):
        a, b = _Group([before[i] for i in left]), _Group([after[j] for j in right])
        if not left or not right:
            if len((a if left else b).content) >= MIN_CONTENT_WORDS:
                report("dropped" if left else "added", "", a.text, b.text)
            continue
        known_a, known_b = a.digits | a.number_words, b.digits | b.number_words
        lost, new = known_a - known_b, known_b - known_a
        # Written-out numbers come and go in idioms; report them only when one replaces another.
        if (lost & a.digits) or (new & b.digits) or (lost and new):
            report("number", "; ".join(f"{label}: {_joined(values)}" for label, values in (("lost", lost), ("new", new)) if values), a.text, b.text)
        if english:
            in_a = {name for name in names if name in a.names or _mentions(a, name)}
            in_b = {name for name in names if name in b.names or _mentions(b, name)}
            lost = {name for name in in_a - in_b if (in_b - in_a) or not _known(name, words_after)}
            new = {name for name in in_b - in_a if (in_a - in_b) or not _known(name, words_before)}
            if (lost | new) - reported_names:
                reported_names |= {name for name in lost | new if not _known(name, words_after & words_before)}
                report("name", "; ".join(f"{label}: {_joined(values)}" for label, values in (("lost", lost), ("new", new)) if values), a.text, b.text)
            for kind, change in (
                ("negation", _negation_change(a, b)),
                ("certainty", _certainty_change(a, b)),
                ("scope", _scope_change(a, b)),
            ):
                if change:
                    report(kind, change, a.text, b.text)
    return found


def _mentions(group: _Group, name: str) -> bool:
    return any(_without_possessive(token) == name for token in _TOKEN_RE.findall(group.text))


def _known(name: str, words: Set[str]) -> bool:
    return name.lower() in words or name.lower() + "'s" in words


# Function: Split Markdown into sentences that can be found and replaced in place, with their positions.
def sentence_spans(text: str) -> List[tuple[int, int]]:
    spans = []
    start = at = 0
    while at < len(text):
        if not text[at].isspace():
            at += 1
            continue
        end = at
        while end < len(text) and text[end].isspace():
            end += 1
        gap, rest = text[at:end], text[end:end + 8]
        new_line = "\n" in gap and (gap.count("\n") > 1 or rest.startswith(("#", "|", ">")) or bool(_LIST_MARK_RE.match(rest)))
        # A heading ends with its line.
        new_line = new_line or ("\n" in gap and text[text.rfind("\n", 0, at) + 1:at].startswith("#"))
        ends = at > start and text[at - 1] in ".!?" and (rest[:1] in "\"'([" or (rest[:1].isascii() and (rest[:1].isupper() or rest[:1].isdigit())))
        if new_line or ends or end == len(text):
            if at > start:
                spans.append((start, at))
            start = end
        at = end
    if at > start:
        spans.append((start, at))
    return spans


# Function: Collect the words and phrases that a fingerprint bans.
def banned_terms(fingerprint: Dict[str, Any]) -> List[str]:
    lexicon = fingerprint.get("lexicon")
    terms: List[str] = []
    for key in ("avoid_words", "avoid_phrases"):
        found = lexicon.get(key) if isinstance(lexicon, dict) else None
        found = [found] if isinstance(found, str) else found
        terms += [term.strip() for term in found if isinstance(term, str)] if isinstance(found, list) else []
    return sorted({_plain(term) for term in terms if any(char.isalnum() for char in term)})


# Function: Lower the case and straighten the quotes without moving any character.
def _plain(text: str) -> str:
    return "".join(char.lower() if len(char.lower()) == 1 else char for char in text.translate(_STRAIGHT))


# Function: Find banned words and phrases in a text, sentence by sentence.
def banned_uses(text: str, terms: Sequence[str]) -> List[Dict[str, Any]]:
    plain = _plain(text)
    found = []
    for start, end in sentence_spans(text):
        sentence = plain[start:end]
        used = [term for term in terms if _occurs(sentence, term)]
        if used:
            found.append({"start": start, "end": end, "sentence": text[start:end], "terms": used})
    return found


def _occurs(text: str, term: str) -> bool:
    at = text.find(term)
    while at >= 0:
        before, after = text[at - 1:at], text[at + len(term):at + len(term) + 1]
        # A whole word: no letter or digit touches a letter or digit at either end.
        if not (before.isalnum() and term[0].isalnum()) and not (after.isalnum() and term[-1].isalnum()):
            return True
        at = text.find(term, at + 1)
    return False


# Function: Put corrected sentences in place of those with banned words; keep any that would do harm.
def replace_banned(text: str, uses: Sequence[Dict[str, Any]], corrected: Dict[int, str], terms: Sequence[str]) -> tuple[str, List[int]]:
    replaced = []
    for number in range(len(uses), 0, -1):
        use, sentence = uses[number - 1], corrected.get(number)
        if not isinstance(sentence, str) or not sentence.strip() or "\n\n" in sentence:
            continue
        old, new = use["sentence"], sentence.strip()
        size = len(new.split()) / max(1, len(old.split()))
        if (
            banned_uses(new, terms) or not 0.5 <= size <= 2.0
            or sorted(_PLACEHOLDER_RE.findall(old)) != sorted(_PLACEHOLDER_RE.findall(new))
            or [change for change in meaning_changes(old, new) if change["kind"] not in ("dropped", "added")]
        ):
            continue
        text = text[:use["start"]] + new + text[use["end"]:]
        replaced.append(number)
    return text, sorted(replaced)


# Different words are counted in stretches of this many words.
_WINDOW = 100
_FIRST_PERSON = frozenset(("i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"))
_LOWERED_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


# Function: Measure the habits that rewriting tends to flatten.
def habits(text: str) -> Dict[str, float]:
    text = text.translate(_STRAIGHT)
    tokens = _LOWERED_RE.findall(text.lower())
    total = max(1, len(tokens))
    lengths = [len(_LOWERED_RE.findall(sentence.lower())) for sentence in split_sentences(text)]
    lengths = [length for length in lengths if length]
    average = sum(lengths) / max(1, len(lengths))
    spread = (sum((length - average) ** 2 for length in lengths) / max(1, len(lengths))) ** 0.5
    windows = [len(set(tokens[at:at + _WINDOW])) for at in range(0, len(tokens) - _WINDOW + 1, 10)]
    endings = ("n't", "'re", "'ve", "'ll", "'d", "'m")
    return {
        "contractions": 1000.0 * sum(token.endswith(endings) for token in tokens) / total,
        "first_person": 1000.0 * sum(token in _FIRST_PERSON or token.startswith(("i'", "we'")) for token in tokens) / total,
        "questions": 1000.0 * text.count("?") / total,
        "vocabulary_width": sum(windows) / max(1, len(windows)),
        "sentence_variety": spread / average if average else 0.0,
    }


# Function: Compare what the draft had with what the rewrite still has.
def removed_habits(source: str, rewrite: str, author: Dict[str, float], asked_for: Sequence[str] = ()) -> List[Dict[str, Any]]:
    limits = LISTS["habits"]
    total = len(_LOWERED_RE.findall(source.lower()))
    if total < limits["min_words"]:
        return []
    before, after = habits(source), habits(rewrite)
    rows = []
    for name, had in before.items():
        left = after[name]
        if name == "vocabulary_width":
            clear = had - left >= limits["vocabulary_width_lost"]
        elif name == "sentence_variety":
            clear = left < had * limits["sentence_variety_left"]
        else:
            clear = had * total / 1000.0 >= limits["min_count"] - 1e-9 and left < had * limits["share_left"]
        row: Dict[str, Any] = {"habit": name, "draft": round(had, 2), "rewrite": round(left, 2)}
        if name in author:
            row["author"] = round(author[name], 2)
        closer = name in author and abs(left - author[name]) < abs(had - author[name])
        row["change"] = "kept" if not clear else "removed_as_asked" if name in asked_for else "removed_as_author_writes" if closer else "removed"
        rows.append(row)
    return rows


# Function: Find runs of whole prose paragraphs, each long enough to be judged on its own.
def prose_passages(text: str, min_words: int) -> List[tuple[int, int]]:
    passages: List[tuple[int, int]] = []
    run: List[tuple[int, int, int]] = []
    in_code = False

    def close_run() -> None:
        first = len(passages)
        start = count = None
        for begin, end, size in run:
            start, count = (begin, 0) if start is None else (start, count)
            count += size
            if count >= min_words:
                passages.append((start, end))
                start = None
        if start is not None and len(passages) > first:
            # A short rest is judged together with the passage before it.
            passages[-1] = (passages[-1][0], run[-1][1])
        run.clear()

    at = 0
    for block in re.split(r"(\n[^\S\n]*\n\s*)", text):
        begin, at = at, at + len(block)
        if not block.strip():
            continue
        lines = block.splitlines()
        fences = sum(line.lstrip().startswith(("```", "~~~")) for line in lines)
        special = in_code or fences or not _PLACEHOLDER_RE.sub("", block).strip() or any(
            line.startswith(("#", "|", ">", "    ", "\t")) or _LIST_MARK_RE.match(line) or (line.strip() and not line.strip("=- \t"))
            for line in lines
        )
        if fences % 2:
            in_code = not in_code
        if special:
            close_run()
        else:
            run.append((begin, at, len(_LOWERED_RE.findall(block.lower()))))
    close_run()
    return passages
