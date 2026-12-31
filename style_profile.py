#!/usr/bin/env python3
# Licensed under the PolyForm Noncommercial License 1.0.0.
# Copyright (c) 2026 Nicolas Pepin (npepin@umiquity.com).
# See LICENSE.md for full license text and terms.
"""How an author's measurements vary, and how a text compares with them.

`measurements.style_profile` in a fingerprint holds, as plain JSON:
- the average and spread of each metric over segments of the corpus,
- how often the author uses common words, next to a group of reference writers,
- how the author's own text and the reference writers' text score (calibration).

`config.style_metrics.json` defines what is compared. `config.style_reference.json` holds
the reference writers' statistics (see `scripts/build_style_reference.py`).
`MCP-Rust/src/style_profile.rs` is the Rust counterpart; change both together.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

from utils import split_paragraphs, split_sentences, words

Measure = Callable[[str], Dict[str, Any]]
Values = Dict[str, Any]

VERSION = 2
_FOLDER = Path(__file__).resolve().parent
DEFINITIONS: Dict[str, Any] = json.loads((_FOLDER / "config.style_metrics.json").read_text(encoding="utf-8"))
METRICS: List[Dict[str, Any]] = DEFINITIONS["metrics"]
# What says how certain, how often or how many is measured but never scored; see the definitions.
SCORED_METRICS = [metric for metric in METRICS if metric.get("scored", True)]
MEANING_WORDS = frozenset(DEFINITIONS["meaning_words"])
FREE_WORDS = frozenset(DEFINITIONS["free_words"])
STYLE_WORDS: List[str] = DEFINITIONS["free_words"] + DEFINITIONS["bound_words"]
SECTIONS: List[str] = sorted(DEFINITIONS["section_weights"])


# Function: Read the reference writers' statistics; the user's own private file replaces the bundled one.
def load_reference() -> Dict[str, Any]:
    name = "config.style_reference.private.json"
    own = [folder / name for folder in (Path.cwd(), _FOLDER) if (folder / name).exists()]
    path = own[0] if own else _FOLDER / "config.style_reference.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference.get("word_order") != STYLE_WORDS or reference.get("metric_order") != [m["name"] for m in METRICS]:
        raise ValueError(f"{path.name} does not match config.style_metrics.json; rebuild it with scripts/build_style_reference.py")
    return reference


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _variance(values: Sequence[float]) -> float:
    average = _mean(values)
    return _mean([(value - average) ** 2 for value in values])


def _at(value: Any, path: Sequence[str]) -> Any:
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


# Function: Extract the compared values from one text.
def text_values(text: str, measure: Measure) -> Values:
    return measured_values(text, measure)[1]


# Function: Measure a text; return the measurements and the compared values.
def measured_values(text: str, measure: Measure) -> tuple[Dict[str, Any], Values]:
    # The measurements count only straight apostrophes; many texts have curly ones.
    text = text.replace("\u2019", "'")
    measured = measure(text)
    metrics: Dict[str, float] = {}
    for metric in METRICS:
        value = _at(measured, metric["measured"])
        if "index" in metric:
            value = value[metric["index"]] if isinstance(value, list) and metric["index"] < len(value) else None
        metrics[metric["name"]] = _number(value) or 0.0
    tokens = [token.lower() for token in words(text)]
    counts = dict.fromkeys(STYLE_WORDS, 0)
    for token in tokens:
        if token in counts:
            counts[token] += 1
    scale = 1000.0 / max(1, len(tokens))
    return measured, {
        "words_total": len(tokens),
        "metrics": metrics,
        "words": {word: count * scale for word, count in counts.items()},
    }


# Function: Split text into paragraphs, cutting very long ones between sentences.
def _pieces(text: str) -> List[tuple[int, str]]:
    limit = DEFINITIONS["segment_words"]
    pieces: List[tuple[int, str]] = []
    for paragraph in split_paragraphs(text):
        size = len(words(paragraph))
        if size <= 2 * limit:
            if size:
                pieces.append((size, paragraph))
            continue
        group: List[str] = []
        count = 0
        for sentence in split_sentences(paragraph):
            group.append(sentence)
            count += len(words(sentence))
            if count >= limit:
                pieces.append((count, " ".join(group)))
                group, count = [], 0
        if count:
            pieces.append((count, " ".join(group)))
    return pieces


# Function: Cut pieces into segments of at least `size` words; a short rest is dropped.
def _segments(pieces: Sequence[tuple[int, str]], size: int) -> List[str]:
    segments: List[str] = []
    group: List[str] = []
    count = 0
    for length, piece in pieces:
        group.append(piece)
        count += length
        if count >= size:
            segments.append("\n\n".join(group))
            group, count = [], 0
    return segments


def _spaced(items: Sequence[Any], limit: int) -> List[Any]:
    if len(items) <= limit:
        return list(items)
    return [items[index * len(items) // limit] for index in range(limit)]


# Function: Measure segments of a corpus, grouped in consecutive parts ("folds").
def corpus_values(text: str, measure: Measure) -> List[Dict[str, List[Values]]]:
    pieces = _pieces(text)
    total = sum(size for size, _ in pieces)
    count = max(1, min(DEFINITIONS["folds"], total // DEFINITIONS["segment_words"]))
    folds: List[List[tuple[int, str]]] = [[] for _ in range(count)]
    seen = 0
    for size, piece in pieces:
        folds[min(count - 1, seen * count // max(1, total))].append((size, piece))
        seen += size
    limit = max(1, DEFINITIONS["max_segments"] // count)
    return [
        {
            str(length): [text_values(segment, measure) for segment in _spaced(_segments(fold, length), limit)]
            for length in DEFINITIONS["lengths"]
        }
        for fold in folds
    ]


# Function: Summarize the author's segments as averages, spreads and word habits.
def _summarize(segments: Sequence[Values], reference: Dict[str, Any]) -> Dict[str, Any]:
    prior = DEFINITIONS["typical_passages"]
    count = len(segments)
    metrics = {}
    for metric in METRICS:
        name = metric["name"]
        observed = [segment["metrics"][name] for segment in segments]
        # A few segments say little about spread, so the reference writers' spread steadies it.
        spread = math.sqrt((count * _variance(observed) + prior * reference["metric_spread"][name] ** 2) / (count + prior))
        metrics[name] = {"mean": _mean(observed), "spread": max(spread, 1e-4)}
    word_rates = {}
    # The fewer segments there are, the larger a difference must be to count as a habit.
    needed = max(DEFINITIONS["habit_above"], 2.0 / math.sqrt(count))
    for word in STYLE_WORDS:
        others, spread = reference["words"][word]
        rate = _mean([segment["words"][word] for segment in segments])
        gap = (rate - others) / spread
        word_rates[word] = {
            "author": rate, "others": others, "spread": spread,
            "use": "more" if gap >= needed else "less" if gap <= -needed else "typical",
        }
    return {"metrics": metrics, "frequent_words": word_rates}


# Function: Read a target range; a range that excludes the measured average is a person's edit.
def _target_range(targets: Any, metric: Dict[str, Any]) -> tuple[float, float] | None:
    found = _at(targets, metric["target"]) if "target" in metric else None
    if not isinstance(found, dict):
        return None
    low, high = _number(found.get("min")), _number(found.get("max"))
    return (low, high) if low is not None and high is not None and low <= high else None


# Function: Score each section between 0 and 1. `targets` moves the goal where a person edited it.
def section_scores(profile: Dict[str, Any], values: Values, targets: Any = None) -> Dict[str, float]:
    cap = DEFINITIONS["cap"]
    distances: Dict[str, List[float]] = {}
    for metric in SCORED_METRICS:
        gap = metric_gap(profile, values, metric, targets)
        if gap is not None:
            distances.setdefault(metric["section"], []).append(min(abs(gap), cap) / cap)
    scores = {section: 1.0 - _mean(gaps) for section, gaps in distances.items()}
    dot = own = other = 0.0
    for word, habit in profile["frequent_words"].items():
        if word in MEANING_WORDS:
            continue
        a = (habit["author"] - habit["others"]) / habit["spread"]
        b = (values["words"].get(word, 0.0) - habit["others"]) / habit["spread"]
        dot, own, other = dot + a * b, own + a * a, other + b * b
    length = math.sqrt(own) * math.sqrt(other)
    scores["frequent_words"] = (1.0 + dot / length) / 2.0 if length > 0 else 0.5
    return scores


# Function: Express one metric's difference in units of the author's own variation.
def metric_gap(profile: Dict[str, Any], values: Values, metric: Dict[str, Any], targets: Any = None) -> float | None:
    usual = profile["metrics"].get(metric["name"])
    if usual is None:
        return None
    goal = usual["mean"]
    span = _target_range(targets, metric)
    if span is not None and not span[0] <= goal <= span[1]:
        goal = (span[0] + span[1]) / 2.0
    return (values["metrics"][metric["name"]] - goal) / (usual["spread"] * _length_factor(values))


# Function: Shorter texts vary more than the segments that the spread was measured on.
def _length_factor(values: Values) -> float:
    return math.sqrt(max(DEFINITIONS["segment_words"] / max(1, values["words_total"]), 0.25))


# Function: Combine the default section weights with those in the fingerprint.
def section_weights(validators: Any) -> Dict[str, float]:
    weights = {section: float(weight) for section, weight in DEFINITIONS["section_weights"].items()}
    given = None
    for key in ("weights", "scoring_weights"):
        found = validators.get(key) if isinstance(validators, dict) else None
        if isinstance(found, dict) and found:
            given = found
            break
    stated: Dict[str, List[float]] = {}
    for name in sorted(given or {}):
        value = _number(given[name])
        if value is None or value < 0:
            continue
        lowered = name.lower()
        for keyword, sections in DEFINITIONS["weight_names"].items():
            if keyword in lowered:
                for section in sections:
                    stated.setdefault(section, []).append(value)
    average = _mean([_mean(values) for values in stated.values()])
    if average > 0:
        for section, values in stated.items():
            weights[section] *= min(_mean(values) / average, 3.0)
    return weights


def combine(scores: Dict[str, float], weights: Dict[str, float]) -> float:
    total = sum(weights.get(section, 0.0) for section in scores)
    if total <= 0:
        return _mean(list(scores.values()))
    return sum(score * weights.get(section, 0.0) for section, score in scores.items()) / total


def _calibration_entry(rows: Sequence[Dict[str, float]]) -> tuple[Dict[str, float], float]:
    weights = section_weights(None)
    means = {section: _mean([row[section] for row in rows]) for section in SECTIONS}
    return means, math.sqrt(_variance([combine(row, weights) for row in rows]))


# Function: Score the author's unseen segments and the reference writers' passages.
def _calibrate(folds: List[Dict[str, List[Values]]], profile: Dict[str, Any], reference: Dict[str, Any]) -> Dict[str, Any]:
    segment = str(DEFINITIONS["segment_words"])
    prior = DEFINITIONS["typical_passages"]
    partial = []
    for index in range(len(folds)):
        rest = [values for other, fold in enumerate(folds) if other != index for values in fold[segment]]
        partial.append(_summarize(rest, reference) if rest else None)
    result = {}
    for length in map(str, DEFINITIONS["lengths"]):
        typical = reference["typical_scores"][length]
        rows = [
            section_scores(part, values)
            for part, fold in zip(partial, folds) if part is not None
            for values in fold[length]
        ]
        author, author_spread = dict(typical["author"]), typical["author_spread"]
        if rows:
            means, spread = _calibration_entry(rows)
            share = len(rows) / (len(rows) + prior)
            author = {section: share * means[section] + (1 - share) * author[section] for section in SECTIONS}
            author_spread = math.sqrt(share * spread ** 2 + (1 - share) * author_spread ** 2)
        passages = [section_scores(profile, passage) for passage in reference_passages(reference, length)]
        others, others_spread = _calibration_entry(passages)
        result[length] = {
            "segments": len(rows), "passages": len(passages),
            "author": author, "author_spread": author_spread,
            "others": others, "others_spread": others_spread,
        }
    return result


# Function: Rebuild the reference writers' passages from their compact form.
def reference_passages(reference: Dict[str, Any], length: str) -> List[Values]:
    return [
        {
            "words_total": row["words_total"],
            "metrics": dict(zip(reference["metric_order"], row["metrics"])),
            "words": dict(zip(reference["word_order"], row["words"])),
        }
        for row in reference["passages"][length]
    ]


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    return round(value, 5) if isinstance(value, float) else value


# Function: Build the author profile, or None when the corpus is too small.
def build_profile(text: str, measure: Measure, reference: Dict[str, Any] | None = None) -> Dict[str, Any] | None:
    reference = reference or load_reference()
    folds = corpus_values(text, measure)
    segments = [values for fold in folds for values in fold[str(DEFINITIONS["segment_words"])]]
    if len(segments) < DEFINITIONS["min_segments"]:
        return None
    profile = _summarize(segments, reference)
    return _rounded({
        "version": VERSION,
        "reference": reference["name"],
        "segment_words": DEFINITIONS["segment_words"],
        "segments": len(segments),
        **profile,
        "calibration": _calibrate(folds, profile, reference),
    })


# Function: List the freely chosen words that the author uses unusually often or rarely.
def word_habits(profile: Dict[str, Any], limit: int = 12) -> Dict[str, List[str]]:
    ranked = sorted(
        ((abs(habit["author"] - habit["others"]) / habit["spread"], word)
         for word, habit in profile["frequent_words"].items() if word in FREE_WORDS and habit["use"] != "typical"),
        key=lambda item: (-item[0], item[1]),
    )
    chosen: Dict[str, List[str]] = {"more": [], "less": []}
    for _, word in ranked:
        use = profile["frequent_words"][word]["use"]
        if len(chosen[use]) < limit:
            chosen[use].append(word)
    return {"uses_more_than_most_writers": chosen["more"], "uses_less_than_most_writers": chosen["less"]}


# Function: Return a fingerprint's profile when this version can read it.
def usable_profile(fingerprint: Any) -> Dict[str, Any] | None:
    profile = _at(fingerprint, ("measurements", "style_profile"))
    try:
        if profile["version"] != VERSION or not profile["metrics"] or not profile["frequent_words"]:
            return None
        numbers = [(usual["mean"], usual["spread"]) for usual in profile["metrics"].values()]
        numbers += [(habit["author"], habit["others"], habit["spread"]) for habit in profile["frequent_words"].values()]
        for length, entry in profile["calibration"].items():
            numbers.append((entry["segments"], entry["passages"], entry["author_spread"], entry["others_spread"], int(length)))
            numbers += [tuple(entry[group][section] for section in SECTIONS) for group in ("author", "others")]
        valid = profile["calibration"] and all(_number(value) is not None for row in numbers for value in row)
        # Every difference is divided by a spread; it comes last in the rows of the first two kinds.
        count = len(profile["metrics"]) + len(profile["frequent_words"])
        return profile if valid and all(row[-1] > 0 for row in numbers[:count]) else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


# Function: Leave out what a forced narrative person changes on purpose.
def without_person(profile: Dict[str, Any]) -> Dict[str, Any]:
    metrics, person = DEFINITIONS["person_metrics"], DEFINITIONS["person_words"]
    return {
        **profile,
        "metrics": {name: usual for name, usual in profile["metrics"].items() if name not in metrics},
        "frequent_words": {word: habit for word, habit in profile["frequent_words"].items() if word not in person},
    }


# Function: Find the score that separates the author from other writers at a text length.
def separation(profile: Dict[str, Any], words_total: int, weights: Dict[str, float]) -> Dict[str, float]:
    points = []
    for length, entry in sorted(profile["calibration"].items(), key=lambda item: int(item[0])):
        points.append((float(length), [
            combine(entry["author"], weights), combine(entry["others"], weights),
            entry["author_spread"], entry["others_spread"],
            float(entry["segments"] + DEFINITIONS["typical_passages"]), float(max(1, entry["passages"])),
        ]))
    at = min(max(float(words_total), points[0][0]), points[-1][0])
    values = points[-1][1]
    for (low, first), (high, second) in zip(points, points[1:]):
        if low <= at <= high:
            share = math.log(at / low) / math.log(high / low)
            values = [a + share * (b - a) for a, b in zip(first, second)]
            break
    author, others, author_spread, others_spread, segments, passages = values
    return {
        "author": author, "others": others, "threshold": (author + others) / 2.0,
        "variance": max((author_spread ** 2 + others_spread ** 2) / 2.0, 1e-6),
        # How far the threshold itself could be off, given the number of texts behind it.
        "threshold_error": math.sqrt(author_spread ** 2 / segments + others_spread ** 2 / passages) / 2.0,
        "shortest": points[0][0],
    }


# Function: Turn a score into the chance that this author, not a reference writer, wrote the text.
def match_probability(score: float, words_total: int, limits: Dict[str, float]) -> Dict[str, Any]:
    gap = max(0.0, limits["author"] - limits["others"])

    def chance(distance: float) -> float:
        # Below the shortest calibrated length there is less evidence than the calibration assumes.
        odds = distance * gap / limits["variance"] * min(1.0, words_total / limits["shortest"])
        return 1.0 / (1.0 + math.exp(-max(-4.6, min(4.6, odds))))

    distance = score - limits["threshold"]
    error = 1.645 * limits["threshold_error"]
    probability = chance(distance)
    return {
        "probability": probability,
        "probability_percent": round(probability * 100.0, 2),
        "confidence_interval_90": [round(chance(distance - error), 4), round(chance(distance + error), 4)],
        "calibration": {
            "method": "author_and_reference_writers",
            "compliance_score": score,
            "threshold": limits["threshold"],
            "typical_author_score": limits["author"],
            "typical_score_of_other_writers": limits["others"],
            "token_count": words_total,
        },
    }


# Function: Find common words that a text uses clearly more or less than the author would.
def _word_differences(profile: Dict[str, Any], values: Values, limit: int = 4) -> Dict[str, List[Dict[str, Any]]]:
    total = values["words_total"]
    found: Dict[str, List[tuple[float, str, Dict[str, Any]]]] = {"use_more": [], "use_less": []}
    for word, habit in profile["frequent_words"].items():
        if word not in FREE_WORDS:
            continue
        expected = habit["author"] * total / 1000.0
        actual = values["words"].get(word, 0.0) * total / 1000.0
        strength = (actual - expected) / math.sqrt(max(expected, 0.5))
        if abs(strength) < DEFINITIONS["flag_above"] or abs(actual - expected) < 1.5:
            continue
        found["use_less" if strength > 0 else "use_more"].append((-abs(strength), word, {
            "word": word, "expected_count": round(expected, 1), "actual_count": round(actual),
        }))
    return {key: [entry for _, _, entry in sorted(items, key=lambda item: item[:2])[:limit]] for key, items in found.items()}


# Function: Compare a text with a fingerprint's author profile.
def compare(fingerprint: Dict[str, Any], profile: Dict[str, Any], values: Values) -> Dict[str, Any]:
    targets = fingerprint.get("targets")
    total = values["words_total"]
    sections = section_scores(profile, values, targets)
    # A forced narrative person leaves a section out; the threshold must leave it out too.
    weights = {
        section: weight for section, weight in section_weights(fingerprint.get("validators")).items() if section in sections
    }
    score = combine(sections, weights)
    limits = separation(profile, total, weights)
    # The targets say how a text should read; only the measurements say who wrote it.
    measured_score = combine(section_scores(profile, values), weights)

    weight_sum = sum(weights.values()) or 1.0
    sizes: Dict[str, int] = {}
    for metric in SCORED_METRICS:
        sizes[metric["section"]] = sizes.get(metric["section"], 0) + 1
    deltas: List[Dict[str, Any]] = []
    for metric in SCORED_METRICS:
        gap = metric_gap(profile, values, metric, targets)
        if gap is None or abs(gap) <= DEFINITIONS["flag_above"]:
            continue
        name, section = metric["name"], metric["section"]
        actual, span = values["metrics"][name], _target_range(targets, metric)
        if span is not None and span[0] <= actual <= span[1]:
            continue
        cap = DEFINITIONS["cap"]
        deltas.append({
            "metric": name,
            "diff": weights[section] * min(abs(gap), cap) / cap / sizes[section] / weight_sum,
            "actual": actual,
            "target": {"min": span[0], "max": span[1]} if span is not None else profile["metrics"][name]["mean"],
            "spreads_away": gap,
        })
    differences = _word_differences(profile, values)
    if any(differences.values()):
        deltas.append({
            "metric": "frequent_words",
            "diff": weights["frequent_words"] * (1.0 - sections["frequent_words"]) / weight_sum,
            **differences,
        })
    deltas.sort(key=lambda delta: (-delta["diff"], delta["metric"]))
    return {
        "score": score,
        "deltas": deltas,
        "method": "style_profile",
        "section_scores": sections,
        "threshold": limits["threshold"],
        "typical_scores": {"author": limits["author"], "other_writers": limits["others"]},
        "style_match_probability": match_probability(measured_score, total, limits),
    }


# Function: Say in whole numbers how often a passage should have what can be counted.
def count_goals(
    fingerprint: Dict[str, Any], profile: Dict[str, Any], measured: Dict[str, Any], values: Values,
    leave_out: Sequence[str] = (), ranges: Dict[str, Sequence[float]] | None = None, limit: int = 6,
) -> List[Dict[str, Any]]:
    targets = fingerprint.get("targets")
    found = []
    for metric in METRICS:
        name = metric["name"]
        gap = metric_gap(profile, values, metric, targets) if "count" in metric and name not in leave_out else None
        if gap is None:
            continue
        size = _number(_at(measured, ("totals", "total_sentences_est"))) if metric["per"] == "sentences" else values["words_total"] / metric["per"]
        usual, now = profile["metrics"][name], values["metrics"][name]
        # The gap was divided by the spread at this length, so this turns it back into a range.
        spread = usual["spread"] * _length_factor(values)
        span = _target_range(targets, metric)
        low, high = usual["mean"] - spread, usual["mean"] + spread
        if span is not None and not span[0] <= usual["mean"] <= span[1]:
            low, high = span
        # The controller varies some goals from chunk to chunk.
        low, high = (ranges or {}).get(name, (low, high))
        least, most, has = (_whole(max(0.0, rate) * (size or 0.0)) for rate in (low, high, now))
        if not least <= has <= most:
            found.append((-abs(gap), name, {"count": metric["count"], "now": has, "min": least, "max": most}))
    return [goal for _, _, goal in sorted(found, key=lambda item: item[:2])[:limit]]


def _whole(value: float) -> int:
    return math.floor(value + 0.5)


# Function: Tell whether a passage clearly reads like the author already.
def already_fits(fingerprint: Dict[str, Any], profile: Dict[str, Any], values: Values, bar: Dict[str, float]) -> Dict[str, float] | None:
    if values["words_total"] < bar["min_words"] or profile["segments"] < bar["min_corpus_segments"]:
        return None
    result = compare(fingerprint, profile, values)
    match = result["style_match_probability"]
    gaps = [abs(metric_gap(profile, values, metric, fingerprint.get("targets")) or 0.0) for metric in SCORED_METRICS]
    # Every condition must hold; see "Keeping passages that already fit" in the README for the test behind them.
    if (
        result["score"] < max(result["typical_scores"]["author"], result["threshold"])
        or match["confidence_interval_90"][0] < bar["min_probability"]
        or max(gaps) > bar["max_spreads_away"]
    ):
        return None
    return {"score": round(result["score"], 4), "probability": round(match["probability"], 4)}


# Function: List target ranges that exclude the measured average; scoring treats them as edits.
def edited_targets(fingerprint: Dict[str, Any], profile: Dict[str, Any]) -> List[str]:
    edited = []
    for metric in METRICS:
        span = _target_range(fingerprint.get("targets"), metric)
        if span is not None and not span[0] <= profile["metrics"][metric["name"]]["mean"] <= span[1]:
            edited.append(".".join(metric["target"]))
    return edited


# Function: Widen the ranges a model wrote so that they include the measured averages.
def reconcile_targets(fingerprint: Dict[str, Any], profile: Dict[str, Any]) -> List[str]:
    changed = edited_targets(fingerprint, profile)
    for metric in METRICS:
        if "target" in metric and ".".join(metric["target"]) in changed:
            found = _at(fingerprint["targets"], metric["target"])
            usual = round(profile["metrics"][metric["name"]]["mean"], 5)
            found["min"], found["max"] = min(found["min"], usual), max(found["max"], usual)
    return changed


# Function: Summarize several writers as the reference that profiles are compared with.
def build_reference(name: str, writers: Dict[str, List[Dict[str, List[Values]]]], passages_per_writer: int = 4) -> Dict[str, Any]:
    writers = dict(sorted(writers.items()))
    segment = str(DEFINITIONS["segment_words"])
    pooled = {writer: [values for fold in folds for values in fold[segment]] for writer, folds in writers.items()}
    count = len(writers)
    word_stats = {}
    for word in STYLE_WORDS:
        rates = {writer: [values["words"][word] for values in segments] for writer, segments in pooled.items()}
        average = _mean([_mean(items) for items in rates.values()])
        spread = math.sqrt(_mean([_mean([(rate - average) ** 2 for rate in items]) for items in rates.values()]))
        # Very rare words would otherwise dominate the comparison.
        word_stats[word] = [average, spread + 0.15]
    metric_spread = {
        metric["name"]: math.sqrt(_mean([
            _variance([values["metrics"][metric["name"]] for values in segments]) for segments in pooled.values()
        ])) for metric in METRICS
    }
    names = [metric["name"] for metric in METRICS]
    passages = {}
    for length in map(str, DEFINITIONS["lengths"]):
        rows = []
        for folds in writers.values():
            for values in _spaced([values for fold in folds for values in fold[length]], passages_per_writer):
                rows.append({
                    "words_total": values["words_total"],
                    "metrics": [float(f"{values['metrics'][name]:.4g}") for name in names],
                    "words": [round(values["words"][word], 2) for word in STYLE_WORDS],
                })
        passages[length] = rows
    reference = {
        "name": name, "writers": sorted(writers), "metric_spread": metric_spread, "words": word_stats,
        "metric_order": names, "word_order": STYLE_WORDS, "passages": passages,
    }
    # How well an author's unseen text usually scores, for corpora too small to show it.
    typical = {}
    for length in map(str, DEFINITIONS["lengths"]):
        rows = []
        for folds in writers.values():
            for index in range(len(folds)):
                rest = [values for other, fold in enumerate(folds) if other != index for values in fold[segment]]
                if rest:
                    part = _summarize(rest, reference)
                    rows.extend(section_scores(part, values) for values in folds[index][length])
        means, spread = _calibration_entry(rows)
        typical[length] = {"author": means, "author_spread": spread}
    reference["typical_scores"] = typical
    return _rounded(reference)
