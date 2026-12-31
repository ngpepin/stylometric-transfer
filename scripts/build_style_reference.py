#!/usr/bin/env python3
# Licensed under the PolyForm Noncommercial License 1.0.0.
# Copyright (c) 2026 Nicolas Pepin (npepin@umiquity.com).
# See LICENSE.md for full license text and terms.
"""Build the reference that author profiles are compared with.

Give at least three writers, each as NAME=PATH. PATH is a text or Markdown file, or a
folder of them. The result holds statistics only: rates, spreads and word counts, no text.

    python3 scripts/build_style_reference.py "First writer=texts/first" \\
        "Second writer=texts/second" "Third writer=texts/third.txt"

The default output, config.style_reference.private.json, is ignored by git and replaces the
bundled reference for new fingerprints. Fingerprints made before keep the one they have.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import apply_fingerprint as af  # noqa: E402
import style_profile  # noqa: E402

MIN_WRITERS = 3
MIN_WORDS = 10_000


# Function: Read one writer's prose, without headings or Project Gutenberg notices.
def read_writer(path: Path) -> str:
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in (".txt", ".md"))
    texts = []
    for file in files:
        text = file.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").lstrip("\ufeff")
        start = re.search(r"\*\*\* ?START OF.*?\*\*\*", text)
        end = re.search(r"\*\*\* ?END OF", text)
        if start and end:
            # The title page and the table of contents come first.
            text = text[start.end():end.start()]
            text = text[len(text) // 20:]
        paragraphs = [" ".join(p.split()) for p in af.split_paragraphs(text)]
        paragraphs = [p for p in paragraphs if not p.isupper() and not re.match(r"(?i)^(chapter|book|part|adventure)\b.{0,60}$", p)]
        texts.append(af.filter_author_voice_text("\n\n".join(paragraphs)))
    return "\n\n".join(texts)


def measure_writer(text: str) -> list:
    return style_profile.corpus_values(text, af.compute_measurements)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("writers", nargs="+", metavar="NAME=PATH")
    parser.add_argument("--name", default="own-reference", help="name stored with every profile")
    parser.add_argument("--out", type=Path, default=ROOT / "config.style_reference.private.json")
    args = parser.parse_args()

    corpora = {}
    for item in args.writers:
        name, separator, path = item.partition("=")
        if not separator or not Path(path).exists():
            parser.error(f"expected NAME=PATH with an existing path, got: {item}")
        corpora[name.strip()] = read_writer(Path(path))
        size = len(af.words(corpora[name.strip()]))
        print(f"{name.strip()}: {size:,} words")
        if size < MIN_WORDS:
            parser.error(f"{name.strip()} has {size:,} words; at least {MIN_WORDS:,} are needed")
    if len(corpora) < MIN_WRITERS:
        parser.error(f"at least {MIN_WRITERS} writers are needed, got {len(corpora)}")

    with ProcessPoolExecutor(max_workers=min(len(corpora), 6)) as pool:
        measured = dict(zip(corpora, pool.map(measure_writer, corpora.values())))
    reference = style_profile.build_reference(args.name, measured)
    # One line per entry keeps the file readable without making it long.
    lines = []
    for key, value in reference.items():
        if key in ("metric_spread", "words", "passages"):
            inner = ",\n".join(f"    {json.dumps(name, ensure_ascii=False)}: {json.dumps(item)}" for name, item in value.items())
            lines.append(f"  {json.dumps(key)}: {{\n{inner}\n  }}")
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}")
    args.out.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
