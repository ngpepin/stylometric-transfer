# stylometric-transfer

> Interpretable stylometric profiling and controlled style transfer, available as Python tools and a standalone Rust MCP server.

`stylometric-transfer` turns a corpus of writing into an explicit, editable JSON style fingerprint. It combines deterministic linguistic measurements with LLM-assisted synthesis and rewriting, so users can apply consistent writing styles to new documents while preserving meaning and inspecting deviations from the intended style.

Unlike model fine-tuning or opaque embedding-based approaches, the fingerprint is a versionable artifact containing measurable style characteristics, targets, lexical preferences, rhetorical templates and rewrite constraints. It can be inspected, revised, reused and compared across documents.

![Example stylometric fingerprint visualization](./media/fingerprint-example.png)

*An example fingerprint (output from `show_fingerprint.py`).*

## Choose an implementation

The project comes in two versions. They share the fingerprint format, so a fingerprint made with one works with the other.

- **Python tools** (this folder): command-line programs and a local web API. Start at [Installation](#installation).
- **Rust MCP server** ([`MCP-Rust/`](MCP-Rust/README.md)): one executable for AI agents, which also works from the command line. Start at the [Rust README](MCP-Rust/README.md), or follow the [step-by-step walkthrough](MCP-Rust/WALKTHROUGH.md).

**New here?** The [starter example](examples/quickstart/README.md) takes you through a first run of either version with a ready-made fingerprint and a short draft.

| | Python implementation (repository root) | Rust implementation ([`MCP-Rust/`](MCP-Rust/README.md)) |
| --- | --- | --- |
| Primary use | Corpus analysis, research, document processing and configurable workflows | Agent integration, portable deployment and fast local processing |
| Interfaces | Python CLI, local REST API, GUI harness and HTML visualization | Standalone CLI and Model Context Protocol (MCP) server over stdio or local HTTP |
| Configuration | External JSON configuration, prompts and linguistic resources | Embedded style resources; optional external LLM connection configuration |
| Runtime | Python and its dependencies | Compiled Rust executable; no Python runtime dependency |
| Feature coverage | Established reference implementation | Core pipeline implemented; some Python-specific heuristics and workflows remain outstanding |
| Model roster | Optional chunk rotation via `--roster [N]` | Operator-configured providers; optional per-request activation, ordering and seed |
| Architecture | [Python architecture](ARCHITECTURE.md) | [Rust architecture](MCP-Rust/ARCHITECTURE.md) |

Both implementations follow the same conceptual workflow: measure a corpus, synthesize a JSON fingerprint, apply the fingerprint to new text, and score the resulting style compliance. Exact feature and output parity is not assumed.

### Python: start here for research and configurable workflows

- [`fingerprint_style.py`](fingerprint_style.py): extract a fingerprint from a writing corpus.
- [`apply_fingerprint.py`](apply_fingerprint.py): rewrite Markdown under explicit style constraints.
- [`fingerprint_api.py`](fingerprint_api.py): local REST endpoints for fingerprint creation, application, rating and similarity.
- [`fingerprint_api_harness.py`](fingerprint_api_harness.py): interactive API demonstration and testing.
- [`show_fingerprint.py`](show_fingerprint.py): standalone HTML fingerprint visualization.
- [`prompts.json`](prompts.json), `config.*` and `scripts/`: editable prompts, linguistic resources, tunables and launchers.

For installation, configuration and usage, continue with the Python reference sections below.

### Rust MCP: start here for agent integration

[`MCP-Rust/`](MCP-Rust/) contains `stylometric-mcp`, an independently runnable Rust implementation intended for MCP clients such as Hermes and OpenClaw. Its nine MCP tools are `fingerprint`, `refresh_profile`, `apply`, `rate`, `similarity`, `get_fingerprint`, `parse_humanizer_guidelines`, `get_roster` and `get_token_usage`. Clients can discover allowed models and enable, disable, reorder or seed model rotation per rewrite request without restarting the server. It also provides direct fingerprinting, rewriting and schema-validation commands.

From the repository root, build and inspect the server:

```bash
cargo build --manifest-path MCP-Rust/Cargo.toml --release
./MCP-Rust/target/release/stylometric-mcp tools
```

Alternatively, run `MCP-Rust/install-update.sh` to build or update the executable without starting a server. Use `MCP-Rust/run-server.sh` for a separate HTTP health check, or add `--keep-running` to leave that server running. `stylometric-transfer.sh` starts the built executable from any folder and passes its arguments on.

On Linux, `MCP-Rust/install-service.sh` makes the server available to Claude Code, Hermes and other MCP clients at one local address. It starts for the first request and ends after 30 idle minutes, so it uses no memory at rest. It can also [load a local model on demand](MCP-Rust/README.md#loading-a-local-model-on-demand), after checking that the GPU has enough free memory. See [One service for all clients](MCP-Rust/README.md#one-service-for-all-clients-linux-systemd).

An OpenAI-compatible LLM endpoint or a [Claude plan](#using-your-claude-plan-instead-of-an-api-key) is required for normal fingerprint synthesis and rewriting; deterministic rating and similarity do not require inference. The Rust executable embeds prompts, tunables, spelling rules and lexical resources rather than depending on the Python source tree at runtime. It never embeds credentials: supply them in a [`config.llm.private.json`](#configuration) in the working directory, or with `--config`. Until the settings are filled in, the server still starts and tells the MCP client what is missing.

#### MCP-backed shell wrappers

```bash
./scripts/apply_fingerprint_MCP.sh -f fingerprint.json -i draft.md -o styled.md -v --metrics
./scripts/show_fingerprint_MCP.sh fingerprint.json -o dashboard.html
```

Both wrappers launch a private stdio MCP subprocess, initialize it, discover its tools, report progress on stderr, and shut it down when finished or interrupted. Progress is emitted to stderr as each stage completes, including input preparation, protected regions, chunk counts, model selection, rewrite attempts, estimated prompt tokens, HTTP responses, retry backoff, compliance scores, post-processing and dashboard output. A heartbeat reports elapsed time during long tool calls. Prompt planning reserves fingerprint and instruction overhead, reports actual rejection reasons, and subdivides oversized chunks within configured recovery limits. Successful guideline parses are cached locally and invalidated when guideline content, prompt resources or provider identity changes. See the MCP-Rust README for context-window configuration. No listening port or agent registration is required. The release executable is built offline on first use if missing; rebuild it after changing Rust sources. `STYLO_MCP_BIN` selects an alternative executable and `STYLO_MCP_TIMEOUT` sets the tool-request timeout in seconds (default 3600).

If the Rust server is [installed as a service](MCP-Rust/README.md#one-service-for-all-clients-linux-systemd), the apply wrapper can use it instead of starting its own: set `STYLO_MCP_URL=http://127.0.0.1:8791/mcp`. It starts a private server when the service does not answer within 5 seconds. It also does so with `--roster`, `--max-prompt-tokens`, `--debug` or a settings file other than the `config.llm.json` in this folder, because the service works with the settings it read when it started. A call that fails in the service is reported and not repeated. The details of each model request are then in the log of the service, not on stderr. The show wrapper always uses a private server.

The apply wrapper uses the Rust `apply` tool and writes Markdown and a JSON deviations report. It supports the reference CLI's file arguments, narrative voice, fiction mode, perplexity, seeds, roster, prompt budget and retry count. The wrapper also accepts custom tunables, separate LLM and deterministic spelling overrides, guideline toggles and custom retry thresholds. Guideline LLM parsing and rewriting use MCP; deterministic guideline filtering, regex parsing and optional metrics use the reference Python helpers. `--debug` displays provider rewrite responses and the MCP result. Optional humanization metrics use the existing Python metric functions. Exact rewrite parity is not guaranteed.

The show wrapper retrieves the fingerprint through `get_fingerprint` using a temporary private store, then uses the existing Python HTML renderer. It supports the original dashboard arguments, including `--open`, and requires no LLM calls. Neither wrapper modifies the original fingerprint.

For optional model rotation, use `./scripts/apply_fingerprint_MCP.sh -f fingerprint.json -i draft.md --roster 42`. The wrapper loads the [model roster](#model-roster) and explicitly enables rotation. Direct MCP clients instead discover available models via `get_roster` and send `roster_enabled`, `roster` and/or `roster_seed` to `apply`. Set `roster_enabled: false` alongside `roster_file` in the Rust server connection configuration for opt-in rotation. See the [Rust roster documentation](MCP-Rust/README.md#dynamic-roster-control-through-mcp).

On the November 27, 2026 synthetic benchmark, the expanded Rust implementation achieved 3.17x faster cold CLI rating and 4.30x faster persistent MCP rating than Python compliance scoring, with identical scores on that fixture. These figures exclude LLM inference and do not establish universal performance or feature parity.

### Documentation map

| Document | Scope |
| --- | --- |
| [Starter example](examples/quickstart/README.md) | First run with either version, using a sample fingerprint and draft |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Python architecture, pipeline, configuration and interfaces |
| [MCP-Rust/README.md](MCP-Rust/README.md) | Rust build, CLI, MCP tools and configuration |
| [MCP-Rust/ARCHITECTURE.md](MCP-Rust/ARCHITECTURE.md) | Rust internals and implementation differences |
| [MCP-Rust/WALKTHROUGH.md](MCP-Rust/WALKTHROUGH.md) | Step-by-step Hermes integration |
| [MCP-Rust/BENCHMARKS.md](MCP-Rust/BENCHMARKS.md) | Reproducible performance comparisons and limitations |
| [MCP-Rust/AGENTS.md](MCP-Rust/AGENTS.md) | Rust development guidance and remaining parity gaps |
| [API specification](api/swagger/openapi.yaml) | Python REST API contract |

Comments and contributions are welcome.

---
## License

PolyForm Noncommercial License 1.0.0. This project is licensed under the **PolyForm Noncommercial License 1.0.0** (see `LICENSE.md`).

Key points:
- Noncommercial only: Use, modification, and redistribution are permitted for noncommercial purposes.
- Commercial use requires permission: Any commercial use (including paid products or services incorporating this code) requires explicit permission from the author.
- Attribution required: Redistribution or use of substantial portions of this project must include clear credit and preserve the license/notice requirements described in `LICENSE.md`.

For commercial use, contact the author to discuss potential participation and/or licensing.

---
## Table of Contents

- [Overview](#overview)
- [Concepts & Terminology](#concepts--terminology)
- [Features](#features)
- [Python architecture](#python-architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [1. Building a Style Fingerprint](#1-building-a-style-fingerprint)
  - [2. Applying a Fingerprint](#2-applying-a-fingerprint)
  - [3. Local HTTP API](#3-local-http-api)
  - [4. API GUI Harness](#4-api-gui-harness)
- [Output Files](#output-files)
- [Testing](#testing)
- [Style Model Schema](#style-model-schema)
- [Ethics and Intended Use](#ethics-and-intended-use)
- [Roadmap](#roadmap)
- [References](#references)

---

## Overview

The project implements a two-stage pipeline:

1. **Stylometric profiling**  
   Quantitative analysis of an author’s corpus to construct a structured **style fingerprint** (JSON)

2. **Author-conditioned style transfer**  
   Rewriting new text to conform to that fingerprint while preserving meaning

The system integrates:
- Local statistical measurement (sentence length, punctuation rates, paragraph structure, etc.)
- LLM-based synthesis into an explicit style model
- Constraint-driven rewriting using that model

This is a practical implementation of:

> **Stylometric profiling + controlled author-style transfer**

---

## Concepts & Terminology

| Term | Meaning |
|------|---------|
| **Stylometry** | Quantitative analysis of writing style (measurable signals, not semantics). |
| **Stylometric profile** | A feature-based summary of an author’s style derived from a corpus. |
| **Style fingerprint** | The explicit JSON artifact that encodes style measurements, targets, and controls. |
| **Style transfer** | Rewriting text to match a fingerprint while preserving meaning. |
| **Author‑conditioned generation** | Generating new text guided by a fingerprint rather than a raw prompt alone. |
| **Measurements** | Observed statistics from the corpus (e.g., sentence length histograms, punctuation rates). |
| **Targets** | Desired ranges or qualitative goals derived from measurements (used in rewriting). |
| **Lexicon** | Preferred/avoided words and phrases; soft or hard constraints. |
| **Templates** | Rhetorical or syntactic patterns (openers, transitions, paragraph moves). |
| **Controls** | Priority/strictness and rewrite policies that govern tradeoffs. |
| **Validators** | Checks and weights used to score compliance or detect deviations. |
| **Deviations** | Structured report of where the model could not comply or had to adjust. |
| **Control normalization** | Deterministic de‑duplication of `rewrite_policy` clauses and token filtering for `priority_order`. |
| **Humanizer rules** | General guidelines (from `general-guidelines.md`) filtered for conflicts with the fingerprint. |
| **Tunables** | Runtime configuration (`config.tunables.json`) that shapes filtering, retries, chunking, and metrics. |
| **Entity blacklist** | Names/places/orgs list used to suppress proper‑name phrases during phrase validation. |
| **Lexical avoidance list** | Common words the author rarely uses (treated as soft avoids). |
| **Fiction vs non‑fiction** | Classification that determines whether multi‑word quotes are rewritten or preserved. |
| **Chunking** | Splitting large inputs to fit the model context, then reconciling outputs. |
| **Style retry** | Optional delta‑feedback loop that re‑prompts if compliance score is low. |
| **Humanization metrics** | Quantitative, research‑grounded signals used to score “human‑likeness.” |

In research terms, the system performs:
- Feature-based stylometric profiling from real corpus statistics
- Interpretable, constraint‑driven rewriting/generation
- Conflict‑aware humanization aligned with explicit style constraints

---

## Features

The detailed features, installation, configuration, usage and testing sections that follow document the Python reference implementation unless explicitly stated otherwise. Rust-specific instructions are maintained in [MCP-Rust/README.md](MCP-Rust/README.md).

- Accepts `.zip` / `.tar*` archives of writing corpora
- Reads `.txt`, `.md`, `.rst`, `.html`, `.docx` (via `python-docx`)
- Computes statistical measurements locally:
  - Sentence length distributions
  - Paragraph structure
  - Punctuation rates
  - Contraction and dash usage
  - US vs Canadian spelling heuristic (English-only)
  - Common n-grams
  - Function-word profile and stance signals (hedging/boosting/pronouns)
  - Sentence-opener and transition templates (top patterns)
  - Rare-word signals (words the author rarely uses)
  - One-sentence paragraph rate / paragraph rhythm
  - Rhetorical move rates (claim/evidence/counterpoint/concession/synthesis)
  - Paragraph cadence (opening/closing sentence length stats)
  - Epistemic stance bands (speculative/probabilistic/assertive/directive)
  - Syntax texture (subordinate/parenthetical/appositive rates)
  - Discourse marker positions (start vs mid-sentence)
  - Repetition signals (bigram/trigram repeat rates)
- Records how the author varies from passage to passage and which common words they use more or less than other writers, and calibrates the style score on the author's own text
- Produces a **comprehensive JSON style profile**
- Rewrites Markdown with:
  - Instructions to preserve meaning, including how certain, how often and how much each statement claims
  - A check of every sentence against the draft that lists possible changes of meaning, such as a lost "not" or another number (it misses some; read the result before you use it)
  - A search for banned words, which sends only the sentences concerned back for correction
  - Whole-number goals ("9 semicolons now, 3 to 6 is normal") for what can be counted
  - Passages that already clearly read like the author left as they are
  - A report of what the rewrite took out of the draft, such as contractions or questions
  - Structural fidelity
  - Deviation reporting
  - Optional style-compliance retry with delta feedback
  - Precedence of the author's measured habits over general writing rules
  - Deterministic normalization of verbose rewrite policies and noisy priority orders before use
- Filters out blockquotes, reference sections, footnotes and citation markers from style measurements and excerpts, preserving them verbatim during rewrite. Copyright, terms and privacy notices are not filtered out: remove them from your corpus, and check them after a rewrite.
- Strips embedded BASE64 images before sending prompts to the LLM and re-embeds them in output
- Exposes a local HTTP API (`make`/`apply`/`rate`) backed by GUID-tracked fingerprint files
  - Includes a fingerprint-to-fingerprint `similarity` method for profile comparison diagnostics
- Compatible with OpenAI (works with OpenAI, Azure OpenAI, vLLM, etc.)
- Interpretable, editable, versionable style models

---

## Python architecture

The diagram below describes the Python implementation only. See [ARCHITECTURE.md](ARCHITECTURE.md) for the detailed Python design and [MCP-Rust/ARCHITECTURE.md](MCP-Rust/ARCHITECTURE.md) for the independent Rust architecture.

```
corpus.tar.gz
      │
      ▼
[fingerprint_style.py]
      │
      ├─ local statistical analysis
      ├─ representative excerpts
      └─ LLM synthesis
      │
      ▼
style_fingerprint.json
      │
      ▼
[apply_fingerprint.py]
      │
      ├─ local measurement of input
      ├─ constraint-driven rewriting
      └─ deviation audit
      │
      ▼
rewritten_text.styled.md

HTTP text
      │
      ▼
[fingerprint_api.py]
      │
      ├─ POST /make  -> fingerprint_style.py + GUID store
      ├─ POST /apply -> apply_fingerprint.py
      └─ POST /rate  -> local probabilistic style scoring
         POST /similarity -> local fingerprint similarity scoring
```

---

## Installation

### Requirements

- Python 3.9+
- `requests`
- `python-docx` (optional, for `.docx` corpora)
- `rich` (optional, for a formatted `--license` text)

```bash
pip install requests python-docx
```

`requirements.txt` lists these and PyInstaller. The build scripts `deploy/Linux/build.sh` and `deploy/Windows/build.bat` use it to turn `fingerprint_style.py` and `apply_fingerprint.py` into stand-alone programs in `dist/`. They replace an existing `dist/` and `build/` folder.

---

## Configuration

Your LLM settings go in **`config.llm.private.json`**, next to `config.llm.json`:

```json
{
  "api_key": "sk-...",
  "base_url": "https://api.openai.com/v1",
  "model": "gpt-4.1-mini"
}
```

- `config.llm.json` is a tracked template that holds placeholders. Leave it as it is; there is nothing to rename or copy.
- Whatever you put in the private file overrides the template, setting by setting. Settings you leave out keep the template's values, such as `max_tokens`, `temperature`, `timeout_seconds` and the retry limits.
- Git ignores every `*.private.json`, so your key stays out of commits.
- For a server that needs no key, such as Ollama or llama.cpp, set `"api_key": ""`.
- Over HTTP, `reasoning_effort` is sent only when `think` is `true`.
- To use a Claude plan without any key, see the next section.

The same rule covers the model roster and any LLM settings file you pass with `-c`: `NAME.private.json` overrides the `NAME.json` beside it. It does not cover the other files, such as `config.tunables.json`.

The tools check these settings before they start. If one that your provider needs is missing or still holds template text, the command-line tools stop with an error (exit code 2 in Python, 1 in Rust) and say what to fill in, and in which file. The HTTP API answers `/make` and `/apply` with status 503, and the Rust server tells the MCP client. Setting values are never shown.

### Using your Claude plan instead of an API key

If you have [Claude Code](https://code.claude.com/docs) installed and are signed in to it with your Claude account, both the Python tools and the Rust MCP server can send their requests through that sign-in. No API key or endpoint is needed; usage counts towards your plan's limits.

1. Sign in once: run `claude` in a terminal and use `/login`.
2. Put this in `config.llm.private.json`:

```json
{
  "provider": "claude_code",
  "model": "claude-opus-5-6",
  "reasoning_effort": "medium",
  "max_tokens": "auto",
  "timeout_seconds": 1800,
  "max_retries": 3
}
```

- `provider`: `claude_code`, or `openai_compatible` (the default when it is left out). Roster entries can set it too; an entry with its own `base_url` and no `provider` uses HTTP.
- `reasoning_effort`: `low`, `medium`, `high`, `xhigh` or `max`; other values are rejected. Leave it out for the model's default. `"think": false` selects the lowest effort, because some Claude models always think.
- `max_tokens` includes the model's thinking. `"auto"` takes the limits from the model; see [How much is rewritten in one go](#how-much-is-rewritten-in-one-go). An answer that reaches it is discarded and the text is split into smaller pieces.
- `temperature` has no effect: Claude Code has no such setting. Reports record it as `null`.
- `claude_command`: full path of the `claude` program. Only needed when it is neither on `PATH` nor in `~/.local/bin`.
- `local_server`: how the Rust version loads a local model on demand; see the [Rust README](MCP-Rust/README.md#loading-a-local-model-on-demand). The Python version ignores it and needs a model server that is already running.
- `ANTHROPIC_API_KEY` and similar variables are removed for these requests, because Claude Code would otherwise use them and bill an API account.
- Requests run without tools, MCP servers, settings, memory or project files, so a document that mentions `@some/file` does not pull that file in.
- When the plan's limit is reached, the run stops if nothing has been rewritten yet. Otherwise the remaining chunks keep their original text and are listed in the deviations report.
- The sign-in is for your own use. Do not offer it to other people through the HTTP API or the HTTP MCP server.

### How much is rewritten in one go

A document goes to the model whole when it fits, and is cut into chunks only when it doesn't. The limits come from the model:

| Setting | A number | `"auto"` |
| --- | --- | --- |
| `max_prompt_tokens` | Your own upper limit for the prompt | What the model's context leaves after the answer. This is also the default |
| `max_tokens` | Your own upper limit for the answer, including any thinking | The longest answer the model can give, or half its context if only that is known |

The tools ask the server for these limits once per run: llama.cpp, vLLM, OpenRouter, Ollama (for a model that is loaded) and the Anthropic API report them. Claude Code reports them with an answer, so a short question is sent first, but only for texts of more than about 9,000 words; for shorter ones, limits that every Claude model has are enough. OpenAI's own API does not report limits. There, `max_prompt_tokens` falls back to `max_tokens`, so set both numbers yourself.

The largest chunk is the smallest of these:

- half of `max_tokens`, because an answer with its thinking and report took about 1.6 times the tokens of its source;
- the room that the fingerprint and instructions leave in the prompt;
- what can be answered within `timeout_seconds`, at `chunking.min_tokens_per_second` (25 source tokens per second). **For long documents, raise `timeout_seconds`:** 1800 allows about 25,000 words in one go;
- `chunking.max_input_tokens`, if you set it.

If an answer to a large chunk cannot be used, the chunk is split and tried again.

In a test with a 5,600-word text, one chunk used less than half the input tokens of three chunks and an eighth of those of eleven. The number of chunks had no clear effect on how well the meaning was kept: two runs with the same setting differed more than the settings did.

### Model roster

`--roster` sends each chunk of a document to the next model in a list. Put your list in `config.llm.roster.private.json`; the tracked `config.llm.roster.json` shows the format. Your list replaces the template's list as a whole. With a roster, a document is cut into at least as many chunks as there are models, if it has enough paragraphs.

```json
{
  "roster": [
    {"model": "gpt-4.1"},
    {"provider": "openai_compatible", "base_url": "http://localhost:11434/v1", "api_key": "", "model": "qwen3.5:9b"}
  ]
}
```

Entries may override `provider`, `model`, `base_url`, `api_key`, `temperature`, token limits, retry/backoff fields, and `think`/`reasoning_effort`. Whatever an entry leaves out comes from your LLM settings.

### Notes

- Lookup for `config.llm.json` and its private file: the current working directory if either is there, otherwise the directory containing the Python scripts. The roster files are found the same way.
- `config.tunables.json` can override humanizer conflict thresholds (same search path as config.llm.json)
- `fingerprint_api.py` uses the same config search behavior as the CLI tools and forwards settings to existing entry points (`fingerprint_style.py`, `apply_fingerprint.py`)
- `max_prompt_tokens` and `max_tokens` limit [how much is rewritten in one go](#how-much-is-rewritten-in-one-go) (a number or `"auto"`; override the first per run with `--max-prompt-tokens`)
- `max_retries`, `backoff_base_seconds`, and `backoff_max_seconds` control exponential backoff retries for transient LLM errors. A timeout is repeated only once; after that, a smaller chunk is tried
- `base_url` should be the API root (no `/chat/completions`)
- Any OpenAI-compatible endpoint can be used, or your [Claude plan](#using-your-claude-plan-instead-of-an-api-key)
- Lower temperature is recommended for consistency
- Prompt templates are stored in `prompts.json` next to the Python scripts and are loaded at runtime (includes the `validate_phrases` template used for common-phrase validation)
- Optional `lexicon_hints.json` (in the current folder, else next to the scripts) can provide preferred or avoided phrases for fingerprinting
- Optional `config.avoid.txt` (in the current folder, else next to the scripts) lists words or phrases to always avoid; it is merged into the fingerprint lexicon and given to the model as a ban. The finished text is [searched for them](#checks-after-a-rewrite)
- Optional `config.common_words.txt` (in the current folder, else next to the scripts) defines the common‑word list used to derive `measurements.lexical_avoidance.rare_words` (words common in English but absent from the corpus). Format: `word <zipf_frequency>`; the frequency is optional but used to prioritize higher‑frequency words first.
- Optional `config.entity_blacklist.txt` (in the current folder, else next to the scripts) lists entities (people, places, organizations) to suppress from common-phrase extraction to avoid proper‑name dominance
- Genre handling: by default the tools auto-detect fiction vs non-fiction; override with `--fiction` or `--non-fiction`. In non-fiction, multi-word quotations are excluded from fingerprinting and preserved verbatim during rewriting. In fiction, dialogue may be reworded, but the narrator and direct speech are kept unless `--1st-person`, `--2nd-person` or `--3rd-person` is given; style retries do not ask for different quotation-mark or first-, second- and third-person rates.
- When fingerprinting, the current `config.tunables.json` can be embedded as `metadata.extraction.tunables_snapshot` for auditability
- If the fingerprint prompt exceeds `max_prompt_tokens`, excerpts are chunked and **partial fingerprints are merged using a second LLM merge pass** (pairwise merge with a dedicated merge prompt).
- Common-phrase validation now includes a deterministic prefilter (honorifics + capitalization‑ratio heuristics, entity blacklist, date patterns) and an optional LLM phrase‑ranking step that drops likely proper‑name phrases before final selection.
- Rare‑word selection can be ranked by the same LLM validation call used for common phrases, to de‑prioritize proper names before truncation.
- `config.rewrite_checks.json` holds the English word lists for the [checks after a rewrite](#checks-after-a-rewrite).
- `config.style_metrics.json` defines what the author profile compares, and `config.style_reference.json` holds the statistics of the writers it is compared with. See [Comparing with your own reference writers](#comparing-with-your-own-reference-writers).
- **Corpus size guidance:** diminishing returns typically appear once core style statistics stabilize. As a rule of thumb, ~20–50k words often yields a stable fingerprint for a single author/genre; ~100k words usually captures most steady signals. If key rates (sentence/paragraph distributions, punctuation per 1k words, function‑word profile, stance rates) drift by <1–2% after adding another 10–20k words, you’re likely in the diminishing‑returns zone. More data still helps when you’re mixing genres/eras or chasing rare rhetorical/lexical signals.

### Tunables: `config.tunables.json`

`apply_fingerprint.py` uses `config.tunables.json` to determine which humanizer guidelines conflict with the fingerprint or the input Markdown style. Any rule that conflicts is dropped before prompting. `fingerprint_style.py` can also embed a `tunables_snapshot` under `metadata.extraction` to preserve the exact tunables used during profile creation.

The tracked `config.tunables.json`:

```json
{
  "humanizer_conflicts": {
    "em_dash_keep_rate": 0.5,
    "hedge_keep_rate": 1.0,
    "first_person_keep_rate": 0.5,
    "contractions_avoid_threshold": 2.0,
    "contractions_use_threshold": 0.5,
    "heading_title_case_keep_rate": 0.6,
    "boldface_keep_per_1000w": 100.0,
    "inline_header_list_keep_rate": 0.2
  },
  "humanizer_mandatory": {
    "respect_author_habits": true,
    "avoid_em_dashes": true,
    "emoji_policy": "replace",
    "normalize_double_quotes": true,
    "normalize_single_quotes": true,
    "heading_case_normalization": "by-level",
    "heading_case_by_level": {
      "h1": "title-case",
      "h2": "title-case",
      "h3": "title-case",
      "h4": "sentence-case",
      "h5": "identical",
      "h6": "automatic",
      "h7": "lower",
      "h8": "upper"
    },
    "preserve_proper_name_case": true,
    "sanitize_heading_qualifiers": {
      "enabled": true,
      "allowlist": ["quick win"]
    },
    "force_local_spelling_LLM": "us",
    "force_local_spelling_rules": "canadian"
  },
  "perplexity_level": "default",
  "perplexity_profiles": {
    "default": {
      "humanizer_variance": {
        "max_ops_per_1000w": 0.5
      },
      "humanization_controller": {
        "quantiles": [0.25, 0.5, 0.75],
        "range_pct": 0.15
      },
      "chunking": {
        "min_chunks_when_perturbing": 1
      },
      "llm": {
        "temperature_multiplier": 1.0
      }
    },
    "low": {
      "humanizer_variance": {
        "max_ops_per_1000w": 1.0
      },
      "humanization_controller": {
        "quantiles": [0.2, 0.5, 0.8],
        "range_pct": 0.2
      },
      "chunking": {
        "min_chunks_when_perturbing": 3
      },
      "llm": {
        "temperature_multiplier": 1.0
      }
    },
    "medium": {
      "humanizer_variance": {
        "max_ops_per_1000w": 1.5
      },
      "humanization_controller": {
        "quantiles": [0.15, 0.5, 0.85],
        "range_pct": 0.25
      },
      "chunking": {
        "min_chunks_when_perturbing": 4
      },
      "llm": {
        "temperature_multiplier": 1.0
      }
    },
    "high": {
      "humanizer_variance": {
        "max_ops_per_1000w": 2.0
      },
      "humanization_controller": {
        "quantiles": [0.1, 0.5, 0.9],
        "range_pct": 0.3
      },
      "chunking": {
        "min_chunks_when_perturbing": 5
      },
      "llm": {
        "temperature_multiplier": 1.0
      }
    },
    "extreme": {
      "humanizer_variance": {
        "max_ops_per_1000w": 2.0
      },
      "humanization_controller": {
        "quantiles": [0.1, 0.5, 0.9],
        "range_pct": 0.3
      },
      "chunking": {
        "min_chunks_when_perturbing": 5
      },
      "llm": {
        "temperature_multiplier": 2.0
      }
    }
  },
  "humanizer_variance": {
    "enabled": true,
    "seed": 12345,
    "max_ops_per_1000w": 0.5,
    "allowed_ops": ["swap_transition", "drop_filler"]
  },
  "humanization_metrics": {
    "weights": {
      "lexical_diversity": 1.0,
      "herdan_c": 1.0,
      "guiraud_r": 1.0,
      "maas_ttr_inverse": 1.0,
      "yules_k_inverse": 1.0,
      "simpson_d_inverse": 1.0,
      "repetition_inverse": 1.0,
      "sentence_burstiness": 1.0,
      "paragraph_burstiness": 1.0,
      "punctuation_variety": 1.0,
      "punctuation_entropy": 1.0,
      "function_word_entropy": 1.0,
      "function_word_kl_inverse": 1.0,
      "sentence_length_js_inverse": 1.0,
      "char_trigram_entropy": 1.0,
      "avg_word_length": 1.0
    }
  },
  "humanization_baseline": {
    "enabled": true,
    "window_words": 800,
    "stride_words": 400,
    "min_window_words": 250,
    "max_windows": 200
  },
  "humanization_controller": {
    "enabled": true,
    "seed": 12345,
    "quantiles": [0.25, 0.5, 0.75],
    "range_pct": 0.15,
    "min_width": 0.05,
    "max_width": 6.0,
    "allowed_metrics": [
      "sentence_length_mean",
      "sentence_length_stdev",
      "one_sentence_paragraph_rate",
      "comma_density_per_100w",
      "punctuation_semicolons_per_1000w",
      "punctuation_colons_per_1000w",
      "punctuation_em_dashes_per_1000w"
    ],
    "feedback_enabled": true,
    "feedback_tolerance": 0.35,
    "max_feedback_retries": 3
  },
  "lexical_signals": {
    "rare_words_limit": 100
  },
  "lexical_avoidance": {
    "rare_words_limit": 100
  },
  "controls_normalization": {
    "rewrite_policy": {
      "jaccard_threshold": 0.6,
      "dedupe_on_subset": true,
      "prefer_more_specific": true,
      "compress_directives": true,
      "directive_verbs": [
        "preserve",
        "avoid",
        "maintain",
        "ensure",
        "keep",
        "favor",
        "use",
        "prefer",
        "minimize",
        "maximize",
        "do not",
        "don't"
      ],
      "stopwords": [
        "the",
        "and",
        "of",
        "to",
        "a",
        "an",
        "in",
        "on",
        "for",
        "with",
        "or",
        "but",
        "as",
        "by",
        "from",
        "into",
        "at",
        "that",
        "this",
        "these",
        "those",
        "be",
        "is",
        "are",
        "was",
        "were",
        "been",
        "being"
      ]
    },
    "priority_order": {
      "token_pattern": "^[A-Za-z][A-Za-z0-9_\\-]*$",
      "dedupe_case_insensitive": true,
      "exclude_tokens": ["lexical", "syntactic", "rhetorical"]
    }
  },
  "fiction_detection": {
    "quote_span_min": 6,
    "quoted_ratio_min": 0.03,
    "quote_para_ratio_min": 0.2,
    "quoted_ratio_force": 0.08
  },
  "chunking": {
    "max_input_tokens": null,
    "min_tokens_per_second": 25,
    "chunk_split_on": "sentence",
    "chunk_summary": {
      "enabled": true,
      "summary_words": 50
    },
    "min_chunks_when_perturbing": 1,
    "recovery_split_max_depth": 2,
    "recovery_split_min_chars": 800,
    "variance_aware": {
      "enabled": true,
      "sentence_stdev_ref": 18.0,
      "paragraph_burst_ref": 0.7,
      "min_factor": 0.6,
      "max_factor": 1.0
    }
  },
  "style_retry": {
    "enabled": true,
    "use_calibrated_threshold": true,
    "threshold": 0.500,
    "max_retries": 1,
    "voice_max_retries": 1
  },
  "rewrite_checks": {
    "meaning": true,
    "banned_words": true,
    "repair_banned_words": true,
    "removed_habits": true
  },
  "count_goals": {
    "enabled": true
  },
  "keep_fitting": {
    "enabled": true,
    "min_words": 500,
    "min_corpus_segments": 10,
    "min_probability": 0.97,
    "max_spreads_away": 3.0
  },
  "section_restore": {
    "enabled": true,
    "max_restore_sections": 20,
    "heading_similarity_threshold": 0.5,
    "signature_similarity_threshold": 0.35,
    "signature_min_overlap": 6
  },
  "postprocess_redundancy": {
    "enabled": true,
    "paragraph_dedupe": {
      "enabled": true,
      "min_words": 30,
      "similarity_threshold": 0.985,
      "lookback_blocks": 20,
      "max_drop_ratio": 0.15
    },
    "list_density": {
      "enabled": true,
      "min_run_length": 9,
      "group_size": 2,
      "joiner": "; "
    }
  },
  "sanity_checks": {
    "line_count_warn_pct": 10.0,
    "word_count_warn_pct": 10.0,
    "paragraph_count_warn_pct": 10.0
  }
}
```

**Explanation of each tunable (grouped by theme)**

**Humanizer Conflict Thresholds (`humanizer_conflicts`)**
*These thresholds decide when humanizer guidance is considered contradictory to measured author style and should be dropped.*
- `em_dash_keep_rate` (per 1000 words): if the fingerprint’s em-dash rate is **at or above** this value, the “avoid em dashes” guideline is considered conflicting and removed.
- `hedge_keep_rate` (per 1000 words): if the fingerprint’s hedging rate is **at or above** this value, “avoid hedging” guidance is dropped.
- `first_person_keep_rate` (per 1000 words): if the fingerprint’s first-person rate is **below** this value (or pronoun preferences avoid first-person), “use I/first-person” guidance is dropped.
- `contractions_avoid_threshold` (per 1000 words): if the fingerprint’s contraction rate is **at or above** this value, any “avoid contractions” guideline is dropped.
- `contractions_use_threshold` (per 1000 words): if the fingerprint’s contraction rate is **below** this value, any “use contractions” guideline is dropped.
- `heading_title_case_keep_rate` (0–1): if the input Markdown’s headings are **mostly Title Case** (ratio at or above this value), the “avoid Title Case” guideline is dropped.
- `boldface_keep_per_1000w` (per 1000 words): if the input uses boldface **at or above** this density, “avoid boldface” guidance is dropped.
- `inline_header_list_keep_rate` (0–1): if the input uses inline-header list style (e.g., `- **Label:** text`) **at or above** this ratio, the “avoid inline-header lists” guideline is dropped.

**Mandatory Deterministic Guards (`humanizer_mandatory`)**
*These are hard post-processing rules.*
- `respect_author_habits` (boolean, default true): the author's measured habits win over general writing rules. Em dashes stay when the author uses at least `humanizer_conflicts.em_dash_keep_rate`, and a guideline is dropped when it tells the model to avoid a word this author favours. Set it to `false` to apply every rule to everyone.
- `avoid_em_dashes` (boolean): when true, em‑dashes are removed from the output, except as described above.
- `emoji_policy` (`remove`, `replace`, or `none`): remove emojis, replace common ones with conventional monochrome symbols, or disable emoji handling.
- `normalize_double_quotes` (boolean): when true, curly double quotes are normalized to straight quotes.
- `normalize_single_quotes` (boolean): when true, curly single quotes are normalized to straight apostrophes. Backticks (including Markdown code ticks like `` ` `` and ``` ``` ``) are not changed.
- `sanitize_heading_qualifiers` (boolean or object): when true (or enabled), trailing parenthetical/comma qualifiers in headings are removed if the remaining title still has at least two words.
- `sanitize_heading_qualifiers.enabled` (boolean): turn the qualifier sanitizer on/off.
- `sanitize_heading_qualifiers.allowlist` (array of regex strings): headings that match any pattern are exempt from qualifier stripping.
- `force_local_spelling_LLM` (`none`, `canadian`, `australian`, `british`, `us`): locale spelling instruction sent to the LLM. `none` sends no explicit locale spelling instruction.
- `force_local_spelling_rules` (`none`, `canadian`, `australian`, `british`, `us`): locale used by deterministic code-side normalization rules after generation.
- `force_local_spelling` (`none`, `canadian`, `australian`, `british`, `us`): legacy fallback. If split settings are absent, this value is used for both LLM and deterministic rules.

**Perplexity Presets (`perplexity_level`, `perplexity_profiles`)**
*These presets provide one-switch variability tuning by overriding a small set of bounded knobs.*
- `perplexity_level` (`default`, `low`, `medium`, `high`, `extreme`): selected preset for the run.
- `perplexity_profiles.<level>`: per-level overrides applied to:
  - `humanizer_variance.max_ops_per_1000w`
  - `humanization_controller.quantiles`
  - `humanization_controller.range_pct`
  - `chunking.max_input_tokens`
  - `chunking.min_chunks_when_perturbing`
  - `llm.temperature_multiplier` (multiplies `config.llm.json` temperature; effective temperature is clamped to `0.0..2.0`)
- `default` should mirror your baseline settings; `low`/`medium`/`high` progressively increase variability and chunk-level perturbation opportunity; `extreme` adds aggressive model sampling by doubling base temperature.

**Heading Case Normalization (`humanizer_mandatory.*`)**
*These settings define deterministic heading-case policy, either globally or by heading level.*
- `heading_case_normalization` (`automatic`, `identical`, `by-level`):
  - `automatic`: do not apply deterministic heading-case normalization.
  - `identical`: restore heading case from the source heading.
  - `by-level`: apply per-level heading case policy from `heading_case_by_level`.
- `heading_case_by_level` (object, used when mode is `by-level`): per-level policy with keys `h1`..`h8`. Allowed values:
  - `automatic` (no deterministic rewrite)
  - `identical` / `unchanged` (restore source casing for that level)
  - `title-case`, `sentence-case`, `caps` (or alias `upper`), `lower`
- `preserve_proper_name_case` (boolean): when true, deterministic heading-case transforms preserve detected proper-name casing from the source heading (for example, `John Black` remains `John Black` even if the level policy is `caps`).
- Deterministic heading-case handling (either `identical`, or `by-level` with at least one non-`automatic` level) causes heading-style humanizer rules (for example, “Title Case in Headings”) to be dropped and logged as deterministic conflicts.

**Stochastic Humanizer Perturbations (`humanizer_variance`)**
*These controls bound randomness so variation is deliberate, reproducible, and limited. At present only the Rust version makes these edits; in Python the settings have no effect, except that `seed` also drives the controller overlays.*
- `humanizer_variance.enabled` (boolean): enables bounded stochastic micro‑variation during application.
- `humanizer_variance.seed` (integer): RNG seed for deterministic runs.
- `humanizer_variance.max_ops_per_1000w` (float): maximum number of micro‑operations per 1000 words. **Recommendation:** start at `0.5`; `0.5–1.5` is usually safe. Values above `2.0` can begin to feel noisy unless the input is highly repetitive.
- `humanizer_variance.allowed_ops` (array): allowed micro‑operations (e.g., `swap_transition`, `drop_filler`). **Recommendation:** begin with `["swap_transition", "drop_filler"]`, add ops gradually, and keep the list short to avoid compounding randomness.
- `swap_transition`: swaps a transition phrase with another compatible transition to vary surface rhythm without changing meaning.
- `drop_filler`: removes low‑information filler words/phrases when safe (bounded by the ops budget).

**Humanization Scoring (`humanization_metrics`)**
*These weights control how individual humanization metrics contribute to the aggregate score.*
- `humanization_metrics.weights` (object): optional weighting for the 0–100 aggregate humanization score. Any metric with a weight of 0 is excluded.

**Baseline Extraction (`humanization_baseline`)**
*These parameters govern rolling-window extraction of corpus-native variability baselines.*
- `humanization_baseline.enabled` (boolean): when true, fingerprinting computes rolling “within-author variability” baselines (stored under `measurements.humanization_baseline`). These baselines are for auditability/controller logic and are stripped from what the LLM sees during rewriting.
- `humanization_baseline.window_words` (integer): rolling window size (in words) used to compute baseline variability stats.
- `humanization_baseline.stride_words` (integer): stride size (in words) between windows.
- `humanization_baseline.min_window_words` (integer): minimum usable window size; if a window is smaller, baseline computation stops early.
- `humanization_baseline.max_windows` (integer): cap on how many windows are computed (keeps runtime bounded on very large corpora).

**Controller Overlay (`humanization_controller`)**
*These settings shape per-chunk target overlays that nudge output toward baseline variation bands.*
- `humanization_controller.enabled` (boolean): enables per‑chunk target overlays derived from the baseline (embedded in fingerprint, stripped from LLM prompt except as derived overlay targets).
- `humanization_controller.seed` (integer): deterministic seed for overlay sampling.
- `humanization_controller.quantiles` (array of 0–1): which baseline quantiles are eligible when sampling per‑chunk targets (e.g., `[0.25, 0.5, 0.75]`).
- `humanization_controller.range_pct` (float): width of the target range around the sampled value (percentage of the value).
- `humanization_controller.min_width` (float): minimum absolute width for a target range.
- `humanization_controller.max_width` (float): maximum absolute width for a target range.
- `humanization_controller.allowed_metrics` (array): which overlay metrics are used (e.g., `sentence_length_mean`, `sentence_length_stdev`, `one_sentence_paragraph_rate`, `comma_density_per_100w`, `punctuation_semicolons_per_1000w`).
- `humanization_controller.feedback_enabled` (boolean): when true, style retry feedback includes overlay‑mismatch guidance.
- `humanization_controller.feedback_tolerance` (float): how far outside the overlay range the output must be before controller feedback is added (fraction of range).
- `humanization_controller.max_feedback_retries` (integer): cap on how many style-retry passes include controller-overlay feedback. This does not create extra retries by itself.

<u>Increasing output variability ("perplexity")</u>

This project does not compute classic language-model perplexity directly. In practice, when users ask for "higher perplexity" they usually mean: the output feels less uniform and less template-like (more natural variation in rhythm, punctuation, transitions, and local phrasing) without changing meaning.

Quick preset option:
- Set `perplexity_level` in `config.tunables.json`, or pass `--perplexity {default|low|medium|high|extreme}` for a one-run override.
- Normal output includes the active mode/perplexity in the compact run header; verbose output prints the effective tuning values.

Recommended workflow:

1. Measure first (so you can see whether changes help).
   - Run `apply_fingerprint.py ... --metrics -v` and compare the printed humanization metrics and aggregate 0-100 score for input vs output.

2. Rust version only: increase bounded stochastic variation (fastest knob, meaning-preserving when kept small). In Python, go to step 3.
   - Increase `humanizer_variance.max_ops_per_1000w` in small steps:
     - `0.5 -> 1.0 -> 1.5` (stop if the output starts to feel noisy or meaning shifts).
   - Use `--seed 0` (or `--seed` with no value) to randomize the seed for that run, so repeated runs do not converge on the same micro-edits.

3. Increase per-chunk variability targets (controller overlays).
   - Expand `humanization_controller.quantiles` to include more extremes, e.g.:
     - `[0.25, 0.5, 0.75] -> [0.15, 0.5, 0.85]` (or add `[0.10, 0.90]` for stronger variation).
   - If overlays feel too weak, increase `humanization_controller.range_pct` modestly:
     - `0.15 -> 0.20` or `0.25`.
   - Why: each chunk receives slightly different distribution targets, so the output can express variability across the document without relying on arbitrary randomness.

4. Give perturbations more "surface area" (optional).
   - Set `chunking.max_input_tokens` (for example to `5000`) so a long document becomes more chunks (more overlay samples, more variance opportunities).
   - If the input is short but you still want perturbations to have room, raise `chunking.min_chunks_when_perturbing` (for example, `1 -> 3`). Chunks are only split between paragraphs, so a one-paragraph input stays one chunk.
   - Tradeoff: more chunks means more LLM calls and more opportunities for coherence drift; chunk summaries help, but you still pay latency.

5. Last resort: increase model randomness.
   - Slightly increase `temperature` in `config.llm.private.json` (for example, `0.2 -> 0.3` or `0.4`).
   - Tradeoff: this increases global sampling variance, which can increase semantic drift risk. Prefer the bounded mechanisms above first.

**Lexical Lists (`lexical_signals`, `lexical_avoidance`)**
*These limits control how many lexical signals and avoidance candidates are retained.*
- `lexical_signals.rare_words_limit` (integer): maximum number of rare words to include in `measurements.lexical_signals.rare_words`.
- `lexical_avoidance.rare_words_limit` (integer): maximum number of absent common words (from `config.common_words.txt`) to include in `measurements.lexical_avoidance.rare_words`.

**Control Normalization (`controls_normalization`)**
*These options compress and de-duplicate control text to reduce prompt noise while preserving intent.*
- `controls_normalization.rewrite_policy.jaccard_threshold` (0–1): similarity threshold for considering two rewrite-policy clauses duplicates (lower = more aggressive de‑dup).
- `controls_normalization.rewrite_policy.dedupe_on_subset` (boolean): treat clauses as duplicates when one clause is a strict subset of another.
- `controls_normalization.rewrite_policy.prefer_more_specific` (boolean): when near-duplicates are found, keep the clause with more unique tokens.
- `controls_normalization.rewrite_policy.compress_directives` (boolean): merge repeated `preserve`/`avoid` directives into a smaller number of interpretable clauses (reduces redundancy and token overhead).
- `controls_normalization.rewrite_policy.directive_verbs` (array): verbs that mark the start of new rewrite-policy clauses.
- `controls_normalization.rewrite_policy.stopwords` (array): stopwords ignored when comparing clauses for de‑duplication.
- `controls_normalization.priority_order.token_pattern` (regex string): which items are allowed to survive normalization (default keeps short token‑like priorities only).
- `controls_normalization.priority_order.dedupe_case_insensitive` (boolean): de‑dup priorities ignoring case.
- `controls_normalization.priority_order.exclude_tokens` (array): drop these token‑like entries even if they match the regex (the pipeline also drops generic `lexical`, `syntactic`, and `rhetorical` tokens by default).

**Genre Detection (`fiction_detection`)**
*These heuristics determine fiction vs non-fiction handling, especially for quotation treatment.*
- `fiction_detection.quote_span_min` (integer): minimum multi‑word quote spans required before classifying as fiction (lower = more likely fiction).
- `fiction_detection.quoted_ratio_min` (float 0–1): minimum fraction of words inside multi‑word quotes to classify as fiction (lower = more likely fiction).
- `fiction_detection.quote_para_ratio_min` (float 0–1): minimum fraction of paragraphs starting with a quote to classify as fiction (lower = more likely fiction).
- `fiction_detection.quoted_ratio_force` (float 0–1): if quoted word ratio exceeds this, force fiction regardless of other signals.

<u>Troubleshooting: non-fiction detected as fiction (quotes getting rewritten)</u>

If the run header shows `Mode fiction (detected); quotes mutable` but your document is non-fiction and you want multi-word quotations preserved:

1. Quick fix (per run): force the mode explicitly.
   - `apply_fingerprint.py`: pass `--non-fiction`
   - `fingerprint_style.py`: pass `--non-fiction` (so profiling excludes multi-word quotations too)
   This is the safest option when the document is structurally "quote heavy" (transcripts, long epigraphs, interview Q/A, policy excerpts).

2. Persistent fix (tuning): raise the thresholds in `config.tunables.json` under `fiction_detection`.
   The current heuristic classifies as fiction when any of the following are true:
   - `quote_spans >= quote_span_min` AND `quoted_ratio >= quoted_ratio_min`, OR
   - `quote_para_ratio >= quote_para_ratio_min` AND `quoted_ratio >= quoted_ratio_min`, OR
   - `quoted_ratio >= quoted_ratio_force` (force-fiction guard).

   Recommended knobs (start here, then re-run and iterate):
   - If the document contains long quoted blocks (high quoted-word share): raise `quoted_ratio_force` first.
     - Typical change: `0.08 -> 0.12` (or `0.15` if the document is extremely quote heavy).
     - Why: this prevents "force fiction" from triggering purely because a non-fiction document contains many quoted words.
   - If you have many short, two-plus-word quotes ("scare quotes") but they are a small fraction of the document:
     - Raise `quoted_ratio_min`: `0.03 -> 0.05`.
     - Why: it makes the classifier require that quoted words occupy a meaningful share of the text before calling it fiction.
   - If you have many multi-word quote spans overall, but they are not dialogue:
     - Raise `quote_span_min`: `6 -> 10` (or `12`).
     - Why: it requires more distinct multi-word quote spans before the span-count signal can trigger fiction.
   - If the document has many paragraphs that begin with quotes (common in transcripts or formatted excerpts):
     - Raise `quote_para_ratio_min`: `0.20 -> 0.30` (or `0.40`).
     - Why: it reduces false positives when a non-fiction document uses quoted paragraphs as formatting rather than dialogue.

**Chunking, Continuity, and Recovery (`chunking`)**
*These settings define chunk size/splitting, continuity summaries, and fallback behavior on invalid outputs.*
- `chunking.max_input_tokens` (integer or `null`): your own cap on input tokens per chunk (after prompt overhead). `null` (default) leaves the size to the [limits of the model](#how-much-is-rewritten-in-one-go). Lower values increase chunk count but reduce per‑request latency and timeouts.
- `chunking.min_tokens_per_second` (number): the slowest speed to expect from the model, in tokens of source text per second. Together with `timeout_seconds`, it keeps chunks small enough to be answered in time. Lower it for a slow local model.
- `chunking.chunk_split_on` (`word`, `sentence`, or `paragraph`): primary unit for chunking. `sentence` is default. If a paragraph exceeds the token budget, it falls back to sentence splitting for that chunk; if a single sentence is still too long, it falls back to word splitting just for that chunk. List items and headings are kept whole when they fit, and a table that fits in a chunk is not cut. Indentation, line breaks and blank lines at the cuts are kept, so nested lists and paragraphs come back as they were.
- `chunking.chunk_summary.enabled` (boolean): when true, each chunk asks the LLM for a short rolling summary of the “gist so far” to carry into the next chunk. This helps maintain narrative/topic continuity across many chunks and is excluded from the final output.
- Retry optimisation: the chunk summary is requested on attempt 1 only, then reused across style/voice retries to reduce prompt tokens. Exception: if the first summary is empty or meta/task-focused, one refresh request is allowed on a later attempt. The final chunk does not request a summary.
- `chunking.chunk_summary.summary_words` (integer): target word count for the rolling summary (project config currently `50`; internal fallback default `25`). Keep small to minimise token overhead.
- `chunking.min_chunks_when_perturbing` (integer): aim for a minimum number of chunks when perturbations are enabled (humanizer variance or controller overlays), so variability has room to express. Extra chunks are cut only between paragraphs; an input with too few paragraphs gets fewer chunks.
- `chunking.recovery_split_max_depth` (integer): when the LLM repeatedly returns invalid output for a chunk, this controls how many recursive recovery splits may be attempted.
- `chunking.recovery_split_min_chars` (integer): minimum chunk size (in characters) before attempting recovery splitting; smaller chunks are preserved verbatim instead.
- `chunking.variance_aware.enabled` (boolean): when true, chunk sizes are scaled based on baseline variability (higher variance -> smaller chunks). Applies only when `max_input_tokens` is set.
- `chunking.variance_aware.sentence_stdev_ref` (float): reference sentence-length stdev for scaling.
- `chunking.variance_aware.paragraph_burst_ref` (float): reference paragraph burstiness for scaling.
- `chunking.variance_aware.min_factor` (float): minimum multiplier applied to `max_input_tokens` when variance is high.
- `chunking.variance_aware.max_factor` (float): maximum multiplier applied to `max_input_tokens` when variance is low.

**Style/Voice Retry Budgets (`style_retry`)**
*These budgets cap compliance retries and forced-person voice retries for each chunk.*
- `style_retry.enabled` (boolean): enable/disable the actionable feedback retry pass after measuring style compliance.
- `style_retry.use_calibrated_threshold` (boolean, default true): when the fingerprint has an author profile, retry below the threshold measured for that author and passage length. `--style-retry-threshold` overrides it for one run.
- `style_retry.threshold` (0–1): used when there is no author profile or `use_calibrated_threshold` is false. Retry when compliance score is below this threshold (currently `0.50` here and `0.55` in the Rust version; internal fallback default `0.75`). Lower values trigger fewer retries (more permissive); higher values trigger more retries (stricter). `0.0` effectively disables threshold-based retries, while `1.0` retries unless the output is nearly perfect.
- `style_retry.max_retries` (integer): maximum additional retry passes for the style loop after the initial attempt.
- `style_retry.voice_max_retries` (integer): maximum retry passes for the forced-person voice loop (`--1st-person` / `--2nd-person` / `--3rd-person`). If omitted, it inherits `style_retry.max_retries`.

What the style score measures

The style score (0 to 1) compares a rewrite with the author, using measurements of author-voice text only: blockquotes, references and citations are left out, and so are multi-word quotations in non-fiction. It says nothing about meaning. It only decides whether another LLM call is worth spending. In verbose logs it is the `score=X.XXX` value of each attempt.

**Fingerprints with an author profile** (`measurements.style_profile`, see [Building a Style Fingerprint](#1-building-a-style-fingerprint)):

- Each value is judged by how unusual it is *for this author*: `z = |out - average| / spread`, where the average and spread come from 500-word segments of the corpus. The spread is adjusted to the length of the passage, and the value scores `1 - min(z, 4) / 4`. A difference counts little where the author varies a lot, and much where the author is steady.
- For about 145 common words, the *pattern* is compared: does the text use more, or less, of the same words as this author, relative to other writers (cosine similarity, scaled to 0-1)? This section counts five times as much as any other, because it identifies authors best.
- What says how certain, how often or how many is measured but never scored: 85 of the common words (`meaning_words` in `config.style_metrics.json`, such as "not", "may" and "often") and the rates of hedging, boosting, directives and certainty. Otherwise dropping a "may" could raise the score.
- When a range in `targets` no longer contains the author's average, because you edited it, the middle of that range becomes the goal.
- `validators.weights` (or the older `scoring_weights`) changes the balance between sections. A section you do not name counts as an average one.
- The threshold is halfway between what the author's own unseen text scores and what other writers' text scores, at the length of the passage. `style_retry.threshold` is not used.

**Fingerprints without one** keep the original scoring: histograms by total variation (`score = 1 - 0.5 * sum_i |p_i - q_i|`), rates by clipped relative error (`score = 1 - clip(|out - target| / max(|target|, 1), 0, 1)`), averaged by section with `validators.weights` when present. They use `style_retry.threshold`.

<u>How to pick a threshold yourself</u> (only needed without a profile, or to be stricter or looser than the calibrated one):

- Treat it as a "good enough" gate, not a guarantee. Scores are computed per chunk, so short chunks are noisier.
- If most chunks stay below it even after retries, it is too strict for that fingerprint and input. Lower it, or reduce the number of retries to cap cost.
- To stress some signals over others, adjust `validators.weights` in the fingerprint instead of raising the threshold.

**Checks After a Rewrite (`rewrite_checks`)**
*These switch the [checks after a rewrite](#checks-after-a-rewrite) on or off. All are on by default.*
- `rewrite_checks.meaning` (boolean): compare each rewritten sentence with the draft and list possible changes of meaning. Among several attempts, the one with the fewest is kept.
- `rewrite_checks.banned_words` (boolean): search the result for `lexicon.avoid_words` and `lexicon.avoid_phrases`.
- `rewrite_checks.repair_banned_words` (boolean): send sentences with banned words back once per chunk. This is one extra LLM call, and only when a banned word is found.
- `rewrite_checks.removed_habits` (boolean): report what the draft had and the rewrite has clearly less of.

**Whole-Number Goals (`count_goals`)**
- `count_goals.enabled` (boolean, default true): when the fingerprint has an [author profile](#the-author-profile), tell the model how many commas, semicolons, colons, pairs of parentheses, em dashes, contractions, and short and long sentences a passage has now, and how many are normal for this author at that length. At most six goals are sent, and only for counts outside the normal range.

**Passages That Already Fit (`keep_fitting`)**
*A passage is left as it is only if it passes every one of these; see [Keeping passages that already fit](#keeping-passages-that-already-fit).*
- `keep_fitting.enabled` (boolean, default true): leave such passages out of the rewrite.
- `keep_fitting.min_words` (integer, default 500): shortest passage that is judged.
- `keep_fitting.min_corpus_segments` (integer, default 10): the author profile must rest on at least this many 500-word segments, about 5,000 words.
- `keep_fitting.min_probability` (0–1, default 0.97): lower end of the 90% confidence interval of the match probability. The probability cannot exceed 0.99.
- `keep_fitting.max_spreads_away` (number, default 3.0): no single scored value may differ from the author's average by more than this many spreads.

**Section Restoration (`section_restore`)**
*These thresholds control recovery of missing sections after rewriting.*
- `section_restore.enabled` (boolean): enable/disable restoration of missing sections detected after rewriting.
- `section_restore.max_restore_sections` (integer): maximum number of missing sections to restore (0 disables restoration).
- `section_restore.heading_similarity_threshold` (0–1): fuzzy heading match threshold for considering a rewritten heading “present”.
- `section_restore.signature_similarity_threshold` (0–1): content‑signature similarity threshold for matching a section by its opening content.
- `section_restore.signature_min_overlap` (integer): minimum number of overlapping signature tokens required for a content match.

**Deterministic Redundancy Post-Processing (`postprocess_redundancy`)**
*These controls reduce repetitive AI-like structure after chunk stitching while preserving semantic content.*
- `postprocess_redundancy.enabled` (boolean): master switch for deterministic anti-redundancy pass.
- `postprocess_redundancy.paragraph_dedupe.enabled` (boolean): enables near-duplicate prose block removal.
- `postprocess_redundancy.paragraph_dedupe.min_words` (integer): minimum block length for dedupe eligibility.
- `postprocess_redundancy.paragraph_dedupe.similarity_threshold` (0.8–1.0): canonical similarity threshold above which a prose block is treated as duplicate.
- `postprocess_redundancy.paragraph_dedupe.lookback_blocks` (integer): how many recent blocks to compare against.
- `postprocess_redundancy.paragraph_dedupe.max_drop_ratio` (0.01–0.5): safety cap on removable block fraction in one document.
- `postprocess_redundancy.list_density.enabled` (boolean): enables unordered-list run throttling.
- `postprocess_redundancy.list_density.min_run_length` (integer): minimum contiguous unordered bullets required before grouping is applied.
- `postprocess_redundancy.list_density.group_size` (integer): number of bullet items merged into each grouped bullet.
- `postprocess_redundancy.list_density.joiner` (string): separator used when grouping multiple bullet items.

**Sanity Check Warnings (`sanity_checks`)**
*These percentage thresholds trigger review warnings when output size drifts materially from input.*
- `line_count_warn_pct` (%): if the output line count changes by this percentage or more, a console warning is emitted to review for missing or expanded content.
- `word_count_warn_pct` (%): if the output word count changes by this percentage or more, a console warning is emitted to review for missing or expanded content.
- `paragraph_count_warn_pct` (%): if the output paragraph count changes by this percentage or more, a console warning is emitted to review for missing or expanded content.

All thresholds are conservative defaults. Lowering a threshold increases the likelihood of a conflict (more rules dropped). Raising a threshold makes the humanizer rules more permissive.

**Retry semantics (clear execution order)**

- `max_retries` in your LLM settings:
  Applies to each HTTP call to the LLM endpoint (`chat_completions`). It retries transport/transient failures (timeouts, 429/5xx, connection errors) with exponential backoff. Over HTTP the Python tools also retry other errors, such as a rejected key (401); the Rust version stops at once.
- `backoff_base_seconds` / `backoff_max_seconds` in your LLM settings:
  Controls the sleep schedule for the transport retries above.
- `max_retries` in your LLM settings (second use in apply path):
  The chunk-rewrite loop also uses this budget to recover invalid model payloads (for example missing/empty `final_markdown`), re-calling the model before falling back to split recovery or verbatim preserve. Before invoking LLM repair, the apply parser attempts deterministic repair for common malformed JSON string quoting in `final_markdown`, `chunk_summary`, deviation `reason` fields, and `self_check.notes`.
- `style_retry.enabled`:
  Enables/disables threshold-based style retry logic entirely.
- `style_retry.threshold`:
  If the style score is below the calibrated threshold (or this value, see `style_retry.use_calibrated_threshold`), a style retry pass is attempted (subject to `style_retry.max_retries`). There is none when no difference is large enough to correct. Retry prompts include prioritized failed constraints, actual vs target measurements, response diagnostics such as long sentences/repetition, sentences whose meaning may have changed, whole-number goals, and explicit preservation instructions. A possible change of meaning alone does not cause a retry, because the check also lists harmless pairs.
- `style_retry.max_retries`:
  Sets retry budget for the style loop (additional passes after the base attempt).
- `style_retry.voice_max_retries`:
  Sets retry budget for the voice loop when forced-person mode is enabled. If absent, uses `style_retry.max_retries`.
- Forced-person voice repair:
  Before consuming a full voice retry, the apply path first attempts high-confidence deterministic sentence repairs, then an optional sentence-only LLM repair for remaining violating sentences. Full chunk retry is used only if those local/micro repairs do not satisfy the forced-person check.
- `humanization_controller.max_feedback_retries`:
  Caps only how many style retries carry controller-overlay delta feedback. It does not increase retry count; it only changes feedback content.

**Practical counting model (per chunk)**

- Base attempt is always 1.
- Style-only mode: up to `1 + style_retry.max_retries` attempts.
- Forced-person mode:
  - Before a full voice retry, sentence-level deterministic and micro-LLM repairs may resolve pronoun violations without resending the whole chunk.
  - Voice loop can consume up to `style_retry.voice_max_retries` additional attempts (or `style_retry.max_retries` if voice cap is unset).
  - Style loop can then consume up to `style_retry.max_retries` additional attempts.
  - Total attempts can therefore approach `1 + voice_cap + style_retry.max_retries` (plus transport retries inside each call).
- Each attempt may itself contain up to `1 + config.llm.max_retries` transport attempts at HTTP level.

Console output is intentionally compact and table-oriented: normal runs print a short run header, mode table, and one consolidated final result table for artifacts, count deltas, and metrics. In verbose mode, grouped settings, retry budgets, token budgets, chunk token min/avg/max, metric scores, concise retry lines, and best-attempt replacement details are shown in compact colorized box-drawing tables where useful. Table headers use a very dark blue background with bright text. Compatible table rows stream under one header; double rules separate headers from data, single rules separate logical rows, and packed setting/value groups use double vertical separators between groups. Non-table status lines close the table so the next table reprints headers. Long cells wrap onto aligned continuation lines. Set `NO_COLOR=1` or `CLICOLOR=0` to disable ANSI colors.

---

### Global avoid list: `config.avoid.txt`

If present, `config.avoid.txt` provides a hard “never use” list. Each non-empty line is treated as a word or short phrase to avoid. Lines may include comments after `#`, and blank lines are ignored. **Entries are treated literally (no spelling normalization)**, so include any local spelling variants you need. The list is:

- Injected into fingerprinting as hard lexicon avoids
- Merged into `lexicon.avoid_words` during application (even if the fingerprint does not include them)

The model is told not to use these entries, and the finished text is searched for them, see [Checks after a rewrite](#checks-after-a-rewrite). A banned word can still remain, for example in a heading, a protected quotation or a sentence whose correction was rejected. What the search finds and leaves is listed in the deviations report. If a ban must hold, for example for legal reasons, look there and search the result yourself.

Organizational bans, regulatory requirements or personal preferences may take precedence over the author's stylistic choices.

The algorithmic common‑word omissions from `config.common_words.txt` populate `lexicon.avoid_words_soft` instead (soft guidance).

---

### Entity blacklist: `config.entity_blacklist.txt`

If present, `config.entity_blacklist.txt` provides a list of entity names (people, places, organizations) that should be excluded from common-phrase extraction. This helps prevent proper‑name phrases (e.g., “new york”, “microsoft”, “jane doe”) from dominating `common_phrases`. Lines may include comments after `#`, and blank lines are ignored. Multi-word names are supported. Single-word names shorter than 3 characters are ignored.

---

## Usage

### 1. Building a Style Fingerprint

Begin by creating a compressed archive of your writing corpus:

```bash
tar -czf my_corpus.tar.gz essays/ notes/ drafts/
```

Fingerprinting is performed as follows:

```bash
python fingerprint_style.py \
  -a my_corpus.tar.gz \
  -o my_fingerprint.json \
  --profile-id "me_style_v1" \
  --author-name "Me"
```

Alternatively, use the wrapper script:

```bash
./scripts/fingerprint_style.sh \
  -a my_corpus.tar.gz \
  -o my_fingerprint.json \
  --profile-id "me_style_v1" \
  --author-name "Me"
```

To specify a non-default configuration path, pass `-c/--config`. If `--profile-id` or `--author-name` are not provided, they default to the output filename without the `.json` extension (for example, `my_fingerprint`). Normal output is compact; progress details are enabled with `-v/--verbose`. To inspect LLM JSON responses, pass `--debug`; each parsed response is emitted to stderr as a jq-formatted JSON object.

By default, common phrases are validated using an additional LLM pass to filter out OCR errors and citation fragments. This can be disabled via `--no-phrase-validation`.

Large corpora are automatically chunked according to `max_prompt_tokens`; override this with `--max-prompt-tokens`. Three more options limit what is read and sent: `--max-files` (default 2,000), `--max-bytes-per-file` (default 2,000,000) and `--excerpt-char-budget`, the total length of the excerpts for the model in characters (default 180,000).

The process will:
- Extract the archive
- Measure stylistic statistics (excluding blockquotes, reference sections, footnotes, and inline citations)
- Send measurements and excerpts to the LLM
- Add the author profile, which the LLM does not see
- Produce `my_fingerprint.json`

#### The author profile

`measurements.style_profile` records, as plain numbers:

- the average and spread of 43 measurements over 500-word segments of the corpus,
- how often the author uses each of about 230 common words, next to other writers, marked `more`, `typical` or `less`,
- how the author's own held-out text and other writers' text score.

It needs about 1,000 words, and gives a clearer picture from 10,000. For a small corpus, typical values of other writers fill in what cannot be measured. When the LLM writes a target range that leaves out the author's own average, the range is widened to include it.

To add the profile to a fingerprint you already have, or to update it, run this with the same corpus. It takes seconds, calls no LLM and changes nothing else in the file:

```bash
python fingerprint_style.py -a my_corpus.tar.gz -o my_fingerprint.json --refresh-profile
```

Add `--fiction` or `--non-fiction` if you used it when you made the fingerprint. The command lists any target range that excludes the author's average and leaves it as it is, because you may have edited it on purpose. Fingerprints without a profile keep working and scoring as before.

#### Comparing with your own reference writers

The bundled reference holds statistics, not text, of seven public-domain novels from the 19th century. It tells an author from those writers well, but two present-day authors of similar non-fiction less well. If you have texts by at least three other writers of your genre, with 10,000 words or more each, build your own reference and refresh your fingerprints:

```bash
python scripts/build_style_reference.py "First writer=texts/first" "Second writer=texts/second" "Third writer=texts/third.txt"
```

This writes `config.style_reference.private.json`, which git ignores and which replaces the bundled reference. It holds statistics and the names you give, no text. Use only texts you are allowed to use. The Rust version always builds profiles with the bundled reference, but it can use a fingerprint that Python made with yours.

---

### 2. Applying a Fingerprint

To rewrite a Markdown file in your style:

```bash
python apply_fingerprint.py \
  -f my_fingerprint.json \
  -i draft.md
```

Alternatively, use the wrapper script:

```bash
./scripts/apply_fingerprint.sh \
  -f my_fingerprint.json \
  -i draft.md
```

Specify a non-default configuration path with `-c/--config`. Normal output is compact; progress details are enabled with `-v/--verbose`. To inspect LLM JSON responses, pass `--debug`; each parsed response is emitted to stderr as a jq-formatted JSON object. `-f/--fingerprint` appends `.json` if no extension is given. Long inputs are chunked automatically based on `max_prompt_tokens`; override this with `--max-prompt-tokens`. `--tunables PATH` uses another file than `config.tunables.json`.

Style compliance is scored locally. The result table shows the style score of the draft and of the rewrite, next to the usual scores of the author's own text and of other writers. If a chunk's score falls below the threshold, which is measured for each author when the fingerprint has an [author profile](#the-author-profile), the system performs bounded retry passes according to `style_retry` tunables (or CLI overrides) and produces actionable feedback between attempts: top failed constraints, actual vs target measurements, response diagnostics, and preservation instructions (disable with `--no-style-retry`, adjust with `--style-retry-threshold` or `--max-style-retries`).

#### Checks after a rewrite

Three checks run on every rewrite, without a language model. What they find is in the deviations report, and the result table gives the totals. They never reject a rewrite.

**Meaning** (`meaning_check`). The sentences of the draft and the rewrite are lined up by the words they share. A pair is listed when a number, a name, a negation, a word of certainty ("may", "probably") or a word of scope ("all", "only", "some") is on one side only, and a sentence when it was dropped or added. Compare the listed pairs with the draft. Many say the same in other words, and a change that uses none of these words is not found:

| Kind | Planted errors found | Pairs listed per 1,000 words |
| --- | --- | --- |
| Number | 96% | 0.03 |
| Name | 88% | 0.04 |
| Negation | 80% | 0.88 |
| Certainty | 70% | 0.71 |
| Scope | 97% | 0.41 |
| Dropped sentence | 95% | 0.14 |
| Added sentence | 91% | 0.07 |

These figures come from 34 real rewrites (71,000 words). The word lists were tuned on the same rewrites, so expect somewhat worse results elsewhere. The lists are English; in other languages only numbers and dropped or added sentences are checked. Protected text, such as quotations in non-fiction, is not compared because it cannot change.

**Banned words** (`lexicon.avoid_words`). The result is searched for whole words and phrases from `lexicon.avoid_words` and `lexicon.avoid_phrases`, without regard to case. Sentences that hold one go back to the model once, on their own. A correction is used only if it is free of banned words, keeps its placeholders, has a similar length and passes the meaning check. Headings are reported, not corrected.

**What was taken out** (`removed_habits`). Rewriting tends to flatten a text. For drafts of 250 words or more, the report compares contractions, first person, questions, the variety of words and the variety of sentence lengths, and says whether each was `kept` (no clear loss), `removed`, `removed_as_author_writes` (the rewrite is closer to the author's own average) or `removed_as_asked` (you forced another person).

#### Keeping passages that already fit

If part of a draft already reads like the author, for example because the author wrote it, a rewrite can only harm it. Such a passage is not sent to the model; the model sees its first and last words, so that the text around it connects. The bar is high on purpose. All of this must hold for a passage of at least 500 words of plain paragraphs:

- its style score is at least what the author's own unseen text typically reaches,
- the match probability is at least 0.97 even at the lower end of its 90% confidence interval,
- no scored value is more than 3 spreads from the author's average,
- it holds no banned word, and no dash or emoji that would have to go,
- the author profile rests on at least 10 segments of 500 words.

On unseen 500-word passages, 31% of the author's own passed. So did 0.3% of passages by other novelists, 1.2% between two present-day authors of similar non-fiction, and none written by a language model. With a corpus of only 2,000 words, 5% passed between the two present-day authors, hence the last condition.

Each run of plain paragraphs is judged from its start in pieces of about 500 words. Headings, lists, quotations and code end a run. So a passage by the author is often missed when it follows other text without a heading, and it is then rewritten as before. The reverse also happens: one test piece passed although a language model had written a quarter of it.

Kept passages are listed as `kept_passages` in the deviations report. Straight quotes and local spelling still apply to them, so that the document stays consistent. With a forced narrative person nothing is kept. To rewrite everything, set `keep_fitting.enabled` to `false`.

If `general-guidelines.md` is present in the repository root or next to the scripts, its humanization rules (adapted from softaworks/agent-toolkit by @leonardocouy) are parsed with an LLM by default. Deterministically conflicting guidance (based on fingerprint signals such as em-dash rate, hedging or first-person use) is dropped before prompting, and so are guidelines against words that this author favours. This introduces one additional LLM call when enabled. Parsed rules are cached in `humanizer_rules.cache.json` next to the scripts and are only re-parsed when `general-guidelines.md` changes. LLM parsing can be disabled via `--no-humanizer-llm-parse`, or the guidelines can be disabled entirely via `--no-humanizer-guidelines`.

Pronoun override flags let you force the narrative voice regardless of the fingerprint: `--1st-person`, `--2nd-person`, or `--3rd-person`. When `--3rd-person` is combined with `--author-name AUTHOR_NAME`, the LLM is instructed to occasionally use that name instead of he/she/they where it reads naturally, including once after each Markdown heading when the following prose naturally refers to the author/narrator.

#### Interpreting forced-voice logs (verbose mode)

When a pronoun override is active, each chunk is checked for "wrong-person" pronouns used in subject-like roles. If violations are detected, the system first tries deterministic sentence-level repair and then sentence-only LLM repair before spending a full chunk voice retry.

You will see log lines like:

```
  - Chunk 1/2: sentence-level voice repair 2 sentence(s)
  - Chunk 1/2: voice retry 1/1 (mode=third; allowed_count=105; violations[first_person=1, second_person=8]; ignored[first_person_non_subject=4, second_person_non_subject=4])
```

How to read this:
- `voice retry 1/1`: the current attempt failed the forced-voice check, and the system is about to spend its 1st (and final) voice retry. `voice_max_retries=N` means "up to N additional voice retries after the initial attempt".
- `mode=third`: the forced voice mode for this run (`first`, `second`, or `third`).
- `allowed_count=105`: how many pronoun tokens match the target mode in the chunk's author-voice text. This is a coverage signal, not a violation signal. It is used as a tie-breaker when selecting the best attempt (more target-voice pronouns is better when violations are equal).
- `violations[...]`: disallowed pronouns that look like grammatical subjects (approximate heuristic, not a full parser). In this example, third-person voice is being forced, but the model still produced some first-person ("I/we") and second-person ("you") subject-like uses.
- `ignored[...]`: disallowed pronouns that were detected but treated as non-subject roles and therefore not counted as voice violations. This is how object/complement cases stay legal. Example: with `--1st-person`, "I had to help him" should not count "him" as a voice violation.

Notes and common gotchas:
- The check runs on "author-voice" text only (blockquotes/references/citations are excluded; and in non-fiction mode, multi-word quotations are masked/preserved), so the voice loop is not usually driven by quoted material unless you are in fiction mode.
- If you see mostly `second_person` violations while forcing `first` or `third`, that often indicates direct address ("you ...") is persisting (commonly in dialogue or instructional prose).
- If voice retries are exhausting frequently, adjust `style_retry.voice_max_retries` (voice budget) independently of `style_retry.max_retries` (style budget). Voice and style loops are separate: voice retries are triggered by pronoun violations; style retries are triggered by compliance score falling below the threshold.

`--local-spelling {none|canadian|australian|british|us}` overrides both split spelling settings for a single run.  
`--local-spelling-llm {none|canadian|australian|british|us}` overrides only `humanizer_mandatory.force_local_spelling_LLM`.  
`--local-spelling-rules {none|canadian|australian|british|us}` overrides only `humanizer_mandatory.force_local_spelling_rules`.  
`--perplexity {default|low|medium|high|extreme}` overrides tunables `perplexity_level` for a single run.  
`--roster [int]` enables multi-model chunk routing from the [model roster](#model-roster); with an integer seed, each roster cycle is shuffled deterministically and no model repeats until all entries are used. Roster entries inherit `think`/`reasoning_effort` from your LLM settings unless explicitly overridden; blank or missing values keep the inherited defaults.  
`--seed [int]` overrides `humanizer_variance.seed` for a single run (`0` or omitted value = random seed). The override also drives controller‑overlay sampling so both systems remain aligned.
`--query perplexity` (or `--query=perplexity`) prints the configured perplexity level on a single line and exits; other arguments are ignored.

Example (British spelling with mixed contexts):

Input:

```
The program compiled quickly. The program airs tonight on the public broadcaster.
```

Output with `--local-spelling british`:

```
The program compiled quickly. The programme airs tonight on the public broadcaster.
```

Rules used for the example (from `config.local_spelling_rules.json`):

```json
{
  "id": "program_programme",
  "variants": {
    "us": "program",
    "canadian": "program",
    "british": "programme",
    "australian": "programme"
  },
  "avoid_if": {
    "any": [
      "algorithm",
      "api",
      "application",
      "binary",
      "code",
      "compile",
      "compiler",
      "debug",
      "programming",
      "software"
    ]
  },
  "apply_if": {
    "any": [
      "broadcast",
      "episode",
      "public",
      "radio",
      "television",
      "tv"
    ]
  },
  "window": 6
}
```

Rule precedence (local spelling):
- **Context rules first** (`context_variants`): evaluated before any direct/suffix rules.  
  - `block_if` wins (no change).  
  - `apply_if` must be satisfied (otherwise the rule is skipped).  
  - `avoid_if` blocks the rule if matched.  
- **Direct variants** next (`direct_variants`), then **suffix variants** (`suffix_variants`), then **double‑L inflections**.

So in the example, the first “program” sees `compile` nearby and is blocked by `avoid_if`, but the second “program” sees `broadcast/public` and is converted to “programme.”

Lexical avoidance vs. local spelling: avoidance checks are normalized to **US spelling** for matching, then the **output** is normalized to the selected local spelling. This avoids missing soft avoids when the output uses local variants (for example, “colour” vs “color”). Fingerprints store lexicon entries in a **US‑normalized baseline** so cross‑profile comparisons are consistent, and local spelling is applied only at rewrite time.

Embedded BASE64 images are removed from prompts to avoid excessive token usage and re-inserted into the rewritten output.
Blockquotes, reference sections, footnotes, and inline citations are preserved verbatim and excluded from style transfer.

Outputs:
- `draft.md.styled.md`: rewritten text
- `draft.md.styled.md.deviations.json`: any rule conflicts or deviations
  - Includes `llm_provenance` with requested model IDs, effective generation parameters, chunk indices, recovery depth, call status, usage where available, and run seeds. Rust also records the provider-reported model when available. The report remains a JSON array; see `deviations.schema.json`. Credentials and endpoint URLs are excluded from provenance. The trace covers rewriting and rewrite-related repairs, not cached guideline parsing or individual transport retry attempts.
  - When `--metrics` is enabled, includes `humanization_metrics` for **both input and output**, with heuristic quantitative scores plus an aggregate 0–100 score (`aggregate_score_100`).
  - Metrics include: lexical diversity (TTR, Herdan’s C, Guiraud’s R, Maas TTR), Yule’s K, Simpson’s D, repetition inverse, sentence/paragraph burstiness, punctuation variety/entropy, function‑word entropy and KL‑inverse vs fingerprint, sentence‑length JS‑inverse vs fingerprint, character trigram entropy, and average word length.

---

### 3. Local HTTP API

Run the local API (HTTP only; local deployment intent):

```bash
python fingerprint_api.py --host 127.0.0.1 --port 8765
```

You can also set the API port with `--api N`:

```bash
python fingerprint_api.py --host 127.0.0.1 --api 8765
```

Wrapper script:

```bash
./scripts/fingerprint_api.sh --host 127.0.0.1 --port 8765
```

`--api` is also accepted by the wrapper because all args are passed through unchanged.

The API stores fingerprints in a repository-root subdirectory (`fingerprint_store/`), or in the folder given with `--store-dir`, as:
- `<guid>.fingerprint.json`
- `<guid>.meta.json`

Methods:
- `POST /make`: accepts text and creates a fingerprint; returns a GUID
- `POST /apply`: accepts GUID + text and returns rewritten text + deviations
- `POST /rate`: accepts GUID + text and returns style-match probability
- `POST /similarity`: accepts two GUIDs and returns fingerprint similarity diagnostics

Example: `make`

```bash
curl -s http://127.0.0.1:8765/make \
  -H "Content-Type: application/json" \
  -d '{"text":"Sample corpus text for style extraction."}'
```

Example: `apply`

```bash
curl -s http://127.0.0.1:8765/apply \
  -H "Content-Type: application/json" \
  -d '{"id":"<GUID_FROM_MAKE>","text":"New text to rewrite."}'
```

Example: `rate`

```bash
curl -s http://127.0.0.1:8765/rate \
  -H "Content-Type: application/json" \
  -d '{"id":"<GUID_FROM_MAKE>","text":"Candidate text segment."}'
```

Example: `similarity`

```bash
curl -s http://127.0.0.1:8765/similarity \
  -H "Content-Type: application/json" \
  -d '{"id_a":"<GUID_A>","id_b":"<GUID_B>"}'
```

Swagger/OpenAPI artifacts:
- `api/swagger/openapi.yaml`
- `api/swagger/openapi.json`

`make` and `apply` need a language model. Until the [LLM settings](#configuration) are filled in, they answer with status 503, `"error": "llm_not_configured"` and instructions in `detail`. You can fill them in while the server runs.

The API also serves:
- `GET /health` (`llm_configured` tells whether the LLM settings are filled in)
- `GET /openapi.yaml`
- `GET /openapi.json`

`rate` probability details:
- Base score: local style compliance score (`0..1`) from the same measurement layer used by rewrite retries.
- With an [author profile](#the-author-profile), the probability compares the score with those of the author's own unseen text and of the reference writers at the same length, and counts both as equally likely beforehand. Edited targets do not change it. Python and Rust give the same result.
- Without one, or when the request sets `threshold`, `slope` or `evidence_tokens`, it is a logistic curve centered at the style threshold (default: `config.tunables.json -> style_retry.threshold`). Rust centers that curve at `0.75`, so do not compare the two.
- Short segments are drawn toward `0.5`, and a 90% confidence interval is returned.
- It answers "this author, or one of the reference writers?", not "did this author write it?". Do not use it as proof of authorship.

`similarity` method details:
- Compares two stored fingerprints directly (no rewrite step).
- Uses interpretable per-component signals (histogram/divergence, rate similarity, function-word distribution, lexical overlap).
- Returns:
  - overall `similarity_score` (`0..1`)
  - `distance_score` (`1 - similarity`)
  - per-component metrics and top differences
  - coverage and confidence hints to show when the comparison is underpowered.

---

### 4. API GUI Harness

The GUI harness provides a no-`curl` way to try all API endpoints:
- `POST /make`
- `POST /apply`
- `POST /rate`
- `POST /similarity`
- utility calls: `GET /health`, `GET /openapi.json`, `GET /openapi.yaml`

Launcher script (runnable from anywhere):

```bash
./scripts/fingerprint_api_harness.sh
```

How port selection works:
- The launcher defines a constant at the top of the script: `API_PORT=8765`
- It starts the harness with `--api "${API_PORT}"` by default
- You can still override it at runtime, for example:

```bash
./scripts/fingerprint_api_harness.sh --api 9000
```

Typical flow:
1. Start the API server (`fingerprint_api.py`) on a chosen port.
2. Start the harness script.
3. In the harness top bar, confirm host/port and click `Apply Host/Port`.
4. Use each endpoint tab to submit requests and inspect JSON responses in the Response panel.

The harness uses Tkinter (`python3-tk` on many Linux distros) plus `requests`.

---

### Visualize a Fingerprint

Generate an HTML dashboard to review key fingerprint settings and measurements:

```bash
python show_fingerprint.py path/to/fingerprint.json -o fingerprint_dashboard.html
```

Use `--open` to launch the dashboard in your browser.

Wrapper script (can be called from anywhere):

```bash
./scripts/show_fingerprint.sh path/to/fingerprint.json -o fingerprint_dashboard.html --open
```

---

## Output Files

### Style Fingerprint (`*.json`)

Contents include:
- `metadata`: corpus and extraction information
  - `metadata.corpus.document_count`: number of corpus documents
- `metadata.corpus.documents`: per-document metadata (path, title when available, size, language/locale, genres, time range)
- `measurements`: raw statistical signals (including `orthography_signals.spelling_variant`, paragraph rhythm, `lexical_signals.rare_words`, and `lexical_avoidance.rare_words` derived from a built-in common-words list)
  - `measurements.style_profile`: the [author profile](#the-author-profile)
- `targets`: stylistic constraints and distributions (including optional persona pronoun preferences)
- `lexicon`: preferred and avoided words and phrases (`avoid_words` = hard avoids, `avoid_words_soft` = soft avoids)
- `templates`: syntactic and rhetorical patterns
- `controls`: strictness, priority ordering, and optional humanizer variance (seeded, bounded micro‑variation)
- `validators`: scoring weights (`weights`, by section name) and checks
- `derived_instructions`: compiled prompts for generation and rewriting

This file is human readable, editable, version controllable and reusable across projects.

---

### API Fingerprint Store (`fingerprint_store/`)

When using `fingerprint_api.py`, fingerprints are tracked by GUID in a repo-root subdirectory:
- `fingerprint_store/<guid>.fingerprint.json`: stored fingerprint artifact
- `fingerprint_store/<guid>.meta.json`: metadata for source/run tracking

---

### API Specification Artifacts

- `api/swagger/openapi.yaml`: primary OpenAPI specification
- `api/swagger/openapi.json`: JSON-form OpenAPI specification

---

## Testing

Lightweight smoke tests are located in `tests/` and exercise the full pipeline using small fixtures when LLM tests are enabled. By default, only the regression suites run (no LLM calls).

To run the smoke test:

```bash
./tests/run_smoke.sh
```

Artifacts are written to `tests/_artifacts/` (gitignored).

The v1.1.0 regression suite (no API calls) is found in `tests/test_v1_1_0_regression.py` and is automatically executed by `run_smoke.sh`. It can also be run directly:

```bash
./tests/run_v1_1_0_regression.sh
```

The v1.5.x regression suite (no API calls) is found in `tests/test_v1_5_X_regression.py` and is also executed by `run_smoke.sh`:

```bash
./tests/run_v1_5_X_regression.sh
```

The v1.7.x regression suite (no API calls) is found in `tests/test_v1_7_X_regression.py` and is also executed by `run_smoke.sh`:

```bash
./tests/run_v1_7_X_regression.sh
```

The v1.8.x regression suite (no API calls) is found in `tests/test_v1_8_X_regression.py` and is also executed by `run_smoke.sh`:

```bash
./tests/run_v1_8_X_regression.sh
```

The original v2.0 aggregate regression runner remains available as `tests/run_v2_0_X_regression.sh`. Both versioned runners discover the current Python regression tests and exercise the current Rust implementation.

The v2.1.x regression suite, which also covers v2.2, adds offline coverage of the author profile and its scoring, the checks after a rewrite, the LLM settings files and their checks, the MCP client, guideline cache and fallback recovery, CLI options, RPC errors and subprocess cleanup. It runs automatically in the smoke suite.

```bash
python3 tests/test_v2_1_X_regression.py
./tests/run_v2_1_X_regression.sh
```

Both versions must reproduce `MCP-Rust/testdata/style_profile.json` and `rewrite_checks.json` beside it, so that a fingerprint scores the same and a rewrite is checked the same in each. After an intended change to the measurements, the reference, the scoring or the checks, write them again with `UPDATE_STYLE_FIXTURE=1 python3 tests/test_v2_1_X_regression.py TestAuthorProfile TestRewriteChecks`.

The full runner includes Python and Rust checks; use `--python-only` or `--rust-only` to isolate either implementation. Live inference requires `--llm-tests`.

See [Release Notes (v2.2.1)](RELEASE_NOTES_v2.2.1.md) for changes since v2.2.0, and [Release Notes (v2.2)](RELEASE_NOTES_v2.2.md) for changes since v2.1.0.

An LLM connectivity check and the end-to-end fingerprint/apply smoke path can be enabled by passing `--llm-tests` to `run_smoke.sh`, which runs `tests/test_llm_smoke.py` using the same LLM settings.

---

## Style Model Schema

The schema models several layers:
- Orthography and formatting
- Punctuation signature
- Sentence rhythm and clause structure
- Paragraph architecture
- Lexical preferences
- Semantic tendencies
- Rhetorical moves
- Persona and stance (including pronoun preferences)

Supported features include:
- Target values with tolerance ranges
- Histograms rather than single averages
- Hard versus soft constraints
- Priority-ordered enforcement

This enables interpretable, controllable generation rather than opaque imitation.

---

## Ethics and Intended Use

The project is intended for:
- Personal writing consistency
- Author self-modelling
- Editing assistance
- Long-term voice preservation

It is not intended for:
- Impersonating living authors without consent
- Passing generated text off as another person
- Circumventing authorship or attribution

Do not use these tools to mimic current authors without their consent, or to make readers believe that someone wrote a text they did not write. A closer stylistic match makes this more important, not less.

You are responsible for following these rules. The software does not check whose writing you use and does not refuse work, because it cannot tell a misuse from a legitimate use such as modelling your own style, editing with an author's permission or studying historic authors.

Recommended practice:
- Use only your own writing, writing you have permission to use, or public-domain corpora
- Keep `do_not_imitate_living_author` in the fingerprint's controls as a reminder for whoever uses the file. It is a note, not a lock
- Clearly label AI-assisted outputs when appropriate

---

## Roadmap

Planned extensions:
- [ ] JSON Schema validation (`jsonschema`)
- [ ] HTML / PDF corpus ingestion
- [ ] Streaming support for long-running LLM calls
- [ ] Style similarity scoring CLI
- [ ] Batch rewriting
- [ ] Fine-grained constraint toggles
- [ ] Visualisation of stylistic distributions

---

## References

Core research areas:

- Stylometry / computational stylistics  
- Authorship attribution  
- Text style transfer  
- Interpretable controllable generation  

Representative terms:

- *Stylometric profiling*  
- *Author‑conditioned text generation*  
- *Feature‑based style modeling*  
- *Constraint‑augmented rewriting*

---

## Acknowledgments

Inspired by:
- Stylometric authorship research
- Controllable text generation literature
- Practical needs for long-term personal voice consistency

---

*stylometric-transfer: explicit style models for interpretable author voice transfer*
