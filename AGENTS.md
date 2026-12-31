# AGENTS.md

> Guidance for automated coding agents working on `stylometric-transfer`

This document describes the **purpose, architecture, conventions, constraints, and development roadmap** for the `stylometric-transfer` project so that an automated agent can reliably continue development without prior conversation context.

---

## 1. Project Mission

`stylometric-transfer` implements:

- **Stylometric profiling** — extracting an explicit, interpretable style model from an author’s writing corpus
- **Author-conditioned style transfer** — rewriting text to match that style while preserving meaning

The defining design principle is:

> **Explicit, interpretable, versionable style models** rather than fine‑tuning or opaque embeddings.

The system must:
- Remain inspectable by humans
- Keep the style model as JSON
- Avoid fine‑tuning or hidden representations
- Preserve meaning strictly in rewriting

---

## 2. Conceptual Terminology (Canonical)

Use the following terms consistently in code, docs, and comments:

- **Stylometry** — quantitative analysis of writing style
- **Stylometric profile / style fingerprint** — the JSON artifact
- **Style transfer** — rewriting while preserving semantics
- **Author‑conditioned generation** — generation guided by fingerprint
- **Explicit style model** — rule‑ and feature‑based JSON

Avoid ambiguous terms like “clone” in public documentation.

---

## 3. Current Architecture

### Files

- `fingerprint_style.py`
  - Input: compressed corpus archive (`.zip`, `.tar*`)
  - Output: `style_fingerprint.json`
  - Responsibilities:
    - Extract archive
    - Read text files
    - Compute stylometric measurements locally
    - Filter out blockquotes, reference sections, footnotes and inline citation markers from style analysis (the boilerplate-notice patterns never match; fixing them would change measurements that existing fingerprints rely on)
    - Detect fiction vs non-fiction; in non-fiction, multi-word quotations are excluded from profiling (override with `--fiction` / `--non-fiction`)
    - Strip embedded BASE64 images from prompts
    - Select representative excerpts
    - Call LLM to synthesise fingerprint JSON
    - If chunking excerpts, merge partial fingerprints via a dedicated LLM merge prompt
    - Prefilter likely proper-name phrases (honorifics + capitalization-ratio heuristics) and rank phrase candidates with the LLM to drop proper names
    - Optionally rank rare-word candidates with the LLM (shared with common-phrase validation) to de-prioritize proper names
    - Validate common phrases via a separate LLM pass to remove OCR/citation noise (with deterministic prefilters for proper names, entity blacklist matches, and date patterns; disable with `--no-phrase-validation`)
    - Repair invalid JSON if necessary
    - Turn the lists in `templates` into arrays when the model wrote another form (`normalize_templates`, also in `MCP-Rust/src/fingerprint.rs`: change both together)
    - Normalize verbose/duplicative `controls.rewrite_policy` clauses and filter `priority_order` to short tokens before writing the fingerprint
    - Normalize lexicon spelling to a US baseline (except literal hard avoids)
    - Add `measurements.style_profile` (see `style_profile.py`) after synthesis, and widen target ranges that exclude the author's own average. The profile is never sent to the LLM
    - `--refresh-profile`: only add or update the profile of the existing `--out` fingerprint; no LLM call, and target ranges are reported, not changed
  - CLI short flags: `-c` (config, optional; defaults to `config.llm.json` with its private file in the working directory, else next to script), `-a` (archive), `-o` (out), `-v` (verbose)
  - Extra: `--max-prompt-tokens` overrides chunking threshold; `--debug` emits jq-formatted parsed LLM JSON responses to stderr
  - Defaults: if `--profile-id` or `--author-name` are omitted, both default to the output filename without the `.json` extension

- `apply_fingerprint.py`
  - Input: fingerprint JSON + Markdown file
  - Output: rewritten Markdown + deviations report
  - Preserve the deviations array and its `llm_provenance` metadata (see `deviations.schema.json`); never serialize credentials or endpoint URLs into provenance.
  - Responsibilities:
    - Measure input text
    - Detect fiction vs non-fiction; in non-fiction, multi-word quotations are preserved verbatim (override with `--fiction` / `--non-fiction`)
    - Preserve front matter, blockquotes, reference sections, footnotes, and inline citations verbatim (excluded from style transfer)
    - Hide inline code, HTML, math (`$...$` by the Pandoc rule, so currency is not math) and HTML entities behind placeholders before the LLM call; undo the masking passes in reverse order (`restore_masked_regions`), because placeholders nest. Fenced code is sent to the LLM but kept out of the deterministic clean-up rules
    - Strip embedded BASE64 images before prompt and re-insert after rewrite
    - Call LLM with fingerprint + measurements
    - Parse LLM JSON with deterministic repair for common malformed quote escaping in `final_markdown`, `chunk_summary`, deviation `reason` fields, and `self_check.notes` before falling back to LLM repair
    - Instruct the model to preserve meaning, including certainty, frequency and scope. The code verifies placeholders, missing sections and changes in length, and lists sentence pairs whose meaning may differ (`rewrite_checks.py`). That check misses changes and lists harmless pairs: never document meaning as guaranteed, and never let the check reject a rewrite
    - Keep the attempt with the fewest possible changes of meaning, then the best style score
    - Search the result for `lexicon.avoid_words` and `avoid_phrases`, and send the sentences concerned back once per chunk; a correction that would do harm is not used
    - Leave passages alone that clearly fit already (`keep_fitting` tunables). The bar was set by measurement; test again before lowering it
    - Report habits of the draft that the rewrite removed, and send whole-number goals for what can be counted
    - Score style compliance locally (against `measurements.style_profile` when the fingerprint has one, else with the original scoring, which must stay unchanged) and retry below the calibrated threshold with actionable feedback (prioritized failed constraints, actual/target measurements, response diagnostics, and preservation instructions; disable with `--no-style-retry`)
    - Apply `general-guidelines.md` humanizer rules when available, using an LLM parser by default then deterministically filtering out conflicts (disable with `--no-humanizer-llm-parse` or `--no-humanizer-guidelines`)
    - Let the author's measured habits win over general rules (`humanizer_mandatory.respect_author_habits`): em dashes stay when the author uses them, and rules against words the author favours are dropped
    - Cache parsed humanizer rules in `humanizer_rules.cache.json` (script directory) and re-parse only when guidelines change
    - Sanitize trailing parenthetical/comma qualifiers in headings when enabled (humanizer_mandatory)
    - Apply heading-case normalization according to `humanizer_mandatory.heading_case_normalization`:
      - `automatic` (no deterministic heading-case transform)
      - `identical` (restore source heading case)
      - `by-level` (per-level policy via `heading_case_by_level`)
    - Optionally preserve source proper-name casing in deterministic heading transforms (`preserve_proper_name_case`)
    - Normalize verbose/duplicative `controls.rewrite_policy` clauses and filter `priority_order` when loading a fingerprint
    - Normalize lexical avoidance checks to US spelling for matching, then apply local spelling to final output
    - In forced-person mode, attempt deterministic sentence-level pronoun repair and sentence-only LLM repair before resending the whole chunk
    - Return rewritten text and deviations
    - Console output uses compact colorized box-drawing tables for run settings, mode, artifacts, counts, and metrics (`NO_COLOR=1` or `CLICOLOR=0` disables ANSI colors); table headers use a very dark blue background with bright text; final apply output consolidates artifacts, count deltas, and metrics into one result table; compatible rows stream under one header, headers use double-line separators, logical rows use single-line separators, packed setting/value groups use double vertical separators between groups, status lines close/restart table sections, and long cells wrap onto aligned continuation lines; verbose mode also reports grouped tuning, retry budgets, chunk token summaries, concise retry lines, and best-attempt selection details
  - CLI short flags: `-c` (config, optional; defaults to `config.llm.json` with its private file in the working directory, else next to script), `-f` (fingerprint; adds `.json` if missing), `-i` (input), `-o` (out), `-v` (verbose)
  - Extra: `--max-prompt-tokens` overrides chunking threshold; `--debug` emits jq-formatted parsed LLM JSON responses to stderr
  - Overrides: `--1st-person` / `--2nd-person` / `--3rd-person` force narrative voice regardless of fingerprint; with `--3rd-person`, `--author-name AUTHOR_NAME` asks the LLM to occasionally use that name instead of he/she/they, including once after headings when natural
  - Runtime overrides: `--local-spelling {none|canadian|australian|british|us}` (applies to both LLM + deterministic rules), `--local-spelling-llm ...`, `--local-spelling-rules ...`, `--perplexity {default|low|medium|high|extreme}`, `--roster [N]` (optional seeded chunk-level roster shuffle), and `--seed [N]` (omitted value or `0` => random run seed)

- `fingerprint_api.py`
  - Local HTTP server (non-production; HTTP only) with:
    - `POST /make`: accepts text, generates/stores fingerprint, returns GUID
    - `POST /apply`: accepts GUID + text, applies stored fingerprint
    - `POST /rate`: accepts GUID + text, returns stylometric match probability
    - `POST /similarity`: accepts two GUIDs, returns fingerprint similarity score + component diagnostics
  - Port controls: `--port` (default `8765`) and `--api` (alias for API port, takes precedence when provided)
  - Uses the same config modalities as CLI (`config.llm.json`, `config.tunables.json`, `config.avoid.txt`, `config.local_spelling_rules.json`, `config.llm.roster.json` via existing entry points)
  - Uses repository-root `fingerprint_store/` for GUID tracking (`<guid>.fingerprint.json`, `<guid>.meta.json`)
  - Exposes local docs helpers: `GET /openapi.yaml`, `GET /openapi.json`, `GET /health`
- `fingerprint_api_harness.py`
  - Tkinter GUI demo harness for local API testing (make/apply/rate/similarity + docs/health helpers)
  - Accepts `--host` and `--api` to target a running local API instance
- `scripts/fingerprint_style.sh`, `scripts/apply_fingerprint.sh`, `scripts/show_fingerprint.sh`, `scripts/fingerprint_api.sh`, and `scripts/fingerprint_api_harness.sh`
  - Bash wrappers around the Python entry points
  - Pass all CLI args through unchanged
  - `scripts/fingerprint_api_harness.sh` seeds a default `API_PORT` constant (`8765`) and still allows runtime override via `--api`
- `scripts/fingerprint_mcp_client.py`
  - Client of the Rust server for the `*_MCP.sh` wrappers. Starts a private server over stdio, or uses the running one in `STYLO_MCP_URL` if it answers within `SERVICE_TIMEOUT`
  - Falls back to a private server only before a tool call. Never repeat a failed call, because it may have used the model. A run with settings of its own must not use the running server, which has its own settings
- `stylometric-transfer.sh`
  - Launcher for the built Rust server; passes all arguments through and defaults to `serve`
- `deploy/Linux/build.sh`, `deploy/Windows/build.bat`, `*.spec`, `requirements.txt`
  - Build stand-alone Python executables with PyInstaller. Never add a `*.private.json` file to a `.spec` file, because it may hold a key
- `emoji-substitutions.json`
  - Text equivalents for the `replace` emoji policy; the Rust copy is `MCP-Rust/resources/emoji-substitutions.json`
- `show_fingerprint.py`
  - Generates a standalone HTML dashboard for a fingerprint JSON
- `utils.py`
  - Shared helper module for lightweight stats and text-splitting primitives used by both entry points
- `common.py`
  - Shared cross-entry-point helpers:
    - CWD/script path resolution
    - required/optional config path resolution
    - GUID store read/write helpers
    - calibrated style probability mapping helpers
- `api/swagger/openapi.yaml`, `api/swagger/openapi.json`
  - Dedicated Swagger/OpenAPI artifacts for `fingerprint_api.py`

- `style_profile.py`, `config.style_metrics.json`, `config.style_reference.json`
  - How the author's values vary, which common words they use more or less than the reference writers, and the calibration of the style score, threshold and match probability. `MCP-Rust/src/style_profile.rs` is the Rust counterpart: change both together, keep both copies of each JSON file identical, and rewrite the shared fixture `MCP-Rust/testdata/style_profile.json` (`UPDATE_STYLE_FIXTURE=1 python3 tests/test_v2_1_X_regression.py TestAuthorProfile`)
  - `free_words` are the only words ever suggested to a model, because each has alternatives that keep the meaning. Never move a word there that carries meaning, such as `not` or `behind`
  - After a change to the metrics, the words or `compute_measurements`, rebuild the reference with `scripts/build_style_reference.py` from public-domain texts. It must hold statistics only, and never statistics of private texts. A user's own reference goes in `config.style_reference.private.json`, which git ignores
  - `meaning_words` and metrics with `"scored": false` say how certain, how often or how many. They are measured, never scored, and must never appear in feedback to a model
- `rewrite_checks.py`, `config.rewrite_checks.json`
  - Model-free checks of a rewrite against its source, the search for banned words, removed habits, and the search for runs of prose. `MCP-Rust/src/rewrite_checks.rs` is the Rust counterpart: change both together, keep both copies of the JSON file identical, and rewrite the shared fixture `MCP-Rust/testdata/rewrite_checks.json` (`UPDATE_STYLE_FIXTURE=1 python3 tests/test_v2_1_X_regression.py TestRewriteChecks`)
  - No regular expression may use look-around, which Rust's `regex` lacks
- `claude_code_llm.py`
  - The `claude_code` provider: sends requests through the user's Claude Code sign-in (`claude -p`) for both Python entry points; `MCP-Rust/src/claude_code.rs` is its Rust counterpart, so change both together
  - Never read, store or print the sign-in itself, and keep API-key variables out of the command's environment
  - Errors carry a `kind`; only `temporary` ones are retried unchanged

- `model_limits.py`
  - Context and output limits of a model, asked from its server once per run, and the largest piece of text that can be rewritten in one go. `MCP-Rust/src/limits.rs` is the Rust counterpart (the budget is in `apply.rs`): change both together
  - Send these requests only to the configured provider, and never trust a trained maximum (`n_ctx_train`) as the running context

- `prompts.json`
  - Externalized prompt templates used by both Python entry points
  - Located next to the Python scripts; loaded at runtime

- `config.llm.json` and `config.llm.private.json`
  - `config.llm.json` is a tracked template with placeholders. **Never put a real key, endpoint or account detail in it.** The user's own settings go in `config.llm.private.json`, which git ignores and which overrides the template key by key
  - The rule covers LLM settings and rosters, not other files such as `config.tunables.json`: `X.private.json` overrides the `X.json` beside it, whichever of the two is named (`common.py`: `read_config_json`; `MCP-Rust/src/settings.rs`: `read`). Change both versions together
  - `read_llm_settings` checks that the provider's required settings are present and no longer hold placeholder text. It raises `SettingsError`, which names the setting and the file but never a value
  - OpenAI‑compatible, or `"provider": "claude_code"` for the user's Claude plan (no key or endpoint)
  - `local_server` (Rust version only) loads a local model on demand after a check of the free GPU memory; see [MCP-Rust/AGENTS.md](MCP-Rust/AGENTS.md)
  - `max_prompt_tokens` and `max_tokens` take a number or `"auto"`; a missing `max_prompt_tokens` counts as `"auto"`, which falls back to `max_tokens` when the provider reports no limits
  - `max_retries` / `backoff_*` control exponential backoff on transient LLM failures (transport-level retries per HTTP call)
  - Optional `lexicon_hints.json` can be used to inject preferred/avoided phrases into fingerprinting
- `config.llm.roster.json` and `config.llm.roster.private.json`
  - Same template and private-file rule; a private `roster` list replaces the template's list as a whole
  - Optional ordered roster used by `apply_fingerprint.py --roster` and `scripts/apply_fingerprint_MCP.sh --roster [N]`.
  - Supports per-entry overrides (`provider`, `claude_command`, `model`, `base_url`, `api_key`, temperature, retry/backoff fields, token limits, `think`, `reasoning_effort`); omitted or blank values inherit from `config.llm.json`
  - In seeded mode, each roster cycle is shuffled without repeating an entry until the cycle is exhausted
  - The standalone Rust server loads an operator-owned `roster_file` relative to its LLM configuration. MCP clients use `get_roster` and per-request `apply` arguments (`roster_enabled`, `roster`, `roster_seed`); the selection cannot change provider URLs or credentials. Set the operator default to `roster_enabled: false` for opt-in rotation. See [MCP-Rust/AGENTS.md](MCP-Rust/AGENTS.md).
- `config.tunables.json`
  - Overrides humanizer conflict thresholds for `apply_fingerprint.py`
  - See README for per‑field explanations and defaults
  - Includes mandatory humanizer controls (precedence of the author's habits, em‑dash ban, emoji policy, curly-quote normalization for single/double quotes, heading qualifier sanitization, heading-case normalization mode)
  - Includes bounded stochastic variance controls (seeded micro‑operations; they run only in the Rust version, because the Python patterns never match)
  - Includes style retry controls (delta‑feedback retries) with separate voice/style caps in forced-person mode
  - `style_retry.use_calibrated_threshold` uses the threshold measured for the author; `style_retry.threshold` applies without an author profile. `--style-retry-threshold` wins over both
  - `style_retry.max_retries` caps style-loop retries; `style_retry.voice_max_retries` (optional) independently caps voice-loop retries in forced-person mode
  - `humanization_controller.max_feedback_retries` only caps how many style retries include controller-overlay feedback; it does not increase retry count
  - Includes humanization metric weights for the aggregate 0–100 score
  - Includes corpus-derived humanization baseline settings (rolling windows embedded in fingerprints for auditability; stripped from what the LLM sees during rewriting)
  - Includes humanization controller overlays (per-chunk target variation derived from baseline)
  - Includes an optional cap on input tokens per chunk (`null` by default: the limits of the model decide), the slowest expected model speed, split strategy (`chunk_split_on`), and rolling chunk summaries for semantic continuity
  - Includes perplexity presets (`perplexity_level` + per-level profile overrides) that tune bounded variability, chunking knobs, and LLM temperature multiplier
  - Includes minimum chunk counts when perturbations are enabled (1 by default, higher in the `low` to `extreme` presets; a target: extra cuts are made only between paragraphs)
  - Chunks are slices of the document that keep the whitespace in front of them: `"".join(chunks)` must give the document back. `unwrap_chunk` takes that whitespace and shared indentation off before the LLM call, `rewrap_chunk` puts it back
  - Includes chunk-recovery split controls when the LLM repeatedly returns invalid output
  - Includes variance-aware chunk sizing (a smaller cap for higher-variance styles)
  - Includes lexical signal limits (rare word list size)
  - Includes lexical avoidance limits (rare word list size)
  - Includes controls normalization (rewrite-policy de-dup + priority-order filtering)
  - Includes fiction-detection thresholds (quote span/ratio heuristics)
  - Includes switches for the checks after a rewrite (`rewrite_checks`), whole-number goals (`count_goals`) and the bar for passages left as they are (`keep_fitting`)
  - Includes section‑restore controls (fuzzy heading match + restoration caps)
  - Includes deterministic redundancy post-processing controls (near-duplicate prose pruning and long unordered-list density throttling)
  - Includes optional sanity checks such as line/word/paragraph count change warnings
  - The current tunables may be embedded into fingerprints as `metadata.extraction.tunables_snapshot` for auditability
- `config.avoid.txt`
  - Optional global avoid list (one word/phrase per line)
  - Applied during fingerprinting (via lexicon hints) and merged into `lexicon.avoid_words` (hard avoids) during application
  - Entries are literal (no spelling normalization); include any local spelling variants you need
  - The finished text is searched for these entries; what is left is reported, not removed by force
- `config.common_words.txt`
  - Optional common-word list (one word per line)
  - Used to derive `measurements.lexical_avoidance.rare_words` (common words absent from the corpus)
  - Supports `word <zipf_frequency>` format to prioritize higher‑frequency words
  - These omissions are intended as soft avoids (`lexicon.avoid_words_soft`) rather than hard bans
- `config.entity_blacklist.txt`
  - Optional entity blacklist (people, places, organizations; one per line)
  - Used to suppress proper‑name phrases during common-phrase validation
- `config.local_spelling_rules.json`
  - Locale spelling rules used by deterministic local-spelling enforcement in `apply_fingerprint.py`
  - Supports direct variants, suffix variants, and context-aware variants with rule precedence

### Data Flow

```
Corpus → Voice-filtered local stats → LLM synthesis → Fingerprint JSON
Fingerprint + Draft → Voice-filtered local stats → LLM rewrite → Styled Markdown
HTTP Text + GUID → fingerprint_api.py → make/apply/rate/similarity orchestration (+ local store)
```

### 3.1 Fast Onboarding for Agents

If you are joining this codebase cold, do this first:

1. Run `./tests/run_smoke.sh` to validate non-LLM regression health.
2. Read `config.tunables.json` to understand active runtime behavior (many defaults are intentionally overridden there).
3. Confirm active CLI surfaces:
   - `python fingerprint_style.py --help`
   - `python apply_fingerprint.py --help`
   - `python show_fingerprint.py --help`
   - `python fingerprint_api.py --help`
   - `python fingerprint_api_harness.py --help`
4. Before changing rewrite behavior, inspect these hotspots:
   - Retry/chunk orchestration and compliance loops in `apply_fingerprint.py`
   - Deterministic post-processing (spelling, quotes, heading normalization) in `apply_fingerprint.py`
   - Lexical normalization and rare/common-word filtering in `fingerprint_style.py`
5. If a change affects tunables, CLI behavior, or HTTP API behavior, update all of:
   - `README.md`
   - `AGENTS.md`
   - `api/swagger/openapi.yaml` and `api/swagger/openapi.json` (when endpoint/request/response contracts change)
   - `config.tunables.schema.json`
   - `UML-Apply.md` / `UML-Fingerprint.md` (if flow changed)

Common pitfalls:
- Retry counts are **additional passes** after attempt 1 (`max_retries=2` means up to 3 total attempts in that loop).
- Voice and style retry budgets are separate in forced-person mode; do not assume one shared budget.
- `humanization_controller.max_feedback_retries` only gates controller feedback injection, not total retry count.
- Soft lexical-avoid matching is US-normalized for comparison; final output spelling is localized afterward.

---

## 4. Design Constraints (Critical)

These must always be preserved.

### 4.1 Explicit Models Only

- The style model MUST remain:
  - JSON
  - Human readable
  - Editable
  - Versionable

Do NOT introduce:
- Fine‑tuning
- Embedding‑only representations
- Hidden latent style vectors without interpretation

### 4.2 Meaning Preservation

In rewriting:
- No new facts
- No new claims
- No new examples
- No semantic drift

Deviation reporting is mandatory when conflicts occur.

### 4.3 Interpretable Metrics

Local measurements must:
- Remain simple and explainable
- Use distributions over single averages where possible
- Prefer sentence/paragraph/lexical statistics

Avoid black‑box scoring models unless clearly labeled optional.

---

## 5. Style Fingerprint Schema (High‑Level)

The fingerprint JSON contains these top‑level keys:

- `schema_version`
- `profile_id`
- `metadata`
- `measurements` (verbatim local statistics)
- `targets` (style constraints)
- `lexicon` (preferred / avoided words & phrases)
- `templates` (syntactic + rhetorical moves)
- `controls` (priority + strictness + rewrite policy)
- `validators` (scoring weights + checks)
- `derived_instructions` (compiled prompts)

The schema is **extensible**, but backward compatibility should be preserved when possible.

Note: `metadata.corpus` includes `document_count` and `documents` (per-document metadata list, including title when available).

---

## 6. Prompting Strategy (Canonical)

### 6.1 Fingerprint Construction

Process:
1. Filter out non‑author voice content (blockquotes, references/footnotes, inline citations)
2. Compute local measurements
3. Validate common phrases with an LLM pass to remove OCR/citation noise (disable with `--no-phrase-validation`)
4. Select representative excerpts
5. Include optional `lexicon_hints.json` if present
6. Send both to LLM with:
   - Schema hint
   - JSON‑only requirement
   - Controlled vocabulary instructions

LLM must:
- Embed measurements verbatim
- Infer stylistic targets from measurements + excerpts
- Produce derived instructions for reuse

### 6.2 Application / Rewriting

Prompt must:
- Include full fingerprint JSON
- Include local measurements of input (computed on author‑voice text only)
- Enforce:
  - Preservation of meaning
  - Markdown validity
  - Priority order in constraints

LLM output format is JSON:

```
{
  "final_markdown": "...",
  "deviations": [...],
  "self_check": {...}
}
```

---

## 7. Coding Conventions

### 7.1 API Client

- Use OpenAI‑compatible REST calls
- Prefer `/v1/chat/completions` unless migrated
- Centralize retry/backoff logic

Recommended improvements (future work):
- Exponential backoff for 429 / 5xx
- Streaming optional flag

### 7.2 Error Handling

Always handle:
- Invalid JSON output
- Partial JSON
- Code‑fenced JSON

Current strategy:
- Attempt strict parse
- Apply deterministic repair for common malformed JSON string quoting in apply outputs
- If failure, call LLM repair mode

Preserve this pattern.

---

## 8. Measurement Layer (Do Not Over‑Engineer)

Current measurements include:

- Sentence length histogram
- Paragraph length histogram
- One‑sentence paragraph rate
- Punctuation rates per 1000 words
- Contraction rate
- US vs Canadian spelling heuristic (English-only)
- Dash / ellipsis counts
- Frequent bigrams / trigrams
- Function‑word profile
- Rare‑word signals (words the author rarely uses)
- Lexical avoidance list derived from a built‑in common‑words set (common words the author rarely uses)
- Stance signals (hedging/boosting/pronouns)
- Sentence‑opener and transition templates
- Rhetorical move signals (claim/evidence/counterpoint/concession/synthesis)
- Paragraph cadence (opening/closing sentence length stats)
- Epistemic profile (speculative/probabilistic/assertive/directive)
- Syntax texture (subordinate/parenthetical/appositive rates)
- Discourse marker position (start vs mid‑sentence rates)
- Repetition signals (bigram/trigram repeat rates)
- Author profile: average and spread of 43 of these values over 500-word segments, and use of about 230 common words next to reference writers

Schema note:
- `measurements.orthography_signals.spelling_variant` records the spelling heuristic output
- `targets.persona.pronoun_preferences` records preferred pronoun sets (if provided)

Guidelines:

- Prefer approximate signals over fragile exact metrics
- Avoid heavy NLP pipelines unless optional
- Do NOT require spaCy / transformers by default
- Exclude non‑author voice regions (blockquotes, references/footnotes, inline citations) from measurements and excerpts

Future additions allowed:
- POS tag distributions (optional)
- Readability indices
- Function word profiles

---

## 9. Ethics & Safeguards

Always preserve:

- Intended use: personal writing, self‑modeling, editing assistance
- Avoid impersonation of living authors
- These are rules for users, stated in the documentation (README, "Ethics and Intended Use"). The code must not refuse or block work on ethical grounds, because it cannot tell a misuse from a legitimate use. Do not add checks that reject a fingerprint, corpus or author

Informational controls in a fingerprint (notes for readers, not enforced):

- `do_not_imitate_living_author = true`
- `copyright_sensitive = true`

Agents must NOT add features that:
- Automate impersonation
- Mask authorship
- Remove deviation reporting

---

## 10. Roadmap (Agent Guidance)

High‑value next steps, in priority order:

### Phase 1 — Reliability

- [x] Add retry + exponential backoff wrapper for API calls  
- [x] Add request timeout handling  
- [x] Add logging verbosity flag  

### Phase 2 — Validation

- [ ] Align/centralize fingerprint schema location and naming (current schema file exists as `style_fingerprint_schema.json`)  
- [ ] Validate fingerprint outputs against schema in runtime and CI  
- [ ] Emit warnings on missing or null critical fields  

### Phase 3 — Scoring & Feedback

- [x] Add post‑rewrite scoring against fingerprint  
- [x] Compute divergence metrics (sentence length, punctuation)  
- [x] Emit compliance score (0–1)  
- [x] Add per-chunk compliance reason breakdowns (top failed constraints) for retry feedback/operator diagnostics

### Phase 4 — Tooling

- [ ] Batch rewrite mode  
- [ ] Batch fingerprint mode  
- [ ] Diff visualizer (original vs styled)  
- [ ] CLI subcommands (`stylometric fingerprint`, `stylometric apply`)  

### Phase 5 — Generation

- [ ] Add `generate_from_fingerprint.py`  
- [ ] Support outlines / prompts conditioned on fingerprint  

### Refactoring (Future)

- [ ] Consolidate additional shared helpers (masking/placeholder, regex utilities, LLM client wrappers) into a shared module alongside `utils.py` to reduce duplication.

---

## 11. Testing Strategy

Current state: lightweight regression tests + smoke test

Recommended additions:

- Golden corpus test:
  - Run fingerprint on fixed small corpus
  - Verify stable JSON fields

- Rewrite invariants:
  - Word count within tolerance
  - Named entities preserved
  - No added sentences unless allowed

- JSON validity tests

Starter example: `examples/quickstart/` (synthetic corpus, fingerprint and draft; keep its commands working when the CLI changes).

Current smoke test:
- `tests/run_smoke.sh` — regression suites by default (no LLM calls); end-to-end pipeline + LLM connectivity check when `--llm-tests` is provided (requires filled-in LLM settings)

Regression suite:
- `tests/test_v1_1_0_regression.py` (run via `./tests/run_v1_1_0_regression.sh`; executed automatically by `run_smoke.sh`)
- `tests/test_v1_5_X_regression.py` (run via `./tests/run_v1_5_X_regression.sh`; executed automatically by `run_smoke.sh`)
- `tests/test_v1_7_X_regression.py` (run via `./tests/run_v1_7_X_regression.sh`; executed automatically by `run_smoke.sh`)
- `tests/test_v1_8_X_regression.py` (run via `./tests/run_v1_8_X_regression.sh`; executed automatically by `run_smoke.sh`)
- `tests/run_v2_0_X_regression.sh` (original v2.0 aggregate Python and Rust regression runner).
- `Research-Paper.md`: Appendices G and H repeat `style_fingerprint_schema.json` and `config.tunables.schema.json`; `TestPaper` fails when they differ. Update Sections 4.7, 6.3 to 6.5 and Appendix C when scoring or calibration changes
- `tests/test_v2_1_X_regression.py` (offline author-profile, rewrite-check, settings, provider and MCP adapter regressions, including a check that no tracked settings file holds a key; executed by `run_smoke.sh` and discovered by `run_v2_1_X_regression.sh`)

---

## 12. Naming & Public Interface

Preferred public names:

- Project: `stylometric-transfer`
- Artifact: **Style Fingerprint** or **Stylometric Profile**
- Process: **Stylometric profiling** + **Author style transfer**

Avoid marketing terms like:
- “Magic”
- “Clone”
- “Deep copy”

---

## 13. Summary for Agents

If you are an automated agent continuing this project:

You are building an **interpretable stylometric profiling and style‑transfer system** with these invariants:

- Explicit JSON style models
- Local statistical grounding
- LLM used only for synthesis and rewriting
- Meaning preservation is sacred
- Deviations must be reported
- Human inspectability is a core feature

Any new feature should improve:

- Reliability
- Interpretability
- Reproducibility
- Control

—not raw imitation fidelity alone.

---

*AGENTS.md — operational context for stylometric-transfer*

### MCP protected content

In `MCP-Rust/`, code, front matter, HTML, math, quotations, citations and references are replaced by placeholders before the LLM and all deterministic text rules, then restored verbatim. New text rules must run on the masked text. The build must never embed credentials (`MCP-Rust/build.rs`).

### MCP large-document reliability

Reserve fingerprint, measurement and instruction overhead before chunking. Validate assembled prompts, subdivide oversized chunks within configured recovery bounds, preserve source order and protected placeholders, and report failures explicitly. Keep input and generation limits independent. Cache successful guideline parses by source and provider identity.

<!-- session-control:commit-storage:start -->
## Session Control: commit saved sessions with your code

Session Control saves chat sessions under `.chat/` in this workspace. When you commit code changes, stage and include any related changes under `.chat/` in the same commit as the related code changes, so the saved session history stays with the code it describes.

Unless the user explicitly instructs otherwise for that commit, do not leave changes under `.chat/` unstaged or for a separate commit. This block is managed by Session Control; content outside the markers is not changed by it.
<!-- session-control:commit-storage:end -->
