# MCP-Rust Review Findings

Issues identified during review of the Rust MCP implementation (`MCP-Rust/src`).
Check the box when a correction is implemented and verified.

Base state at review time: `cargo build --release` succeeded, `cargo test`
25 passed / 1 ignored (live LLM).

---

## High severity

- [x] **GUID path traversal in the fingerprint store.**
  Both path helpers now reject invalid GUIDs; `save` and `load` use validated helpers.
  *Test:* `all_guid_path_helpers_reject_unsafe_values`.

- [x] **HTTP server originally lacked bounded concurrency and read timeouts.**
  Eight workers, sixteen queued connections, absolute read deadlines, write
  timeouts, and header/body request size limits are implemented. Transport
  regressions verify incomplete, oversized and stalled requests are rejected.

- [ ] **HTTP server does not validate request path or `Content-Type`.**
  Methods other than `POST` now return 405 and web pages on other hosts are refused
  through their `Origin` header. Path and content type are still ignored.
  *Test:* `errors_are_answered_with_a_status`.

- [x] **`apply.rs` chunk loop aborts the whole run on a single chunk failure.**
  `chat_completions(...)?`, `parse_json_lenient(...)?`, and `extract_markdown(...)?`
  propagated out of the per-chunk loop, discarding already-completed chunks.
  *Fix applied:* per-attempt failures (transport, unparseable JSON, empty
  rewrite, damaged placeholders) are captured into `chunk_error`, counted
  against the retry budget, and after the budget is exhausted the original
  chunk is preserved and an `apply.chunk` deviation is recorded.
  *Test:* `chunk_failure_preserves_completed_chunks_and_records_deviation`.

---

## Medium severity

- [ ] **`mcp.rs` `initialize` advertises revisions without conformance tests.**
  A client asking for an unknown revision is now offered the newest listed one, as
  the specification recommends, instead of the oldest. Conformance with each
  listed revision has not been tested.

- [x] **`handle_request` has no initialization state.**
  Documented as intended: HTTP connections carry no session, so requests are
  accepted without `initialize`. See [ARCHITECTURE](ARCHITECTURE.md#8-transports).

- [x] **`apply.rs` `build_apply_prompt` used `format!` over a JSON template.**
  `apply.user` is a JSON object; string-formatting it risked double-injection
  if the template ever gained `{...}` placeholders.
  *Fix applied:* the template is rendered with `Value::to_string()` and the
  prompt is assembled by `push_str` concatenation, never through `format!`.
  *Test:* `rewrite_prompt_does_not_double_inject_template_braces`.

- [x] **`fingerprint.rs` `synthesize_batches` used `as_object_mut().unwrap()`.**
  The merge loop no longer unwraps.

- [x] **Representative excerpts previously underfilled their word budget.**
  Sampling now distributes the allowance across the document and retains whole
  sentences. *Test:* `representative_excerpt_covers_long_documents`.

- [x] **`llm.rs` `model_roster` previously accepted arbitrary caller-supplied model strings.**
  The allowlist now consists of configured providers and the base model only.
  `get_roster` exposes IDs, not credentials or endpoints. Per-call selections
  cannot mutate the server's configuration.
  *Tests:* `provider_roster_inherits_and_overrides`,
  `roster_discovery_and_request_validation`, and `roster_selection_changes_between_mcp_apply_calls`.

- [ ] **`llm.rs` `load_roster`/`parse` silently ignore unknown keys.** A missing or
  unfilled `api_key`, `base_url` or `model` is now reported (`settings.rs`).

- [x] **`llm.rs` retry loop treated a JSON-decode failure of a 2xx body as terminal.**
  A truncated or garbled 200 aborted instead of retrying.
  *Fix applied:* JSON decode failures and unexpected response shapes are now
  recorded in `last_err` and retried under the existing backoff policy; only a
  well-formed completion returns early.
  *Test:* `retries_garbled_2xx_response`.

- [x] **`validate.rs` is a partial JSON-Schema implementation.** Accepted: a test fails if the
  embedded schema ever uses a keyword that the validator does not support.
  Ignores `minLength`, `maxLength`, `minItems`, `maxItems`, `uniqueItems`,
  `oneOf`/`anyOf`/`allOf`/`not`, `format`, `const`, `dependencies`,
  `if/then/else`, non-local `$ref`.
  *Fix:* audit the schema and extend the validator or reject unsupported
  keywords explicitly.

- [ ] **`filters.rs` citation heuristics can over-strip.**
  `is_parenthetical_citation` strips any parenthetical with a year-like token
  plus a comma/semicolon (e.g. `(as in 1984, which was cold)`);
  `INLINE_NUMERIC_CITE_RE` matches bare `[IVX]` tokens. Mirrors Python.

- [x] **`measurements.rs` `lexical_signals` capitalization ratio.**
  Already correct in the current source: capitals are counted per token of the same
  sequence, so the ratio cannot exceed 1.0. Confirmed by reading only.


---

## Low severity / polish

- [x] **`main.rs` previously ignored unknown CLI flags.**
  Command-specific validation now rejects unknown flags, missing values and
  contradictory switches. A single parse pass remains a possible refactor.
  *Test:* `rejects_unknown_missing_and_conflicting_flags`.
- [x] **CLI excerpt and prompt-budget overrides.**
  `--excerpt-words` and `--max-prompt-tokens` are parsed and applied. Complete-message
  estimated prompt limits are checked before network requests.

- [x] **`apply.rs` `variance_seed` vs `roster_seed` zero semantics differ.**
  The intentional distinction is documented: zero requests fresh randomness for
  variance and is a literal deterministic roster seed. See [README](README.md#dynamic-roster-control-through-mcp).

- [x] **`apply.rs` continuity summary previously used the original chunk.**
  Rolling context is now derived from `best_text`, the accepted rewrite or preserved source.

- [x] **`apply.rs` joined chunks with `\n\n` unconditionally**, which turned one
  long paragraph into hundreds. Chunks now carry their original separators.
  *Test:* `long_paragraphs_line_endings_and_final_newline_survive`.

- [ ] **`text.rs` `estimate_tokens` (chars/4) and
  `estimate_tokens_for_messages` (+4/message, ignores role length) are coarse;
  `synthesize_batches` budget math mixes estimators.** Leave extra headroom or
  unify.

- [ ] **`text.rs` `split_sentences` treats an apostrophe as a sentence starter**
  (over-splits `'tis`, quoted words starting with `'`). Mirrors Python.

- [x] **`variance.rs` random sampling previously risked panics on invalid bounds.**
  Zero bounds return zero; full-width rejection sampling maintains CPython-compatible draws.

- [x] **Embedded resource validation at startup.**
  `main` calls `resources::prewarm` before processing commands and reports
  malformed embedded JSON as an error.

- [x] **Temporary fingerprint store fallback was silent.**
  `store_dir` now warns on stderr when falling back to a temporary directory.

---

## Review of December 30, 2026

Code review with offline tests and a mock provider. No live model was available, so
the effect of the prompt and retry changes on real rewrites is **not verified**.

### Corrected

- [x] **Code, HTML and math were edited.** Fenced and inline code went to the model and
  through the spelling, dash and emoji rules (`color` became `colour` inside code).
  `protect.rs` now hides them, along with front matter, tags and comments.
  *Test:* `protected_content_never_reaches_the_model_or_the_cleanup_rules`.
- [x] **Placeholder-shaped text in a source was overwritten** with protected content.
- [x] **Cleanup rules damaged text:** `word — word` became `word ,  word`; `✓` and `☐`
  were deleted; sentence case produced `INTRODUCTION to testing`.
- [x] **Retries repeated the same prompt.** The next attempt now receives the reason for
  a rejection or the failed style constraints, as in Python.
- [x] **Answers cut off at `max_tokens`** were retried unchanged. The chunk is split
  instead, and a cut-off answer is never repaired into a shorter "complete" one.
- [x] **Oversized paragraphs were flattened** to one line, which broke attached lists,
  quotations and code blocks. *Test:* `oversized_paragraphs_keep_their_lines`.
- [x] **Malformed model JSON** is repaired deterministically, then by one LLM request.
- [x] **Total failure looked like success.** `apply` returned the unchanged document;
  it now returns an error.
- [x] **Credentials could be compiled in.** `resources/config.llm.json` was embedded as it
  stood, including a real key, and is not tracked, so a fresh clone did not compile.
  `build.rs` strips credentials and builds from a tracked template.
- [x] **Provider errors could expose** the endpoint or key to MCP clients.
- [x] **stdio:** a long `apply` blocked `ping`; invalid UTF-8 ended the session; there was
  no cancellation or progress.
- [x] **Wrongly typed arguments were ignored**; they are now errors naming the argument.
- [x] **Fingerprints** could lack required metadata, and an answer that was valid JSON but
  not a fingerprint was accepted.
- [x] **Fingerprint files** are written atomically.

### Corrected after live tests (December 31, 2026)

- [x] **Style retries changed the narrator and dissolved dialogue** in fiction. The
  feedback asked for lower quotation-mark and first-person rates. It now leaves them out,
  and the prompt keeps narrator and direct speech unless `person` is given.
- [x] **Formulas between two lines holding only `$`** were not protected. An `=` line
  inside made the line above it a heading, so `\rm useful` became `\Rm Useful`.
- [x] **Feedback on hedging** could lead to an added "probably". It now says to keep the
  source's certainty.

### Author profiles (December 31, 2026)

- [x] **The style score hardly separated authors**, the threshold rarely triggered and the
  probability differed between versions. `style_profile.rs` now scores against the author's
  natural variation and common-word habits, with a threshold and probability measured for
  the author. *Tests:* `matches_the_python_version`,
  `original_scoring_without_a_readable_profile`, `calibrated_threshold_decides_about_a_retry`.
- [x] **The em-dash ban overrode authors who use em dashes.** *Test:*
  `author_habits_override_general_rules`.
- [x] **Edited targets had no effect on the score.** *Test:*
  `edited_target_moves_the_goal_but_not_the_probability`.

### Corrected with proposals 11 to 14 and 17 to 19 (December 31, 2026)

- [x] **The style score could reward a change of meaning.** Words and rates that say how
  certain, how often or how many are no longer scored. Python test:
  `test_what_carries_meaning_is_never_scored`.
- [x] **Meaning was not checked.** Sentence pairs that may differ are listed, and the
  attempt with the fewest is kept. *Tests:* `matches_the_python_version` in
  `rewrite_checks.rs`, `attempt_that_keeps_the_meaning_wins`.
- [x] **Avoided words were not searched for in the finished text.** *Test:*
  `banned_words_are_corrected_once_and_reported`.
- [x] **Passages by the author were rewritten too.** *Test:*
  `passages_that_clearly_fit_are_left_alone`.
- [x] **A chunk that met the style target was often rewritten a second time**, because it
  missed a controller goal. This could double the model calls. As in Python, controller
  feedback now goes along with a style retry and never causes one, and
  `max_feedback_retries: 0` leaves it out. *Test:*
  `controller_feedback_goes_along_with_a_retry_but_never_causes_one`.

### Known gaps

- [ ] **The meaning check is mechanical.** It misses some changes and lists harmless pairs; the README gives [test results](../README.md#checks-after-a-rewrite). Its word lists are English.
- [ ] **A style retry does not contain the attempt it is told to revise.** The request holds the source and the feedback only. Both versions; proposal 15.
- [ ] Forced narrative voice (`person`) is only requested in the prompt. Python also
  detects and repairs remaining pronouns.
- [ ] Python's redundancy pruning and section restoration are not ported.
- [ ] `measurements.rs` can treat the prose between two dollar amounts as math. Python
  does the same; changing one side only would make scores incomparable.
- [x] A disconnected HTTP client did not stop its run. It does now, if the client reads
  event streams, as MCP clients do. *Test:* `a_run_stops_when_its_client_is_gone`.
- [ ] Cancellation does not abort a model call already in flight at an HTTP provider. The
  Claude Code provider does stop it.
- [ ] `local_server` checks GPU memory only before it starts a program itself. A server that
  loads models on its own, such as Ollama, is not checked. Only NVIDIA GPUs can be read.
- [ ] `max_tokens` and `max_prompt_tokens` rely on the estimate of four characters per
  token, which is low for code and for many non-English languages.
- [ ] The style score does not reflect quality well on technical text: rewrites that read
  well scored the same as or lower than their source (0.62 to 0.62, 0.64 to 0.58). This was
  measured with the original scoring; the author profile has not been tested on it.
- [ ] The reference for author profiles is built in. Only the Python version can build a
  profile with a reference of the user's own.
- [ ] The bundled reference writers are 19th-century novelists. Present-day authors of similar
  non-fiction are harder to tell apart with it.
- [x] Models return `templates` entries and `synonym_preferences` in richer shapes than the
  schema allowed. The schema now accepts text or a small object for these.
  *Tests:* `accepts_both_forms_models_write`, `TestStarterFingerprintMatchesSchema`.

---

## Laboratory efficiency and robustness programme

Verification update (2026-11-30): Rust 1.95.0 is available in the current environment. Offline release build succeeded; 40 Rust tests passed, one live test ignored. Python smoke suite: 126 passed. Mock-provider end-to-end MCP apply passed with citation preservation, separate spelling overrides, custom tunables, regex guidelines, metrics and server shutdown. Items still requiring targeted verification remain open. Live provider performance is not established.

Verification update (2026-12-18): offline Rust tests: 43 passed, one live test ignored; Python smoke tests: 141 passed. Release build and isolated stdio initialization, seven-tool discovery, `get_roster`, and `rate` succeeded. The request-local roster regression verified base-only routing, ordered selection, and restoration of the server default using a mock provider. Real multi-provider and full agent-driven workflow validation remain open.

Verification update (2026-12-31): 154 offline Rust tests and 224 Python smoke tests passed. The on-demand service was tested under systemd with the MCP library of Hermes and with Claude Code, including rewrites. Loading, idle unloading and refusal for lack of GPU memory were tested with `llama-server` and a 0.5 GB model. The MCP server was run live through the Claude Code provider (Claude Opus 5.6 at `medium` and `high`) on made-up and real documents of up to 3,400 words, including `fingerprint`, `rate`, `parse_humanizer_guidelines` and cancellation.

Verification update (2026-12-30): offline Rust tests: 109 passed, one live test ignored; Python smoke tests: 141 passed. A mock provider verified the CLI, the Python MCP client and the HTTP health checks.

Source-level progress:

1. HTTP: eight workers, sixteen queued connections, 8 MiB request cap, 30-second socket I/O timeouts, incomplete-body rejection. Absolute request-read deadlines and three transport regression tests have now been added; All three transport regressions pass.
2. Pipeline: cached transport agents cloned before releasing the cache lock, rewritten continuity context, invariant prompt reuse. Identical consecutive rewrite candidates now reuse their compliance score. Independent chunk parallelism was assessed: rewritten continuity creates a sequential dependency, and parallel attempts would complicate the shared retry budget. Retain sequential execution for correctness; independent documents can run concurrently through the bounded HTTP worker pool. Performance benchmarks remain outstanding.
3. Retries: shared rewrite-run retry budget and independent input/output token limits, transient HTTP retry handling, malformed response recovery. Fingerprint lexical ranking, synthesis and merging now share a retry allowance. The rewrite loop also stops style retries for permanent HTTP client errors and over-budget prompts; The offline retry and token-limit regressions pass.
4. Variance: retain the already validated candidate when perturbation damages placeholders.
5. Prompts: compact JSON serialization, omit audit-only tunables snapshots, reuse invariant chunk messages; synthetic regression added. Real provider token savings remain unmeasured.
6. Schema: inspected all keywords in the current embedded schema; a regression audit flags newly introduced unsupported keywords. This is not a general-purpose JSON Schema validator.
7. Resources: validate embedded JSON before accessing lazy initializers.
8. Store: both GUID path helpers reject traversal and unsafe identifiers; regression added and callers inspected.
9. CLI: command-specific argument validation and token/excerpt overrides added; the transport now checks the estimated complete prompt before sending. Adaptive chunk sizing now reserves estimated prompt overhead and dynamically splits locally rejected chunks using the configured recovery depth and minimum size. Large-document and live-provider regression verification remains outstanding.
10. RNG: zero-bound recovery and full-width rejection sampling with CPython mixed-bound reference fixture added.

- [x] 1. HTTP transport: enforce bounded concurrency, request size limits, read/write timeouts, and reject incomplete requests.
- [x] 2. Pipeline efficiency: reuse pooled LLM agents without holding a global lock during I/O; use rewritten continuity context; assess duplicate scoring and independent chunk parallelism.
- [x] 3. Retry economics: enforce a run-wide retry budget, distinguish permanent provider errors from retryable failures, and validate configuration and token limits.
- [x] 4. Variance recovery: retain the validated candidate if perturbation damages protected placeholders.
- [x] 5. Prompt efficiency: cache invariant prompt sections and compact fingerprint payloads without removing style constraints or deterministic scoring inputs.
- [x] 6. Schema correctness: audit embedded schema keywords and implement applicable missing constraints or report unsupported keywords explicitly.
- [x] 7. Startup resources: eagerly validate embedded resources and report malformed JSON without panicking.
- [x] 8. Store paths: centralize GUID validation and verify all callers.
- [x] 9. CLI robustness: reject unknown arguments and support excerpt-word and prompt-token overrides.
- [x] 10. Random sampling: remove panic-prone bounds assertions while preserving unbiased sampling and CPython-compatible seeded sequences.

## What's solid

- Placeholder masking, validation and restoration (`protect.rs`) with tests.
- `llm.rs` backoff+jitter, status-class retry policy, and CPython-compatible
  MT19937 (`variance.rs`) tested against a reference.
- `store.rs` GUID validation on `load`.
- `synthesize_batches` no-silent-drop contract and its merge test.
- Meaning-preservation and deviation reporting preserved per AGENTS.md; no
  impersonation features.
