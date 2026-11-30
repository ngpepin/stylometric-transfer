# MCP-Rust Review Findings

Issues identified during review of the Rust MCP implementation (`MCP-Rust/src`).
Check the box when a correction is implemented and verified.

Base state at review time: `cargo build --release` succeeded, `cargo test`
25 passed / 1 ignored (live LLM).

---

## High severity

- [ ] **Path traversal in the fingerprint store (`store.rs:49-56`).**
  `is_valid_guid` rejects unsafe GUIDs and `load` calls it, but
  `fingerprint_path`/`meta_path`/`save` do not. Any future caller passing a
  caller-influenced GUID into `fingerprint_path` builds `dir/<guid>.fingerprint.json`.
  *Fix:* validate inside `fingerprint_path` (single choke point) or route every
  caller through a validated helper.

- [ ] **HTTP server is single-threaded, unbounded, and has no read timeout
  (`mcp.rs` `serve_http` / `handle_http_connection`).**
  One slow or stalled client blocks the whole server; the 8 MB cap is enforced
  in the header loop but not the body loop, so an attacker-controlled
  `Content-Length` with a trickling sender ties up the process.
  *Fix:* set read/write timeouts, enforce the size cap in both loops, and either
  spawn a thread per connection or document single-client-only behavior.

- [ ] **HTTP server ignores request method, path, and `Content-Type`.**
  Any `GET`/`POST` to any path is parsed as JSON-RPC; `GET /health` and CORS
  preflight get a parse error. Diverges from the Python API routes
  (`/make`, `/apply`, `/rate`, `/similarity`, `/health`, `/openapi.*`) described
  in AGENTS.md.
  *Fix:* implement the documented routes, or state clearly in README that the
  Rust HTTP transport is raw JSON-RPC only.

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

- [ ] **`mcp.rs` `initialize` advertises untested protocol revisions.**
  `SUPPORTED_PROTOCOLS` lists future revisions (`2025-11-25`) the server may
  not implement; unsupported versions silently fall back to the default.
  *Fix:* advertise only tested revisions; log/error on unsupported versions.

- [ ] **`handle_request` has no initialization state.**
  `tools/call` before `initialize` is accepted; there is no pre-init guard.
  *Fix:* track initialization and reject pre-init calls, or document behavior.

- [x] **`apply.rs` `build_apply_prompt` used `format!` over a JSON template.**
  `apply.user` is a JSON object; string-formatting it risked double-injection
  if the template ever gained `{...}` placeholders.
  *Fix applied:* the template is rendered with `Value::to_string()` and the
  prompt is assembled by `push_str` concatenation, never through `format!`.
  *Test:* `rewrite_prompt_does_not_double_inject_template_braces`.

- [ ] **`fingerprint.rs` `synthesize_batches` uses `as_object_mut().unwrap()`**
  (merge loop). Safe today because `request(...)` filters to objects, but
  fragile if that filter loosens. *Fix:* return an error instead.

- [ ] **`fingerprint.rs` `representative_excerpt` can return far fewer words
  than `max_words`** (~24 sampled sentences cap on long documents with short
  sentences), silently shrinking excerpt coverage.
  *Fix:* guarantee approximate coverage and add a regression test.

- [ ] **`llm.rs` `model_roster` accepts arbitrary caller-supplied model strings**
  and clones the server's `base_url`/`api_key`, despite the doc comment saying
  only model identifiers are accepted. Potential billing/abuse vector.
  *Fix:* restrict to configured providers (allowlist).

- [ ] **`llm.rs` `load_roster`/`parse` silently ignore unknown keys and do not
  validate `api_key` presence** for providers that need one.

- [x] **`llm.rs` retry loop treated a JSON-decode failure of a 2xx body as terminal.**
  A truncated or garbled 200 aborted instead of retrying.
  *Fix applied:* JSON decode failures and unexpected response shapes are now
  recorded in `last_err` and retried under the existing backoff policy; only a
  well-formed completion returns early.
  *Test:* `retries_garbled_2xx_response`.

- [ ] **`validate.rs` is a partial JSON-Schema implementation.**
  Ignores `minLength`, `maxLength`, `minItems`, `maxItems`, `uniqueItems`,
  `oneOf`/`anyOf`/`allOf`/`not`, `format`, `const`, `dependencies`,
  `if/then/else`, non-local `$ref`.
  *Fix:* audit the schema and extend the validator or reject unsupported
  keywords explicitly.

- [ ] **`filters.rs` citation heuristics can over-strip.**
  `is_parenthetical_citation` strips any parenthetical with a year-like token
  plus a comma/semicolon (e.g. `(as in 1984, which was cold)`);
  `INLINE_NUMERIC_CITE_RE` matches bare `[IVX]` tokens. Mirrors Python.

- [ ] **`measurements.rs` `lexical_signals` computes `caps` from
  `text::words(source)` but counts from `tokens`.** If tokenization diverges,
  `cap_ratio` can exceed 1.0. *Fix:* derive from the same call.


---

## Low severity / polish

- [ ] **`main.rs` CLI flag parsing is scattered and duplicated** across
  `load_config`, `read_input`, `run_fingerprint`, `run_apply`; unknown flags are
  silently ignored (`_ => {}`), so typos like `--ficiton` are dropped.
  *Fix:* single parse pass with explicit unknown-flag errors.

- [ ] **`main.rs` `run_fingerprint` hard-codes `excerpt_words: 1200`** and
  drops `--excerpt-words` / `--max-prompt-tokens` overrides that the Python CLI
  and the MCP tool expose.

- [ ] **`apply.rs` `variance_seed` vs `roster_seed` zero semantics differ**
  (`0` = random for variance, literal seed for roster). Document or unify.

- [ ] **`apply.rs` continuity summary is built from the original chunk**
  (`chunk.split_whitespace()...`), not the rewrite, so
  `PREVIOUS_CHUNK_CONTEXT` feeds pre-rewrite text. Likely should summarize
  `best_text`.

- [ ] **`apply.rs` joins chunks with `\n\n` unconditionally**, which can
  introduce blank lines when a paragraph was split. Add a single-long-paragraph
  test.

- [ ] **`text.rs` `estimate_tokens` (chars/4) and
  `estimate_tokens_for_messages` (+4/message, ignores role length) are coarse;
  `synthesize_batches` budget math mixes estimators.** Leave extra headroom or
  unify.

- [ ] **`text.rs` `split_sentences` treats an apostrophe as a sentence starter**
  (over-splits `'tis`, quoted words starting with `'`). Mirrors Python.

- [ ] **`variance.rs` `PythonRandom::below` uses `assert!`** in a hot path;
  a panic rather than a graceful error on a huge slice. Consider
  `debug_assert!` or a fallback for server use.

- [ ] **`resources.rs` uses `expect()` on embedded JSON at first use**, so a bad
  `resources/*.json` panics on first tool call rather than at startup.
  *Fix:* parse eagerly in `main` so misconfiguration fails fast.

- [ ] **`store.rs` `store_dir` silently falls through to the system temp dir**
  when CWD and exe-dir are unwritable; saved fingerprints may be lost on reboot
  with no warning. *Fix:* log which directory was chosen.

---

## Laboratory efficiency and robustness programme

Implementation status (2026-11-30): source changes have been applied, but Rust compilation and regression execution remain blocked. Neither cargo nor rustc is installed in the gateway execution environment, and three isolated managed-runtime provisioning attempts failed with `unsupported managed runtime environment key: CARGO_HOME`. Host compatibility is unverified. Keep verification checkboxes open until a fresh build and tests succeed.

Latest verification evidence:

- Bash syntax validation and git diff --check passed.
- Both root launcher help switches passed without starting the application.
- The CPython mixed-bound random sampling reference fixture passed independently; the corresponding Rust test has not executed.
- The installer prerequisite check returned its documented status 3 (compatibility uncertain), identifying missing cargo, rustc and jq in the gateway container.
- The latest isolated-target cargo test invocation exited 127 because cargo is unavailable. This is a blocked test, not a passing regression suite.
- Debian's package planner offers Rust 1.85.1; no compatible managed Rust installation has been activated. Do not downgrade dependencies or replace shared runtimes merely to obtain a passing build.
- The managed-runtime provisioning failure requires correction in the gateway runtime adapter before normal Rust validation can proceed.

Source-level progress:

1. HTTP: eight workers, sixteen queued connections, 8 MiB request cap, 30-second socket I/O timeouts, incomplete-body rejection. Absolute request-read deadlines and three transport regression tests have now been added; execution remains unverified.
2. Pipeline: cached transport agents cloned before releasing the cache lock, rewritten continuity context, invariant prompt reuse. Independent chunk parallelism and scoring benchmarks remain outstanding; sequential execution preserves continuity.
3. Retries: shared rewrite-run retry budget and independent input/output token limits, transient HTTP retry handling, malformed response recovery. Fingerprint lexical ranking, synthesis and merging now share a retry allowance. The rewrite loop also stops style retries for permanent HTTP client errors and over-budget prompts; regression execution remains pending.
4. Variance: retain the already validated candidate when perturbation damages placeholders.
5. Prompts: compact JSON serialization, omit audit-only tunables snapshots, reuse invariant chunk messages; synthetic regression added. Real provider token savings remain unmeasured.
6. Schema: inspected all keywords in the current embedded schema; a regression audit flags newly introduced unsupported keywords. This is not a general-purpose JSON Schema validator.
7. Resources: validate embedded JSON before accessing lazy initializers.
8. Store: both GUID path helpers reject traversal and unsafe identifiers; regression added and callers inspected.
9. CLI: command-specific argument validation and token/excerpt overrides added; the transport now checks the estimated complete prompt before sending. Adaptive chunk sizing accounting for all dynamic overhead remains an improvement opportunity.
10. RNG: zero-bound recovery and full-width rejection sampling with CPython mixed-bound reference fixture added.

- [ ] 1. HTTP transport: enforce bounded concurrency, request size limits, read/write timeouts, and reject incomplete requests.
- [ ] 2. Pipeline efficiency: reuse pooled LLM agents without holding a global lock during I/O; use rewritten continuity context; assess duplicate scoring and independent chunk parallelism.
- [ ] 3. Retry economics: enforce a run-wide retry budget, distinguish permanent provider errors from retryable failures, and validate configuration and token limits.
- [ ] 4. Variance recovery: retain the validated candidate if perturbation damages protected placeholders.
- [ ] 5. Prompt efficiency: cache invariant prompt sections and compact fingerprint payloads without removing style constraints or deterministic scoring inputs.
- [ ] 6. Schema correctness: audit embedded schema keywords and implement applicable missing constraints or report unsupported keywords explicitly.
- [ ] 7. Startup resources: eagerly validate embedded resources and report malformed JSON without panicking.
- [ ] 8. Store paths: centralize GUID validation and verify all callers.
- [ ] 9. CLI robustness: reject unknown arguments and support excerpt-word and prompt-token overrides.
- [ ] 10. Random sampling: remove panic-prone bounds assertions while preserving unbiased sampling and CPython-compatible seeded sequences.

## What's solid

- Placeholder masking/restoration (`filters.rs`) with count-checking
  (`validate_placeholders`) and tests.
- `llm.rs` backoff+jitter, status-class retry policy, and CPython-compatible
  MT19937 (`variance.rs`) tested against a reference.
- `store.rs` GUID validation on `load`.
- `synthesize_batches` no-silent-drop contract and its merge test.
- Meaning-preservation and deviation reporting preserved per AGENTS.md; no
  impersonation features.
