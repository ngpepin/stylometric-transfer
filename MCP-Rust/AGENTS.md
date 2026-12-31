# AGENTS.md - MCP-Rust

Operational context for automated agents working on the Rust MCP server in
`MCP-Rust/`. Read this before changing code.

---

## 1. Purpose

`stylometric-mcp` is a self-contained Rust re-implementation of the
`stylometric-transfer` pipeline, served over MCP (stdio and minimal HTTP) so agents
can call it as a tool.

Defining constraint: **no runtime dependency on the Python tree.** Everything the
server needs is either compiled in via `include_str!` or supplied by the caller.

---

## 2. Hard rules

1. **Never read from the parent Python tree at runtime.** No `../prompts.json`, no
   `../config.tunables.json`, no `../general-guidelines.md`. If you need new data,
   copy it into `MCP-Rust/resources/` and embed it in `src/resources.rs`.
2. **Never bake build-machine paths into the binary.** No `env!("CARGO_MANIFEST_DIR")`
   in runtime path resolution. Resolve from `current_dir`, `current_exe`, env vars,
   or an explicit argument.
3. **No silent fallbacks.** If fingerprint synthesis fails or returns unparseable
   output, return an error unless the deterministic scaffold is explicitly enabled
   via `allow_scaffold` / `--scaffold`; log a warning when used. If an apply chunk
   cannot be recovered, retain its original content and record an `apply.chunk`
   deviation instead of silently discarding it.
4. **The style model stays explicit JSON.** No embeddings, no fine-tuning, no opaque
   style vectors.
5. **Meaning preservation is sacred.** Rewrites may not add facts, claims, or
   examples. Report `deviations` instead of guessing.
6. **Report only what you verified.** `cargo check` passing is not functional
   correctness.

---

## 3. Module map

| File | Responsibility |
| --- | --- |
| `src/main.rs` | CLI parsing, validation, config resolution, subcommands |
| `src/mcp.rs` | JSON-RPC dispatch, typed tool arguments, nine-tool catalogue |
| `src/transport.rs` | stdio reader and worker, cancellation, progress, HTTP listener, event streams, socket from systemd, idle exit |
| `src/control.rs` | `RunControl`: cancellation and progress handle passed through a run |
| `src/fingerprint.rs` | corpus -> voice filter -> measurements -> token-budgeted synthesis and merge |
| `src/apply.rs` | mask -> resolve roster -> chunk -> rewrite/recovery -> post-process -> score |
| `src/measurements.rs` | deterministic measurement bundle |
| `src/scoring.rs` | compliance, retry feedback, JSD/cosine/Jaccard, probability without a profile, similarity |
| `src/style_profile.rs` | author profile: natural variation, common-word habits, calibrated threshold and probability |
| `src/rewrite_checks.rs` | model-free checks after a rewrite: possible changes of meaning, banned words, removed habits; counterpart of `rewrite_checks.py`, sharing `testdata/rewrite_checks.json` |
| `src/protect.rs` | placeholder masking, validation and restoration of protected content |
| `src/limits.rs` | context and output limits, asked from the provider for `"auto"` settings; counterpart of `model_limits.py` |
| `src/chunking.rs` | token-budgeted splitting that rejoins with the original separators |
| `src/filters.rs` | author-voice filtering for measurement, citations, fiction detection |
| `src/postprocess.rs` | humanizer rules, guarded spelling, emoji/quotes/dashes |
| `src/spelling.rs` | locale spelling maps, noun/verb disambiguation |
| `src/headings.rs` | heading detection, case normalization, qualifier cleanup |
| `src/text.rs` | tokenization, sentence/paragraph splitting, stats helpers |
| `src/llm.rs` | OpenAI-compatible client, operator roster resolution, retry/backoff, redaction |
| `src/claude_code.rs` | requests through the operator's Claude Code sign-in (`claude -p`) |
| `src/local_model.rs` | `local_server` setting: GPU memory check, start, idle unloading and end of a model process |
| `src/json_repair.rs` | lenient parsing and deterministic repair of model JSON |
| `src/resources.rs` | embedded data, startup validation and accessors |
| `src/store.rs` | GUID-addressed fingerprint store |
| `src/usage.rs` | tally of the tokens that providers report, one line per answer, and its sums; both providers call `record` |
| `src/settings.rs` | settings files, private overrides, placeholder checks and setup messages |
| `src/validate.rs` | embedded fingerprint-schema validation |
| `src/variance.rs` | seeded random sampling, controller overlays and bounded variation |
| `src/integration_tests.rs` | offline cross-module fixtures and opt-in live workflow |
| `build.rs` | writes the embedded LLM defaults, always without credentials |

`resources/` holds embedded data. `fingerprint_store/` is runtime state, not source.

---

## 4. Build and verify

```bash
cargo check --offline
cargo build --release --offline

./target/release/stylometric-mcp --help
./target/release/stylometric-mcp tools

printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  | ./target/release/stylometric-mcp serve
```

Self-containment checks (run before claiming a change is safe):

```bash
grep -rn 'CARGO_MANIFEST_DIR' src/ || echo OK
grep -rn 'include_str!' src/resources.rs
strings target/release/stylometric-mcp | grep -c '/workspace/Projects/stylometric-transfer'   # expect 0
```

Isolation test: copy only the binary into an empty directory, run `initialize`,
`tools/list`, and a `rate` call, then confirm no files were created and stderr is
empty, apart from the settings warning when no LLM settings are built in.

Functional test without an API key: `fingerprint ... --scaffold` must exit 0 with a
warning; the same command without `--scaffold` must exit 1 with the LLM error.

---

## 5. Common change recipes

**Add or change a tunable.** Edit `resources/config.tunables.json` and read it via
`resources::tunable_f64(&["section", "key"], default)` or `tunable_u64`. Do not
hardcode a new default in Rust without also adding it to the JSON.

**Add a tool.** Add an entry in `tool_definitions()` and a match arm in
`call_tool_controlled()` in `src/mcp.rs`. Keep the handler thin: parse arguments
with the `arg_*` helpers (they reject wrong types), call a library function,
return JSON. `Err(String)` becomes `isError: true`. If the tool calls a model, add
it to `LLM_TOOLS` and pass the `RunControl` on, or it will block the stdio reader.

**Add a CLI flag.** Parse it in the relevant `run_*` function in `src/main.rs`,
then update `USAGE`. Flags are scanned by hand; there is no clap.

**Add embedded data.** Drop the file in `resources/`, add an `include_str!` const
and (if JSON) a `Lazy<Value>` in `src/resources.rs`, and reference it only through
that module.

**Change scoring.** `compute_style_compliance` averages per-section scores and
weights them by `validators.weights` when present, otherwise unweighted. Section
names in `scoring.rs` must match measurement keys in `measurements.rs`. That is the
original scoring; keep it unchanged for fingerprints without `measurements.style_profile`.

With a profile, `style_profile::compare` scores instead. It must give the same result as
`../style_profile.py`: both test suites check `testdata/style_profile.json`, which the
Python suite writes (`UPDATE_STYLE_FIXTURE=1`, see `../AGENTS.md`). What is compared is
defined in `resources/config.style_metrics.json`; the root holds an identical copy.

---

## 6. Pitfalls

- Some metrics follow from content. In fiction, quotation-mark and person rates come from
  who narrates and who speaks, so retry feedback leaves them out
  (`scoring::content_bound_metrics`, same name in Python). Asking for them made models
  replace a first-person narrator and turn dialogue into reported speech.
- `src/claude_code.rs` and `../claude_code_llm.py` implement the same provider; change
  both. A run that reports more than one turn returned only the end of a cut-off
  answer, and one that reports none never reached the model: treat both as errors.
  Keep whatever is constant for a document in the system prompt, which Claude Code
  caches, and what varies per chunk (`targets`) out of it.
- Retry counts are **additional attempts** after the first (`max_retries = 2`
  means up to 3 attempts).
- `apply` hides protected content behind placeholders (`protect::Masks`). Add a new
  masking pass to `mask_document`, in the right order, and allocate names through
  `Masks::hide`. Deterministic text rules must run on masked text and must leave
  `[[KIND_N]]` tokens alone, including their case.
- Only fingerprint measurements of author-voice text are comparable. Pass text
  through the same filter before measuring or scoring it.
- A document that fits the limits of the model is one chunk; do not add minimum
  counts to the defaults. Chunking is paragraph-based and token-budgeted.
  Oversized paragraphs are cut at lines, sentences or words. Join chunks with
  `chunking::append`, never with a fixed separator.
- Never put a provider error into a result without `llm::redact`.
- Measurement keys are a compatibility surface: prompts and the Python scorer
  expect the same shapes. Renaming a key silently degrades scoring.
- `apply` scores against the whole fingerprint but sends the model a copy without
  `style_profile` and with short `word_habits` lists (`variance::overlay`). Only `free_words`
  may be suggested to a model: asking for more or less of `not` or `behind` changes meaning.
- `validators.weights` is often absent from LLM output; unweighted averaging is
  the intended graceful path, not a bug.
- Embedded common-word and entity-blacklist resources are consumed by lexical measurements.

---

## 7. Implementation and verification status

Updated December 31, 2026.

- Token-budgeted synthesis and sequential merge: mocked regression verifies all 6,000 excerpt markers arrive in order, with one fewer merge than synthesis calls.
- Lexical ranking: Python-compatible MD5 ordering, capitalization ranking, spelling consolidation, absent-word inventory, and LLM validation. A Python-generated reference fixture passes; broader corpus equivalence is not established.
- Variance controller: rolling-window baseline, per-chunk quantile overlays, feedback, variance-aware chunk budgets, bounded micro-edits, and explicit seed override. CPython random-sequence fixture passes. Full controller equivalence across diverse corpora is not established.
- Provider roster: operator-owned `roster_file` supports per-provider URLs, credentials, headers and model settings. Configuration inheritance, allowlisting, seeded rotation and request-isolation tests pass. A mocked MCP workflow verifies actual model selection across successive calls; real multi-provider routing remains unverified.
- Roster activation and ordering can be overridden for each MCP `apply` request via `roster_enabled`, `roster` and `roster_seed`; `get_roster` exposes model IDs only. Set operator configuration `roster_enabled: false` to make a loaded roster opt-in. Do not mutate shared configuration or accept caller-supplied endpoint credentials.
- Tests: 154 offline Rust tests and 224 Python smoke tests passed on December 31, 2026; one opt-in Rust live workflow test was ignored. A mock provider and the built binary verified the CLI, the Python MCP client, stdio and HTTP. On December 31 `fingerprint`, `apply` and `parse_humanizer_guidelines` were also run live through the Claude Code provider; no other live provider has been tried with the current code. The earlier local Qwen live fingerprint/rewrite regression passed in 467.82 seconds with a 1,200-second per-request timeout, including connectivity, fingerprint synthesis, citation preservation and compliance scoring. Its three schema errors (missing corpus size, non-string document path, non-array validator checks) predate `finalize_fingerprint`, which now supplies the first two. Earlier direct lexical validation requests exhausted 512 and 2048 output tokens in reasoning without returning content; that case now reports truncation explicitly, but independent lexical validation remains unverified.
- On December 31 the on-demand service was tested under systemd: real rewrites through the MCP library of Hermes and through Claude Code, start, idle exit and restart. A run started by a Hermes agent itself remains unverified, as does OpenClaw beyond tool discovery.

See BENCHMARKS.md for historical performance results; the latest changes have not been benchmarked.

### Script lifecycle

`install-update.sh` is build-only and must never launch or contact an MCP server. Use `run-server.sh` for HTTP startup and health checks; stdio clients manage their own server processes. `install-service.sh` is the only script that installs something outside the repository: a copy of the executable and two systemd units of the user.

### On-demand service and local models

- Nothing may contact or load a model before a request needs it: not at startup, and not for `rate`, `similarity` or other local tools.
- A model is never started without the GPU check, unless the operator sets `min_free_vram_mib` to `0`. Not knowing the free memory counts as not having enough.
- Never stop a model server that this program did not start, and never put the `command` in a message, because it may hold a key.
- Decide about an idle exit before accepting a connection, never after.

### MCP large-document reliability

Reserve fingerprint, measurement and instruction overhead before chunking. Validate assembled prompts, subdivide oversized chunks within configured recovery bounds, preserve source order and protected placeholders, and report failures explicitly. Keep input and generation limits independent. Cache successful guideline parses by source and provider identity.
