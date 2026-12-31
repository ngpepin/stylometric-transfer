# Architecture - MCP-Rust

How `stylometric-mcp` is structured, and why.

---

## 1. Goals

| Goal | Consequence |
| --- | --- |
| Zero runtime dependency on Python | all config and prompt data embedded via `include_str!` |
| Relocatable binary | no compile-time paths; runtime resolution only |
| Interpretable output | explicit JSON fingerprints, named measurement keys |
| Agent-usable | MCP over stdio, plus a minimal HTTP transport |
| Deterministic where possible | statistics, spelling, post-processing in Rust; the LLM only synthesizes |

---

## 2. Layers

```
Transport        transport.rs    stdio (JSON-RPC lines) | HTTP/1.1
Protocol         mcp.rs          JSON-RPC dispatch and tool catalogue
Entry points     main.rs         CLI subcommands
Orchestration    fingerprint.rs (profiling)   apply.rs (rewriting)
Domain           protect  chunking  measurements  scoring  postprocess
                 spelling  filters  headings  text  variance  validate
Infrastructure   llm.rs (HTTP client)   claude_code.rs (claude command)   json_repair.rs   control.rs
                 local_model.rs (loads a model on demand)
                 settings.rs (private files, checks)   store.rs   usage.rs (token tally)   resources.rs (+ build.rs)
```

The domain layer principally takes `&str` / `&Value` and returns `Value` or
`String`. Network I/O is handled by `transport.rs` and `llm.rs`; connection configuration,
CLI input/output and fingerprint persistence are resolved at runtime.

---

## 3. Fingerprint flow

```
documents -> join -> fiction detection -> filter_author_voice
                                              |
                                              v
                                     compute_measurements
                                              |
                     representative_excerpt <-+-> per-doc strided sampling
                                              |
                                              v
                        prompts.json[fingerprint] + schema_hint
                                              |
                                              v
          chat_json: parse -> repair syntax -> LLM repair -> repeat
                                              |
                                              v
                   finalize_fingerprint: measurements, safeguards,
                   corpus statistics, model, date and tunables_snapshot
                   overwritten; other required metadata defaulted
                                              |
                                              v
                                       fingerprint JSON
```

Key decisions:

- **Measurements are authoritative.** The model's `measurements` field is
  overwritten with the locally computed bundle, so a hallucinating model cannot
  fabricate statistics.
- **Excerpts are distributed across the document**, allocating the requested
  word budget across complete sentences rather than limiting selection to a fixed
  number of samples. One sentence of budget overshoot is allowed.
- **Bookkeeping is authoritative too.** Corpus size, document list, model and date
  come from the server, so they are correct even when the model omits or
  misshapes `metadata`.
- **Scaffold is opt-in.** On LLM failure the default path returns `Err`; with
  `allow_scaffold` it emits a deterministic fingerprint containing real
  measurements, empty `targets`/`validators`, and the global avoid list.
- **The author profile comes last.** `style_profile::add_to` computes it from the same
  author-voice text after synthesis, so the model neither sees nor alters it. Target ranges
  that exclude the author's own average are widened to include it.

---

## 4. Apply flow

```
markdown -> protect::mask_document (front matter, code, images, HTML, math,
            non-voice blocks, citations, quotations) -> masked text + Masks
                                   |
                                   v
        keep passages that clearly read like the author (placeholders)
                                   v
                resolve request-local provider roster
          limits::resolve: context and output limits of each model
                    and effective chunk budget
                                   |
                                   v
                     chunking::split(masked, budget)
                                   |
                   assign provider indices by chunk
                                   |
                     per chunk:    |
        no author voice? keep verbatim (skip_llm)
        compute_measurements(author voice of chunk)
                                   v
              prompts.json[apply] + fingerprint
                                   v
              chat_completions -> parse_json_lenient (or one JSON repair)
                                   v
        normalize + validate placeholders -> isolate block placeholders
                                   v
              compute_style_compliance(author voice) -> score
              rewrite_checks::meaning_changes(chunk, answer) -> sentences to compare
                                   v
   rejected or below the author's threshold: retry with the reason or STYLE_FEEDBACK
   too large, too slow or no usable answer: split the chunk and requeue the parts
                                   v
         score >= threshold or retries exhausted
                                   v
   keep the attempt with the fewest changes of meaning, then the best score
                                   v
   banned words left? send those sentences back once, accept harmless corrections
                                   v
 apply_mandatory_humanizer -> Masks::validate -> Masks::restore
                                   v
         final compliance + calibrated probability
```

Notes:

- Per chunk, the attempt with the **fewest possible changes of meaning** is kept, and
  among equals the best-scoring one, not the last one.
- `rewrite_checks.rs` only reports. It never rejects a rewrite.
- Placeholder names never collide with placeholder-shaped text in the source.
  A protected region may contain earlier ones (a quotation with a code span);
  restoration expands them recursively.
- Quotation marks and math delimiters are paired within one paragraph, so a stray
  `6"` or `$5` cannot invert what is protected in the rest of the document.
- Chunks are slices of the masked document and remember the whitespace before
  them, so rejoining restores lines, indentation and paragraphs exactly.
- Measurements and scores use author-voice text only, as fingerprints do.
- `apply` returns `final_markdown`, `deviations`, `postprocess_changes`, `checks`,
  `compliance`, `style_match_probability`, `chunks`, `perplexity`,
  `chunk_models`, `roster_enabled` and `llm_usage`.
- Provider assignment is resolved before chunking. The smallest limits of
  the selected providers constrain planning; retries and recovery splits retain the
  original chunk's provider. Rolling context uses the preceding accepted rewrite.
- Post-processing runs before restoration to protect masked material. If a rule
 damages a placeholder anyway, that pass is discarded and reported, not the
 rewrite. Final compliance and probability are computed from the author-voice
 text of the post-processed document.
- Repetition measurements use borrowed token windows instead of allocating a
 separate string for each n-gram.
- Only deviations from the selected rewrite attempt are retained, together with
  explicit failures and logical LLM call provenance.

### Request-local provider selection

`LlmConfig::load` resolves the operator's optional `roster_file` and connection
settings at startup. `get_roster` returns allowed model identifiers and default
activation, never provider secrets. `apply` resolves `roster_enabled`, the ordered
`roster` selection and `roster_seed` into a request-local provider list:

- Without a configured roster, rotation defaults to off. A configured roster is
  enabled by default for compatibility unless `roster_enabled: false` is set.
- A nonempty explicit selection or seed enables rotation unless explicitly
  disabled. Conflicting parameters, an enabled empty roster with no configured
  entries, and unknown model IDs are rejected.
- Without a seed, entries are used in order; with a seed (including zero), each
  complete cycle is reproducibly shuffled. Zero for `variance_seed` instead
  requests a fresh random controller seed.
- Clients do not change shared server configuration or submit provider URLs,
  credentials or headers. Per-request rotation does not affect other clients.

---

## 5. Measurement bundle

`compute_measurements` returns 16 top-level sections, including:

- `sentence` and `paragraph` length histograms (5 bins each)
- `punctuation` rates per 1000 words
- `orthography_signals` (US vs Canadian/British heuristic)
- function-word profile
- stance signals (hedging, boosting, pronouns)
- sentence-opener and transition templates
- rhetorical move signals
- paragraph cadence (opening and closing sentence length)
- `epistemic_profile`, `syntax_texture`
- `lexical_avoidance` category rates
- `repetition` (bigram and trigram repeat rates)
- `comma_density_per_100w`

All values are rates, means, standard deviations, or histograms. There are no
black-box models: every number can be explained to a user and reproduced.

---

## 6. Scoring

`scoring.rs` provides:

- `compute_style_compliance` - with an author profile, `style_profile::compare`: each value
  is judged by how unusual it is for this author, and common words by their pattern of use
  next to other writers. Without one, the original scoring: per-metric agreement,
  per-section average, then a weighted aggregate using `validators.weights` (unweighted
  when absent).
- `jensen_shannon_divergence`, `cosine_similarity`, `jaccard_similarity`,
  `l1_distance`, `relative_diff` - interpretable comparison primitives.
- `style_match_probability` - from the author profile, or a logistic curve of score and
  text length without one.
- `compute_fingerprint_similarity` - weighted component comparison of two
  fingerprints with per-component diagnostics.

Metric paths in `scoring.rs` are string arrays that mirror the measurement key
tree. That coupling is the main compatibility hazard when editing either file.

---

## 7. Resources and prompts

`resources.rs` embeds the runtime resources, including the fingerprint schema, and exposes:

- `prompt_group(name)` and `prompt(group, field)` - prompt templates
- `tunables()`, `tunable(path)`, `tunable_f64`, `tunable_u64` - runtime policy
- `avoid_entries()` and `avoid_json()` - global avoid list
- `common_words()` and `entity_blacklist()` - embedded lexical filtering resources
- `LLM_CONFIG_JSON` - default LLM settings; `LLM_TEMPLATE_JSON` - the unfilled template

Prompts live in externalized JSON rather than Rust string literals so they can be
diffed against the Python originals and updated without touching code.

---

## 8. Transports

**stdio** reads lines from stdin; each line is one JSON-RPC message or batch.
Requests without an `id` produce no response when they are valid JSON-RPC
notifications. Malformed input receives explicit protocol errors.

The reader thread answers local requests itself and queues model-backed tools for
a single worker, which keeps one run at a time on the provider. Each queued
request owns a `RunControl`: the reader sets its cancellation flag, and the
pipeline checks it before each model call and during backoff, reporting progress
at chunk boundaries. A model call already in flight is aborted by the Claude Code provider, not by an HTTP provider. At end of
input, accepted work is finished; if stdout breaks, it is cancelled.

**HTTP** is a minimal HTTP/1.1 JSON-RPC listener on a `TcpListener` with eight
workers, sixteen queued connections, a 1 GiB request cap, a 64 KiB header cap and
I/O deadlines. It refuses methods other than `POST` and non-loopback `Origin`s.
Model-backed tools are answered as an event stream when the client accepts one. A
failed write means that the client is gone and cancels the run. The listener is a local
convenience surface, not a production API: no TLS, no auth, no Python REST routes and no
complete MCP Streamable HTTP support.

**On demand.** `inherited_listener` takes over a listening socket from systemd, and
`--idle-exit` ends the process after a time without connections and without a loaded
model. The decision is made before a connection is accepted. One that arrives later
stays in the queue of the socket, which systemd holds, and starts a new process, so none
is lost. If the settings cannot be read, the process starts all the same and tells
clients why. Otherwise systemd would restart it until it gives up on the port.

Both call the same `handle_message()`, so protocol behavior cannot drift between
transports. Unknown methods return `-32601`. A panic inside a tool is caught and
returned as `-32603`. Requests are accepted without a preceding `initialize`,
because HTTP connections carry no session.

---

## 9. State

The server is stateless apart from the fingerprint store and the token tally:

- `store::save` writes `<guid>.meta.json`, then `<guid>.fingerprint.json`, each
  through a temporary file, so a stored fingerprint is always complete
- `store::load` validates the GUID before touching the filesystem
- Directory resolution: explicit base, then `./fingerprint_store`, then
  `<exe-dir>/fingerprint_store`, then the system temp directory
- `usage::record` appends one line of token counts per model answer to a file in the
  user's data folder; `get_token_usage` adds the lines up. Appending needs no lock, so
  several server processes can share the file

`local_model.rs` keeps one entry per `base_url` with the state of the model process and
the number of requests that use it. One thread per process starts, watches and ends it.
On Linux the process also ends when the server is killed.

The HTTP server has a bounded worker pool and the LLM layer caches transport
agents by timeout. Provider configuration is immutable during calls; roster
selection and retry budgets are request-local.

---

## 10. Error handling

- `parse_json_lenient` tries a strict parse, then drops a reasoning trace and tries
  a fenced code block and the outermost `{...}` span, then repairs raw control
  characters, invalid escapes and unescaped quotes. If that fails, one LLM repair
  request is made from the shared retry budget.
- A timeout is repeated once; then a rewrite splits the chunk.
- `finish_reason: length` marks an answer as truncated. It counts only if its JSON
  is complete and is never repaired, which would pass off a fragment as the whole.
  Rewrites split the chunk, or retry one too small to split; fingerprint and
  guideline requests are repeated once.
- Retry and backoff apply to 408, 429, 5xx except 507, transport errors and malformed successful
  response bodies, subject to the shared run retry budget.
- Other 4xx return immediately with a truncated body, so auth failures are
  obvious rather than silently retried. Credentials and the endpoint are redacted.
- Tool failures become `isError: true` with the message; protocol errors use
  standard JSON-RPC codes.

---

## 11. Divergence from the Python implementation

| Area | Python | MCP-Rust |
| --- | --- | --- |
| Prompt chunking + merge | yes | yes; token-budgeted synthesis and sequential merging |
| Rolling chunk summaries | yes | yes; extractive context from the preceding accepted rewrite |
| Perplexity presets / roster rotation | yes | yes; operator-configured providers with per-request selection and activation |
| `general-guidelines.md` LLM parsing | yes | yes; supplied text via MCP, with cache and filtering in the Python wrapper |
| Rare-word / entity-blacklist filtering | yes | implemented using embedded resources; broader parity unverified |
| Forced narrative voice | prompt plus pronoun detection and repair | prompt only |
| Redundancy pruning, section restore | yes | no |
| Prompt storage | external `prompts.json` | embedded copy |
| Transports | HTTP API + CLI | MCP stdio + minimal HTTP |
| Measurement / scoring | reference implementation | ported, approximately equivalent |

Scores are therefore comparable but not bit-identical to the Python
implementation.

---

## 12. Extending the server

The server offers its abilities as *tools*: named actions, such as `rate` or `apply`,
that an AI assistant can call through the Model Context Protocol (MCP). More can be added
over time. Assistants that are already connected keep working, because the address or
command they use to reach the server stays the same.

### Without programming

| To add | Do this |
| --- | --- |
| Another writing style | Create a fingerprint with the `fingerprint` tool and set `store`. It gets its own ID, which `apply` and `rate` accept |
| Another language model | List it in a roster file and name that file in the setting `roster_file`. Rewrites then take turns between the listed models, unless you set `roster_enabled` to `false`. See [Dynamic roster control](README.md#dynamic-roster-control-through-mcp) |
| Another assistant | Register the server there as well. Several assistants can share [one service](README.md#one-service-for-all-clients-linux-systemd) |

### Adding a tool

A new tool needs a change to the source code, in [`src/mcp.rs`](src/mcp.rs):

1. **Describe it** in `tool_definitions()`: its name, what it does and which inputs it
   takes. Assistants read this text to decide when to use the tool, so write it for a
   reader who does not know the code.
2. **Implement it** in `call_tool_controlled()`, next to the existing tools. Return an
   error message that says what to do if an input is missing or wrong.
3. **If it calls a language model**, add its name to `LLM_TOOLS`, and pass the `control`
   value on to the code that calls the model. Clients can then follow its progress and
   cancel it, and local tools stay available while it runs.
4. **Add a test**, and add the tool to the [tool list](README.md#tools).

Then run `cargo test --offline`, and build with `./install-update.sh`. If you use the
shared service, run `./install-service.sh` as well, with the same options as the first
time. This ends a request that is running.

The server does not announce new tools to clients that are already connected. Start a new
session, or reload the server's connection, to see them. If you allowed only certain
tools in the client, add the new one there.

### What belongs here

Tools should serve the purpose of the project: describing a writing style in a readable
form, and applying it without changing what a text says. Unrelated tools are better off in
a server of their own. Every tool description takes up some of the space an assistant has
for its work, and separate servers can be updated without affecting each other.
