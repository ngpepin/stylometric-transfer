# stylometric-mcp (MCP-Rust)

A self-contained, high-performance Rust implementation of the `stylometric-transfer`
pipeline, exposed as a **Model Context Protocol (MCP)** server for agents such as
OpenClaw and Hermes.

It builds **explicit, interpretable, versionable JSON style fingerprints** from an
author corpus and rewrites Markdown to match that fingerprint while preserving
meaning.

> **No runtime dependency on the Python implementation.** Prompts, tunables,
> spelling rules, word lists, and the default LLM config are compiled into the
> binary with `include_str!`. The binary can be copied anywhere and run alone.

---

**New here?** The [starter example](../examples/quickstart/README.md) has a ready-made
fingerprint and a draft to rewrite. The [main README](../README.md) compares this
server with the Python tools.

---

## Design invariants

1. **Explicit models only** — the style model is JSON: human-readable, editable,
   diffable. No fine-tuning, no embedding-only style vectors.
2. **Local statistical grounding** — measurements are computed deterministically in
   Rust; the LLM only synthesizes and rewrites.
3. **Meaning preservation** — rewriting may not add facts, claims, or examples;
   conflicts are reported as `deviations`. This is an instruction to the model: the server
   checks protected placeholders, not facts, so read the result before you use it.
4. **Loud failures** — fingerprint synthesis failures return errors unless the
   deterministic scaffold is explicitly enabled (`--scaffold` / `"allow_scaffold": true`).
   Unrecoverable rewrite chunks retain their source and report explicit deviations.
5. **Inspectability** — every score is traceable to named measurements and deltas.

---

## Build

```bash
cd MCP-Rust
cargo build --release --offline      # target/release/stylometric-mcp
```

Requires a Rust toolchain (edition 2021). Release profile: `opt-level = 3`, thin
LTO, `codegen-units = 1`, `strip = true`.

The artifact is a single stripped file with its prompts, rules and word lists
inside; it needs only the system's C library. The dependency list is maintained in
[Cargo.toml](Cargo.toml).

`./install-update.sh --static` links the C library in as well, so the file runs on
any Linux machine with the same processor type. It needs the static glibc files
(`libc6-dev` on Debian and Ubuntu). Pass `--static` on every update; without it, the
next build is a normal one. The Claude Code provider still needs the `claude` program
on the machine.

---

## CLI

```
stylometric-mcp serve [--config PATH]           MCP over stdio (default)
stylometric-mcp http [--bind ADDR] [--idle-exit SECONDS] [--config PATH]
stylometric-mcp tools                           Print the MCP tool catalogue
stylometric-mcp fingerprint --input FILE [--title T] [--profile-id ID]
                           [--author-name N] [--fiction|--non-fiction]
                           [--out FILE] [--store] [--scaffold]
                           [--excerpt-words N] [--max-prompt-tokens N]
stylometric-mcp apply --fingerprint FILE --input FILE [--out FILE]
                      [--1st-person|--2nd-person|--3rd-person] [--fiction|--non-fiction]
                      [--author-name N] [--perplexity LEVEL]
                      [--roster|--no-roster] [--roster-model MODEL ...]
                      [--roster-seed N] [--variance-seed N] [--max-prompt-tokens N]
stylometric-mcp refresh-profile --fingerprint FILE --input CORPUS [--out FILE]
stylometric-mcp validate --fingerprint FILE
stylometric-mcp --help | --version
```

Short flags: `-c` (config), `-i` (input), `-o` (out), `-f` (fingerprint; `.json`
appended when missing).

```bash
./target/release/stylometric-mcp fingerprint \
  --input corpus.md --title "On Small Tools" --profile-id me --author-name me \
  --non-fiction --out me.fingerprint.json --store

./target/release/stylometric-mcp apply \
  --fingerprint me.fingerprint.json --input draft.md --out styled.md
```

`apply` writes rewritten Markdown to `--out` (or stdout), prints the compliance
score to stderr, and writes a `<output>.deviations.json` report when `--out` is supplied.
It accepts `--fiction` / `--non-fiction`; otherwise the document type is detected.

### What a rewrite protects

Before any text is sent to the model, the server replaces these regions with
placeholders and restores them unchanged afterwards. Neither the model nor the
deterministic cleanup rules (spelling, dashes, quotes, emoji) can edit them:

- fenced code blocks and inline code
- YAML or TOML front matter
- HTML tags, comments and entities, and whole `table`, `pre`, `code`, `svg`,
  `math`, `script`, `style` and `blockquote` elements
- LaTeX math (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`, environments, and formulas
  between two lines that hold only `$`)
- blockquotes, reference sections, footnotes and link definitions
- inline citations, embedded base64 images, and multi-word quotations in
  non-fiction

An answer that drops, duplicates, invents or reorders protected blocks is
rejected, and the next attempt is told why. Chunks without any prose of the
author's own are not sent to the model at all.

---

## Installation and server lifecycle

Run `./install-update.sh` from this directory to build or update the executable without launching a server. Use `./install-update.sh --force` (or `-f`) to force recompilation of the MCP package while retaining cached dependencies. Run `./run-server.sh` separately to start and health-check the HTTP server; add `--keep-running` to leave it running. MCP stdio clients launch their own subprocesses.

### One service for all clients (Linux, systemd)

```bash
./install-update.sh && ./install-service.sh
```

This makes the server available to every MCP client on the computer at
`http://127.0.0.1:8791/mcp`. systemd holds the port, so **no server process runs
until a client connects**. The first request starts the server, which takes a few
milliseconds, and it ends after 30 minutes without work. Change that with
`--idle SECONDS`. The LLM settings are read at every start. After changing them,
run `systemctl --user stop stylometric-mcp.service`; the next request starts the
server again.

Measured on one laptop: no process at rest, about 8 MB of memory after the start and
25 MB after two rewrites.

| Client | Command |
| --- | --- |
| Claude Code | `claude mcp add --scope user --transport http stylometric http://127.0.0.1:8791/mcp` |
| Hermes | `hermes mcp add stylometric --url http://127.0.0.1:8791/mcp`, answer "n" to authentication, then `hermes config set mcp_servers.stylometric.timeout 1800` |
| Codex | `codex mcp add stylometric --url http://127.0.0.1:8791/mcp` |
| Gemini CLI | `gemini mcp add --scope user --transport http stylometric http://127.0.0.1:8791/mcp` |

The first two were tested with real requests. For the others, only the command's options
were checked. A rewrite can take minutes, so raise the client's time limit for a tool
call if it has one. The [shell wrapper](../README.md#mcp-backed-shell-wrappers) for
rewriting uses the service when `STYLO_MCP_URL` holds its address.

`./install-service.sh --status` shows the state without starting the server, and
`--uninstall` removes the service but keeps stored fingerprints. Logs:
`journalctl _SYSTEMD_USER_UNIT=stylometric-mcp.service`. Without
`loginctl enable-linger`, the port is open only while you are logged in. Any program on
the computer can use the service, and with it your model account.

## MCP server

JSON-RPC 2.0, server name `stylometric-mcp`. Initialization recognizes protocol
revisions `2024-11-05`, `2025-03-26`, `2025-06-18`, and `2025-11-25` for the
implemented tool interface. This is not a claim of full transport conformance
with every revision. A client that names no revision gets `2024-11-05`; one that
asks for an unknown revision is offered the newest listed here.

- **stdio** - newline-delimited JSON-RPC on stdin/stdout (`serve` / `stdio`).
 Valid notifications (requests without `id`) get no response. Malformed
 requests receive JSON-RPC errors and do not end the session. Tools that call a
 model (`fingerprint`, `apply`, `parse_humanizer_guidelines`) run one at a time
 in the background, so `ping`, `rate` and other local requests are answered
 meanwhile, possibly before an earlier `apply`. Match responses by `id`.
 `notifications/cancelled` stops a run: at once with the Claude Code provider, at the next model call over HTTP. Requests with
 `_meta.progressToken` receive `notifications/progress` per chunk.
- **HTTP** - minimal HTTP/1.1 listener (`http --bind`, default `127.0.0.1:8765`).
  Local convenience only: no auth, no TLS. Send one JSON-RPC message per `POST`.
  Notifications return `202`; unreadable requests return a matching `4xx` status.
  Requests from web pages on other hosts (`Origin` header) are refused with `403`.
  Tools that call a model answer clients that accept `text/event-stream` with a stream:
  progress, if the request has a `progressToken`, a sign of life every 15 seconds, and
  the result. If the client disconnects, the run stops before its next model call. Other
  clients get plain JSON. `notifications/cancelled` works over stdio only.
  A request may be up to 1 GB, enough for a corpus of many books.
  `--idle-exit SECONDS` ends the server when it has nothing to do (Linux). The listener
  can take over one socket from systemd; `--bind` is then not used.

Methods: `initialize`, `ping`, `tools/list`, `tools/call`. Unknown methods return
`-32601`.

### Tools

| Tool | Purpose | Key arguments |
| --- | --- | --- |
| `fingerprint` | Build a fingerprint from a corpus | `documents[]` or `text`, `title`, `profile_id`, `author_name`, `fiction`, `excerpt_words` (>=200, default 1200), `store`, `allow_scaffold` |
| `refresh_profile` | Add or update the [author profile](#author-profile-and-style-score) of a fingerprint from its corpus; no language model | `documents[]` or `text`, `fingerprint` or `guid`, `fiction`, `store` |
| `apply` | Rewrite Markdown to match a fingerprint | `markdown` (required), `fingerprint` or `guid`, `fiction`, `person`, `author_name`, `max_retries`, `perplexity`, `variance_seed`, `roster_enabled`, `roster`, `roster_seed`, `tunables`, `humanizer_rules`, `debug` |
| `get_roster` | Discover allowed models and the server's default rotation policy | None |
| `parse_humanizer_guidelines` | Parse supplied guideline text using the base model | `raw_guidelines` (required), `debug` |
| `get_token_usage` | [Tokens used so far](#token-tally): in total, by model and by day | `days` |
| `rate` | Score text against a fingerprint | `text` (required), `fingerprint` or `guid` |
| `similarity` | Compare two fingerprints | `fingerprint_a`/`guid_a`, `fingerprint_b`/`guid_b` |
| `get_fingerprint` | Fetch a stored fingerprint | `guid` (required) |

Results carry a JSON `content` text block plus `structuredContent`; failures set
`isError: true` with the message. Unknown tools return the protocol error `-32602`.

- Arguments of the wrong type are rejected by name instead of being ignored; an
  explicit `null` counts as absent.
- `tunables` may be partial: settings left out keep their embedded defaults.
- `fingerprint` returns `schema_warnings`, listing any schema violations in the
  model's output. A corpus without author-voice prose, or an answer without any
  style section, is an error.
- `rate` adds a `warning` when the fingerprint contains no measurements, because
  the score is then meaningless.
- `apply` fails if no chunk at all could be rewritten. If only some fail, they
  keep their original text and appear as `apply.chunk` deviations.

Deviations that `apply` adds itself:

| `rule_or_field` | Meaning |
| --- | --- |
| `apply.chunk` | Chunk `chunk_index` (from 1) could not be rewritten and kept its text |
| `skip_llm` | Chunk contains no author-voice prose; its `chunk_models` entry is `null` |
| `postprocess` | Cleanup rules were discarded because they altered protected content |
| `humanizer_rules` | Supplied rules or the em-dash ban were skipped because the author measurably does the opposite |
| `line_count_change`, `word_count_change`, `paragraph_count_change` | Input and output counts, to expose lost or added text |
| `llm_provenance` | Model settings and usage for every rewrite or JSON repair call |

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  | ./target/release/stylometric-mcp serve
```


---

## Configuration

LLM connection config resolution order:

1. `--config PATH` / `-c PATH`
2. `./config.llm.private.json`, or a `./config.llm.json` that you filled in, in the
   working directory
3. **embedded** defaults, written at build time by `build.rs`

Put your settings in `config.llm.private.json`. The tracked `config.llm.json` files
are templates: leave them as they are. In options 1 and 2, `NAME.private.json`
overrides the `NAME.json` beside it key by key, and git ignores it. A roster file
follows the same rule, and a private roster list replaces the other list as a whole.

To choose what is built into the executable, create `resources/config.llm.private.json`
before you build; it overrides `resources/config.llm.json`. `build.rs` always removes
the key, `extra_headers`, `roster_file`, `claude_command` and `local_server`, so an executable
never carries credentials. A server that needs a key therefore needs option 1 or 2.

### When settings are missing

The server checks the settings its provider needs: `api_key`, `base_url` and `model`,
or only `model` for `claude_code`. A setting that is missing or still holds template
text (such as `YOUR_KEY_HERE`) does not stop the server. Instead:

- `initialize` returns instructions that begin with `SETUP NEEDED` and say what to
  fill in, and in which file
- `fingerprint`, `apply` and `parse_humanizer_guidelines` return that text as a tool
  error (`isError: true`); the other tools work
- the same text is written to stderr at startup, and command-line runs end with it

Setting values are never shown. Restart the server after you fill the settings in; the
[service](#one-service-for-all-clients-linux-systemd) is restarted with
`systemctl --user stop stylometric-mcp.service` and the next request.
For a server without authentication, set `"api_key": ""`.

Recognized keys: `provider`, `claude_command`, `api_key`, `base_url`, `model`, `max_tokens`,
`max_prompt_tokens`, `temperature`, `timeout_seconds`, `max_retries`,
`backoff_base_seconds`, `backoff_max_seconds`, `extra_headers`, `think`,
`reasoning_effort`, `roster_file`, `roster_enabled`, `local_server`.

Transient failures (408 / 429 / 5xx except 507 / transport and malformed successful responses)
retry with exponential backoff and jitter up to `max_retries` and the shared run
retry allowance. A numeric `Retry-After` is honoured up to `timeout_seconds`.
Other 4xx fail immediately so auth errors are visible. Credentials and the
endpoint are removed from error messages before they reach a client.

`reasoning_effort` is sent only when `think` is true. An `Authorization` entry in
`extra_headers` replaces the bearer token; without a key, no such header is sent.

### Loading a local model on demand

With `local_server`, the server starts the program behind `base_url` when a request
needs the model, and ends it when it is idle:

```json
{
  "base_url": "http://127.0.0.1:18080/v1",
  "api_key": "",
  "model": "my-model",
  "local_server": {
    "command": ["/path/to/llama-server", "--model", "/path/to/model.gguf", "--port", "18080"],
    "min_free_vram_mib": 9000,
    "unload_after_seconds": 1800
  }
}
```

| Setting | Meaning |
| --- | --- |
| `command` | Program and arguments, without a shell. `~/` works for the program only |
| `min_free_vram_mib` | Required. Free GPU memory in MiB that must be available before the program is started, read with `nvidia-smi`. `0` loads without a check |
| `gpu` | GPU to check, as `nvidia-smi` counts (default `0`) |
| `start_timeout_seconds` | How long loading may take (default `300`) |
| `unload_after_seconds` | Idle time before the model is unloaded (default `1800`) |

- If there is too little GPU memory, or it cannot be read, nothing is loaded. The tool
  returns an error at once that names the needed and the free amount.
- `rate`, `similarity` and the other local tools never load a model.
- A model server that already runs at `base_url` is used as it is, without a check, and
  never stopped. This includes programs that load models themselves, such as Ollama: they
  decide on their own what fits.
- The figure is yours to choose. The server does not estimate what a model needs.
- `base_url` must be on this computer. The setting has no effect with `claude_code`, and
  the Python version ignores it.

If other programs use the same model, let a service of its own load it, so that it is not
unloaded under them. When such a service answers `507`, the message goes to the client
without retries.

### Claude Code sign-in instead of an endpoint

With `"provider": "claude_code"` the server sends requests through the `claude`
command, using the account that is signed in to Claude Code on this machine. No
`api_key` or `base_url` is needed, and usage counts towards that account's plan.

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

The [main README](../README.md#using-your-claude-plan-instead-of-an-api-key)
explains each setting. For the server in particular:

- The command is looked up on the server's `PATH`, then in `~/.local/bin`. Set
  `claude_command` to its full path if neither applies.
- Cancelling a tool call stops the command. The request timeout does too.
- MCP clients cannot change the provider or the command. `get_roster` does not
  reveal them.
- The sign-in is for the operator's own use. Do not put such a server on a network
  where other people can reach it.

### Embedded resources

| File | Used for |
| --- | --- |
| `prompts.json` | Fingerprint, apply and guideline parsing prompts |
| `config.tunables.json` | Thresholds, chunking, retry budgets, humanizer policy |
| `config.local_spelling_rules.json` | Deterministic locale spelling |
| `config.avoid.txt` | Global hard-avoid list |
| `config.common_words.txt` | Lexical measurements |
| `config.entity_blacklist.txt` | Lexical measurements and filtering |
| `config.llm.json`, overridden by your `config.llm.private.json` | Default LLM settings, without credentials |
| `emoji-substitutions.json` | Text equivalents for the `replace` emoji policy |
| `style_fingerprint_schema.json` | Embedded fingerprint validation schema |

These resources are compiled snapshots of the files under `resources/`, not
runtime reads of the Python counterparts. Operators may supply connection
configuration; MCP callers may supply supported tunable overrides and structured
humanizer rules as request arguments.

---

## Fingerprint store

GUID-addressed artifacts `<guid>.fingerprint.json` and `<guid>.meta.json`.
Directory resolution is runtime-only, so no build paths are baked in:

1. `STYLOMETRIC_MCP_STORE_DIR` environment variable, if set and non-empty
2. `./fingerprint_store`
3. `<exe-dir>/fingerprint_store`
4. system temp directory

GUIDs are validated (alphanumeric, `-`, `_`, max 64 chars) to prevent path escape.

## Token tally

The server counts the tokens that every language model answer used. Ask for the sums with
the tool `get_token_usage`: in total, by model, and for each of the latest 31 days with
answers. `{"days": 7}` limits all of them to the last seven days, today included. Days
begin at midnight UTC.

The counts are those that the provider reports: an answer without them is not counted, nor
is a request that failed or was cancelled before an answer arrived. `cached_input_tokens`
are part of `input_tokens`; many providers charge less for them.

Each answer adds one line to `~/.local/share/stylometric-mcp/token_usage.jsonl`
(`%LOCALAPPDATA%\stylometric-mcp\` on Windows). The service, stdio servers and the
command line of the same user share the file, so the tally survives restarts. A line holds
the time, the provider type, the model name and the counts, and none of your text. Delete
the file to start again. `STYLOMETRIC_MCP_USAGE_FILE` names another file; set it to an
empty value to keep no tally. The Python programs do not add to it.

---

## Status and limitations

Rust implements deterministic measurements, scoring, spelling, post-processing, token-budgeted fingerprint synthesis and merging, lexical filtering, chunked rewriting, rolling context, variance overlays and feedback, and multi-provider roster selection.

Run `cargo test --offline` for regression tests. To run the opt-in live test, set `LLM_SMOKE_CONFIG` to your connection configuration and run `cargo test --offline live_llm_workflow -- --ignored --nocapture`. The live test uses the configured timeout or 1,200 seconds, whichever is greater, unless overridden by `LLM_SMOKE_TIMEOUT_SECONDS`. A reachable endpoint and sufficient inference time are required. The local Qwen3.5 9B regression passed in 467.82 seconds, including synthesis and rewriting, but reported three fingerprint schema validation errors. Strict live schema conformance remains outstanding.

Use stdio for a single client and the [service](#one-service-for-all-clients-linux-systemd) for several. The HTTP listener is not a complete Streamable HTTP implementation: it has no sessions, no server-initiated messages and no way to fetch a missed answer. See AGENTS.md section 7 for tested behavior and remaining verification gaps.

---

## Documentation

- [`WALKTHROUGH.md`](WALKTHROUGH.md) - step-by-step Hermes Agent setup, fingerprint creation, rewriting, scoring, and troubleshooting
- [`ARCHITECTURE.md`](ARCHITECTURE.md) - layers, data flow, module map
- [`AGENTS.md`](AGENTS.md) - guidance for automated agents working on this crate
- [`BENCHMARKS.md`](BENCHMARKS.md) - measured Rust vs Python performance

## License

PolyForm Noncommercial 1.0.0 (matches the parent project).


## Additional CLI controls

- `refresh-profile --fingerprint FILE --input CORPUS`: add or update the [author profile](#author-profile-and-style-score) from the corpus, without a language model; writes to `--out`, or prints the fingerprint. Accepts `--fiction` and `--non-fiction`.
- `validate --fingerprint FILE`: validate against the embedded fingerprint schema; returns JSON and a nonzero exit code on invalid input.
- `apply --perplexity LEVEL`: select default, low, medium, high or extreme variation guidance.
- `apply --roster` enables the configured roster; `--no-roster` disables it. Repeated `--roster-model MODEL` selects and orders allowed models. `--roster-seed N` shuffles each roster cycle reproducibly (including seed zero). Without a seed, rotation follows roster order. Unconfigured model IDs are rejected.
- Rolling context uses an extractive tail of the preceding accepted rewritten chunk, or its preserved source when rewriting fails.
- `fingerprint --excerpt-words N` overrides the default excerpt size of 1200 words.
- `fingerprint --max-prompt-tokens N` overrides the estimated synthesis and merge prompt budget. The same option on `apply` limits source chunk size and enforces an estimated complete-message budget before provider requests. Over-budget chunks retain their source and report a deviation; token estimates are not provider-specific tokenizer counts.
- Unknown arguments, missing flag values and conflicting narrative switches are rejected.
- Rewrite transport and style retries share a run-wide allowance. Failed chunks preserve their source and report a deviation.
- Offline compilation and regression verification have passed; see [ISSUES.md](ISSUES.md) for remaining limitations.

- `apply --variance-seed N` (MCP `variance_seed`): override the deterministic controller seed; zero requests a fresh seed.
- Add `roster_file` to the operator-owned LLM connection JSON to load a roster relative to that file. The roster is an array of model strings or objects, optionally wrapped in a `roster` property. Objects can override `model`, `base_url`, `api_key`, `extra_headers`, token budgets, timeout, temperature and retry settings. Unspecified fields inherit the base configuration; explicitly set credentials for different providers.

### Dynamic roster control through MCP

Set `"roster_enabled": false` in the server's LLM configuration alongside `roster_file` to make rotation opt-in per request. If the setting is omitted, a configured roster file retains its historical enabled-by-default behavior; without a roster file, rotation defaults to off.

Call `get_roster` with `{}` to discover `base_model`, `roster_enabled` (the default), `roster` (the configured order), and `available_models` (the allowed model IDs). No endpoint URLs, headers or credentials are returned.

Supply the desired options alongside `markdown` and `fingerprint` or `guid` in an `apply` tool call:

| Arguments | Effect |
| --- | --- |
| `{"roster_enabled": false}` | Only the base model |
| `{"roster_enabled": true}` | All configured roster entries, in order |
| `{"roster": ["model-b", "model-a"]}` | Enable a custom ordered selection of allowed models |
| `{"roster": ["model-b", "model-a"], "roster_seed": 42}` | Enable the selection with reproducible shuffled cycles |
| `{"roster_seed": 0}` | Enable the configured roster with deterministic seed zero |
| Omit all roster arguments | Use server default |

An empty `roster` array means no custom selection. Explicitly enabling without any configured providers or selected allowed model returns an error. Disabling while providing a nonempty selection or seed is also an error. Each request is independent: changes never modify server configuration or affect other clients, and no restart is needed to switch selections. Provider registration and credentials remain controlled by the operator; changes to those connection files require a new server process. Use the exact model IDs returned by `get_roster`. Rotation applies only to rewriting, not fingerprint synthesis or guideline parsing. The result includes `roster_enabled` and `chunk_models` for auditability; retries and recovery splits keep their assigned provider.

Optional `think` and `reasoning_effort` settings are forwarded to compatible endpoints. Providers may ignore them. See [the Hermes walkthrough](WALKTHROUGH.md) for a complete roster configuration example.

Offline end-to-end tests verify switching models between requests against a mock provider. Full Python equivalence and live multi-provider validation have not yet been demonstrated. See AGENTS.md section 7.

### Large-document prompt budgeting

The apply pipeline deducts estimated fingerprint, instructions, measurements and variation-profile overhead from the smallest selected provider prompt limit, with additional headroom for dynamic context. The assembled prompt is checked before inference. A document that fits is rewritten in one go. Otherwise, chunks are kept below half of the smallest `max_tokens`, below what the context leaves for prompt and answer together, and below what can be answered within `timeout_seconds` at `chunking.min_tokens_per_second`. Chunks that are too large, whose answer was cut off or came too late, or whose answers could not be used are subdivided using `chunking.recovery_split_max_depth` and `chunking.recovery_split_min_chars`; unsuccessful chunks retain their source and record a deviation. Chunks are rejoined with the separators they were cut at, so splitting a long paragraph or list adds no paragraph breaks. If the fingerprint and instructions alone exceed the limit, the run reports a configuration error. Token counts are estimates, not provider tokenizer measurements.

`max_prompt_tokens` limits input; `max_tokens` limits generated output. Either can be `"auto"`, and a missing `max_prompt_tokens` counts as `"auto"`: the server then [asks the provider for the limits of its model](../README.md#how-much-is-rewritten-in-one-go) before the first run, after loading a model that is started on demand. A number is your own upper limit, lowered if the model can do less. If the provider reports nothing, `max_prompt_tokens` falls back to `max_tokens`. A local server may allocate much less context than the model was trained for (Qwen3.5-9B: 262,144 tokens); only the allocated context is used.

The Python MCP client caches successful guideline parses separately in `humanizer_rules.mcp.cache.json`, invalidating on guideline content, prompt resources or provider identity changes. Delete that file to force a fresh parse. Regex fallbacks are cached for one hour, retaining their source label, before retrying LLM parsing. The guideline request is limited to 4096 generated tokens, 120 seconds and no transport retries. On local Ollama endpoints using port 11434, it requests structured JSON and disables thinking. The optional think setting is mapped to reasoning_effort for these endpoints.


### Author profile and style score

`fingerprint` adds `measurements.style_profile`: the average and spread of 43 measurements over 500-word segments of the corpus, how often the author uses about 230 common words next to other writers, and what the author's own and other writers' text typically scores. [The README of the project](../README.md#the-author-profile) explains it. Both versions give the same profile, score, threshold and probability.

With a profile:

- `compliance` also holds `section_scores`, `threshold` and `typical_scores` (`author`, `other_writers`), so that a score can be read next to what is usual.
- `apply` retries a chunk that scores below `threshold`. To choose your own, pass `"tunables": {"style_retry": {"threshold": 0.8}}`.
- `apply` also returns `checks`: how many sentence pairs to compare with the draft, which banned words are left, which habits of the draft are gone, and how many passages were left alone. The [checks](../README.md#checks-after-a-rewrite) and the [bar for kept passages](../README.md#keeping-passages-that-already-fit) are the same as in Python; change them with `rewrite_checks`, `count_goals` and `keep_fitting` in a call's `tunables`.
- `style_match_probability` compares the score with those of the author's own unseen text and of the reference writers. It answers "this author, or one of the reference writers?" and is no proof of authorship. Below about 250 words it says little.
- The author's habits win over general rules: em dashes stay when the author uses them, and supplied `humanizer_rules` against words the author favours are skipped and reported. Turn this off with `"tunables": {"humanizer_mandatory": {"respect_author_habits": false}}`.

Fingerprints without a profile keep the original scoring, the fixed `style_retry.threshold` (0.55) and a probability curve centered at 0.75. `refresh_profile` adds a profile to them in seconds. With `store: true` it saves the result under a new GUID and leaves the original as it is. It lists target ranges that exclude the author's own average in `edited_targets` and does not change them.

The bundled reference writers are seven 19th-century novelists. For your own, build the profile with [the Python version](../README.md#comparing-with-your-own-reference-writers) and use that fingerprint here.

### Rewrite model provenance

MCP apply results include an `llm_provenance` entry in `deviations`, with effective per-call model, temperature, prompt/output limits, timeout, retry limit, thinking flag, chunk index, recovery depth, status and optional provider-reported model and token usage. The standalone apply CLI writes the same deviations array beside its Markdown output when `--out` is supplied, followed by the post-processing changes and an `mcp_compliance` entry. A validated response is not necessarily the selected best candidate. Endpoint URLs and credentials are omitted. The trace covers logical rewrite calls, not individual HTTP retries.
