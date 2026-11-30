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

## Design invariants

1. **Explicit models only** — the style model is JSON: human-readable, editable,
   diffable. No fine-tuning, no embedding-only style vectors.
2. **Local statistical grounding** — measurements are computed deterministically in
   Rust; the LLM only synthesizes and rewrites.
3. **Meaning preservation** — rewriting may not add facts, claims, or examples;
   conflicts are reported as `deviations`.
4. **Loud failures** — LLM or parse failures return errors. The deterministic
   scaffold is opt-in (`--scaffold` / `"allow_scaffold": true`), never silent.
5. **Inspectability** — every score is traceable to named measurements and deltas.

---

## Build

```bash
cd MCP-Rust
cargo build --release --offline      # target/release/stylometric-mcp
```

Requires a Rust toolchain (edition 2021). Release profile: `opt-level = 3`, thin
LTO, `codegen-units = 1`, `strip = true`.

Artifact: ~4.6 MB stripped binary, 5,425 lines across 14 modules, 12 direct
dependencies (`serde`, `serde_json`, `regex`, `ureq`, `zip`, `flate2`, `tar`,
`uuid`, `chrono`, `rand`, `sha2`, `once_cell`).

---

## CLI

```
stylometric-mcp serve [--config PATH]           MCP over stdio (default)
stylometric-mcp http [--bind ADDR] [--config PATH]
stylometric-mcp tools                           Print the MCP tool catalogue
stylometric-mcp fingerprint --input FILE [--title T] [--profile-id ID]
                           [--author-name N] [--fiction|--non-fiction]
                           [--out FILE] [--store] [--scaffold]
stylometric-mcp apply --fingerprint FILE --input FILE [--out FILE]
                      [--1st-person|--2nd-person|--3rd-person]
                      [--author-name N]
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

`apply` writes only the rewritten Markdown to `--out` (or stdout) and prints the
compliance score to stderr.

---

## Installation and server lifecycle

Run `./install-update.sh` from this directory to build or update the executable without launching a server. Use `./install-update.sh --force` (or `-f`) to force recompilation of the MCP package while retaining cached dependencies. Run `./run-server.sh` separately to start and health-check the HTTP server; add `--keep-running` to leave it running. MCP stdio clients launch their own subprocesses.

## MCP server

JSON-RPC 2.0, server name `stylometric-mcp`. Initialization recognizes protocol
revisions `2024-11-05`, `2025-03-26`, `2025-06-18`, and `2025-11-25` for the
implemented tool interface. This is not a claim of full transport conformance
with every revision. The default remains `2024-11-05`.

- **stdio** - newline-delimited JSON-RPC on stdin/stdout (`serve` / `stdio`).
 Valid notifications (requests without `id`) get no response. Malformed
 requests receive JSON-RPC errors.
- **HTTP** - minimal HTTP/1.1 listener (`http --bind`, default `127.0.0.1:8765`).
  Local convenience only: no auth, no TLS.

Methods: `initialize`, `ping`, `tools/list`, `tools/call`. Unknown methods return
`-32601`.

### Tools

| Tool | Purpose | Key arguments |
| --- | --- | --- |
| `fingerprint` | Build a fingerprint from a corpus | `documents[]` or `text`, `title`, `profile_id`, `author_name`, `fiction`, `excerpt_words` (>=200, default 1200), `store`, `allow_scaffold` |
| `apply` | Rewrite Markdown to match a fingerprint | `markdown` (required), `fingerprint` or `guid`, `fiction`, `person`, `author_name`, `max_retries` |
| `rate` | Score text against a fingerprint | `text` (required), `fingerprint` or `guid` |
| `similarity` | Compare two fingerprints | `fingerprint_a`/`guid_a`, `fingerprint_b`/`guid_b` |
| `get_fingerprint` | Fetch a stored fingerprint | `guid` (required) |

Results carry a JSON `content` text block plus `structuredContent`; failures set
`isError: true` with the message.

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
2. `./config.llm.json` in the working directory (if present)
3. **embedded** `resources/config.llm.json` - a copy of the Python config with
   `api_key` blank

Recognized keys: `api_key`, `base_url`, `model`, `max_tokens`,
`max_prompt_tokens`, `temperature`, `timeout_seconds`, `max_retries`,
`backoff_base_seconds`, `backoff_max_seconds`, `extra_headers`.

Transient failures (429 / 5xx / transport) retry with exponential backoff and
jitter up to `max_retries`; other 4xx fail immediately so auth errors are visible.

### Embedded resources

| File | Bytes | Used for |
| --- | --- | --- |
| `prompts.json` | 14,020 | fingerprint and apply prompts |
| `config.tunables.json` | 6,925 | thresholds, chunking, retry budgets, humanizer policy |
| `config.local_spelling_rules.json` | 34,269 | deterministic locale spelling |
| `config.avoid.txt` | 140 | global hard-avoid list |
| `config.common_words.txt` | 63,025 | consumed by lexical measurements |
| `config.entity_blacklist.txt` | 192,738 | consumed by lexical measurements |
| `config.llm.json` | 238 | default LLM connection config |

All six data files are byte-identical to their Python originals (md5-verified).
Only LLM connection settings can come from outside the binary.

---

## Fingerprint store

GUID-addressed artifacts `<guid>.fingerprint.json` and `<guid>.meta.json`.
Directory resolution is runtime-only, so no build paths are baked in:

1. `STYLOMETRIC_MCP_STORE_DIR` environment variable, if set and non-empty
2. `./fingerprint_store`
3. `<exe-dir>/fingerprint_store`
4. system temp directory

GUIDs are validated (alphanumeric, `-`, `_`, max 64 chars) to prevent path escape.

---

## Status and limitations

Rust implements deterministic measurements, scoring, spelling, post-processing, token-budgeted fingerprint synthesis and merging, lexical filtering, chunked rewriting, rolling context, variance overlays and feedback, and multi-provider roster selection.

Run `cargo test --offline` for regression tests. To run the opt-in live test, set `LLM_SMOKE_CONFIG` to your connection configuration and run `cargo test --offline live_llm_workflow -- --ignored --nocapture`. The live test uses the configured timeout or 1,200 seconds, whichever is greater, unless overridden by `LLM_SMOKE_TIMEOUT_SECONDS`. A reachable endpoint and sufficient inference time are required. The local Qwen3.5 9B regression passed in 467.82 seconds, including synthesis and rewriting, but reported three fingerprint schema validation errors. Strict live schema conformance remains outstanding.

Stdio is the recommended MCP transport. The minimal HTTP listener is not a complete Streamable HTTP implementation. See AGENTS.md section 7 for tested behavior and remaining verification gaps.

---

## Documentation

- [`WALKTHROUGH.md`](WALKTHROUGH.md) - step-by-step Hermes Agent setup, fingerprint creation, rewriting, scoring, and troubleshooting
- [`ARCHITECTURE.md`](ARCHITECTURE.md) - layers, data flow, module map
- [`AGENTS.md`](AGENTS.md) - guidance for automated agents working on this crate
- [`BENCHMARKS.md`](BENCHMARKS.md) - measured Rust vs Python performance

## License

PolyForm Noncommercial 1.0.0 (matches the parent project).


## Additional CLI controls

- `validate --fingerprint FILE`: validate against the embedded fingerprint schema and required safeguards; returns JSON and a nonzero exit code on invalid input.
- `apply --perplexity LEVEL`: select default, low, medium, high or extreme variation guidance.
- `apply --roster-model MODEL --roster-model MODEL`: rotate model IDs using configured providers, or the base endpoint for unlisted models. Optional `--roster-seed N` shuffles each roster cycle reproducibly. MCP apply accepts `perplexity`, `roster` and `roster_seed`.
- Rolling context uses an extractive tail of the preceding accepted rewritten chunk, or its preserved source when rewriting fails.
- `fingerprint --excerpt-words N` overrides the default excerpt size of 1200 words.
- `fingerprint --max-prompt-tokens N` overrides the estimated synthesis and merge prompt budget. The same option on `apply` limits source chunk size and enforces an estimated complete-message budget before provider requests. Over-budget chunks retain their source and report a deviation; token estimates are not provider-specific tokenizer counts.
- Unknown arguments, missing flag values and conflicting narrative switches are rejected.
- Rewrite transport and style retries share a run-wide allowance. Failed chunks preserve their source and report a deviation.
- These robustness changes await fresh Rust compilation and regression verification; see ISSUES.md.

- `apply --variance-seed N` (MCP `variance_seed`): override the deterministic controller seed; zero requests a fresh seed.
- Add `roster_file` to the operator-owned LLM connection JSON to load a roster relative to that file. The roster is an array of model strings or objects, optionally wrapped in a `roster` property. Objects can override `model`, `base_url`, `api_key`, `extra_headers`, token budgets, timeout, temperature and retry settings. Unspecified fields inherit the base configuration; explicitly set credentials for different providers.
- Optional `think` boolean is forwarded to compatible LLM endpoints. Providers may ignore it.

Full Python equivalence and live end-to-end validation have not yet been demonstrated. See AGENTS.md section 7.

### Large-document prompt budgeting

The apply pipeline deducts estimated fingerprint, instructions, measurements and variation-profile overhead from the smallest configured provider prompt limit, with additional headroom for dynamic context. The assembled prompt is checked before inference. Locally rejected oversized chunks can be subdivided using `chunking.recovery_split_max_depth` and `chunking.recovery_split_min_chars`; unsuccessful chunks retain their source and record a deviation. If the fingerprint and instructions alone exceed the limit, the run reports a configuration error. Token counts are estimates, not provider tokenizer measurements.

`max_prompt_tokens` limits input; `max_tokens` limits generated output and also supplies the default prompt limit when the latter is absent. For Qwen3.5-9B, the advertised native context is 262,144 tokens, but the inference server may allocate considerably less. Check the loaded model with `ollama ps` and its metadata with `ollama show qwen3.5:9b-q4_K_M`. For an allocated 65,536-token context, a possible starting configuration is `max_prompt_tokens: 48000` and `max_tokens: 12000`, subject to actual memory availability, tokenizer overhead and generation requirements. Do not increase limits blindly.

The Python MCP client caches successful guideline parses separately in `humanizer_rules.mcp.cache.json`, invalidating on guideline content, prompt resources or provider identity changes. Delete that file to force a fresh parse. Regex fallbacks are cached for one hour, retaining their source label, before retrying LLM parsing. The guideline request is limited to 4096 generated tokens, 120 seconds and no transport retries. On local Ollama endpoints using port 11434, it requests structured JSON and disables thinking. The optional think setting is mapped to reasoning_effort for these endpoints.


### Rewrite model provenance

MCP apply results include an `llm_provenance` entry in `deviations`, with effective per-call model, temperature, prompt/output limits, timeout, retry limit, thinking flag, chunk index, recovery depth, status and optional provider-reported model and token usage. The standalone apply CLI writes the same deviations array beside its Markdown output when `--out` is supplied. A validated response is not necessarily the selected best candidate. Endpoint URLs and credentials are omitted. The trace covers logical rewrite calls, not individual HTTP retries.
