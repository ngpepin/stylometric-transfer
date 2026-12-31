# Using stylometric-mcp with Hermes Agent

This walkthrough connects the standalone Rust stylometric-transfer server to Nous Research's Hermes Agent. It covers building the server, registering it as an MCP tool provider, creating a reusable style fingerprint, rewriting Markdown, evaluating the results, and diagnosing problems.

The examples target Linux and the existing checkout at `/workspace/Projects/stylometric-transfer/MCP-Rust`. Adjust absolute paths if Hermes runs on a different machine, in a container, or under another user account.

## 1. Understand the architecture

```text
User -> Hermes Agent -> stylometric-mcp (local stdio subprocess, or a shared local service)
 |-- Rust measurements and scoring
 |-- Local JSON fingerprint store
 `-- OpenAI-compatible LLM endpoint, or your Claude Code sign-in
```

Hermes decides when to invoke a tool. The Rust server performs stylometric measurements, manages explicit JSON fingerprints, and orchestrates the rewriting process. Fingerprint synthesis and rewriting use an independently configured LLM endpoint. Rating, similarity and fingerprint retrieval do not require an LLM request.

Hermes' own conversation model does not have to be the same model used by the Rust server. No model fine-tuning is involved.

Use your own writing or material you have permission to use. Treat fingerprints as descriptions of general writing characteristics, not as a way to impersonate someone or establish their identity.

## 2. Build and inspect the Rust server

Check that the prerequisites are available:

```bash
rustc --version
cargo --version
hermes --version
hermes mcp --help
```

Hermes' standard installation includes MCP support. See the official Hermes documentation linked at the end if Hermes is not installed or was installed without the MCP dependency.

### Recommended installation and health check

Build or update the release executable without starting a server:

```bash
cd MCP-Rust
./install-update.sh
```

The installer rebuilds only when necessary, tries offline Cargo first, and verifies the executable version. It never starts or contacts an MCP server. The binary remains at `target/release/stylometric-mcp`.

To independently launch and health-check a local HTTP server (requires curl and jq):

```bash
./run-server.sh
./run-server.sh --port 8792 --keep-running
```

The first command performs initialization, ping, tool discovery and an LLM-free rating check, then stops the server it started. The second leaves it running. Existing compatible servers are left untouched. Pass `--config` to run-server.sh to select an absolute configuration path. Hermes and the MCP wrappers start their own stdio subprocesses and do not require this HTTP launcher.

To share one server between Hermes, Claude Code and other clients, install the on-demand service instead: `./install-service.sh`. See [One service for all clients](README.md#one-service-for-all-clients-linux-systemd).

### Manual build and regression tests

To run the Rust regression suite and build manually:

```bash
cd /workspace/Projects/stylometric-transfer/MCP-Rust
cargo test --locked --offline
cargo build --release --locked --offline
```

If dependencies have not been downloaded previously, omit `--offline` on the first build. Subsequent builds can be offline.

Inspect the executable and its tools:

```bash
/workspace/Projects/stylometric-transfer/MCP-Rust/target/release/stylometric-mcp --version
/workspace/Projects/stylometric-transfer/MCP-Rust/target/release/stylometric-mcp tools
```

You should find nine tools: `fingerprint`, `refresh_profile`, `apply`, `rate`, `similarity`, `get_fingerprint`, `parse_humanizer_guidelines`, `get_roster`, and `get_token_usage`.

The release executable includes its prompts, tunables, spelling rules, and word lists. It does not require the parent Python application at runtime.

## 3. Configure the server's LLM

Create a private runtime directory outside the Git checkout. Keeping runtime files outside the repository avoids committing credentials and personal writing samples.

```bash
mkdir -p "$HOME/.config/stylometric-mcp" "$HOME/.local/share/stylometric-mcp/fingerprint_store"
chmod 700 "$HOME/.config/stylometric-mcp" "$HOME/.local/share/stylometric-mcp/fingerprint_store"
```

Create `$HOME/.config/stylometric-mcp/config.llm.json` with a text editor. For a local Ollama installation, the following is a starting configuration:

```json
{
 "api_key": "ollama",
 "base_url": "http://127.0.0.1:11434/v1",
 "model": "qwen3.5:9b-q4_K_M",
 "max_tokens": 6000,
 "max_prompt_tokens": 20000,
 "temperature": 0.4,
 "timeout_seconds": 180,
 "max_retries": 0,
 "backoff_base_seconds": 2,
 "backoff_max_seconds": 20
}
```

The model identifier above is an example and may not be installed locally. The prompt limit must leave room for the whole fingerprint: the starter example needs about 12,500 tokens. The model's context window must hold `max_prompt_tokens` plus `max_tokens`. Always pass this file with `--config`: the executable's built-in defaults contain no API key. Check the available models first:

```bash
ollama list
curl --fail --silent --show-error http://127.0.0.1:11434/v1/models
```

If Ollama is not running, start it using your normal service manager or run `ollama serve` in a separate terminal. Select an installed model with sufficient context capacity, reliable JSON output and good instruction following. Obtain a model through Ollama if necessary. Local Ollama normally does not require a real API key; the placeholder above is suitable for a typical local setup.

For a hosted OpenAI-compatible provider, replace `base_url`, `model` and `api_key` with that provider's actual settings. The Rust client appends `/chat/completions` to `base_url`, so do not include that suffix in the configured base URL. To use your Claude plan instead of an API key, see [Claude Code sign-in](README.md#claude-code-sign-in-instead-of-an-endpoint). The server reads credentials from its JSON configuration; it does not automatically inherit Hermes' provider credentials or resolve shell-variable placeholders inside the JSON.

```bash
chmod 600 "$HOME/.config/stylometric-mcp/config.llm.json"
realpath "$HOME/.config/stylometric-mcp/config.llm.json"
realpath "$HOME/.local/share/stylometric-mcp/fingerprint_store"
```

Keep these two resolved paths for the registration step. Never paste a real API key into a Hermes chat, tool argument or Git commit. If a hosted model is used, corpus excerpts and draft content may leave your machine. Hermes' conversation model may also receive the tool arguments and returned fingerprints independently of the Rust server's provider.

The example starts with zero transport retries to make initial troubleshooting predictable. `max_tokens` is the requested output limit. `max_prompt_tokens` is the estimated complete-message input budget checked before provider requests; it is not an exact provider tokenizer count. Begin with short samples and adjust both limits to the model's allocated context window.

### Optional: configure a model roster

To make a loaded roster available without enabling it for every rewrite, add these two keys to the existing private LLM configuration (retain the other settings):

```json
{
  "roster_file": "roster.json",
  "roster_enabled": false
}
```

Create a sibling `roster.json` containing an ordered list of installed or otherwise authorized provider model IDs. For illustration, replace both example IDs with actual models available through your configured endpoint:

```json
["model-a", "model-b"]
```

For separate providers, roster objects can override connection settings and inference parameters; keep these files private (`chmod 600`) and never send credentials as tool arguments. See [Rust configuration](README.md#dynamic-roster-control-through-mcp).

Omitting `roster_enabled` preserves the historical behavior: a configured roster is used by default, and without a roster file rotation is off. Start a new server process after editing provider configuration. Once the server is running, individual rewrite requests can change roster activation, selection, order and seed without restarting or modifying the server's configuration.

## 4. Test the server without Hermes

Run an MCP handshake directly over standard input/output. This verifies the executable and protocol before involving the agent or LLM.

```bash
printf '%s\n' \
 '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"manual-smoke","version":"1"}}}' \
 '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
 '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
 '{"jsonrpc":"2.0","id":3,"method":"ping"}' \
 '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"get_roster","arguments":{}}}' \
 | /workspace/Projects/stylometric-transfer/MCP-Rust/target/release/stylometric-mcp serve --config "$HOME/.config/stylometric-mcp/config.llm.json"
```

Expect four JSON response lines, with IDs 1 through 4. Initialization should report `stylometric-mcp`, and `tools/list` should return the nine tools. `get_roster` returns the base model, current default activation, configured roster and available model IDs, without credentials or endpoint details. The initialized notification intentionally produces no response. No model invocation is needed.

If you run the `serve` command interactively without piping input, the process waits for JSON-RPC messages. That is normal; press Ctrl+C to exit. Do not run it permanently in another terminal for Hermes stdio integration: Hermes will launch its own subprocess.

## 5. Register the MCP server with Hermes

### With the shared service

If you ran `./install-service.sh`, register its address and skip options A and B:

```bash
hermes mcp add stylometric --url http://127.0.0.1:8791/mcp
```

```bash
hermes config set mcp_servers.stylometric.timeout 1800
```

Answer "n" when Hermes asks about authentication, and accept the nine tools. The second command raises Hermes' limit of 300 seconds for a tool call. The service reads the settings file and the store folder that the installer printed.

### Option A: Register using the Hermes CLI

The installed Hermes CLI supports `mcp add`, `mcp list` and `mcp test`. Register the server under the short, stable name `stylometric`:

```bash
hermes mcp add stylometric \
 --command /workspace/Projects/stylometric-transfer/MCP-Rust/target/release/stylometric-mcp \
 --env "STYLOMETRIC_MCP_STORE_DIR=$HOME/.local/share/stylometric-mcp/fingerprint_store" \
 --args serve --config "$HOME/.config/stylometric-mcp/config.llm.json"
```

Keep `--args` last, because Hermes passes the remaining arguments to the subprocess. Complete any tool discovery and selection prompts displayed by Hermes. Allow the nine tools if you intend to use the full workflow.

If `stylometric` is already registered, inspect the existing entry instead of blindly replacing it. Use the manual configuration method below to adjust it as needed.

### Option B: Edit Hermes' configuration manually

The default Hermes configuration is `~/.hermes/config.yaml`. If using a non-default Hermes profile or a custom Hermes home, edit the configuration for that active profile instead.

Back up the default configuration before editing, if it exists:

```bash
if [ -f "$HOME/.hermes/config.yaml" ]; then
 cp -p "$HOME/.hermes/config.yaml" "$HOME/.hermes/config.yaml.bak.$(date +%Y%m%d-%H%M%S)"
fi
```

Merge the following entry into the existing top-level `mcp_servers` mapping. Do not replace other registered servers or create a duplicate `mcp_servers` key.

```yaml
mcp_servers:
  stylometric:
    command: /workspace/Projects/stylometric-transfer/MCP-Rust/target/release/stylometric-mcp
    args:
      - serve
      - --config
      - /home/YOUR_USER/.config/stylometric-mcp/config.llm.json
    env:
      STYLOMETRIC_MCP_STORE_DIR: /home/YOUR_USER/.local/share/stylometric-mcp/fingerprint_store
    connect_timeout: 30
    timeout: 600
    tools:
      include:
        - fingerprint
        - refresh_profile
        - apply
        - rate
        - similarity
        - get_fingerprint
        - parse_humanizer_guidelines
        - get_roster
        - get_token_usage
      resources: false
      prompts: false
```

Replace the `/home/YOUR_USER` paths with the actual absolute paths from Step 3. Avoid relying on shell expansion of `~` or `$HOME` in the subprocess arguments. The explicit `serve` argument is required by the current binary.

The environment variable fixes the store location regardless of Hermes' working directory. Otherwise stored fingerprints may end up in different directories between runs.

Options A and B start one server for each Hermes process. The shared service is a local HTTP listener without authentication. Never expose it to a network.

## 6. Verify Hermes can discover the tools

From your shell:

```bash
hermes mcp list
hermes mcp test stylometric
```

The test should connect and discover all nine tools. A successful discovery does not by itself prove that the LLM endpoint works or that rewriting is accurate.

Start a new Hermes session:

```bash
hermes chat
```

If already in a chat, use `/reload-mcp` or restart Hermes after configuration changes. For a background gateway, restart the relevant gateway process if its tools have not been reloaded.

Ask Hermes:

> List the tools available from the stylometric MCP server. Use the actual discovered tools, not a description from your general knowledge. Tell me if any are unavailable.

Hermes typically exposes names prefixed with the server name, such as `mcp_stylometric_rate`. The MCP server's native tool names are the unprefixed names listed above. Use native names in `tools.include` and the discovered names when asking Hermes to invoke a tool.

### LLM-free functional check

Ask Hermes:

> Call the stylometric rate tool with the text `Small tools work well. They stay clear.` and the inline fingerprint `{"measurements":{},"targets":{},"validators":{}}`. Show me the returned compliance score and output measurements. Do not calculate these yourself.

The underlying tool arguments are:

```json
{
 "text": "Small tools work well. They stay clear.",
 "fingerprint": {"measurements": {}, "targets": {}, "validators": {}}
}
```

The empty fingerprint is only a connectivity fixture. A score of 1.0 with no comparison evidence is possible in the current implementation and must not be interpreted as a meaningful stylistic match.

## 7. Create your first real fingerprint

Choose several representative pieces of your own writing, preferably from a consistent genre. Exclude copied passages, reference lists and text written by other people where practicable. A few substantial samples are more useful than two short sentences; there is no fixed minimum corpus size that guarantees accuracy.

Start with a manageable corpus. A larger one is split into several requests whose results are merged, which takes longer.

In Hermes, paste your samples and use a request like this:

> Use the stylometric fingerprint MCP tool to create a reusable fingerprint of my technical writing. Treat the following samples as nonfiction. Use profile ID `my-technical-style`, author name `self`, store the fingerprint, and do not allow a deterministic scaffold. Return the exact GUID, document count, principal style characteristics and any limitations. Do not invent missing results. The following samples are mine: [paste samples here].

If Hermes has authorized filesystem access, it can read your selected Markdown files and pass their contents to the tool instead. The MCP tool itself accepts text, not file paths.

The actual tool arguments should have the following shape. Replace these short illustrative samples with your real corpus:

```json
{
 "documents": [
 {
 "title": "Notes on small services",
 "text": "A small service should have a clear purpose. We measure its behaviour before adding complexity. The results guide the next change."
 },
 {
 "title": "Notes on testing",
 "text": "Tests provide evidence, not reassurance. Start with the behaviour that matters. Add the smallest test that can expose a regression."
 }
 ],
 "profile_id": "my-technical-style",
 "author_name": "self",
 "fiction": false,
 "excerpt_words": 1200,
 "store": true,
 "allow_scaffold": false
}
```

For one document, use `text` and optionally `title` instead of `documents`.

Expected result structure (abbreviated):

```text
document_count: 2
fingerprint: {schema_version, profile_id, metadata, measurements, ...}
guid: <actual server-generated GUID>
```

The GUID is returned only when `store` is true. Record the exact returned value. `profile_id` is a descriptive identifier, not a substitute for the GUID. Do not ask Hermes to invent one.

Setting `allow_scaffold` to true permits a limited deterministic fallback when model synthesis fails. This is useful for infrastructure debugging, but a scaffold is not equivalent to a completed LLM-synthesized fingerprint. Keep it false for normal use.

## 8. Inspect and reuse the stored fingerprint

Ask Hermes:

> Call get_fingerprint using GUID [paste actual GUID]. Summarize the measurement distributions, punctuation, paragraph rhythm, function words, spelling signals and target constraints. Distinguish measured observations from LLM-inferred preferences. Report missing sections rather than guessing.

Arguments:

```json
{"guid": "REPLACE_WITH_ACTUAL_GUID"}
```

The store contains two JSON files per saved fingerprint:

```text
<guid>.fingerprint.json
<guid>.meta.json
```

Inspect them locally if desired:

```bash
ls -lh "$HOME/.local/share/stylometric-mcp/fingerprint_store"
GUID='REPLACE_WITH_ACTUAL_GUID'
python3 -m json.tool "$HOME/.local/share/stylometric-mcp/fingerprint_store/$GUID.fingerprint.json"
```

Keep the fingerprint private if it contains personal excerpts, vocabulary or identifying metadata. Back up both files. The tools do not list, delete or overwrite stored fingerprints, so manage stored files explicitly through an authorized filesystem workflow.

A fingerprint made before the author profile existed can get one without a language model: call `refresh_profile` with its `guid`, the same corpus and `"store": true`, and use the new GUID it returns. [Author profile and style score](README.md#author-profile-and-style-score) explains what changes.

To evolve a style profile, generate a new fingerprint and retain its new GUID alongside the previous one. The GUID remains the most reliable cross-session reference; a chat or agent memory feature is not the fingerprint store.

## 9. Rate a draft before rewriting

Use a real draft so you have a baseline against which to compare the rewritten version. For example, ask Hermes:

> Call stylometric rate using my stored technical-style GUID [GUID] and the exact following draft. Return the compliance score, style-match probability, and largest measurement differences. Save these as the baseline for this conversation. Do not rewrite anything yet.
>
> The service processes 240 documents each day. Its average processing time is 35 milliseconds per document. The next release will add a validation step.

Arguments:

```json
{
 "guid": "REPLACE_WITH_ACTUAL_GUID",
 "text": "The service processes 240 documents each day. Its average processing time is 35 milliseconds per document. The next release will add a validation step."
}
```

Read `compliance.score`, `compliance.deltas`, `compliance.output_measurements` and `style_match_probability.probability` from the result. Compliance is a value between zero and one. Compare it with `compliance.typical_scores`, which shows what the author's own text and other writers' text usually score at this length. The probability says how well the text fits this author rather than the reference writers; it is no proof of authorship. Short passages like this one provide weak stylistic evidence. Neither metric measures factual accuracy or semantic equivalence.

This operation is deterministic and does not call the server's LLM.

## 10. Apply the fingerprint to a draft

Ask Hermes:

> Call the stylometric apply MCP tool using my technical-style fingerprint GUID [GUID] and the exact draft below. Preserve every fact, number, unit and claim. Do not introduce new examples or information. Preserve Markdown structure, citations and quoted material. Return the final Markdown verbatim, then separately summarize deviations, deterministic post-processing changes and style compliance. If the tool fails, report its error rather than generating a substitute rewrite yourself.
>
> The service processes 240 documents each day. Its average processing time is 35 milliseconds per document. The next release will add a validation step.

Arguments:

```json
{
 "guid": "REPLACE_WITH_ACTUAL_GUID",
 "markdown": "The service processes 240 documents each day. Its average processing time is 35 milliseconds per document. The next release will add a validation step.",
 "fiction": false,
 "max_retries": 1
}
```

Note that `apply` requires `markdown`, while `rate` requires `text`. Both accept either a stored `guid` or an inline fingerprint object.

Optional `person` values are `first`, `second` and `third`. Omit the override unless you specifically need to change narrative perspective. A change in perspective must not imply a change in who actually performed an action or made a claim. The optional `author_name` can accompany third-person requests.

The result contains:

| Field | Meaning |
| --- | --- |
| `final_markdown` | The actual rewritten document |
| `deviations` | Reported conflicts or exceptions from the selected rewrite attempts |
| `postprocess_changes` | Deterministic rule changes and counts |
| `checks` | Totals of the [checks after a rewrite](../README.md#checks-after-a-rewrite): `sentences_to_compare`, `banned_words_left`, `habits_removed` and `passages_kept`. The details are in `deviations` |
| `compliance` | Final style score, deltas and measurements |
| `style_match_probability` | How well the text fits this author rather than the reference writers |
| `chunks` | Number of input chunks processed |
| `perplexity` | Effective variation preset |
| `roster_enabled` | Whether this request enabled roster rotation |
| `chunk_models` | Assigned model trace, including recovery work; `null` for a chunk with nothing to rewrite |
| `llm_usage` | Provider-reported usage records when available |

Code, front matter, HTML, math, block quotations, references, citations and quotations are hidden from the model and restored verbatim. The server repairs or rejects malformed model JSON and rejects missing, duplicated or invented placeholders, telling the model why on the next attempt. A chunk that still fails keeps its original text and is listed as an `apply.chunk` deviation; if every chunk fails, the call returns an error. Its meaning-preservation checks are not comprehensive: always review the original and rewritten text for semantic drift, especially numbers, technical terms, citations, code and contractual language.

The `max_retries` tool argument controls style retries; the LLM connection configuration's `max_retries` controls transport retry limits. Rewriting also enforces a shared run-wide allowance for extra attempts. Set both conservatively during development.

### Optional: choose a roster dynamically

Ask Hermes to call `get_roster` with `{}` first, then select the exact returned model IDs. For example, if the server returns the IDs `model-a` and `model-b`, add the following arguments to the existing `apply` request:

```json
{"roster_enabled": true, "roster": ["model-b", "model-a"], "roster_seed": 42}
```

Omit `roster_seed` for ordered round-robin rotation. Seed zero is also deterministic for roster rotation (unlike `variance_seed: 0`, which requests fresh randomness). Omit the model list to use all configured roster entries, or send `{"roster_enabled": false}` with no roster or seed to force the base model. Unsupported models and contradictory arguments are errors. A subsequent request with no roster arguments returns to the server default. Inspect `roster_enabled`, `chunk_models` and the `llm_provenance` deviation to verify routing. Each chunk's assigned model persists through its retries and recovery splits.

## 11. Re-rate and review the result

Ask Hermes:

> Call stylometric rate on the exact returned final_markdown, using the same GUID as the baseline. Show the before and after compliance scores, probability estimates and important deltas. Independently compare the source and rewrite for factual equivalence. Check 240 documents per day, 35 milliseconds per document and the planned validation step. Flag any factual change regardless of the style score.

Do not rate a paraphrase of the rewritten text. Use the exact `final_markdown` string. A higher score is desirable only when meaning and readability are preserved. A lower score does not necessarily indicate poor writing, particularly for short documents or profiles with weak evidence.

When saving the result to disk, use Hermes' authorized file-writing capability and explicitly name a new output file. Do not overwrite the original draft. The stylometric `apply` MCP tool returns text; it does not itself write the Markdown output to a user-selected path.

## 12. Compare two fingerprints

Create a second fingerprint using a different collection of your writing (for example, technical notes versus informal essays), with a different `profile_id` and `store: true`. Record the new GUID.

Ask Hermes:

> Call the stylometric similarity tool to compare technical profile [GUID A] and essay profile [GUID B]. Report the overall similarity and component scores, explaining the strongest similarities and differences. Do not infer authorship or identity from the result.

Arguments:

```json
{
 "guid_a": "REPLACE_WITH_FIRST_GUID",
 "guid_b": "REPLACE_WITH_SECOND_GUID"
}
```

You may alternatively pass `fingerprint_a` and `fingerprint_b` as JSON objects. Similarity compares available measured style components, such as sentence and paragraph distributions and function-word patterns. It does not require an LLM or establish that two documents share an author.

## 13. Use a repeatable Hermes workflow

Once you have a reliable GUID, you can use the following prompt in a new conversation whenever you have a draft to edit. Replace the placeholder with the saved GUID:

```text
Use the stylometric MCP server, with stored fingerprint GUID <GUID>.

1. Read my input draft exactly as provided.
2. Call rate on the original and retain the baseline.
3. Call apply with fiction=false and max_retries=1.
4. Call rate on the exact returned final_markdown.
5. Compare the source and rewritten text for factual and semantic changes.
6. Show the rewritten Markdown verbatim, separately from the evaluation.
7. Report before/after scores, deviations and post-processing changes.
8. If any tool returns an error, stop and report the error. Do not silently
 substitute your own rewrite or invent tool results.
9. Preserve the original file. Write to a new file only if I request it.

Meaning preservation takes priority over style scores.
```

For a production workflow, use a stable fingerprint GUID rather than asking Hermes to rebuild the fingerprint for every draft. That avoids repeated synthesis calls, reduces latency and makes evaluation more consistent.

## 14. Performance and timeouts

- Build in release mode. The debug executable is not representative of deployed performance.
- Keep the server on the same host as Hermes.
- Reuse fingerprints by GUID rather than repeatedly transmitting the full JSON object or regenerating it.
- Start with modest inputs. Large prompts, model context limits, output limits and paragraph-based chunking can constrain reliability.
- Rating, similarity and retrieval are local operations. Model inference generally dominates fingerprint and rewrite latency.
- Budget for multiple sequential LLM requests when applying a fingerprint to multiple chunks. A single request may take up to the configured LLM timeout, with additional time for retries and backoff.
- Increase Hermes' per-server tool-call timeout if it expires before the Rust server completes. Set `timeout: 600` (seconds) inside the `stylometric` server entry as shown in Step 5. The installed Hermes version defaults to 300 seconds. `connect_timeout: 30` separately controls initial discovery. For long documents, increase the execution timeout based on chunk count and retry budgets.
- One stdio server runs one model-backed call (`fingerprint`, `apply`, `parse_humanizer_guidelines`) at a time; further ones wait. Local calls such as `rate` and `get_roster` are answered meanwhile. Clients that support MCP cancellation can stop a run: at once with the Claude Code provider, before the next model call with an HTTP provider, and clients that send a progress token receive progress per chunk.

See [BENCHMARKS.md](BENCHMARKS.md) for existing deterministic-path measurements. Those benchmarks are not a prediction of end-to-end Hermes latency or LLM quality.

## 15. Troubleshooting

| Symptom | Diagnosis and action |
| --- | --- |
| `hermes mcp test stylometric` cannot start the process | Confirm that the absolute binary path exists and is executable, and that Hermes runs on a host with access to it. |
| Server exits with `missing command` | Ensure `serve` is the first subprocess argument. |
| Server exits with a config error | Check the absolute `--config` path, file permissions and JSON validity. |
| Server discovers no tools | Check the active Hermes profile, server enabled state, allowlist and `/reload-mcp`. |
| Tool appears under an unexpected name | Inspect discovered names. Hermes may prefix the native tool name with the server key. |
| Fingerprint or apply returns a connection error | Check the LLM service, endpoint URL, installed model, network access and credentials. |
| `401` or `403` from LLM | Correct the server's own API key or provider permissions. Hermes credentials do not automatically configure it. |
| `429`, provider errors or timeouts | Reduce concurrency and input size, inspect provider limits, and tune the Rust request and Hermes tool-call timeouts. |
| `no chunk could be rewritten` | The message ends with the last underlying error. Fix that cause; no output was produced. |
| Answer was cut off | The model reached `max_tokens`. Chunks are split and retried automatically; for fingerprints, raise `max_tokens` or disable reasoning with `think: false`. |
| Invalid rewrite JSON | Try a model with better structured-output reliability; reduce input size or adjust the output limit. Do not accept raw output as a successful rewrite. |
| Protected placeholder error | Review the original for complex citations or quotations, retry a smaller section, or select a more reliable model. Do not remove protected content just to force success. |
| GUID cannot be found | Use the exact returned GUID, ensure the fingerprint was stored, and verify that both sessions use the same `STYLOMETRIC_MCP_STORE_DIR`. |
| Hermes reports `SETUP NEEDED` or "The LLM settings are not set up yet" | A setting is missing or still holds template text. The message names it and the file to edit. Fill it in, then reload the server connection. |
| Rating succeeds but fingerprint creation fails | Rating is LLM-free; fingerprint synthesis requires a functioning model endpoint unless scaffold fallback is explicitly allowed. |
| Unusually high score for an empty profile | Missing comparison data may yield a default score of 1.0. `rate` adds a `warning` when the fingerprint has no measurements. Use a substantive fingerprint and inspect the measurements. |
| Rebuild does not affect Hermes | Restart or reload the server connection so Hermes launches the newly built executable. With the shared service, run `./install-service.sh` again. |
| "The local model was not loaded" | The message names the GPU memory that is needed and free. Close programs that use the GPU, or change `min_free_vram_mib` under [`local_server`](README.md#loading-a-local-model-on-demand). |

Useful diagnostic commands:

```bash
hermes mcp list
hermes mcp test stylometric
python3 -m json.tool "$HOME/.config/stylometric-mcp/config.llm.json" >/dev/null
curl --fail --silent --show-error http://127.0.0.1:11434/v1/models
ls -lh "$HOME/.local/share/stylometric-mcp/fingerprint_store"
```

Check Hermes' logs for subprocess stderr and MCP exceptions. Redact credentials, corpus content, fingerprints and drafts before sharing diagnostic logs. Do not add debug prints to the Rust server's stdout: stdout is reserved for JSON-RPC messages.

## 16. Disable, update or remove the integration

To temporarily disable the connection, add `enabled: false` inside the `stylometric` entry in Hermes' configuration, then reload MCP.

After updating the checkout, run the regression tests and use [install-update.sh](install-update.sh) to rebuild the executable, then separately health-check the server:

```bash
cd /workspace/Projects/stylometric-transfer/MCP-Rust
cargo test --offline --locked
./install-update.sh
./run-server.sh --config "$HOME/.config/stylometric-mcp/config.llm.json"
```

Use `--force` if you need to rebuild regardless of source changes. The script does not restart existing Hermes subprocesses or replace a running HTTP process. Use `/reload-mcp` or restart Hermes so it launches the updated executable, then verify the connection:

```bash
hermes mcp test stylometric
```

Keep the same configuration and store paths so existing GUIDs remain available.

To remove the registration entirely:

```bash
hermes mcp remove stylometric
```

Removing a Hermes connection is not the same as deleting its fingerprint store. Back up or explicitly manage the runtime files separately.

## 17. Current integration status and further reading

The Rust release executable, its regression suite and standalone JSON-RPC stdio exchange have been verified in this checkout. The locally installed Hermes CLI reports version `v0.23.4+298.g8545fee` and supports the registration and connection-test commands described here. At the time this walkthrough was prepared, native Hermes discovery and a live end-to-end LLM rewrite had not yet been validated together. Complete Steps 6–11 to establish that your actual installation, chosen model and corpus work together.

Known Rust limitations are incomplete Python feature parity and incomplete Streamable HTTP conformance. A successful MCP handshake does not resolve them.

Project documentation:

- [README.md](README.md): CLI, tool schemas and configuration overview.
- [ARCHITECTURE.md](ARCHITECTURE.md): internal data flow and implementation.
- [BENCHMARKS.md](BENCHMARKS.md): existing performance measurements.

Official Hermes documentation:

- MCP integration reference: https://hermes-agent.nousresearch.com/docs/user-guide/features/mcp
- Use MCP with Hermes: https://hermes-agent.nousresearch.com/docs/guides/use-mcp-with-hermes
