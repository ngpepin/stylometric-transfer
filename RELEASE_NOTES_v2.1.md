# Release Notes (v2.1)

## Overview

Version 2.1 builds on the dual Python/Rust architecture introduced in v2.0. It focuses on practical MCP integration, large-document rewriting, operational reliability and predictable LLM resource usage. The explicit JSON style fingerprint, local linguistic measurements and meaning-preservation requirements remain central to both implementations.

## 1. MCP document workflows

- Added `scripts/apply_fingerprint_MCP.sh` and `scripts/show_fingerprint_MCP.sh`, backed by a Python adapter that owns a private Rust MCP subprocess over stdio.
- Added a sixth MCP tool, `parse_humanizer_guidelines`, alongside fingerprint, apply, rate, similarity and get_fingerprint.
- Subsequent roster update (December 18, 2026): added the seventh tool, `get_roster`, and request-local `apply` controls for roster activation, ordered model selection and deterministic shuffling. The standalone Rust CLI adds `--roster` and `--no-roster`. The Python MCP wrapper explicitly enables rotation only when `--roster [N]` is supplied.
- Exposed rewrite controls for spelling, narrative person, perplexity, model rosters, seeded variability, custom tunables, style retries, metrics and debugging through the MCP adapter.
- The MCP dashboard retrieves fingerprints through the server and uses the existing Python HTML renderer, restoring original JSON key order for consistent presentation.
- Added stage-level stderr diagnostics, provider timing, request heartbeats and interruption-safe child-process cleanup. The stdio wrappers do not require a listening HTTP port.

## 2. Large-document rewriting and reliability

- Adaptive chunk planning reserves space for fingerprint instructions, local measurements, variation guidance and rolling context before allocating source tokens.
- Complete assembled prompts are checked against the configured estimated input limit before transmission. Oversized prompts can trigger bounded recovery subdivision, with source-order and protected-placeholder checks.
- Failed chunks retain their original text and produce explicit deviations; the MCP CLI returns a nonzero status when chunks could not be rewritten.
- Reuses invariant prompt data, connection pools and identical-candidate compliance scores. Rolling context comes from accepted rewritten text.
- Shares retry allowances across logical runs and avoids unnecessary retries for permanent HTTP errors or locally rejected oversized prompts.
- Retains validated rewrites if optional stochastic variation damages protected content.

## 3. Humanizer parsing and provider controls

- Caches successful guideline parses locally, invalidating them when source text, prompt resources or relevant provider settings change. Regex fallbacks retain their provenance and expire after one hour so inference can be retried later.
- Caps the guideline parsing request at 4,096 generated tokens and 120 seconds, or the lower configured limits, with no transport retries.
- For Ollama-compatible endpoints on port 11434, guideline parsing requests structured JSON and disables thinking. The optional `think` setting maps to Ollama reasoning effort for normal MCP requests.
- Input and generation limits are independent (`max_prompt_tokens` and `max_tokens`); if the former is absent, it defaults to the latter.

## 4. Installation, security and robustness

- `MCP-Rust/install-update.sh` now builds and verifies the executable without launching a server. Source hashing avoids unnecessary rebuilds; `--force` recompiles the application while retaining cached dependencies.
- `MCP-Rust/run-server.sh` separately launches the HTTP server, performs protocol/tool health checks and shuts it down unless explicitly requested to keep running.
- HTTP handling now enforces bounded workers, request sizes, read deadlines and malformed or incomplete request rejection.
- GUID store paths reject traversal and unsafe identifiers; embedded resources are checked before use.
- CLI arguments are validated, schema keyword coverage is audited, and seeded sampling has additional CPython compatibility regressions.

## 5. Upgrading and configuration

Existing Python workflows remain available. To rebuild the Rust executable from the repository root:

```bash
./MCP-Rust/install-update.sh --offline
```

Apply an existing fingerprint or render its dashboard through the private MCP adapter:

```bash
./scripts/apply_fingerprint_MCP.sh -f fingerprint.json -i draft.md -o styled.md
./scripts/show_fingerprint_MCP.sh fingerprint.json
```

For local Ollama deployments, inspect the allocated context with `ollama ps` rather than assuming the advertised native context. A verified 65,536-token allocation can accommodate a starting configuration of 48,000 estimated prompt tokens and 12,000 generation tokens, subject to tokenizer overhead and memory availability. For Qwen3.5, `think: false` can reduce reasoning overhead in rewriting. These are operator-specific recommendations, not universal defaults.

Delete `humanizer_rules.mcp.cache.json` to force guideline reparsing. Use `--no-humanizer-llm-parse` to select deterministic guideline parsing or `--no-humanizer-guidelines` to disable guideline processing.

For opt-in Rust roster routing, specify `roster_file` and `roster_enabled: false` in the operator-owned LLM configuration. Clients can then discover allowed model IDs and pass `roster_enabled`, `roster` and `roster_seed` per `apply` request without changing shared configuration. Omitting the operator setting preserves the historical enabled default for a configured roster. Provider endpoints and credentials remain operator-owned. See [dynamic roster control](MCP-Rust/README.md#dynamic-roster-control-through-mcp).

## 6. Regression coverage and verification

The Python v2.x regression suite is available in `tests/test_v2_1_X_regression.py`. It exercises the MCP adapter, guideline caching and invalidation, fallback recovery, CLI options, JSON-RPC handling and subprocess cleanup without live inference. Rust tests cover prompt budgeting, protected content, failed-chunk preservation, transport robustness, seeded sampling and other core operations.

```bash
python3 tests/test_v2_1_X_regression.py
./tests/run_smoke.sh
./tests/run_v2_1_X_regression.sh
```

Development verification included a synthetic large-document rewrite using a local mock provider: all 34 requests respected the 24,000-token estimated prompt limit, preserving all 100 citations and source words. A separate local Qwen3.5-9B test confirmed structured guideline parsing, cache reuse and a short live rewrite with citation preservation. Full-length live rewriting and complete Python/Rust behavioral equivalence remain outstanding; performance depends on hardware, model and workload.

The December 18 roster update passed 43 offline Rust tests (one live test ignored), 141 Python smoke tests, and an isolated release-binary stdio discovery check. A mock-provider regression confirmed switching model order between independent requests and returning to the default. Live multi-provider routing was not tested.

### Rust MCP review update (December 30, 2026)

- Rewrites now protect code, front matter, HTML and math in addition to quotations, citations and references, and keep paragraph structure, line endings and the final newline.
- Retries tell the model what was wrong. Malformed JSON is repaired, and answers cut off at the output limit lead to smaller chunks.
- `apply` returns an error when nothing could be rewritten. Line, word and paragraph count changes are reported as deviations.
- The stdio server answers local requests during a rewrite and supports cancellation and progress. Wrongly typed arguments are rejected by name.
- Executables no longer embed credentials. **Rebuild executables made from a `resources/config.llm.json` containing a key, and put your connection settings in a [`config.llm.private.json`](README.md#configuration).**
- Clients should accept `null` entries in `chunk_models`, the new `schema_warnings` and `warning` fields, and stdio responses that arrive out of order.

Verified with 109 offline Rust tests, 141 Python smoke tests and a mock provider. These changes have not been run against a live model. See [the review findings](MCP-Rust/ISSUES.md#review-of-december-30-2026).

### Python protection and splitting fixes (December 30, 2026)

Several patterns in `apply_fingerprint.py` were over-escaped and never matched.

- Tables, `<pre>` and similar HTML elements, `$...$`, `$$...$$` and LaTeX environments are now hidden from the model and restored exactly. Currency is left alone.
- Inline code containing tags, entities or math no longer comes back as a placeholder such as `[[HTML_BLOCK_0]]`.
- Spelling, dash, quote, emoji and heading clean-up no longer edits fenced code.
- Short documents are no longer cut inside words, sentences, lists, code blocks or placeholders to reach `min_chunks_when_perturbing`. Cuts are made only between paragraphs, so an input with few paragraphs gets fewer chunks.
- Splitting a document into chunks no longer changes its layout. Nested lists keep their indentation, tables and hard-wrapped lines keep their line breaks, and a paragraph stays one paragraph when a chunk ends inside it. If the model trims the start of its answer, the indentation is put back. Removing repeated paragraphs and grouping long lists also keep indentation now.
- The split after repeated invalid model output cuts at paragraphs, list items or sentences and rejoins the parts with the original spacing. A single sentence is kept unchanged and reported.
- The forced-voice check respects sentence boundaries, so it can find more pronouns to correct. List and boldface detection for guideline filtering works.

Verified with 164 Python smoke tests, random documents and a mock provider, not with a live model. Known and unchanged: fenced code is still sent to the model, and a code block larger than a whole chunk comes back as several code blocks; the `humanizer_variance` operations never run, and need more than a pattern fix; in `fingerprint_style.py`, boilerplate notices and `\begin...\end` math are not filtered, because fixing that would change measurements that existing fingerprints rely on.

### Claude plan support and fixes from live tests (December 31, 2026)

- **`"provider": "claude_code"`** lets the Python tools and the Rust MCP server send requests through your Claude Code sign-in, without an API key. See [Using your Claude plan instead of an API key](README.md#using-your-claude-plan-instead-of-an-api-key). Existing configurations work as before.
- In fiction, rewrites keep the narrator and direct speech unless a person override is given. Before, a style retry could turn a first-person story into a third-person one or dialogue into reported speech.
- Formulas written between two lines that hold only `$` are protected.
- `apply_fingerprint.py` leaves YAML and TOML front matter alone and keeps the final line break. It could capitalize the last metadata key.
- Style feedback no longer invites added hedging, and "unfavorable" follows the chosen spelling.

Tested live with Claude Opus 5.6 on four real documents (1,200 to 3,400 words, two seeds each). `medium` and `high` reached the same style scores within run-to-run variation, and `high` took about a quarter longer. In runs with these fixes, all formulas, code, links, citations and numbers came back unchanged. Verified offline with 120 Rust tests and 180 Python smoke tests.

### Private settings files, setup checks and a starter example (December 31, 2026)

> **Before you update an existing copy, rename your own settings files.** Older versions told you to create `config.llm.json` and `config.llm.roster.json`, which git ignored. These names now belong to tracked templates, so updating can replace your files, including your key, without a warning. Rename them first:
>
> - `config.llm.json` to `config.llm.private.json`
> - `config.llm.roster.json` to `config.llm.roster.private.json`
> - `MCP-Rust/resources/config.llm.json` to `MCP-Rust/resources/config.llm.private.json`

- **Nothing to rename for new users.** Your settings go in `config.llm.private.json`, which git ignores and which overrides the tracked template setting by setting. See [Configuration](README.md#configuration). `config.llm_rename.json` and `config.llm.roster_rename.json` are gone.
- **Settings are checked.** If a required one is missing or still holds template text, the command-line tools stop and say what to fill in. The HTTP API answers `/make` and `/apply` with 503 `llm_not_configured`, and `/health` reports `llm_configured`. The Rust server starts anyway and tells the MCP client when it connects and when a tool needs a model.
- **[Starter example](examples/quickstart/README.md)** with a made-up corpus, its fingerprint and a draft, for both versions.
- `stylometric-mcp validate` no longer fails a fingerprint because `do_not_imitate_living_author` or `copyright_sensitive` is off or missing. The rules for responsible use are in the [README](README.md#ethics-and-intended-use); the software does not enforce them.
- `fingerprint_style.py` records the `--author-name` you give, even when the model leaves the name out.
- The rewrite and dashboard commands create a missing output folder. Before, a finished rewrite could be lost.
- The fingerprint schema accepts the forms that models write: text or a small object for `templates` entries, and a list or an object for `synonym_preferences`. The starter fingerprint now passes `validate`.
- **History was rewritten.** Files that should not have been published were removed from all past commits, so every commit and release tag has a new identifier. Clone the repository again instead of merging into an old copy.

Verified offline with 131 Rust tests and 196 Python smoke tests, and live with Claude Opus 5.6 on the starter example.

### Closer matching of an author's style (December 31, 2026)

Fingerprints now record how an author *varies*, and the style score uses it. Existing fingerprints keep working and scoring exactly as before until you refresh them. With the same corpus, that takes seconds and needs no language model:

```bash
python fingerprint_style.py -a my_corpus.tar.gz -o my_fingerprint.json --refresh-profile
```

In Rust, use `stylometric-mcp refresh-profile` or the new eighth MCP tool, `refresh_profile`.

- **Judged by the author's own variation.** Each value is compared with the author's average and usual spread over 500-word segments, instead of a fixed relative error. See [The author profile](README.md#the-author-profile).
- **Common words count.** The fingerprint records how often the author uses about 230 common words, next to other writers. The score includes this pattern, the rewriting model sees short lists of words that the author favours or avoids, and retries can ask for more or less of a word. Only words with alternatives that keep the meaning are ever suggested.
- **A threshold and probability for each author.** Both follow from what the author's own unseen text and other writers' text score. Python and Rust now give the same figures. `--style-retry-threshold`, or `style_retry.threshold` in a call's `tunables`, still wins.
- **The author's habits win.** The em-dash ban and guidelines against words the author favours are skipped when the author measurably does the opposite (`humanizer_mandatory.respect_author_habits`).
- **Targets and weights are used.** A target range that you edit moves the goal. `validators.weights` and `scoring_weights` both work. Target ranges that a model writes are widened if they leave out the author's own average.
- **No pointless retries.** Nothing is sent again when no difference is large enough to correct.
- `scripts/build_style_reference.py` builds a reference from writers of your own genre.
- The packaged executables contain the prompts, word lists and default settings they need. Before, they stopped at the start because `prompts.json` was missing. The `.spec` files list these files.
- `fingerprint_style.py` reads corpus files in name order, so that the same corpus gives the same measurements on every machine.

Measured on unseen text by nine authors, each compared with a reference that left that author out:

| Passage length | Author's own text above the threshold | Other writers' text above it |
| --- | --- | --- |
| 250 words | 91% | 22% |
| 500 words | 93% | 15% |
| 1,000 words | 96% | 10% |
| 2,000 words | 96% | 6% |

Before, the threshold of 0.50 let 69% of other writers' 500-word passages through.

Limits: this measures recognition of an author, not the quality of a rewrite. With a corpus of only 2,000 words, about a quarter of the author's own passages fall below the threshold. The bundled reference consists of 19th-century novels, so two present-day authors of similar non-fiction can be hard to tell apart; a reference of your own helps there. Passages under about 250 words say little.

### Protecting what a text says (December 31, 2026)

- **The style score no longer rewards changes of meaning.** The 85 words and six rates that say how certain, how often or how many are measured but not scored. This hardly changes how well the score recognizes an author. Profiles made earlier the same day must be refreshed with `--refresh-profile`; until then they fall back to the original scoring.
- **Every rewrite is compared with the draft**, sentence by sentence and without a model. Pairs whose numbers, names, negations, certainty or scope differ are listed in the deviations report, as are dropped and added sentences. Among several attempts, the one with the fewest is kept.
- **The main instruction names certainty, frequency and scope** as things that must stay.
- **Banned words are searched for in the result.** Only the sentences concerned go back to the model, once. What remains is reported.
- **Goals in whole numbers**, such as "semicolons: 9 now, 3 to 6", for what can be counted.
- **Passages that already read like the author stay as they are.** The bar is high: 31% of an author's own unseen 500-word passages passed, against 0.3% by other novelists and none written by a language model.
- **A report of what the rewrite took out**, such as contractions, first person or questions.
- **Fewer model calls in Rust.** A chunk that reaches the style target is no longer rewritten a second time. Python already worked this way.

In MCP, `apply` returns the totals as `checks`. The new tunables are `rewrite_checks`, `count_goals` and `keep_fitting`. See [Checks after a rewrite](README.md#checks-after-a-rewrite).

Limits: the check for meaning uses English word lists. It finds between 70% and 97% of simple planted errors, depending on the kind, and also lists harmless rewordings. It never rejects a rewrite, and it does not replace reading important text.

Verified offline with 154 Rust tests and 224 Python smoke tests, which share two fixtures that both versions must reproduce, and live with Claude Opus 5.6 in both versions.

### On-demand service for all MCP clients (December 31, 2026)

- **`MCP-Rust/install-service.sh`** makes the Rust server available to every MCP client on a Linux computer at one local address. systemd holds the port. The server starts for a request and ends after 30 idle minutes, or another time of your choice.
- **Local models on demand.** With the new setting `local_server`, the server starts a program such as `llama-server` when a request needs the model, and ends it after the idle time.
- **GPU memory check.** The model is loaded only if the GPU has the free memory you set. Otherwise the client gets an error at once that names both amounts.
- **Long calls over HTTP** are answered as a stream with progress and regular signs of life. If the client disconnects, the run stops before its next model call.
- Status `507` from a model server is no longer retried by the Rust version. Python already worked this way.

Limits: the service needs systemd, and the memory check needs an NVIDIA GPU. Models that another program loads, such as Ollama, are not checked. See [One service for all clients](MCP-Rust/README.md#one-service-for-all-clients-linux-systemd).

### Research paper and documentation

- [Research-Paper.md](Research-Paper.md) now describes what the code computes: the author profile, the score, the calibrated threshold with its test results, and the match probability. Theory that the code does not implement is labelled as such. Appendices G and H repeat the current schemas, and a test fails when they differ.
- Two wrong references in the paper were corrected.
- The documentation states what the checks after a rewrite can and cannot find. Further ideas are described as open proposals in [STYLE_METRICS_PROPOSALS.md](background/STYLE_METRICS_PROPOSALS.md#second-round-proposals-11-to-21).

See [README](README.md), [Rust README](MCP-Rust/README.md) and [known issues](MCP-Rust/ISSUES.md) for configuration and verification boundaries.

## Release summary

Version 2.1 makes the Rust MCP implementation easier to operate from existing document workflows while improving prompt-budget awareness, failure recovery and repeatability. It preserves explicit style models, protected content and deviation reporting rather than introducing opaque author representations.
