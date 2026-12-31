# Release Notes (v2.2)

## Overview

Version 2.2 matches an author's style more closely, checks every rewrite for changes of meaning, and makes both versions easier to set up and run. Fingerprints now record how much an author varies, and the style score uses it. You can send requests through a Claude plan instead of an API key. On Linux, one Rust server can serve every MCP client and uses no memory between requests.

Style models remain explicit, readable JSON. Existing fingerprints keep working, and they score exactly as before until you refresh them.

## 1. Before you upgrade from v2.1

**Clone the repository again.** The repository's history was rewritten, so every commit and release tag has a new identifier. An old copy cannot be updated with `git pull`. Do not push from one.

**Move your settings to the new file names.** Older versions told you to create `config.llm.json` and `config.llm.roster.json`, which git ignored. These names now belong to tracked templates. Copy your own files from the old folder to the new one under these names:

| Old file | New file |
| --- | --- |
| `config.llm.json` | `config.llm.private.json` |
| `config.llm.roster.json` | `config.llm.roster.private.json` |
| `MCP-Rust/resources/config.llm.json` | `MCP-Rust/resources/config.llm.private.json` |

**Rebuild the Rust executable** with `./MCP-Rust/install-update.sh`. Executables no longer contain credentials. Do not pass on an older one that was built from a settings file with a key.

**Refresh your fingerprints** to use the new scoring. With the same corpus, this takes seconds and needs no language model:

```bash
python fingerprint_style.py -a my_corpus.tar.gz -o my_fingerprint.json --refresh-profile
```

In Rust, use `stylometric-mcp refresh-profile` or the MCP tool `refresh_profile`.

**MCP clients** should accept `null` entries in `chunk_models`, the new fields `schema_warnings`, `warning` and `checks`, and stdio responses that arrive out of order. `apply` now returns an error when nothing could be rewritten.

## 2. Closer matching of an author's style

- **Judged by the author's own variation.** Each value is compared with the author's average and usual spread over 500-word segments, instead of a fixed relative error. See [The author profile](README.md#the-author-profile).
- **Common words count.** The fingerprint records how often the author uses about 230 common words, next to other writers. The rewriting model sees short lists of words that the author favours or avoids. Only words with alternatives that keep the meaning are ever suggested.
- **A threshold and probability for each author.** Both follow from what the author's own unseen text and other writers' text score. Python and Rust now give the same figures. `--style-retry-threshold`, or `style_retry.threshold` in a call's `tunables`, still wins.
- **The author's habits win.** The em-dash ban and guidelines against words the author favours are skipped when the author measurably does the opposite (`humanizer_mandatory.respect_author_habits`).
- **Targets and weights are used.** A target range that you edit moves the goal. `validators.weights` and `scoring_weights` both work.
- **No pointless retries.** Nothing is sent again when no difference is large enough to correct, or when a chunk already reaches the style target.
- `scripts/build_style_reference.py` builds a reference from writers of your own genre.

Measured on unseen text by nine authors, each compared with a reference that left that author out:

| Passage length | Author's own text above the threshold | Other writers' text above it |
| --- | --- | --- |
| 250 words | 91% | 22% |
| 500 words | 93% | 15% |
| 1,000 words | 96% | 10% |
| 2,000 words | 96% | 6% |

Before, the threshold of 0.50 let 69% of other writers' 500-word passages through.

Limits: this measures recognition of an author, not the quality of a rewrite. With a corpus of only 2,000 words, about a quarter of the author's own passages fall below the threshold. The bundled reference consists of 19th-century novels, so two present-day authors of similar non-fiction can be hard to tell apart; a reference of your own helps there. Passages under about 250 words say little.

## 3. Protecting what a text says

- **Every rewrite is compared with the draft**, sentence by sentence and without a model. Pairs whose numbers, names, negations, certainty or scope differ are listed in the deviations report, as are dropped and added sentences. Among several attempts, the one with the fewest is kept.
- **The style score does not reward changes of meaning.** Words and rates that say how certain, how often or how many are measured but not scored.
- **Banned words are searched for in the result.** Only the sentences concerned go back to the model, once. What remains is reported.
- **Passages that already read like the author stay as they are.** The bar is high: 31% of an author's own unseen 500-word passages passed, against 0.3% by other novelists and none written by a language model.
- **Goals in whole numbers**, such as "semicolons: 9 now, 3 to 6", for what can be counted.
- **A report of what the rewrite took out**, such as contractions, first person or questions.
- **Fiction keeps its narrator and direct speech** unless you ask for another person.

The new tunables are `rewrite_checks`, `count_goals` and `keep_fitting`. See [Checks after a rewrite](README.md#checks-after-a-rewrite).

Limits: the check for meaning uses English word lists. It finds between 70% and 97% of simple planted errors, depending on the kind, and also lists harmless rewordings. It never rejects a rewrite, and it does not replace reading important text.

## 4. Models and settings

- **Use a Claude plan.** `"provider": "claude_code"` sends requests through your Claude Code sign-in, without an API key. See [Using your Claude plan instead of an API key](README.md#using-your-claude-plan-instead-of-an-api-key).
- **Private settings files.** Your settings go in `config.llm.private.json`, which git ignores and which overrides the tracked template setting by setting. See [Configuration](README.md#configuration).
- **Settings are checked.** If a required one is missing or still holds template text, the command-line tools stop and say what to fill in. The HTTP API answers `/make` and `/apply` with 503 `llm_not_configured`. The Rust server starts anyway and tells the MCP client.
- **More control in a roster.** Entries can set `think` and `reasoning_effort`. Blank or missing values are taken from your LLM settings.
- **Roster control through MCP.** The new tool `get_roster` lists the allowed models. `apply` can turn rotation on or off, choose and order models, and shuffle them with a seed. Provider addresses and keys stay with the operator. See [dynamic roster control](MCP-Rust/README.md#dynamic-roster-control-through-mcp).

## 5. Rust MCP server

There are now eight MCP tools; `get_roster` and `refresh_profile` are new.

- **One service for all clients.** On Linux, `MCP-Rust/install-service.sh` makes the server available to every MCP client on the computer at one local address. It starts for a request and ends after 30 idle minutes, or another time of your choice. See [One service for all clients](MCP-Rust/README.md#one-service-for-all-clients-linux-systemd).
- **Local models on demand.** With the setting `local_server`, the server starts a program such as `llama-server` when a request needs the model, and ends it after the idle time. The model is loaded only if the GPU has the free memory you set. Otherwise the client gets an error at once that names both amounts.
- **Long calls.** Over HTTP, they are answered as a stream with progress and regular signs of life. If the client disconnects, the run stops before its next model call. Over stdio, the server answers local requests during a rewrite and supports cancellation and progress.
- **Protected content.** Code, front matter, HTML and math are now protected in addition to quotations, citations and references. Paragraph structure, line endings and the final newline are kept.
- **Better recovery.** Retries tell the model what was wrong. Malformed JSON is repaired, and answers cut off at the output limit lead to smaller chunks. Status `507` from a model server is not retried.
- `stylometric-mcp validate` no longer fails a fingerprint because `do_not_imitate_living_author` or `copyright_sensitive` is off or missing. The rules for responsible use are in the [README](README.md#ethics-and-intended-use); the software does not enforce them.

Limits: the service needs systemd, and the memory check needs an NVIDIA GPU. Models that another program loads, such as Ollama, are not checked.

## 6. Python tools

- Tables, `<pre>` and similar HTML elements, `$...$`, `$$...$$` and LaTeX environments are hidden from the model and restored exactly. Currency is left alone.
- Inline code containing tags, entities or math no longer comes back as a placeholder such as `[[HTML_BLOCK_0]]`.
- Spelling, dash, quote, emoji and heading clean-up no longer edits fenced code, and YAML and TOML front matter is left alone.
- Splitting a document into chunks no longer changes its layout or cuts inside sentences, lists or code blocks. Nested lists, tables and hard-wrapped lines keep their form.
- `fingerprint_style.py` records the `--author-name` you give, and reads corpus files in name order, so that the same corpus gives the same measurements on every machine.
- The rewrite and dashboard commands create a missing output folder. Before, a finished rewrite could be lost.
- Stand-alone programs made with the scripts in `deploy/` contain the prompts, word lists and default settings they need. Before, they stopped at the start.

Known and unchanged: fenced code is still sent to the model, and a code block larger than a whole chunk comes back as several code blocks. The `humanizer_variance` operations never run in Python. In `fingerprint_style.py`, boilerplate notices and `\begin...\end` math are not filtered, because fixing that would change measurements that existing fingerprints rely on.

## 7. Documentation and starter example

- The [starter example](examples/quickstart/README.md) has a made-up corpus in the style of Edgar Allan Poe, its fingerprint and a draft, for both versions.
- The [research paper](Research-Paper.md) now describes what the code computes. Theory that the code does not implement is labelled as such.
- The [Rust architecture document](MCP-Rust/ARCHITECTURE.md) explains how to extend the server.
- Further ideas are described as open proposals in [STYLE_METRICS_PROPOSALS.md](background/STYLE_METRICS_PROPOSALS.md).

## 8. Verification

Verified offline with 154 Rust tests and 224 Python smoke tests, which share two fixtures that both versions must reproduce. Tested live with Claude Opus 5.6 in both versions, and on four real documents of 1,200 to 3,400 words. Loading and unloading a local model was tested with a small model.

Not tested: a roster with several live providers, and the service on systems other than Linux with systemd. See [known issues](MCP-Rust/ISSUES.md).

```bash
./tests/run_smoke.sh
./tests/run_v2_1_X_regression.sh
```

The regression runner keeps its v2.1 name and covers this release.
