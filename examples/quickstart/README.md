# Starter example

This folder lets you try both versions of `stylometric-transfer` before you collect any writing of your own.

| File | What it is |
| --- | --- |
| [`corpus/`](corpus/) | Three short tales in the manner of Edgar Allan Poe |
| [`poe-style.fingerprint.json`](poe-style.fingerprint.json) | The style fingerprint made from them |
| [`draft.md`](draft.md) | A plain report to rewrite |
| [`sample-output.md`](sample-output.md) | One rewrite of that draft, for comparison |

Everything here is made up. The tales were written for this repository by an AI model to imitate the style of Poe (1809-1849); none of the text is his. With only about 2,200 words, the corpus is large enough to see an effect but too small for a dependable fingerprint. For your own, aim for at least 20,000 words.

Run all commands from the repository root. They write to `examples/quickstart/out/`, which git ignores.

## 1. Look at the fingerprint (no language model needed)

Python, as a web page:

```bash
python3 show_fingerprint.py examples/quickstart/poe-style.fingerprint.json -o examples/quickstart/out/dashboard.html --open
```

You should see long sentences, many semicolons and dashes, no contractions, and `upon` where most people write `on`.

## 2. Set up a language model

Create `config.llm.private.json` in the repository root. Use one of these:

```json
{"api_key": "sk-...", "base_url": "https://api.openai.com/v1", "model": "gpt-4.1-mini"}
```

```json
{"provider": "claude_code", "model": "claude-opus-5-6", "reasoning_effort": "medium", "max_tokens": 32000, "max_prompt_tokens": 80000, "timeout_seconds": 800}
```

The second one uses your Claude plan through Claude Code and needs no key. [Configuration](../../README.md#configuration) explains the settings. If you skip this step, the next commands stop and tell you what to fill in.

## 3a. Rewrite the draft with Python

```bash
pip install requests python-docx
```

```bash
python3 apply_fingerprint.py -f examples/quickstart/poe-style.fingerprint.json -i examples/quickstart/draft.md -o examples/quickstart/out/python.md
```

## 3b. Rewrite the draft with Rust

Build the program once (this needs a [Rust toolchain](https://rustup.rs)):

```bash
./MCP-Rust/install-update.sh
```

From the command line:

```bash
./MCP-Rust/target/release/stylometric-mcp apply -f examples/quickstart/poe-style.fingerprint.json -i examples/quickstart/draft.md -o examples/quickstart/out/rust.md
```

As an MCP server, through the included client. It starts the server, calls its `apply` tool and stops it again:

```bash
./scripts/apply_fingerprint_MCP.sh -f examples/quickstart/poe-style.fingerprint.json -i examples/quickstart/draft.md -o examples/quickstart/out/mcp.md
```

To use it from your own agent, register `MCP-Rust/target/release/stylometric-mcp serve` as a stdio server, with `--config` and the full path of `config.llm.json`. Your private file beside it is used automatically. In Claude Code, for example:

```bash
claude mcp add stylometric -- "$PWD/MCP-Rust/target/release/stylometric-mcp" serve --config "$PWD/config.llm.json"
```

To share one server between several agents on Linux, use the [on-demand service](../../MCP-Rust/README.md#one-service-for-all-clients-linux-systemd) instead.

Then ask the agent: *Rewrite examples/quickstart/draft.md with the fingerprint in examples/quickstart/poe-style.fingerprint.json, using the stylometric tools.* The [walkthrough](../../MCP-Rust/WALKTHROUGH.md) covers Hermes.

## 4. Check the result

Compare your rewrite with `draft.md`:

- The facts should be unchanged: 14 weeks, $8,200, 612 boxes, nine lost ledgers, 1931, 2 days instead of 3 weeks, Dana Whitlock, and `boxes.csv`.
- The style should have moved: longer and more varied sentences, semicolons, inversions, long dashes, `upon`.
- The style score should have risen. Both versions print it next to the usual scores of this author's own text and of other writers. The draft scores about 0.70 and the sample 0.75, where the author's own text usually scores 0.76 and other writers 0.64.
- The wording differs on every run and with every model. A model can also add a flourish that the draft does not support, so read the result before you use it.
- Long dashes stay because this author uses them. `config.tunables.json` removes them for authors who do not (`humanizer_mandatory`).

Each run also writes a `.deviations.json` file. It lists where the rewrite could not follow the style or the source, and sentences whose meaning may have changed (`meaning_check`). Compare those with the draft.

## 5. Build the fingerprint yourself

Python reads the corpus from an archive:

```bash
python3 -m zipfile -c examples/quickstart/out/corpus.zip examples/quickstart/corpus/
```

```bash
python3 fingerprint_style.py -a examples/quickstart/out/corpus.zip -o examples/quickstart/out/my-poe-style.json --author-name "Poe-style sample" --fiction
```

The Rust command line reads a single file. This joins the tales with a blank line between them:

```bash
awk 'FNR == 1 && NR > 1 {print ""} 1' examples/quickstart/corpus/*.md > examples/quickstart/out/corpus.md
```

```bash
./MCP-Rust/target/release/stylometric-mcp fingerprint -i examples/quickstart/out/corpus.md -o examples/quickstart/out/my-poe-style-rust.json --author-name "Poe-style sample" --fiction
```

This takes a few minutes. If you later change only the corpus, or have a fingerprint from an older version, `--refresh-profile` (Python) or `refresh-profile` (Rust) updates the [author profile](../../README.md#the-author-profile) without a language model.

To make a fingerprint of your own style, replace the corpus with your own writing. Please read [Ethics and Intended Use](../../README.md#ethics-and-intended-use) first.
