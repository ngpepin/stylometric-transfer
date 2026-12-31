# Release Notes (v2.2.1)

## Overview

Version 2.2.1 fixes a spelling error that the Rust version put into rewrites. It also rewrites a document in one go when the model has room for it, instead of always cutting it into at least two pieces. The Rust server can now report how many tokens it has used, and accepts much larger requests.

Existing fingerprints and settings keep working.

## 1. Spelling fix in the Rust version

**With Canadian, British or Australian spelling, every "check" became "cheque"**, even in "a practical check". With British or Australian spelling, the verb "tire" became "tyre" in the same way. These words now change only where the words around them call for it, such as "bank" or "payment".

Canadian is the default, so v2.2 with its default settings is affected. **If you rewrote texts with the Rust version, search them for "cheque".** The Python version did not have this fault.

## 2. Whole documents in one go

- **The model's limits decide.** A document is cut into chunks only when it does not fit. The rule of at least two chunks is gone from the default preset; the `low` to `extreme` variation presets still ask for more, and so does a model roster.
- **Limits are read from the provider**, where it reports them: llama.cpp, vLLM, OpenRouter, Ollama, the Anthropic API and Claude Code. `max_tokens` and `max_prompt_tokens` accept `"auto"`, and a missing `max_prompt_tokens` now counts as `"auto"`. Your own numbers still count as upper limits.
- **Large chunks that fail are split.** The Rust version now also does this when an answer cannot be used or comes too late, as the Python version did before. A timeout is repeated only once.
- **Tunables.** `chunking.max_input_tokens` is now an optional cap, `null` by default. The new `chunking.min_tokens_per_second` keeps chunks small enough to be answered within `timeout_seconds`.

See [How much is rewritten in one go](README.md#how-much-is-rewritten-in-one-go).

In a test with a 5,600-word text, one chunk needed about 41,000 input tokens, three chunks 95,000 and eleven chunks 311,000. The number of chunks had no clear effect on how well the meaning was kept.

## 3. Rust MCP server

- **Token tally.** The new tool `get_token_usage`, the ninth, shows input, cached and output tokens in total, by model and by day. See [Token tally](MCP-Rust/README.md#token-tally).
- **Requests of up to 1 GB** over HTTP, instead of 8 MB: enough for a corpus of many books.
- **Less memory** for large corpora, and freed memory goes back to the system after each request.

## 4. Upgrading from v2.2

1. Update your copy with `git pull`. If it is older than v2.2, first read the [notes for v2.2](RELEASE_NOTES_v2.2.md).
2. Rebuild the Rust executable with `./MCP-Rust/install-update.sh`. If you run it as a service, build with `--static` and then run `./MCP-Rust/install-service.sh` again with your options.
3. To use the model's full limits, set `max_tokens` to `"auto"` and remove `max_prompt_tokens` from your private settings. For long documents, raise `timeout_seconds`: 1800 allows about 25,000 words in one go.
4. OpenAI's own API does not report limits. Set both numbers yourself there.
5. If you use a tunables file of your own, it keeps its old chunk settings until you change them.

## 5. Verification

Verified offline with 163 Rust tests and 232 Python tests. Tested live with Claude Opus 5.6: a text of 11,271 words in one go with the Rust version, and a short text with the Python version.

Not tested live: reading limits from the other providers, which was tested with stand-in servers, and single pieces of more than 11,271 words.
