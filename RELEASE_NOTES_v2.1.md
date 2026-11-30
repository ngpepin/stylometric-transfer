# Release Notes (v2.1)

## Overview

Version 2.1 builds on the dual Python/Rust architecture introduced in v2.0. It focuses on practical MCP integration, large-document rewriting, operational reliability and predictable LLM resource usage. The explicit JSON style fingerprint, local linguistic measurements and meaning-preservation requirements remain central to both implementations.

## 1. MCP document workflows

- Added `scripts/apply_fingerprint_MCP.sh` and `scripts/show_fingerprint_MCP.sh`, backed by a Python adapter that owns a private Rust MCP subprocess over stdio.
- Added a sixth MCP tool, `parse_humanizer_guidelines`, alongside fingerprint, apply, rate, similarity and get_fingerprint.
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

## 6. Regression coverage and verification

The Python v2.x regression suite is available in `tests/test_v2_1_X_regression.py`. It exercises the MCP adapter, guideline caching and invalidation, fallback recovery, CLI options, JSON-RPC handling and subprocess cleanup without live inference. Rust tests cover prompt budgeting, protected content, failed-chunk preservation, transport robustness, seeded sampling and other core operations.

```bash
python3 tests/test_v2_1_X_regression.py
./tests/run_smoke.sh
./tests/run_v2_1_X_regression.sh
```

Development verification included a synthetic large-document rewrite using a local mock provider: all 34 requests respected the 24,000-token estimated prompt limit, preserving all 100 citations and source words. A separate local Qwen3.5-9B test confirmed structured guideline parsing, cache reuse and a short live rewrite with citation preservation. Full-length live rewriting and complete Python/Rust behavioral equivalence remain outstanding; performance depends on hardware, model and workload.

See [README](README.md), [Rust README](MCP-Rust/README.md) and [known issues](MCP-Rust/ISSUES.md) for configuration and verification boundaries.

## Release summary

Version 2.1 makes the Rust MCP implementation easier to operate from existing document workflows while improving prompt-budget awareness, failure recovery and repeatability. It preserves explicit style models, protected content and deviation reporting rather than introducing opaque author representations.
