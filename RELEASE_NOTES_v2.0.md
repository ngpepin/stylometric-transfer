# Release Notes (v2.0)

## Overview

Version 2.0 expands stylometric-transfer from a Python-based stylometric analysis and controlled rewriting toolkit into a dual-implementation platform for research, document processing, application integration and agent workflows.

The principal addition since v1.9 is a standalone Rust implementation exposed through the Model Context Protocol (MCP). The Python implementation remains the established reference implementation, retaining its configurable linguistic resources, explicit JSON fingerprints and document-oriented workflows. Both implementations combine deterministic linguistic measurements with LLM-assisted synthesis and rewriting rather than requiring model fine-tuning.

These notes describe the planned v2.0 release, including the cumulative improvements since v1.7 and the new Rust implementation since v1.9.

## 1. Standalone Rust implementation and MCP integration

- Added `MCP-Rust/`, a native Rust implementation distributed as the `stylometric-mcp` executable.
- No Python runtime dependency: prompts, tunables, spelling rules, lexical resources and fingerprint schema are embedded in the binary.
- Five MCP tools support fingerprint extraction (`fingerprint`), style transfer (`apply`), compliance evaluation (`rate`), fingerprint comparison (`similarity`) and retrieval of stored fingerprints (`get_fingerprint`).
- Supports JSON-RPC 2.0 over stdio and a minimal local HTTP transport. Stdio is recommended for agent integrations.
- Recognizes MCP protocol revisions from November 2024 through November 2025.
- Includes a standalone CLI for fingerprint extraction, rewriting, schema validation and tool discovery.
- Provides GUID-addressed fingerprint storage and configurable storage locations.
- Adds installation/update tooling and a detailed Hermes Agent walkthrough.
- Hermes MCP SDK initialization, tool discovery and rating have been exercised; OpenClaw 2026.6.1 successfully discovered all five tools in an isolated test configuration.

## 2. Fingerprint extraction and linguistic analysis

- Ports deterministic linguistic measurements, style-compliance scoring, fingerprint similarity and locale spelling normalization to Rust.
- Adds token-budgeted fingerprint synthesis with sequential merging for large corpora.
- Consumes embedded common-word and entity-blacklist resources for lexical analysis and phrase filtering.
- Improves Python-compatible rare-word selection through MD5-based ordering, capitalization ranking and consolidation of spelling variants.
- Adds LLM-assisted lexical candidate validation and corpus-derived rolling-window humanization baselines.
- Adds an explicit fingerprint schema-validation command using the embedded schema.
- LLM and parsing failures are surfaced rather than silently replaced by a deterministic fingerprint; scaffold fallback is opt-in.

## 3. Controlled rewriting and reproducibility

- Adds Rust chunked rewriting with per-chunk compliance retries and retention of the best-scoring attempt.
- Handles oversized paragraphs and uses extractive rolling context to support continuity between chunks.
- Supports perplexity presets from default through extreme, with corresponding prompt guidance and temperature adjustments.
- Implements variance-aware chunk sizing, deterministic per-chunk controller overlays, bounded feedback retries and micro-variations.
- Uses a CPython-compatible seeded random generator for reproducible controller and model-roster selections.
- Exposes `--variance-seed` and `--roster-seed` controls, with corresponding MCP arguments.
- Supports multi-provider model rosters configured by the operator, including per-provider endpoints, credentials, headers, token budgets and inference settings.
- Retains deterministic spelling, punctuation and heading normalization, and validates protected placeholders so missing or duplicated protected content is reported explicitly.

## 4. Cumulative Python improvements since v1.7

The following capabilities were introduced or expanded during the v1.7-to-v1.9 development cycle and are retained in v2.0:

- Local REST API for fingerprint extraction, application, compliance rating and similarity workflows.
- Interactive GUI-based API test and demonstration harness.
- OpenAPI specifications in both JSON and YAML formats.
- Perplexity presets, including an extreme variation level and configurable temperature multipliers.
- LLM model-roster configuration, including provider-specific settings and seeded model selection.
- Expanded deterministic normalization for single quotes, locale spelling, redundancy and list density.
- Improved LLM debugging, JSON repair, retry feedback and CLI output.
- Expanded regression coverage and more detailed configuration and operator documentation.

## 5. Performance and verification

Historical reproducible benchmarks dated November 27, 2026 compared deterministic Python compliance scoring with an expanded Rust build using a synthetic 16,923-word corpus. LLM inference was excluded.

| Operation | Median latency | Speedup vs Python |
| --- | ---: | ---: |
| Python compliance scoring, including measurement | 113.644 ms | 1.00x |
| Rust cold CLI rating, including process startup | 35.859 ms | 3.17x |
| Rust persistent stdio MCP rating | 26.452 ms | 4.30x |

All three paths produced the identical compliance score of `0.9300678619271098` on this fixture. The benchmarked release binary was 5,273,384 bytes. Raw timings, corpus hashes, methodology and a reproduction script are provided in [MCP-Rust/BENCHMARKS.md](MCP-Rust/BENCHMARKS.md).

These results apply to the benchmarked build, not necessarily the final v2.0 binary. Subsequent lexical-ranking and variance-controller changes have not been rebenchmarked. The figures do not imply equivalent LLM inference speed, universal scoring parity or equivalent authorship accuracy.

Recorded regression results:

- 25 Rust offline tests passed, including a Python-derived rare-word fixture, CPython random-sequence equivalence, controller overlays and feedback, provider configuration inheritance, and mocked rewriting.
- Dedicated multi-batch regression verified delivery of all 6,000 synthetic excerpt markers in order and the expected number of sequential merge operations.
- 126 Python offline regression tests passed in the previous verification run.
- Rust release compilation, formatting, compiler checks with warnings treated as errors and Git whitespace checks passed.

## 6. Known limitations

- Rust implements the major Python workflow components, but complete feature-for-feature and numerical equivalence across diverse corpora has not been established.
- The opt-in live fingerprint/rewrite regression passed against Qwen3.5 9B (q4_K_M) in 467.82 seconds after increasing the per-request timeout from 180 to 1,200 seconds. Connectivity, fingerprint synthesis, rewriting, citation preservation and numeric compliance scoring succeeded. However, the generated fingerprint reported three schema validation errors (missing corpus size, non-string document path and non-array validator checks); strict live schema conformance remains outstanding.
- Multi-provider configuration and selection have been tested; routing requests across independent live providers remains unverified.
- Full agent-driven fingerprinting and rewriting workflows remain unverified, despite successful MCP discovery and rating checks.
- The minimal Rust HTTP listener is not a complete implementation of MCP Streamable HTTP.
- The Python implementation remains the preferred reference for established configurable workflows and Python-specific heuristics.

See [MCP-Rust/AGENTS.md](MCP-Rust/AGENTS.md) for detailed verification status.

## 7. Documentation and repository organization

- Reworked the root [README.md](README.md) to introduce both implementations and guide users to the appropriate workflow.
- Added separate architecture documents for [Python](ARCHITECTURE.md) and [Rust](MCP-Rust/ARCHITECTURE.md).
- Added the [Rust README](MCP-Rust/README.md), [agent walkthrough](MCP-Rust/WALKTHROUGH.md), benchmark documentation and implementation guidance.
- Removed generated PDF documentation from version control in favor of Markdown sources.
- Excluded local workspace metadata, lock files and Markdown Explorer metadata from tracking while preserving existing local files.

## 8. Getting started with v2.0

Existing Python users can continue to use the established commands and configuration files described in the root README. Rust is an additional implementation, not a mandatory migration.

Build and inspect the Rust server from the repository root:

```bash
cargo build --manifest-path MCP-Rust/Cargo.toml --release
./MCP-Rust/target/release/stylometric-mcp tools
```

Run the Rust MCP server over stdio using an operator-owned LLM connection configuration:

```bash
./MCP-Rust/target/release/stylometric-mcp serve --config config.llm.json
```

Run offline Rust regression tests:

```bash
cargo test --manifest-path MCP-Rust/Cargo.toml --offline
```

An OpenAI-compatible LLM endpoint is required for normal fingerprint synthesis and rewriting. Deterministic rating and similarity do not require live inference.

For configuration, installation and agent integration instructions, see the [Rust README](MCP-Rust/README.md) and [Hermes walkthrough](MCP-Rust/WALKTHROUGH.md).

## Release summary

Version 2.0 preserves the explicit, inspectable style-fingerprint approach of earlier releases while extending it into a portable native implementation and an agent-accessible toolset. It establishes a common conceptual workflow across Python and Rust, with reproducible local analysis, configurable LLM integration and documented verification boundaries.
