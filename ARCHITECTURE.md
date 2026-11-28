# Python architecture — stylometric-transfer

This document describes the Python reference implementation located at the repository root. The independent Rust MCP implementation is documented in [MCP-Rust/ARCHITECTURE.md](MCP-Rust/ARCHITECTURE.md). See the [repository README](README.md) for an introduction to both implementations.

## 1. Architectural overview

The Python implementation combines deterministic stylometric analysis, explicit JSON style models, OpenAI-compatible LLM orchestration and deterministic postprocessing. The fingerprint is the interface between corpus analysis and subsequent style-transfer operations.

```mermaid
flowchart TD
 A[Writing corpus] --> B[Ingestion and author-voice filtering]
 B --> C[Local stylometric measurements]
 B --> D[Representative excerpts]
 C --> E[LLM fingerprint synthesis and merge]
 D --> E
 E --> F[JSON style fingerprint]
 G[Input Markdown] --> H[Content masking and chunking]
 F --> I[Constraint-guided rewriting]
 H --> I
 I --> J[Local compliance scoring and retry]
 J --> K[Postprocessing and content restoration]
 K --> L[Rewritten Markdown and deviations]
```

## 2. Components and responsibilities

| Component | Responsibility |
| --- | --- |
| `fingerprint_style.py` | Corpus ingestion, filtering, measurements, excerpt selection, fingerprint synthesis and merge |
| `apply_fingerprint.py` | Input analysis, rewrite prompting, chunking, retries, style scoring and postprocessing |
| `common.py` | Shared configuration, storage, path handling, similarity and probability helpers |
| `utils.py` | Shared text-processing utilities |
| `fingerprint_api.py` | Local HTTP interface and GUID-addressed fingerprint workflows |
| `fingerprint_api_harness.py` | Interactive GUI for testing the HTTP API |
| `show_fingerprint.py` | Standalone HTML visualization of a fingerprint |
| `scripts/` | Shell launchers for the Python tools |
| `tests/` | Regression tests and optional live LLM smoke testing |

## 3. Fingerprint construction

The fingerprinting pipeline reads writing samples from supported corpus archives and extracts the authorial text. It excludes non-authorial material, including references, citations and boilerplate; fiction classification influences quotation handling. Embedded base64 images are excluded from prompts.

Local measurements capture sentence and paragraph distributions, punctuation, function words, stance, rhetoric, cadence, lexical preferences, spelling and repetition. Representative excerpts complement those measurements with qualitative context. Prompt budgets determine when excerpts must be divided and partial fingerprints merged. Phrase validation and lexical filtering reduce proper-name and extraction noise.

The LLM synthesizes an explicit style model using the measurements and excerpts. JSON repair, normalization and lexical processing prepare the resulting fingerprint for downstream use. The [style fingerprint schema](style_fingerprint_schema.json) describes its intended structure.

## 4. Style application

The apply pipeline loads the fingerprint, measures the input and masks protected regions. It divides large inputs into manageable chunks and constructs rewrite prompts containing style constraints and relevant context. Humanizer guidance is reconciled with the fingerprint to reduce conflicting instructions.

The model returns rewritten Markdown and structured deviations. Local compliance scoring supports optional feedback-driven retries. Deterministic postprocessing applies configured punctuation, spelling and heading rules, and protected content is restored before output. Rolling summaries, perplexity profiles and optional model rosters support longer and configurable workflows.

Meaning preservation is an explicit rewrite objective, not a mathematical guarantee; outputs should be reviewed for semantic fidelity.

## 5. Configuration and external dependencies

| Resource | Role |
| --- | --- |
| `config.llm.json` | LLM endpoint, model, credentials and request settings |
| `config.llm.roster.json` | Optional model roster configuration |
| `config.tunables.json` | Measurement, filtering, retry, chunking and humanizer policies |
| `config.tunables.schema.json` | Tunables structure |
| `prompts.json` | Externalized LLM prompt templates |
| `config.avoid.txt` | Global lexical avoidance rules |
| `config.common_words.txt` | Common-word reference inventory |
| `config.entity_blacklist.txt` | Proper-name filtering resource |
| `config.local_spelling_rules.json` | Deterministic spelling conversion |
| `general-guidelines.md` | Humanizer guidance |

Python dependencies include `requests` and optional `python-docx` for Word corpus ingestion. An OpenAI-compatible endpoint is required for normal LLM-assisted synthesis and rewriting. Local scoring and fingerprint comparison can operate without inference.

## 6. Interfaces and persistence

The CLI tools operate on corpus archives, Markdown and JSON fingerprint files. The local HTTP API exposes `POST /make`, `POST /apply`, `POST /rate` and `POST /similarity`, together with health and API documentation endpoints. The API uses GUID-addressed artifacts in `fingerprint_store/`. See the [OpenAPI specification](api/swagger/openapi.yaml) for the interface contract.

## 7. Relationship to MCP-Rust

Both implementations share the conceptual pipeline and explicit JSON fingerprint approach. The Rust implementation embeds its style resources, provides MCP tools and runs without the Python source tree or interpreter. Its configuration mechanisms, transports and some algorithms differ; full feature and measurement parity should not be assumed. See the [Rust architecture](MCP-Rust/ARCHITECTURE.md), [benchmark results](MCP-Rust/BENCHMARKS.md) and [implementation status](MCP-Rust/AGENTS.md).

For detailed Python usage, tunables and examples, consult the [root README](README.md).