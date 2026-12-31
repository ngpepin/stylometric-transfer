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
| `style_profile.py` | The author profile: natural variation, common-word habits, and calibration of the style score |
| `rewrite_checks.py` | Model-free checks after a rewrite: possible changes of meaning, banned words, removed habits |
| `claude_code_llm.py` | Requests through the user's Claude Code sign-in (`claude -p`) |
| `model_limits.py` | How much a model can read and write at once, asked from its server |
| `common.py` | Shared configuration, storage, path handling, similarity and probability helpers |
| `utils.py` | Shared text-processing utilities |
| `fingerprint_api.py` | Local HTTP interface and GUID-addressed fingerprint workflows |
| `fingerprint_api_harness.py` | Interactive GUI for testing the HTTP API |
| `show_fingerprint.py` | Standalone HTML visualization of a fingerprint |
| `scripts/` | Shell launchers for the Python tools, and a client for the Rust MCP server |
| `deploy/` | Build scripts for stand-alone executables of the two main tools |
| `tests/` | Regression tests and optional live LLM smoke testing |

## 3. Fingerprint construction

The fingerprinting pipeline reads writing samples from supported corpus archives and extracts the authorial text. It excludes non-authorial material, including block quotations, references and citations; fiction classification influences quotation handling. Embedded base64 images are excluded from prompts.

Local measurements capture sentence and paragraph distributions, punctuation, function words, stance, rhetoric, cadence, lexical preferences, spelling and repetition. Representative excerpts complement those measurements with qualitative context. Prompt budgets determine when excerpts must be divided and partial fingerprints merged. Phrase validation and lexical filtering reduce proper-name and extraction noise.

The LLM synthesizes an explicit style model using the measurements and excerpts. JSON repair, normalization and lexical processing prepare the resulting fingerprint for downstream use. The program then adds the author profile: the average and spread of each compared value over segments of the corpus, common-word habits next to a group of reference writers, and the typical style scores of the author's own and of other writers' text. The LLM never sees it. The [style fingerprint schema](style_fingerprint_schema.json) describes its intended structure.

## 4. Style application

The apply pipeline loads the fingerprint, measures the input and masks protected regions. A document that fits the limits of the model is rewritten in one go; a longer one is divided into chunks. The limits are read from the provider where it reports them. The pipeline constructs rewrite prompts containing style constraints and relevant context. Humanizer guidance is reconciled with the fingerprint; where the two conflict, the author's measured habits win.

The model returns rewritten Markdown and structured deviations. Local compliance scoring judges each value by how unusual it is for this author, and supports optional feedback-driven retries below a threshold measured for the author. Fingerprints without an author profile keep the original scoring. Deterministic postprocessing applies configured punctuation, spelling and heading rules, and protected content is restored before output. Rolling summaries, perplexity profiles and optional model rosters support longer and configurable workflows.

Meaning preservation is an explicit rewrite objective, not a mathematical guarantee. The code checks protected placeholders, missing sections and changes in length. It also lines up the sentences of draft and rewrite and lists pairs whose numbers, names, negations, certainty or scope differ, and dropped or added sentences. Among several attempts, the one with the fewest such pairs is kept, then the one with the best style score. The check uses word lists, so it misses some changes and lists some harmless pairs. Outputs should be reviewed for semantic fidelity.

Words that the fingerprint bans are searched for in the result; the sentences that hold them go back to the model once, and what remains is reported. Passages that clearly read like the author already are hidden behind placeholders before chunking and never sent. A last report lists habits of the draft, such as contractions or questions, that the rewrite removed.

## 5. Configuration and external dependencies

| Resource | Role |
| --- | --- |
| `config.llm.json` | Tracked template for the LLM settings, with placeholders only |
| `config.llm.private.json` | The user's endpoint, model, credentials and request settings; overrides the template and is ignored by git |
| `config.llm.roster.json`, `config.llm.roster.private.json` | Optional model roster: template and the user's own list |
| `config.tunables.json` | Measurement, filtering, retry, chunking and humanizer policies |
| `config.style_metrics.json` | What the author profile compares, and with which weights |
| `config.style_reference.json`, `config.style_reference.private.json` | Statistics of the reference writers: bundled, and the user's own |
| `config.tunables.schema.json` | Tunables structure |
| `prompts.json` | Externalized LLM prompt templates |
| `config.avoid.txt` | Global lexical avoidance rules |
| `config.common_words.txt` | Common-word reference inventory |
| `config.entity_blacklist.txt` | Proper-name filtering resource |
| `config.local_spelling_rules.json` | Deterministic spelling conversion |
| `general-guidelines.md` | Humanizer guidance |

Python dependencies include `requests` and optional `python-docx` for Word corpus ingestion. An OpenAI-compatible endpoint, or a signed-in Claude Code installation, is required for normal LLM-assisted synthesis and rewriting. Local scoring and fingerprint comparison can operate without inference.

## 6. Interfaces and persistence

The CLI tools operate on corpus archives, Markdown and JSON fingerprint files. The local HTTP API exposes `POST /make`, `POST /apply`, `POST /rate` and `POST /similarity`, together with health and API documentation endpoints. The API uses GUID-addressed artifacts in `fingerprint_store/`. See the [OpenAPI specification](api/swagger/openapi.yaml) for the interface contract.

## 7. Relationship to MCP-Rust

Both implementations share the conceptual pipeline and explicit JSON fingerprint approach. The Rust implementation embeds its style resources, provides MCP tools and runs without the Python source tree or interpreter. Its configuration mechanisms, transports and some algorithms differ; full feature and measurement parity should not be assumed. See the [Rust architecture](MCP-Rust/ARCHITECTURE.md), [benchmark results](MCP-Rust/BENCHMARKS.md) and [implementation status](MCP-Rust/AGENTS.md).

The MCP server is meant to grow. New writing styles, language models and AI assistants can be added without programming, and new tools with a small change to the source code. [Extending the server](MCP-Rust/ARCHITECTURE.md#12-extending-the-server) explains how.

For detailed Python usage, tunables and examples, consult the [root README](README.md).