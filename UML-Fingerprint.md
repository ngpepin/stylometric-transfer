

This document contains PlantUML Class, Activity, and Sequence diagrams for the fingerprinting pipeline.

The diagrams are conceptual: some method names describe a step instead of naming a function.

## Class Diagram

```plantuml
@startuml
skinparam style strictuml
skinparam classAttributeIconSize 0

class LLMConfig {
  +provider: string
  +claude_command: string
  +api_key: string
  +base_url: string
  +model: string
  +max_tokens: int
  +max_prompt_tokens: int or "auto"
  +temperature: float
  +timeout_seconds: int
  +max_retries: int
  +backoff_base_seconds: float
  +backoff_max_seconds: float
  +think: bool
  +reasoning_effort: string
  +extra_headers: object
}

class FingerprintPipeline {
  +extract_archive()
  +iter_corpus_texts()
  +normalize_text()
  +filter_author_voice_text()
  +detect_fiction()
  +strip_quoted_passages()
  +compute_measurements()
  +compute_humanization_baseline()
  +add_style_profile()
  +refresh_style_profile()
  +prefilter_proper_name_phrases()
  +pick_representative_excerpts()
  +build_fingerprint_prompt()
  +build_merge_prompt()
  +derive_new_measurements()
  +chat_completions()
  +repair_json_with_llm()
  +normalize_rewrite_policy()
  +write_fingerprint()
}

class PhraseValidator {
  +validate_common_phrases()
}

class Utils {
  +words()
  +split_sentences()
  +split_paragraphs()
  +histogram()
  +approx_rate_per_1000_words()
  +clamp01()
  +safe_mean()
  +safe_stdev()
}

class LexiconHints {
  +lexicon_hints: dict
  +avoid_list: list
  +entity_blacklist: list
  +merge_avoid_list_into_hints()
}

class PromptTemplates {
  +fingerprint.system: string
  +fingerprint.user: json
  +validate_phrases: json
  +merge: json
}

class StyleFingerprint {
  +schema_version: string
  +profile_id: string
  +metadata: object
  +measurements: object
  +targets: object
  +lexicon: object
  +templates: object
  +controls: object
  +validators: object
  +derived_instructions: object
}

FingerprintPipeline --> LLMConfig
FingerprintPipeline --> PromptTemplates
FingerprintPipeline --> PhraseValidator
FingerprintPipeline --> LexiconHints
FingerprintPipeline --> StyleFingerprint
FingerprintPipeline --> Utils
@enduml
```

<hr style="page-break-before: always;">

## Activity Diagram
<div align="center">

```plantuml
@startuml
start
:Load config.llm.json, overridden by config.llm.private.json;
if (Required LLM settings filled in?) then (yes)
else (no)
  :Say what to fill in, exit code 2;
  stop
endif
:Load prompts.json;
:Load config.tunables.json (optional);
:Load lexicon_hints.json (optional);
:Load config.avoid.txt (optional);
:Load config.entity_blacklist.txt (optional);
:Merge avoid list into lexicon hints;

:Extract corpus archive;
:Read corpus files;
:Normalize OCR artifacts;
:Detect fiction vs non-fiction (can be forced by flags);
:Filter non-author voice text;
:If non-fiction, drop multi-word quoted passages;
:Compute measurements (rhetoric moves, cadence, discourse markers, repetition; uses shared utils);
:Compute humanization baseline (rolling windows; embedded for auditability; stripped from LLM prompts during apply);
stop
```
```plantuml
start
if (Phrase validation enabled?) then (yes)
  :Prefilter proper-name phrases;
  :Apply entity blacklist + date-pattern filters;
  :Validate common phrases via LLM;
  :Drop OCR/citation noise;
endif

:Select representative excerpts;
:Build fingerprint prompt;

if (Prompt too large?) then (yes)
  :Chunk excerpts;
  :Synthesize partial fingerprints;
  :Merge partial fingerprints via LLM merge prompt;
else (no)
  :Synthesize fingerprint JSON;
endif

:Retry LLM call with backoff on timeout/5xx (up to max_retries);

:Ensure required metadata fields;
:Embed tunables snapshot (optional);
:Embed measurements verbatim;
stop
```
```plantuml
start
:Embed humanization baseline under measurements.humanization_baseline;
:Add the author profile under measurements.style_profile (never sent to the LLM);
:Widen target ranges that exclude the author's own average;
:Include targets for rhetoric/cadence/epistemic/syntax/repetition;
:Normalize rewrite_policy clauses + filter priority_order tokens;
:Normalize lexicon spelling to US baseline (except literal hard avoids);
:Write style_fingerprint.json;
stop
@enduml
```
</div>

<hr style="page-break-before: always;">

## Sequence Diagram

```plantuml
@startuml
actor User
participant "fingerprint_style.py" as FS
participant "Filesystem" as FSYS
participant "LLM API" as LLM

User -> FS : run -a corpus.zip -o fingerprint.json
FS -> FSYS : read config.llm.json + config.llm.private.json
FS -> FSYS : read prompts.json
FS -> FSYS : read config.tunables.json (optional)
FS -> FSYS : read lexicon_hints.json (optional)
FS -> FSYS : read config.avoid.txt (optional)
FS -> FSYS : read config.entity_blacklist.txt (optional)
FS -> FSYS : extract archive & read files
FS -> FS : detect fiction vs non-fiction
FS -> FS : normalize/filter text
FS -> FS : compute measurements
note right of FS : Measurements use shared utils\n(words/splits/histograms)
FS -> FS : compute humanization baseline
FS -> FS : prefilter proper-name phrases
FS -> LLM : validate common phrases (optional)
LLM --> FS : validation decisions
FS -> FS : pick excerpts
FS -> LLM : synthesize fingerprint JSON (retry on transient errors)
LLM --> FS : fingerprint JSON (maybe repaired)
FS -> FS : normalize lexicon spelling to US baseline (except literal hard avoids)
FS -> FSYS : read config.style_metrics.json and config.style_reference.json
FS -> FS : add author profile, reconcile targets
note right of FS : --refresh-profile runs only the corpus reading\nand this step, without any LLM call
FS -> FSYS : write style_fingerprint.json
FS --> User : done
@enduml
```
