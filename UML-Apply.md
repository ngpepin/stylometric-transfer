
This document contains PlantUML Class, Activity, and Sequence diagrams for the apply pipeline.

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
  +max_tokens: int or "auto"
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

class ApplyPipeline {
  +load_fingerprint()
  +load_markdown()
  +detect_fiction()
  +normalize_rewrite_policy()
  +strip_humanization_baseline()
  +mask_quoted_passages()
  +mask_non_voice_blocks()
  +mask_inline_citations()
  +mask_inline_code()
  +mask_math()
  +mask_html()
  +mask_entities()
  +compute_measurements()
  +compute_humanization_metrics()
  +compute_humanization_aggregate()
  +apply_humanizer_variance()
  +filter_humanizer_rules()
  +build_apply_prompt()
  +chat_completions()
  +compute_style_compliance()
  +retry_threshold()
  +evaluate_pronoun_override()
  +apply_deterministic_pronoun_repairs()
  +build_pronoun_sentence_repair_prompt()
  +rewrite_with_retry()
  +rewrite_with_recovery_split()
  +enforce_heading_case_normalization_from_source()
  +restore_missing_sections()
  +restore_placeholders()
  +write_outputs()
}

class HumanizerGuidelines {
  +parse_humanizer_guidelines()
  +parse_humanizer_guidelines_llm()
  +normalize_humanizer_rules()
  +filter_humanizer_rules()
}

class StyleCompliance {
  +compute_style_compliance()
  +deltas: list
  +score: float
}

class Utils {
  +words()
  +split_sentences()
  +split_paragraphs()
  +histogram()
  +approx_rate_per_1000_words()
  +safe_mean()
  +safe_stdev()
}

class StyleFingerprint {
  +lexicon: object
  +targets: object
  +templates: object
  +controls: object
  +measurements: object
}

class Tunables {
  +humanizer_conflicts: object
  +humanizer_mandatory: object
  +humanizer_variance: object
  +humanization_metrics: object
  +humanization_baseline: object
  +humanization_controller: object
  +controls_normalization: object
  +fiction_detection: object
  +chunking: object
  +style_retry: object
  +section_restore: object
  +sanity_checks: object
  +postprocess_redundancy: object
  +perplexity_profiles: object
}

ApplyPipeline --> LLMConfig
ApplyPipeline --> StyleFingerprint
ApplyPipeline --> HumanizerGuidelines
ApplyPipeline --> StyleCompliance
ApplyPipeline --> Tunables
ApplyPipeline --> Utils
@enduml
```

<hr style="page-break-before: always;">

## Activity Diagram

<div align="center-vh">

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
:Load config.avoid.txt (optional);

:Read fingerprint JSON;
:Merge avoid list into lexicon.avoid_words;
:Normalize rewrite_policy clauses + filter priority_order tokens;
:Strip measurements.humanization_baseline and style_profile from the fingerprint payload; add short word_habits lists;
:Read input Markdown;
:Detect fiction vs non-fiction (can be forced by flags);
:Strip base64 images;
:Mask HTML, math, entities, inline code;
:If non-fiction, mask multi-word quoted passages;
:Mask blockquotes, references, footnotes, citations;
 :Ask the provider for the limits of the model ("auto" settings);
 :Compute chunk budget from prompt, answer, context and time limits;
 :Apply optional cap (variance-aware);
 :Choose chunk split strategy (word/sentence/paragraph; fallback to sentence/word if oversized);
 :Enforce minimum chunks when perturbations are enabled (optional);
 :If chunk-summary chaining enabled, carry forward rolling summary (~N words);
stop
```
```plantuml
start
:Compute input measurements (author-voice only; uses shared utils);
if (Metrics enabled?) then (yes)
  :Compute input humanization metrics;
endif

if (Humanizer guidelines enabled?) then (yes)
  :Load general-guidelines.md;
  :Parse humanizer rules via LLM;
  if (No rules returned?) then (yes)
    :Fallback to regex parser;
  endif
  :Filter rules by fingerprint + input style (the author's habits win);
  :Normalize avoid-word matching to US spelling (local spelling rules);
endif

:Build apply prompt;
:Call LLM to rewrite (retry with backoff on timeout/5xx);
:If output is repeatedly invalid, split chunk and retry recovery (else preserve chunk verbatim);
 :Apply per-chunk controller overlay to targets (optional);
:Apply bounded humanizer variance (optional; no effect in Python at present);
:Restore placeholders;
:Apply mandatory output normalizations (em dashes unless the author uses them, quotes, heading qualifiers, local spelling);
:If forced-person mode, evaluate pronoun override;
:Apply deterministic sentence-level pronoun repair when high confidence;
:If violations remain, request sentence-only LLM repair;
:Apply heading-case normalization policy (automatic/identical/by-level);
stop
```
```plantuml
start
:If preserve_proper_name_case=true, keep source proper-name casing in deterministic heading transforms;
:Compute style compliance (against the author profile when present);
:List possible changes of meaning, sentence by sentence;

if (Below calibrated threshold, with something to correct?) then (yes)
  :Build delta feedback with listed sentences and whole-number goals;
  :Retry rewrite (max N);
  :Keep the attempt with the fewest possible changes of meaning, then the best score;
  :Restore placeholders;
endif

if (Banned words in the result?) then (yes)
  :Send these sentences back once; keep only harmless corrections;
endif
:Restore kept passages;
:Restore missing sections (fuzzy heading match);
:Report habits of the draft that were removed;
if (Metrics enabled?) then (yes)
  :Compute output humanization metrics;
  :Compute aggregate score (weighted);
endif
:Write rewritten Markdown;
:Write deviations report with LLM provenance;
stop
@enduml
```
</div>

<hr style="page-break-before: always;">

## Sequence Diagram

```plantuml
@startuml
actor User
participant "apply_fingerprint.py" as AF
participant "Filesystem" as FS
participant "LLM API" as LLM

User -> AF : run -f fingerprint.json -i input.md -o output.md
AF -> FS : read config.llm.json + config.llm.private.json
AF -> FS : read prompts.json
AF -> FS : read config.tunables.json (optional)
AF -> FS : read config.avoid.txt (optional)
AF -> FS : read fingerprint.json
AF -> AF : merge avoid list into lexicon
AF -> AF : strip humanization_baseline and style_profile from fingerprint payload; add word_habits
AF -> FS : read input.md
AF -> AF : detect fiction vs non-fiction
AF -> AF : mask non-voice blocks & placeholders
AF -> LLM : ask for context and output limits ("auto" settings)
AF -> AF : compute chunk budget from the limits (whole document if it fits)
AF -> AF : compute input measurements
note right of AF : Measurements use shared utils\n(words/splits/histograms)
AF -> AF : compute input humanization metrics (optional)
AF -> FS : read general-guidelines.md (optional)
AF -> LLM : parse humanizer guidelines (optional; retry on transient errors)
LLM --> AF : rules JSON
AF -> AF : fallback regex parse if needed
AF -> AF : filter humanizer rules
AF -> AF : normalize avoid-word matching to US spelling
AF -> LLM : rewrite request (fingerprint + measurements + rules; retry on transient errors)
LLM --> AF : JSON with final_markdown
AF -> AF : recovery split if output invalid after retries (optional)
AF -> AF : apply controller overlay feedback on retry (optional)
AF -> AF : apply humanizer variance (optional)
AF -> AF : restore placeholders
AF -> AF : forced-person deterministic sentence repair (optional)
AF -> LLM : sentence-only pronoun repair (optional)
LLM --> AF : sentence replacements JSON
AF -> AF : compute style compliance and calibrated threshold
AF -> AF : list possible changes of meaning
AF -> LLM : retry with deltas (optional)
LLM --> AF : revised JSON
AF -> LLM : sentences with banned words (optional)
LLM --> AF : corrected sentences JSON
AF -> AF : restore kept passages and missing sections (fuzzy match)
AF -> AF : compute output humanization metrics + aggregate (optional)
AF -> FS : write output.md and deviations.json
AF --> User : done
@enduml
```
