# Proposals: more and better-used style metrics

Status, December 31, 2026: proposals 1 to 4 are built in both versions, see [What was built](#what-was-built). 5 to 10 are open. Of the [second round](#second-round-proposals-11-to-21), 11 to 14 and 17 to 19 are built as well, see [What was built in the second round](#what-was-built-in-the-second-round); 15, 16, 20 and 21 are open. The sections before the proposals describe the tools as they were.

These tools are for your own writing, or writing you have permission to model. Do not use them to imitate living authors. See [Ethics and Intended Use](../README.md#ethics-and-intended-use).

## Summary

The tool measures far more than it uses well. The strongest known authorship signal, how often an author uses common words, is measured but left out of the score that decides whether to retry a rewrite. Better scoring should come before new metrics, because every new metric would pass through the same score.

## What was tested

Seven public-domain novels by seven authors (Austen, Carroll, Dickens, Doyle, Melville, Shelley, Twain). Profiles came from the first 60% of each book, and test passages from the rest. The question: does the right author's profile score highest? Chance is 14%.

| Scoring method | 250 words | 500 words | 1,000 words | 2,000 words |
| --- | --- | --- | --- | --- |
| Current compliance score | 52% | 62% | 76% | 87% |
| The same measurements, scaled by natural variation | 66% | 80% | 84% | 94% |
| The tool's own 64 function words (Cosine Delta) | 73% | 82% | 87% | 92% |
| 250 most frequent words, names masked (Cosine Delta) | 82% | 88% | 94% | 95% |
| Scaled measurements and 250 words together | 86% | 93% | 98% | 98% |

Limits of this test: 107 to 140 passages per length, one book per author, and old fiction only. Each author's test passages share a book, and so a topic, with the profile, which makes every method look better than it would across different works. It measures recognition of an author, not the quality of a rewrite.

## What was wrong before proposals 1 to 4

1. **The score hardly separates authors.** At 500 words an author's own unseen text averages 0.61 and other authors' text 0.54.
2. **The retry threshold rarely triggers.** At Python's 0.50, 69% of passages by the *wrong* author pass at 500 words, and 97% at 1,500. At Rust's 0.55 it is 40% and 83%.
3. **The match probability is not a probability.** For 1,500 words, Python reports 71% on average for a different author. Rust, centered at 0.75, reports 47% for the right one.
4. **Function words are left out** of the compliance score. They appear only in the separate humanization report and in fingerprint-to-fingerprint similarity.
5. **Some differences are invisible.** `relative_diff` divides by at least 1.0, but contraction and repetition rates are fractions far below 1. Against an author who never uses contractions, a text that contracts 3% of its words still scores 0.97 on that measure, and nothing is flagged for the retry.
6. **The author's targets and weights are ignored.** The model writes target ranges and `validators.scoring_weights`; the scorer reads neither. It looks for `validators.weights`, which models rarely write.
7. **Two groups carry no signal.** Repetition rates and transition positions separate authors no better than chance (AUC 0.52 and 0.49 to 0.54), yet count as much as punctuation (0.75 to 0.84).
8. **One rule overrides the author.** `humanizer_mandatory.avoid_em_dashes` removes long dashes even for an author who uses 12 per 1,000 words, as the starter fingerprint does.
9. **The rewriting model never sees the author's sentences.** It gets the profile, not sample passages.

## Proposals, in recommended order

Each keeps the fingerprint as readable, editable JSON, needs no fine-tuning, and adds no required dependency.

| # | Proposal | What changes | Evidence |
| --- | --- | --- | --- |
| 1 | Scale by natural variation | Store each metric's average and spread across segments of the corpus. Judge a rewrite by how unusual it is *for this author*. Fixes points 1, 5 and 7 | Own test: 62% to 80% at 500 words |
| 2 | Frequent-word profile | About 250 common words, names masked, stored as "over", "typical" or "under" use against a bundled reference table | Own test: 88% at 500 words; [Evert 2016], [Pronin 2026] |
| 3 | Calibrated scores | Score held-out author text (ceiling) and other authors' text (floor). Derive the threshold and probability from them, the same way in both versions | Points 2 and 3; [Sawant 2026] |
| 4 | The author's habits win | Skip a humanizer rule, long dashes included, when the author measurably does the opposite. Use the target ranges and weights | Points 6 and 8 |
| 5 | Reliability grades | Mark each metric with the word count it needs. Never enforce one on a chunk that is too short | [Camps 2020]; a marker used once per 1,000 words needs roughly 30,000 words for a rate within 30% |
| 6 | Sample passages and contrasts | Store 5 to 8 short passages on *varied* topics, plus notes such as "uses *upon* where most writers use *on*". Add a check against copying | Examples raised attribution from 29% to 60%; same-topic ones lowered it [Wang 2025]. Evidence on contrasts is mixed |
| 7 | Targeted repair | Send back only the sentences that drive the score away, not the whole chunk. Optionally make several versions and keep the best that preserves meaning | Indirect: light edits leave a smaller machine trace than full generation [Shan 2026] |
| 8 | New metrics | Punctuation *sequences*, function-word pairs with content words masked, and habits typical of language models (trailing "-ing" clauses, nominalizations) compared with the author's own rate | [Darmon 2020]: 66% against 54% for punctuation rates; [Nini 2026]; [Reinhart 2025] |
| 9 | Several registers | Keep separate sub-profiles, for example for reports and letters, instead of one average | One profile suited only 21% of authors best [Yadav 2026]; needs about 10 to 20 documents |
| 10 | Built-in evaluation | Report three figures: distance from the source style, closeness to the author, and meaning kept. Hold some metrics back from the model so that it cannot tune to them | Standard practice in this field, for example [Horvitz 2024] |

### What was built

Proposals 1 to 4, as described in [the README](../README.md#the-author-profile). Points 1 to 6 and 8 above are resolved for fingerprints with an author profile; repetition rates and transition positions (point 7) are no longer scored. Point 9 is open.

Tested on unseen text by nine authors, with a reference that left out the author under test:

| | 250 words | 500 words | 1,000 words | 2,000 words |
| --- | --- | --- | --- | --- |
| Author's own text above the threshold | 91% | 93% | 98% | 99% |
| Other writers' text above it | 22% | 15% | 10% | 7% |
| Match probability, author's own text | 0.85 | 0.88 | 0.93 | 0.96 |
| Match probability, other writers' text | 0.26 | 0.20 | 0.14 | 0.09 |

Of the word habits listed for an author, 96% also held in their unseen text. The limits are the same as for the first test, and two more were found: with only 2,000 words of corpus, 23% to 27% of the author's own passages fall below the threshold, and a reference of old fiction separates present-day authors of similar non-fiction poorly.

### Suggested first package

Proposals 1 to 4. They fix the score that everything else depends on, make no extra model calls, and need little new text in the prompt. Proposal 10 should follow, so that 6 to 9 can be judged by measurement.

### Points to decide

The first two are settled: older fingerprints keep the original scoring until refreshed, and the bundled reference can be replaced with your own.

- **Existing fingerprints.** Proposals 1 to 3 need new fields. Older fingerprints could keep the current scoring until rebuilt from their corpus.
- **Reference table.** Proposals 2 and 3 need text by other authors. Public-domain novels are free to bundle but suit modern non-fiction poorly, and the choice of reference matters.
- **Privacy.** Proposal 6 puts passages of the author's text into the fingerprint. It should be optional.

### Not recommended now

Trained style embeddings as the core model (not readable), full grammatical parsing (heavy, and weaker than embeddings in one comparison), word-adjacency networks (need about 100,000 words) and steering a model's word probabilities (fragile).

## Second round: proposals 11 to 21

Added on December 31, 2026, after proposals 1 to 4 were built. The weak spots and tests below describe the tools before any of them was built. The search covered four areas: measuring style, rewriting with language models, checking meaning, and learning from a user's edits.

### Weak spots found in the code at that time

1. **The score rewards changes of meaning.** 85 of the 229 scored words carry meaning ("not", "may", "must", "all", "often"), and six scored values measure certainty. The attempt with the best style score is kept. So if the author writes "may" less often than the draft does, an attempt that drops "may" scores higher.
2. **Nothing checks facts.** Placeholders, sections and lengths are checked. Numbers, names, negations and certainty are not.
3. **A retry does not see its own attempt.** It is told to "revise the current response", but receives the original text and the feedback only.
4. **Banned words are never looked for.** `config.avoid.txt` and `lexicon.avoid_words` are instructions to the model. The finished text is not searched.

### What was tested

All tests are small and use no model. They show whether an idea can work here, not how much it improves a rewrite.

**Leaving meaning out of the score.** Same nine authors as before; the figures are average AUC, the chance that an author's own passage scores above another writer's (0.5 is guessing):

| | 250 words | 500 words | 1,000 words |
| --- | --- | --- | --- |
| Current score | 0.936 | 0.968 | 0.988 |
| Without the 85 words and six values | 0.936 | 0.964 | 0.986 |
| Grammar skeleton alone (proposal 16) | 0.969 | 0.983 | 0.986 |
| Current score and skeleton together | 0.983 | 0.991 | 0.997 |

Leaving meaning out costs almost nothing. For two authors of similar modern non-fiction it even helped slightly (0.848 to 0.898 at 250 words). The skeleton helped overall, but not for those two (0.850). The combined row is slightly optimistic, because the two scores were scaled on the test passages.

**Checking facts without a model.** Source and rewrite were aligned sentence by sentence and compared, in 34 earlier rewrites (72,000 words of source text, one model family). Then errors were planted in the rewrites:

| Kind of change | Flags per 1,000 words in real rewrites | Planted errors caught |
| --- | --- | --- |
| Number | 0.40 | 100% (84) |
| Name | 2.69 | 100% (192) |
| Negation | 2.03 | 98% (198) |
| Certainty | 1.27 | 90% (186) |
| Quantity, such as "some" to "all" | 0.55 | 90% (192) |
| Sentence dropped | 0.12 | 70% (204) |
| Sentence added | 0.21 | 79% (204) |

Most flags in the samples read were harmless rewordings, for example "nothing more than" for "only", or a name in place of "he". The check is therefore good for pointing a reader or a second model to a sentence, and not good enough to reject a rewrite by itself. The planted errors were simple ones, so real errors will be caught less often.

**What rewrites still miss.** In 31 of these rewrites, measured with the new author profile, punctuation moved 44% of the way from the draft to the author, common words 16%, and contractions not at all. Those rewrites were made before the profile existed, so this is a starting point for comparison and not a verdict on the current version.

### Proposals, in recommended order

| # | Proposal | What changes | Evidence |
| --- | --- | --- | --- |
| 11 | Keep meaning out of the style score | Leave the 85 words and six values out when scoring a rewrite. Keep them in the fingerprint for reading | Own test above |
| 12 | Check facts after every rewrite | Compare numbers, names, negation, certainty, quantities, and dropped or added sentences. List the differences in the deviations report, including those the model did not declare. Prefer the attempt with fewer unexplained changes, then the better style | Own test above. Rules find what similarity scores miss: with every hedge removed, a common overlap score stayed at 0.994 [Nnamdi 2026] |
| 13 | Name certainty in the main instruction | Add a rule to keep each statement's certainty, frequency and scope. Today only some retry hints say so | Changed certainty fell from 64% to 42% of news rewrites when the prompt named it, with other rules added on the way [Belem 2026] |
| 14 | Search the result for banned words | Report every hit, and send only that sentence back | Weak spot 4 |
| 15 | Show the retry its own attempt | Send the attempt with its weakest sentences marked and accept changes only there. This gives proposal 7 its method. One repair, then a fresh draft | An outside check, with earlier attempts in view, about doubled exact hits on four measured features [Controllable 2024]; the effect of seeing the attempt was not isolated. **Not yet tested here** |
| 16 | Grammar skeleton | Replace content words by `*` and compare the author's word sequences with other writers'. Readable, needs no tagger, and gives a value per sentence, which could select the sentences for 15. Use it for evaluation first, not as feedback | Own test above; better than a standard method on all 12 collections [Nini 2026]. Replaces the "word pairs" part of proposal 8 |
| 17 | Report what was taken out | Compare rewrite and draft: lost contractions, lost first person, wider vocabulary, and passages that have become too alike | Three models all moved 13 markers the same way; asking them to keep the voice reduced this by only 32% [van Nuenen 2026] |
| 18 | Whole numbers instead of rates | "3 to 7 semicolons in this passage, you have none", for the five to eight largest differences only | Models follow bare numeric features poorly and tend to exaggerate them [Personalization 2025]. The conversion to counts is an inference |
| 19 | Leave alone what already fits | Pass paragraphs that already score like the author through unchanged, or ask for spelling and grammar only | Follows from 17; saves calls as well |
| 20 | Learn from your edits | Keep a readable list of rules drawn from your corrections, each with its evidence and an off switch. Never add AI-assisted text to the corpus unmarked | Evidence is mixed: people rated edited AI drafts as "like me" although they measured closer to the AI, and the two judgements barely agreed (r = 0.24) [Baumler 2026] |
| 21 | Age of the corpus | Record dates, give recent texts more weight, and warn when a corpus is old | Recognition in online reviews fell from 0.90 to 0.69 (F1) after 9 to 10 years [Drift 2026]. Published novelists change more slowly |

**Suggested first: 11 to 14**, because they protect meaning, which matters most, and are small. They are now built, together with 17 to 19. 15 should follow with a proper comparison of rewrites, which needs proposal 10.

### What was built in the second round

Proposals 11 to 14 and 17 to 19, in both versions. [The README](../README.md#checks-after-a-rewrite) describes how they work and gives the test results.

| # | Result |
| --- | --- |
| 11 | As proposed. At 500 words 93% of an author's own passages and 15% of other writers' reach the threshold, as before; at 2,000 words 96% instead of 99% of the author's own do |
| 12 | Fewer false alarms than in the first test (2.3 instead of 7.3 per 1,000 words), but also fewer planted errors found: certainty 70% instead of 90%, negation 80% instead of 98%. More dropped and added sentences are found (95% and 91%). The check only reports, and decides between attempts |
| 13 | A binding rule in the main instruction. Its effect was not measured separately |
| 14 | One request per chunk for the sentences concerned. What remains is reported |
| 17 | Contractions, first person, questions, variety of words and of sentence lengths. "Passages that have become too alike" is not included |
| 18 | At most six counts per passage, only where the count is outside the author's normal range. Its effect was not measured separately |
| 19 | The bar: at least 500 words, a score typical of the author, a match probability of 0.97 at the lower end of its interval, no value far off, and a corpus of about 5,000 words. 31% of an author's own passages passed, 0.3% by other novelists, 1.2% between two similar present-day authors, none by a language model |

### What changes for the open proposals

- **5 (reliability grades)** can wait: the cap and the spread already limit unreliable values.
- **6 (sample passages)** is now both better supported and riskier. Writing from a style description without samples lost all 27 comparisons in one study [Explicit 2026], but samples made the rhythm flatter than a plain instruction in all nine models of another (abstract only) [Burstiness 2026]. Test it before building it.
- **7 (targeted repair)** is covered in more detail by 15, and **8 (new metrics)** partly by 16.
- **10 (built-in evaluation)** becomes more important, because no study was found that measures errors of meaning when long documents are rewritten in an author's style.

### Considered and left out

Parsing the structure of an argument (helps only from 600 to 1,000 words), detecting figurative language (needs a neural model), long lists of banned phrases, one pass per style dimension, and more than two rounds of revision. No evidence was found that the *order* of sentence lengths helps for texts below 1,000 words.

## Sources

The figures above come from a literature search made for this document, not from a full review of each paper. Many of these are recent preprints.

- [Baumler 2026] Study of 81 people editing AI drafts, ACL 2026. <https://aclanthology.org/2026.acl-long.2030.pdf>
- [Belem 2026] Study of certainty in rewritten scientific and medical text. <https://arxiv.org/abs/2606.07951>
- [Burstiness 2026] Study of sentence rhythm in nine models (abstract read only). <https://neurips.cc/virtual/2026/loc/sydney/164820>
- [Camps 2020] Stylometry for Noisy Medieval Data. <https://arxiv.org/abs/2012.03845>
- [Controllable 2024] Fine-grained Controllable Text Generation through In-context Learning with Feedback. <https://arxiv.org/abs/2406.11338>
- [Darmon 2020] Pull out all the stops: Textual analysis via punctuation sequences. <https://arxiv.org/abs/1901.00519>
- [Drift 2026] Kiefer et al., same-author recognition in reviews over ten years. <https://arxiv.org/abs/2608.17979>
- [Evert 2016] Outliers or Key Profiles? <https://dh2016.adho.org/abstracts/253>
- [Explicit 2026] Explicit style extraction. <https://arxiv.org/abs/2611.27211>
- [Horvitz 2024] TinyStyler. <https://arxiv.org/abs/2406.15586>
- [Nini 2026] Grammar as a Behavioral Biometric. <https://arxiv.org/abs/2403.08462>
- [Nnamdi 2026] Study of certainty in clinical, legal and scientific output, AACL 2026. <https://aclanthology.org/2026.aacl-long.223/>
- [Personalization 2025] Improving RAG for Personalization with Author Features and Contrastive Examples. <https://arxiv.org/abs/2504.08745>
- [Pronin 2026] Rank-Turbulence Delta. <https://arxiv.org/abs/2604.19499>
- [Reinhart 2025] Do LLMs write like humans? <https://arxiv.org/abs/2410.16107>
- [Sawant 2026] Theory-Grounded Evaluation Exposes the Authorship Gap in LLM Personalization. <https://arxiv.org/abs/2604.26460>
- [Shan 2026] AI Writers Have a Consistent Stylometric Footprint, but AI Editors Do Not. <https://arxiv.org/abs/2608.27855>
- [van Nuenen 2026] Voice Under Revision. <https://arxiv.org/abs/2604.22142>
- [Wang 2025] Catch Me If You Can? Not Yet. <https://arxiv.org/abs/2509.14543>
- [Yadav 2026] Consistent yet Contextual. <https://arxiv.org/abs/2611.07111>
