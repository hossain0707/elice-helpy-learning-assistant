# Final compact-context diagnostic

Decision: do not adopt compact RAG. Close the RAG enhancement investigation and retain Variant A. No further retrieval or prompt optimization follows this development test.

All 12 new runs completed using 33 of 72 allowed calls. Same epoch-2 checkpoint, tokenizer, BM 25 corpus/ranking, Variant A action interface and orchestration, greedy decoding,512 token generation cap and six-call budget. Existing A/B runs were reused, not repeated. This is a development diagnostic on known questions, not an independent test.

| Metric | Saved A | Saved expanded BM 25 B | Compact BM 25 D |
|---|---:|---:|---:|
| Correct final answers /12 | 4 | 2 | 4 |
| Explanation quality /5 | 1.750 | 1.417 | 1.583 |
| Evidence utilization /2 | 0.250 | 0.417 | 0.417 |
| Invalid JSON / operational failures | 4 | 6 | 2 |
| Supported explicit citations | 1 | 0 | 1 |
| Model calls | 33 | 32 | 33 |
| Mean total latency seconds | 15.646 | 16.052 | 11.216 |
| P 95 total latency seconds | 23.886 | 23.898 | 20.979 |
| Mean generation seconds | 15.595 | 15.994 | 11.156 |
| Mean retrieval seconds | 0.001 | 0.011 | 0.015 |
| Total input tokens | 11508 | 33210 | 18310 |
| Largest input context | 719 | 1966 | 1487 |
| Maximum observation tokens | 314 | 1600 | 499 |
| Peak GPU allocation GiB | 3.339 | 3.533 | 3.458 |
| Peak GPU reservation GiB | 4.172 | 4.172 | 4.172 |

A generated-token total: 4787; loop termination counts: {'repeat_guard': 4, 'execution_failure': 4, 'abstain': 2, 'final': 2}.

B generated-token total: 5072; loop termination counts: {'repeat_guard': 4, 'execution_failure': 6, 'final': 1, 'abstain': 1}.

D generated-token total: 3551; loop termination counts: {'repeat_guard': 3, 'clarify': 3, 'execution_failure': 2, 'abstain': 2, 'final': 2}.

Compact observations averaged 458.27 tokens, maximum 499. Eleven actual searches occurred across ten questions because G01 used two different searches. Cumulative prompt/history can exceed the per-observation cap; largest input 1487 tokens. Generation stop-token IDs were not saved, so the report distinguishes the observed application termination from inferred length-ceiling events rather than inventing EOS reasons.

## Acceptance criteria

The frozen protocol required >=5/12 correct, explanation>=1.75/5, evidence use>=.5/2, <=3 operational failures, <=4 unsupported-claim answers, zero false availability refusals, <=1 paired correctness regression against A and zero budget violations. All criteria were fixed before generation.

- correct_min: FAIL
- explanation_min: FAIL
- evidence_use_min: FAIL
- operational_max: PASS
- unsupported_max: PASS
- false_abstention_max: FAIL
- paired_regressions_max: PASS
- budgets: PASS

Correctness, explanation, evidence-use and false-abstention requirements failed. Reduced operational failure is insufficient for adoption. No net final correctness gain over A was observed.

## Paired outcomes and evidence review

| Question | Saved A | Saved B | Compact D | Finding |
|---|---|---|---|---|
| G01 | Correct | Correct | Correct | Correct median 8 and valid C0066 citation; no requested calculator and no explicit averaging calculation. Two distinct searches plus repeat guard. |
| G02 | Incorrect | Incorrect | Incorrect | Exact mean correctly unavailable but the missing-versus-zero issue remains unexplained; repeated learner-awareness fallacy. |
| G03 | Incorrect | Incorrect | Incorrect | Action JSON still reaches 512 tokens after irrelevant retrieval. |
| G04 | Incorrect | Incorrect | Incorrect | Refuses on irrelevant mathematical snippets; original BM 25 ranking misses shallow-copy information. |
| G05 | Correct | Incorrect | Incorrect | Provides index definition but omits enumerate loop. Relevant C15 was removed by packing. Citation names a retrieved file, but that snippet does not establish the asserted index rule. |
| G06 | Incorrect | Incorrect | Incorrect | Same initial action 512 token failure before any retrieval. |
| G07 | Correct | Incorrect | Correct | Core N/N-1 distinction is correct, but falsely claims variance() automatically switches population/sample behavior. Retain core-answer credit consistent with baseline A/G07 and penalize explanation. |
| G08 | Correct | Correct | Correct | Correct non-independence conclusion with E101 support; Yes opening remains awkward and there is no explicit citation. |
| G09 | Incorrect | Incorrect | Incorrect | Same bare lack-of-evidence statement as all saved baselines; no confounding explanation. |
| G10 | Incorrect | Incorrect | Incorrect | Wrong scaling advice persists. Relevant E99 was omitted by extraction. It does not contradict a currently shown E99 but still makes an unsupported factual claim. |
| G11 | Incorrect | Incorrect | Incorrect | Same premature refusal without search despite Fraction content in expanded corpus. |
| G12 | Incorrect | Incorrect | Correct | Core replacement distinction is correct; unqualified unique-elements wording omits repeated-value caveat for duplicate population entries. Core-answer credit with explanation penalty; source evidence is incomplete. |

Core-answer scoring follows the saved convention that final-answer correctness and explanation defects are separate. D/G07 receives core denominator credit but makes an incorrect claim about variance() switching its estimator. D/G12 receives core replacement credit but omits duplicate-population-value qualifications. Rejecting either complete response under stricter wording would lower D; rejecting both gives 2/12. Saved A likewise contains explanation defects in G07/G08, so this sensitivity must not be used to imply a new stricter standard applied only to D. Adoption fails under either interpretation.

D had four answers with unsupported or overgeneralized statements (G02,G07,G10,G12), one clear contradiction of a shown source on G07, and one false availability refusal on G11. G04 also refused but its retrieved passages were irrelevant and the corpus contains only partial shallow-copy support, so it is documented as premature without crediting a definite full-answer availability failure. D's G05 source file citation resolves to a shown file but does not support the asserted index rule. D/G01 has a valid C0066 citation. Unsupported student-awareness speculation also occurred in saved B/C G02; supplementing the earlier narrower unsupported-claim tally gives B 2 and C3 rather than 1 and 2. Original result files are preserved. This correction does not affect any adoption decision.

## What the compact method tested

The same BM 25 note selection supplied complete API/section units to a deterministic word-overlap/token-cost packer. No generative compressor was used. Selected text is verbatim; formulas, examples and qualifications within a unit are retained. Long source URLs and other metadata are represented through stable IDs and retained in the full corpus. Units are omitted whole if they cannot fit 500 tokens. This changes evidence selection and presentation as well as length, so it does not isolate a pure context-length effect.

CPU extraction checks used saved B queries before the diagnostic. Source-preservation checks also cover all actually shown compact passages. Source chunk boundaries can already split qualifications across notes. On G05 the compact selection dropped C15 with the enumerate example. On G10 it dropped E99 with the training-only preprocessing rule. On G07 a leading population-variance fragment can be misread as describing variance(). These are practical losses of useful context and source relationships despite avoiding arbitrary character/token truncation.

## Generation-limit investigation

The 15 earlier failures consisted of 9 answer and 6 action generations. Every failed generation reached 512 tokens and ended with an unterminated JSON string. Compact D had two failures, both action generations (G03 and G06), again at 512 tokens. G06 fails before retrieval in every condition. Context reduction therefore does not explain or repair that failure. Conversely, all compact final-answer generations parsed successfully. This supports a bounded evidence-presentation effect on formatting/termination, but cannot establish that the fixed cap alone is the cause of incorrect planning or endless strings.

If studied later, a separate diagnostic could compare 512 versus a higher fixed cap on a few preserved failure prompts, holding retrieval, weights and decoding constant, and score both complete JSON and answer semantics. Longer generation may simply extend repetition. That proposal is not executed here; the RAG investigation closes now as requested.

## Resource and experimental limits

Actual compact generation time summed 133.87 seconds, mean 11.156 seconds per query; total response mean 11.216 seconds, P 9520.979 seconds. CPU process time 134.60 seconds, process-lifetime peak RSS 4.529 GiB, GPU peak allocated 3.458 GiB and reserved 4.172 GiB. CPU time/RSS include the shared process and retained embedding model. Saved baselines were run earlier, with a separate duplicate download process present for part of that experiment; absolute latency differences are descriptive rather than a clean simultaneous benchmark. No peak resources from the full physical GPU or host are assumed.

This is single AI-assisted semantic review on reused development questions. No independent human adjudication or population-level reliability claim is made. No fine-tuning, final-submission modification, model replacement, publication or automatic chatbot integration occurred. All failed approaches and the exact checkpoint backup remain supplementary artifacts.
