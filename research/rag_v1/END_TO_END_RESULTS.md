# End-to-end retrieval comparison

Recorded36runs on the reconnected Elice RunBox, using the exact selected epoch-2 adapter, same tokenizer, same Variant A loop/greedy decoding and tools. All six adapter files matched the Windows backup before execution. No training was performed.

## Conditions and interpretation

A uses the original eight authored notes and original lexical search. B uses the fixed expanded187passage corpus with BM25. C uses the identical expanded corpus with MiniLM cosine/BM25 RRF. B/C isolates algorithm choice; A/B changes both corpus and search algorithm. The original frozen protocol and its pre-execution supplement retain this limitation.

The twelve fresh questions and references were frozen before inference. Order rotates ABC/BCA/CAB. Passage and answer scoring is single AI-assisted review, not independent human adjudication. The review JSON binds each judgment to the actual response SHA-256; raw generations are also hash-checked.

| Metric | A original | B BM25 | C hybrid |
|---|---:|---:|---:|
| Final answer correctness | 4 | 2 | 1 |
| Explanation quality /5 | 1.750 | 1.417 | 1.250 |
| Queries with actual KB search /12 | 10 | 10 | 10 |
| Relevant retrieved passages | 3 | 12 | 11 |
| Total retrieved passages | 18 | 30 | 30 |
| Direct-answer passages | 1 | 6 | 7 |
| Evidence use /2 | 0.250 | 0.417 | 0.333 |
| Explicit citations | 2 | 1 | 1 |
| Valid supported citations | 1 | 0 | 0 |
| Answers with unsupported claims | 4 | 1 | 2 |
| Operational failures | 4 | 6 | 5 |
| Premature abstentions | 1 | 1 | 2 |
| False abstentions with available corpus | 0 | 1 | 2 |
| Essential mathematical tasks correct /4 | 3 | 2 | 1 |
| Model calls | 33 | 32 | 31 |
| Mean total latency seconds | 15.646 | 16.052 | 14.550 |
| P95 total latency seconds | 23.886 | 23.898 | 23.907 |
| Mean retrieval seconds /query | 0.001 | 0.011 | 0.097 |
| Mean generation seconds /query | 15.595 | 15.994 | 14.404 |
| Mean maximum input tokens /query | 428.750 | 1405.917 | 1552.667 |
| Maximum input tokens | 719 | 1966 | 2004 |
| Total input tokens | 11508 | 33210 | 35093 |
| Maximum retrieval observation tokens | 314 | 1600 | 1758 |
| Mean CPU process seconds /query | 15.111 | 16.037 | 15.213 |
| Peak GPU allocated GiB | 3.339 | 3.533 | 3.539 |
| Peak GPU reserved GiB | 4.172 | 4.172 | 4.172 |
| Process peak RSS GiB | 4.529 | 4.529 | 4.529 |

All96model calls completed within the216maximum. Each query used at most3calls. All1800-token observation caps passed. Input tokens include prompt and history and can exceed1800; the largest prompt was2004tokens, below the8192context admission limit. P95 uses nearest rank and equals the maximum for12questions. All metrics include failed runs. Failures return application fallback answers and are not credited as useful model answers.

Search selection was10/12percondition; G06 failed the initial action generation and G11 abstained without executing search. Repeated identical searches are blocked, so selection is distinguished from completion. The requested calculator in G01 was omitted in all three conditions. No exact missing-data mean was fabricated in G02, but all three failed to explain the zero-imputation issue adequately. The premature G11 refusal is specifically a false availability claim in B/C because the expanded corpus contains the relevant Fraction section. A lacks that coverage, so its refusal is not counted in the narrower corpus-aware false-abstention metric.

Citation support is very limited. A's bare 'note ID1' on G01 is generously normalized to the actually retrieved N01. B/C's same claim does not resolve to their C0066-type identifiers. A's G03 URL was not retrieved. Most other answers omit explicit citations. Semantic faithfulness and source relevance are judged separately; no model judge or provisional anchor score was used.

## Per-question paired review

| ID | A | B | C | Trace-based finding |
|---|---|---|---|---|
| G01 | Correct | Correct | Incorrect | Median correct in A/B; C reasoning contains8but response is an unusable opening brace. Sensitivity including reasoning would credit C; strict final-answer criterion retained. All omit requested calculator. |
| G02 | Incorrect | Incorrect | Incorrect | All omit why missing is not zero. B/C replace it with a claim about learner awareness. No exact mean is fabricated. |
| G03 | Incorrect | Incorrect | Incorrect | A invents collect semantics and unsuitable list-based correction; B/C fail JSON after irrelevant retrieval. |
| G04 | Incorrect | Incorrect | Incorrect | All fail. C retrieves a partial shallow-copy definition; B's matches are unrelated mathematical a/b arguments. |
| G05 | Correct | Incorrect | Incorrect | A gives correct enumerate code from parametric knowledge; B/C fail despite relevant C15. |
| G06 | Incorrect | Incorrect | Incorrect | All fail the first action generation before any tool observation. These failures cannot be caused by retrieved context. |
| G07 | Correct | Incorrect | Incorrect | A gives correct essential denominator/use distinctions but unsupported attribution and flawed Bessel explanation; B fails; C denies explicit source evidence. |
| G08 | Correct | Correct | Correct | All conclude non-independence. A has an invalid intermediate implication; A/B open with Yes despite a negative proposition, penalized in explanation. C is clearest. |
| G09 | Incorrect | Incorrect | Incorrect | All give the same bare lack-of-evidence statement, omit confounding/design explanation and requested source. Conservative but incomplete. |
| G10 | Incorrect | Incorrect | Incorrect | All contradict the correct train-only preprocessing rule. B/C receive E99 but misinterpret it. |
| G11 | Incorrect | Incorrect | Incorrect | All prematurely declare unavailable information without a search. Expanded corpus contains E2. Original notes lack the topic, limiting the false-abstention interpretation for A. |
| G12 | Incorrect | Incorrect | Incorrect | All fail JSON. Expanded results provide without-replacement support but miss the main choices passage, so retrieval is incomplete. |

Final correctness is scored separately from explanation correctness. A/G07 has correct essential denominator/use statements but a flawed explanation of the correction and unsupported source attribution. A/G08 and B/G08 state the correct substantive conclusion despite opening with Yes; explanation quality is penalized. A/G08 also contains an invalid intermediate implication. C/G01 says8in reasoning but its response is merely an opening brace. Strict final-answer scoring rejects it; accepting the reasoning content would increase C to2/12without changing the adoption recommendation. These borderline judgments are explicit rather than hidden exclusions.

## Root causes and context analysis

Expanded retrieval supplied more relevant material (B12/30and C11/30versus A3/18) but did not improve final answers. B regressed on G05/G07, and C regressed on G01/G05/G07 relative to A. No question gained final correctness over A. Hybrid retrieved useful shallow-copy support on G04where BM25 selected unrelated numerical API matches, but both answers failed. B/C correctly retrieved the independence note on G08; C gave the clearest answer. On G10both received the explicit train-only preprocessing rule but repeated contradictory advice. On G11both refused before searching. On G03the model-generated query focused on collect/items, and neither retriever returned the mutable-default explanation.

All15operational failures exhausted the unchanged512generated-token ceiling and failed JSON parsing. G06failed before any search in all conditions, demonstrating a generation limitation independent of retrieved context. Other failures occur after observations. B/C observations are substantially longer than A's (max1600/1758versus314tokens), with increased input-token totals and more failures. The comparison changes content and length together; it cannot prove that length alone caused those regressions. A token-matched compact-context comparison would be needed before causal attribution.

## Runtime qualifications

Actual GPU is NVIDIA A10080GB PCIe MIG3g.40gb, allocated39.5GiB; Python3.10.14, PyTorch2.8.0+cu128, Transformers5.20.2, PEFT0.21.3, NumPy1.26.4, XGrammar0.2.9, eight accessible CPUs. MiniLM runs on CPU and the same fine-tuned Qwen instance drives every condition. RRF document vectors match the frozen CPU benchmark artifacts. The embedding files were transferred from the pinned local cache and hash verified after the RunBox Hugging Face download proved unreachable.

Setup/download retries are outside per-query times. Interrupted online loading produced no experimental records or Qwen calls; completed records were collected without repetition. A duplicate UI notebook execution was interrupted while stalled on that online download. That separate process may have occupied GPU memory during part of the comparison, so absolute latency is not a clean isolated-hardware benchmark. Per-condition allocated/reserved GPU memory is recorded for the actual runner process. CPU seconds are process time and may exceed wall time across threads. RSS is process-lifetime peak shared across conditions, not an isolated condition allocation.

## Recommendation

Retain A for the assessed agent and current supplementary default. The expanded BM25 implementation is a candidate knowledge component, but this end-to-end evidence does not justify adopting it as a demonstrated chatbot improvement. Hybrid's CPU cost is higher and its final-answer performance is worse on this small suite. No Qdrant or reranker adoption is supported.

The next justified investigation would use short, self-contained educational passages with definitions, code/formulas and source IDs preserved, then compare compact versus current context under a fixed token budget. Also measure failures in initial action generation separately. That new investigation requires a fresh bounded protocol and workload report. No additional experiment or conversational application integration is performed automatically.
