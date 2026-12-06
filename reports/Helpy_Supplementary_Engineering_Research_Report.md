# Helpy: An Empirical Investigation of Grounded Tool Calling and Retrieval-Augmented Reasoning in a Fine-Tuned Small Language Model

Supplementary Engineering Research Report

Elice AI Engineer (AX AI) Mini Project

Md Najmul Hossain

6 December 2026

Fine-tuned Qwen3-1.7B · ReAct · resource-aware educational assistance

Decision: retain the assessed Variant A. The enhanced agents did not satisfy the complete advancement criteria.

Supplementary evidence. The completed IPYNB remains the primary assessment deliverable. No public-sharing or supplementary-submission permission is implied.



<!-- pagebreak -->

# Abstract and contents

Helpy is an educational assistant built around a fine-tuned Qwen3-1.7B model, genuine ReAct tool execution and a six-model-call budget. This report investigates whether explicit numerical references or stronger educational retrieval can improve its reliability without replacing or retraining the model. A paired Grounded ReAct diagnostic increased correct final answers from 7/12 to 10/12, but exercised no explicit references and reduced successful dependent calculator–converter workflows from 1/3 to 0/3. A CPU study compared six retrieval pipelines over 84 passages. BM25 achieved Recall@3 of 0.768 and approximately 1.0 ms warm query latency; cross-encoder reranking achieved the highest nDCG@3, 0.887, at approximately 2.56 seconds. Expansion to 187 passages improved information availability but did not improve the agent: the original, expanded BM25 and expanded hybrid conditions answered 4/12, 2/12 and 1/12 questions correctly. Deterministic compact BM25 evidence reduced operational failures from 6/12 to 2/12 and mean latency from 16.05 to 11.22 seconds, but only matched the original 4/12 correctness and failed the complete adoption criteria. Across three diagnostics, 72 agent executions used 204 model calls; reused questions are not independent samples. All enhanced agent variants remain experimental. The original assessed Variant A and checkpoint are retained. These findings support component-level measurement and conservative architecture selection, not claims of general superiority or independent generalization.

## Contents

Navigation

| Section | Page |

| --- | --- |

| Executive summary | 3 |

| 1  Introduction and research questions | 4 |

| 2  Original architecture and assessed results | 5–6 |

| 3  Initial failure analysis | 7 |

| 4  Grounded ReAct | 8–10 |

| 5  Educational retrieval | 11–14 |

| 6  Vector-storage comparison | 15 |

| 7  End-to-end educational RAG | 16–18 |

| 8  Compact-context diagnostic | 19–20 |

| 9  Consolidated findings and architecture decision | 21 |

| 10  Resources and engineering contributions | 22 |

| 11  Validity, future work and conclusion | 23 |

| 12  References | 24–25 |

| Appendices A–E | 26–30 |



<!-- pagebreak -->

# Executive summary

The retained architecture is the original fine-tuned Qwen3-1.7B Variant A with its restricted calculator, dimensional converter and eight-note lexical knowledge search. The existing Evidence Ledger Revision remains the assessed Part 4 feature; it is an optional bounded same-model review, not an independent verifier.

The engineering problem was semantic reliability: the model sometimes selected the wrong quantities or operation, reused results with incorrect units, invented missing inputs, contradicted evidence or stopped with incomplete JSON. Correct tool arithmetic and schema-constrained generation were necessary but insufficient. The investigation therefore separated numerical grounding, retrieval ranking and end-to-end evidence use.

Grounded ReAct made quantities and numeric observations addressable through Q/O identifiers. Its 24 paired runs yielded 7/12 versus 10/12 correct answers, but no reference use and a regression in requested dependent workflows. The predeclared mechanism-use gate failed. Improved answer counts alone did not justify adopting the interface or implementing Variant C.

Six CPU retrieval pipelines were evaluated with passage-level graded labels. BM25 offered the strongest Recall@3, 0.768, at about 1 ms. Reranking raised nDCG@3 to 0.887 but cost about 2,560 ms. Exact NumPy, FAISS and local Qdrant returned equivalent top-three sets over 84 vectors; the database added no measured quality benefit at that scale.

The 36-run agent comparison contradicted the assumption that stronger retrieval must produce stronger tutoring. Correct answers fell from 4/12 in original A to 2/12 with expanded BM25 and 1/12 with hybrid search, despite more relevant passages. A final compact-context diagnostic improved operational reliability and descriptive latency, but not correctness over A or evidence use enough to pass its frozen gates.

The supplementary generative workload totalled 72 runs and 204 calls, without retraining. Raw traces, protocols, labels, source licenses and the external checkpoint backup are preserved. Judgments were AI-assisted and single-reviewer; the diagnostic questions were small development sets, not independent benchmarks. Latency comparisons include shared-process and earlier-run confounds.

The practical decision is to stop these enhancement paths, preserve the negative results and complete the stable assessment deliverable. Future work would be justified only by targeted tests of value–unit binding, observation-reference selection, structured termination and independently reviewed educational cases. None is executed or authorized by this report.



<!-- pagebreak -->

# 1  Introduction and research questions

A small model can provide a practical educational interface within limited memory, but fluent explanations are not reliable mathematical verification. The original Helpy model was trained on worked mathematics and authored tool trajectories. It must still map a learner’s language to quantities, choose actions and explain actual results. ReAct supplies an interaction pattern [2]; it does not certify the correctness of any selected operation.

Retrieval and reasoning address different bottlenecks. A passage can contain the correct rule while the agent ignores a qualification or cites an unrelated source. A calculator can return an exact number for a semantically wrong expression. These distinctions motivate separate component and end-to-end measurements. RAG literature establishes useful designs in other settings [4], not a guarantee for this checkpoint or educational corpus.

Table 1. Research questions and falsifiable expectations

| Question | Tested expectation |

| --- | --- |

| RQ1  Numerical grounding | Optional source/observation references should improve correct dependent tool use without reducing final correctness. |

| RQ2  Retrieval selection | A lightweight pipeline should supply relevant educational passages at acceptable CPU latency. |

| RQ3  End-to-end transfer | Better passage relevance should improve answer correctness, explanation and grounding under the same agent. |

| RQ4  Compact context | Shorter deterministic evidence should reduce operational failures without unacceptable educational regressions. |

| RQ5  Architecture choice | Adoption should require the complete relevant gates, not one attractive component score. |

## Research scope

The studies use one fixed fine-tuned model and bounded development questions. No additional model training, teacher model or external LLM API was introduced. The comparisons examine local engineering choices under the six-call assessment constraint. They neither establish a novel scientific algorithm nor measure student learning outcomes. Literature informs hypotheses; actual saved project artifacts determine results.

The report was produced by inspecting and recalculating existing records only. The candidate operated the project and reviewed decisions; implementation, research synthesis and semantic judgments were AI-assisted. No independent human adjudication is claimed. Original assessment instructions are not reproduced as public material.



<!-- pagebreak -->

# 2  Original Helpy architecture

Qwen3-1.7B was selected for the completed project after model-suitability work; this report does not repeat that selection benchmark. The public base [1] is pinned at revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. The selected epoch-2 LoRA adapter and tokenizer remain unchanged throughout the supplementary studies. The technical-report family claims are not treated as measured capability of this particular fine-tuned checkpoint.

![Figure 1. Actual assessed architecture. Arrows to tools represent genuine execution and returned observations; the editor is optional and shares the call budget.](figures/fig01_assessed_architecture.svg)

## Action and observation contract

The model produces an action JSON object containing thought, name and arguments, or a final/clarify/abstain action. XGrammar constrains the action/answer schema [13]; JSON/schema validation still occurs after generation. A restricted arithmetic AST prevents arbitrary execution. The converter supports g/kg and cm/m with dimensional validation. Original knowledge search ranks eight authored notes and returns at most three.

The controller permits at most five action generations and reserves one answer generation: six total model calls, each capped at 512 generated tokens with greedy decoding. Identical repeated actions are blocked. The final model-generated reasoning/response fields are application-serialized into Helpy tags; that format success must not be confused with raw model learning or semantic reliability.

## Part 4 integration

Evidence Ledger Revision uses actual observations from the baseline trace and the same generator. It may add one review generation only when the combined run remains within six calls. It cannot execute a skipped tool or prove its own reasoning correct. Its original ten paired demonstrations are assessment evidence, separate from all supplementary RAG comparisons.



<!-- pagebreak -->

# 2.1  Training and original assessment results

GSM8K main [14] was the sole external fine-tuning dataset. Two reviewed quality exclusions left 7,471 of 7,473 source records. A grouped SEED=42 split yielded 5,976 training and 1,495 validation records; answer annotations were cleaned, mathematical meaning and required tags checked, and the actual tokenizer preprocessing enforced MAX_LENGTH=512. Source reasoning was supplied by GSM8K, not generated by another model.

The established training mixture added 120 project-authored trajectories with actual deterministic tool observations, producing 304 training and 76 validation turns. Thus the mixed training/validation totals were 6,280/1,571 turns. LoRA [3] trained q_proj and v_proj at rank 16, alpha 32, dropout 0.05, learning rate 1e-5, weight decay 0.01, cosine schedule with 3% warm-up and effective batch 16 (microbatch 4, accumulation 4). Only 3,211,264 of 1,723,786,240 parameters were trainable.

Table 2. Model-level evidence from the original assessed run

| Metric | Original base | Selected fine-tuned |

| --- | --- | --- |

| Completed epochs / updates | Not trained in this comparison | 2 / 786 |

| Joint validation loss | 2.613052 | 0.544973 |

| Mathematical validation perplexity | 13.631514 | 1.719653 |

| ROUGE-L mean ± sample SD, n=40 | 0.419369 ± 0.103556 | 0.498389 ± 0.140386 |

| Raw Helpy format | 28/40 | 39/40 |

| Strict source-answer agreement | 30/40 | 29/40 |

| Post-hoc unambiguous sensitivity | 29/37 | 29/37 |

Epoch 2 was selected by minimum assistant-token-weighted full joint validation loss, 0.544973 versus epoch 1 at 0.555187. Perplexity uses all 1,495 mathematical validation records; ROUGE uses 40 fixed validation generations and the full cleaned explanation/response target. Neither metric measures independent mathematical reasoning. Source ambiguities in 2364, 4273 and 5087 motivated the explicitly post-hoc sensitivity; no record was silently removed.

Table 3. Agent-level and innovation evidence — different question sets

| Assessed condition | Correct | Composite / interpretation |

| --- | --- | --- |

| Primary educational suite | 6/15 | 0.624000 |

| Educational follow-up | 9/15 | 0.741333; different distribution |

| Ledger revision pairs | 4/10 → 5/10 | Mean latency 7.975 → 11.306 s |

The original composite is 0.4×correct + 0.2×format_ok + 0.2×faithfulness/5 + 0.2×clarity/5. All figures above describe preserved outputs; this report does not re-score or reinterpret them as new experiments.



<!-- pagebreak -->

# 3  Initial failure analysis

Observed failures implicate several stages of the pipeline. A working calculator can validate the chosen arithmetic without validating the word-problem model. Schema constraints narrow allowed token sequences but cannot force a meaningful operand or ensure that an unbounded string terminates before the generation cap.

Table 4. Trace-supported symptoms and causal limits

| Symptom | Saved evidence | What remains uncertain |

| --- | --- | --- |

| Quantity binding | Grounded case 4 A converts count 5 as grams; final answer nevertheless says 1.8 kg. | Whether explicit value–unit training would repair the mapping. |

| Operation selection | Case 5 A computes occupied-seat percentage, 75%, instead of empty-seat 25%. | Whether prompt wording or model representation dominates. |

| Dependent tool use | Case 3 B calculates 1,290 g but skips the requested converter. | Whether familiar literal continuation competes with references. |

| Intermediate units | Cases 4/12 B reconvert an already kilogram-valued result as grams. | Literal magnitude matching cannot infer semantic units. |

| Missing inputs | Case 6 both variants invent 100 passengers and report 1,300 dollars. | Reference annotations do not prevent parametric guessing. |

| Evidence contradiction | RAG G10 B/C retrieve train-only scaling advice but endorse whole-data scaling. | Context burden, interpretation and prior habits are not isolated. |

| Termination / JSON | Fifteen RAG generations end at 512 tokens with unterminated strings. | A higher cap may merely prolong repetition. |

## Engineering limitations versus model limitations

Input validation, restricted tools, hash verification and call guards are application responsibilities. Those mechanisms worked within their tested contracts. Selecting the right referent, interpreting a definition, recognizing missing information and grounding a final explanation are model-dependent behaviors. The application’s serialization can hide raw-format difficulty if scored without provenance; this report keeps raw and serialized format separate.

The traces demonstrate incorrect decisions and incomplete outputs, not a uniquely identified internal cause. Proposed explanations such as context overload, action-format mismatch or weak semantic planning remain hypotheses unless an experiment isolates them. This distinction informed the staged investigation and its stopping rules.



<!-- pagebreak -->

# 4  Experiment I Grounded ReAct design

Variant A is unchanged. Variant B adds explicit decimal source-span annotations Q1, Q2, … and successful numeric observation identifiers O1, O2, …. Adjacent recognized mass/length units are recorded conservatively; the extractor does not infer entity roles. Fractions, written-out numbers and unsupported surface forms remain literal-only. No separate planning or extraction model was added.

![Figure 2. Evaluated Variant B. References were optional and backward-compatible; no explicit Q/O selection occurred in the actual diagnostic.](figures/fig02_grounded_architecture.svg)

A converter value can be numeric or a Q/O string; calculator expressions can contain references. The resolver rejects unknown references, substitutes values before restricted arithmetic execution, and checks a referenced converter unit when known. Literal arguments remain valid. Provenance labels distinguish observed magnitudes, conventional constants with unverified purpose and unverified literals. These are audit categories, not semantic proof.

## Actual execution example — case 3 B

```text
calculator(expression="6*215")
→ actual value 1290; evidence_id O1
repeated calculator(expression="6*215")
→ application repeat guard, no second execution
final response: "1.29 kilograms"
```

The final value is correct, but the requested converter was not executed and O1 was not referenced. This observed trace is not an example of successful reference resolution. Proposed Variant C would add narrow consistency checking and bounded feedback; it was not implemented because B failed advancement.



<!-- pagebreak -->

# 4.1  Grounded diagnostic methodology and results

Twelve development questions covered arithmetic, direct conversion, three expressly dependent calculator–converter tasks, misleading numbers, missing inputs, invalid dimensions, a forged observation, fractions and a revised count. The runner alternated AB/BA order, reused the same loaded epoch-2 model/tokenizer, tools and greedy constrained generator, and allowed 144 calls across 24 runs. Actual usage was 75 calls; every query stayed within six.

Table 5. Grounded ReAct paired outcomes

| Metric | A | B |

| --- | --- | --- |

| Correct final answers | 7/12 | 10/12 |

| Task-appropriate executed arguments | 8/11 | 13/17 |

| Correct dependent workflows | 1/3 | 0/3 |

| Explicit reference reuse on dependent tasks | Not applicable | 0/3 |

| Operational failures | 2 | 1 |

| Model calls | 34 | 41 |

| Mean latency, seconds | 7.6233 | 6.8786 |

| Nearest-rank P95, seconds | 22.7996 | 24.5718 |

![Figure 3. Different denominators: answer correctness n=12, task-appropriate arguments n=11/17, dependent workflows n=3. Bars are descriptive, not a pooled benchmark.](figures/fig03_grounded_outcomes.svg)

Advancement required valid budgets, no invalid references reaching tools, correct referenced operands on at least two of three dependent tasks, and no net correctness loss or increase in invented quantities/false abstention. The mechanism-use criterion failed. Zero invalid references is vacuous when none were attempted; it does not establish reference robustness. Deterministic tests verified supported reference/unit checks, not model selection ability.



<!-- pagebreak -->

# 4.2  Grounded diagnostic interpretation

The answer gain is three questions, or 25 percentage points (58.3% to 83.3%). It cannot be attributed to reference resolution: the model selected no explicit Q or O references. B also used 41 rather than 34 calls, a 20.6% increase, despite a lower descriptive mean latency. Question lengths and generation lengths influence that timing; the small paired set does not justify a speed-superiority claim.

Table 6. Paired improvements and workflow regressions

| Case | A | B | Interpretation |

| --- | --- | --- | --- |

| 5  Empty seats | 75% | 25% | Corrected target without executing a tool. |

| 7  Combined sheet mass | 0.7 kg | 1.05 kg | Correct arithmetic chain, all literals. |

| 11  Revised packet count | Invalid generation | 108 cards | Operational gain; no reference use. |

| 3  Total mass | Both tools, 1.29 kg | Calculator only, 1.29 kg | Answer same, workflow regressed. |

| 4  Tin mass | Converts count as mass | Re-converts 1.8 kg as grams | Correct final value masks wrong trace. |

| 12  Contents mass | 0.6 kg via calculator | Converter returns 0.0006 kg | Final 0.6 kg contradicts last conversion. |

## Why magnitude provenance was insufficient

In B case 4, 1.8 matched a previously observed magnitude and was passed as grams although the calculation had already converted to kilograms. A reference-based unit check was not applied because the model used a literal. Conversely, 1,000 was logged as an unverified literal even when used as a legitimate conversion factor. Such flags identify review targets; they should not automatically reject a valid expression or certify a matching number.

The code serializes the initial Q annotations once for the generation wrapper. O identifiers appear in subsequent actual observations, but the appended initial annotation string is not refreshed with the growing observation map. Calculator-derived facts also lack inferred semantic units. These implementation facts limit claims of rich typed grounding. No attempt was made to repair them through another experiment after the failed gate.

Both variants invent 100 passengers in the missing-count case. The B prompt and schema change together, so any answer gain is confounded with interface presentation. The historical 8/11 and 13/17 task-appropriateness judgments were reproduced against the saved traces for this report, with hashes, as another assisted audit—not independent adjudication. Variant A was retained; C remained unexecuted.



<!-- pagebreak -->

# 5  Experiment II Educational corpus

The first corpus contained 84 passages from four CPython documentation files: tutorial/datastructures.rst, tutorial/controlflow.rst, tutorial/errors.rst and library/statistics.rst. Downloads were pinned to commit a8d15704295419e94f06e1e0727839113faabbf7 with author, subject, section, source URL, license and SHA-256 metadata. The complete PSF license and applicable historical/documentation notices are preserved [20].

Table 7. Corpus versions and educational scope

| Condition | Content | Limits |

| --- | --- | --- |

| Assessed KB | Eight authored mathematics/units notes | Original A; not the 84-passage retrieval corpus. |

| Initial retrieval | 84 CPython passages | Python APIs and introductory statistics; paragraph boundaries can separate examples. |

| Expanded retrieval | 187 = 84 + 98 + 5 | Adds math/random/fractions API blocks and five attributed conceptual cards. |

| Additional coverage | Math, probability, statistics, introductory data science | Coverage probes, not comprehensive school STEM content. |

The 98 additional CPython blocks came from library/fractions.rst, library/math.rst and library/random.rst at the same commit. Five project-authored cards include conceptual rules such as training-only preprocessing and probability reasoning; their attribution and CC BY 4.0 notice are retained. Added API/section chunks preserve code, formulas and following context. The original 84 text-equivalent passages remain in the expanded set.

## Expansion as a separate condition

Original-query BM25 nDCG@3 decreased from 0.8482 to 0.7794 after expansion, as new material competed for rank. Six new coverage queries were written after expansion and reported separately: BM25/dense Recall@3 were both 0.9444; hybrid was 1.0. These are coverage probes related to added sources, not an unbiased held-out student sample.

Passage-level judgments replaced provisional source-anchor matches before neural selection. Grade 2 denotes direct answer support, grade 1 partial support and grade 0 no support. All 84 IDs are labelled for each of the twelve original retrieval queries. Labels are AI-assisted and single-reviewer. Source licensing and query-label completeness were inspected; neither establishes that every passage is pedagogically complete or every judgment is correct.



<!-- pagebreak -->

# 5.1  Retrieval methods and controlled protocol

The twelve frozen queries, identical 84-passage title/text corpus, passage labels and cutoffs K=1,3,5 were shared across comparable pipelines. Reported Recall@3 counts grades 1 and 2 as relevant. MRR is reciprocal rank of the first positive-grade passage across the stored ranking, not MRR@3. nDCG@3 uses gain 2^grade−1 and log2(rank+1) discount. Macro means weight each query equally.

Table 8. Implemented retrieval configuration

| Method | Implementation details |

| --- | --- |

| Original lexical | Assessed A uses weighted term counts over eight notes; separate from the six-pipeline fixed-corpus table. |

| BM25 | BM25Okapi, rank-bm25 defaults k1=1.5, b=0.75, epsilon=0.25; tokenized title + text [5]. |

| MiniLM dense | all-MiniLM-L6-v2; 22,713,216 parameters; 384 dimensions; normalized cosine [6,7,17]. |

| E5 dense | e5-small-v2; 33,360,000 parameters; documented query:/passage: prefixes [8,18]. |

| Hybrid RRF | Top 20 sparse and dense candidates; sum 1/(60+rank), rank starts at 1; stable tie order [9]. |

| Cross-encoder | ms-marco-MiniLM-L6-v2 reranks top 10 MiniLM hybrid candidates; maximum score over document windows [10,19]. |

MiniLM and E5 maximum sequence lengths were 256 and 512. Long source text was encoded in overlapping token windows: width = model limit −16, stride = width −32, batch 8, mean window embeddings followed by normalization. This preserves stored source text but can dilute useful evidence. The reranker used a query-dependent window width and maximum-over-window scores, which can favor one strong fragment over complete support.

CPU retrieval used four PyTorch threads. Query encoding/tokenization is included in dense/hybrid latency; index construction, downloads and model cold loads are excluded. Ordinary pipelines used median-of-three warm repetitions per query; cross-encoder scoring was measured once per query and added to median hybrid latency. These are specific implementation comparisons, not optimized best-possible versions of each technology. Official model cards guided pooling, prefixes, licenses and limits [17–19].



<!-- pagebreak -->

# 5.2  Retrieval quality results

Table 9. Recalculated fixed-corpus results, twelve queries

| Pipeline | Recall@3 | MRR | nDCG@3 |

| --- | --- | --- | --- |

| BM25 | 0.7681 | 0.9167 | 0.8482 |

| MiniLM dense | 0.6889 | 0.8750 | 0.7512 |

| MiniLM hybrid | 0.6639 | 0.9583 | 0.8134 |

| MiniLM reranked | 0.7097 | 1.0000 | 0.8865 |

| E5 dense | 0.3264 | 0.6731 | 0.4646 |

| E5 hybrid | 0.6681 | 0.8611 | 0.7832 |

![Figure 4. Macro ranking metrics recalculated from each stored ranking and graded passage labels. Higher is better.](figures/fig04_retrieval_quality.svg)

![Figure 5. Recall@3 over the same corpus and labels. Dense and reranked gains in another metric do not imply greater recall here.](figures/fig05_retrieval_recall.svg)



<!-- pagebreak -->

# 5.3  Retrieval cost and provisional selection

![Figure 6. Warm CPU query latency on a logarithmic scale. Neural timings include encoding; cross-encoder is a single pass per query.](figures/fig06_retrieval_latency.svg)

![Figure 7. nDCG@3 versus latency, with a logarithmic horizontal axis. This is a descriptive trade-off, not a universal Pareto frontier.](figures/fig07_quality_cost.svg)

BM25 was provisionally selected for agent integration: Recall@3 0.7681 and approximately 1.0 ms warm latency versus 26.2 ms MiniLM dense and 27.5 ms MiniLM hybrid. Reranking had the best nDCG@3 (0.8865) and MRR (1.0), but its 2,560 ms query cost was not justified without an agent-level gain. E5 underperformed on this small RST corpus despite broader published evidence for its embeddings [8]. BEIR likewise motivates testing heterogeneous retrieval settings rather than assuming neural superiority [16].

The model-specific windowing, source syntax, labels and tiny English corpus restrict interpretation. BM25 was a measured integration candidate—not a finding that lexical retrieval generally outperforms neural methods.



<!-- pagebreak -->

# 6  Experiment III Vector-storage comparison

The storage comparison fixed the same 84 normalized 384-dimensional float32 vectors. Twelve equivalence probes used corpus vectors, not the frozen relevance queries. Each probe performed ten timed repetitions for NumPy exact inner products, FAISS IndexFlatIP and Qdrant local cosine search. Top-three set equality was asserted; this is not a study of approximate-index recall.

Table 10. Storage lookup and size, excluding text encoding

| Store | Index bytes | Mean lookup ms | Build seconds |

| --- | --- | --- | --- |

| NumPy | 129024 | 0.0435 | Not separately timed |

| FAISS FlatIP | 129069 | 0.0618 | 0.001089 |

| Qdrant local | 356944 | 0.8374 | 0.722529 |

## Measured result

All three returned equivalent top-three sets on all twelve probes. The raw NumPy matrix was 84×384×4 = 129,024 bytes. FAISS serialization added 45 bytes. Qdrant’s 356,944 bytes were measured after closing the persistent local store. The shared-process RSS snapshot was approximately 101.53 MiB; it cannot be assigned as isolated memory usage to one store. No per-store peak RAM or concurrency benchmark was recorded.

## Practical engineering choice

NumPy exact search was sufficient for the tested scale, with no server, collection lifecycle or extra query dependency. FAISS supports useful exact/approximate search designs at larger scale [11], while Qdrant offers persistence and metadata filtering [12]. Those capabilities were not benchmarked here as production services; metadata filtering and distributed deployment were not exercised. Persistence alone is not an educational-quality improvement.

Query encoding dominated dense retrieval cost, so changing the vector store could not remove that cost. The benchmark does not establish that NumPy is best for large collections, concurrent clients, incremental updates or filtered search. No vector database was deployed in the final assessed agent. Dense retrieval itself ultimately remained supplementary after the end-to-end result.



<!-- pagebreak -->

# 7  Experiment IV End-to-end educational RAG

Twelve newly authored retrieval-oriented development questions, G01–G12, were frozen with references and scoring criteria before this comparison. They were new relative to the earlier numerical grounding diagnostic, but not an independently human-curated or guaranteed pretraining-clean test. The unchanged action schema, selected checkpoint/tokenizer, decoder and six-call Variant A orchestration were shared across conditions.

Table 11. Controlled agent conditions

| Condition | Corpus and retrieval | Interpretable comparison |

| --- | --- | --- |

| A | Original eight authored notes, original lexical search | Baseline agent in this question set. |

| B | Expanded 187 passages, BM25 | A/B combines content and algorithm changes. |

| C | Same expanded corpus, MiniLM hybrid RRF | B/C more directly isolates retrieval algorithm. |

Only search_knowledge_base(query) was replaced inside a supplementary tool dictionary. Calculator and converter were retained. Expanded search scored title + text, selected whole passages under an exact 1,800-token serialized observation budget, skipped over-budget passages and returned at most three notes with IDs, text, source URL and section identifier. The model chose its own search queries and subsequent actions; references were not supplied to it.

## Measurements and execution discipline

The runner rotated A/B/C condition order across questions, recorded raw generations and prompt/answer hashes, actual searches, tool observations, retrieval/generation/total latency, input lengths, calls and memory/CPU measurements. Maximum workload was 216 calls; 36 runs used 96. Resumable records prevented duplicate runs after a network interruption. Offline pinned caches restored the same model; an authentication attempt did not repair the unavailable network.

Semantic scores separate final correctness, explanation quality (1–5), evidence utilization (0–2), passage relevance, citations, unsupported claims, mathematics and appropriate uncertainty. Operational failures are retained, not excluded. The original 15-question assessment metrics are not compared directly to this different twelve-question set.



<!-- pagebreak -->

# 7.1  End-to-end RAG results

Table 12. Agent outcomes on the same twelve questions

| Metric | A | BM25 B | Hybrid C |

| --- | --- | --- | --- |

| Correct answers | 4/12 | 2/12 | 1/12 |

| Explanation quality /5 | 1.750 | 1.417 | 1.250 |

| Relevant shown passages | 3/18 | 12/30 | 11/30 |

| Evidence utilization /2 | 0.250 | 0.417 | 0.333 |

| Operational failures | 4 | 6 | 5 |

| Model calls | 33 | 32 | 31 |

| Mean latency, s | 15.646 | 16.052 | 14.550 |

| Supported explicit citations | 1/2 | 0/1 | 0/1 |

![Figure 8. Better relevance did not produce better educational answers. Passage relevance counts grade 1 or 2 and uses distinct shown IDs per query; denominators differ. Latency is descriptive.](figures/fig08_rag_outcomes.svg)

Relevant-passage share increased from 16.7% in A to 40.0% in B and 36.7% in C, yet correctness and explanation quality decreased. These passage proportions are not Recall@3 from the frozen retrieval benchmark; they describe the passages the live agent actually requested and saw. Citation failures further separate retrieving evidence from using it faithfully.



<!-- pagebreak -->

# 7.2  Trace-level RAG failure analysis

Table 13. Representative failures, all retained

| Record | Observed evidence | Outcome |

| --- | --- | --- |

| G05 B/C | Search returns C0015 with the relevant enumerate example. | Agent fails rather than producing the loop that A supplied from parametric knowledge. |

| G07 C | C0071/C0072 contain variance denominator distinctions. | Answer says denominator evidence is unavailable. |

| G10 B/C | E0099 states preprocessing should be fit on training data only. | Answer endorses whole-dataset scaling, contradicting the retrieved rule. |

| G01 B | Median evidence directly supports 8. | Correct answer, but bare note ID1 does not resolve to the returned C identifiers; requested calculator omitted. |

| G06 A/B/C | Failure occurs on the initial action, before any retrieval. | Context length cannot explain this specific failure. |

| G11 B/C | Corpus contains Fraction material, but no search is executed. | Premature lack-of-information response. |

## Structured generation failures

The fifteen operational failures comprised nine answer generations and six action generations. Each reached exactly 512 generated tokens and failed JSON parsing with an unterminated-string error. The saved raw token count supports a length-ceiling interpretation; stop-token IDs were not retained, so an explicit EOS reason cannot be reconstructed. Grammar constraints allowed long strings and did not guarantee completion inside the cap.

The experiment did not isolate context length, model capability, passage selection or prompt effects. B/C received more information and used larger input contexts (maximum 1,966/2,004 tokens versus A’s 719), but correlation with failures does not establish cause. G06 is a direct counterexample to attributing all failures to retrieval.

Assisted relevance judgments and semantic reviews are preserved separately. The later compact analysis identified that B/C G02 also contained unsupported learner-awareness speculation; reporting that narrow supplement changes unsupported-claim answer counts from 1/2 to 2/3, without modifying old raw records or correctness. The final decision is unchanged: expanded RAG was not adopted.



<!-- pagebreak -->

# 8  Experiment V Compact-context methodology

A final bounded diagnostic tested whether a smaller evidence presentation could improve the same model’s use of educational information. The 187-passage corpus, full BM25 ranking, model, tokenizer, action schema, original agent orchestration, greedy decoder and 512-token generation cap were held fixed. It reused G01–G12 and saved A/B outputs; no baseline condition was rerun. Maximum workload was twelve runs or 72 calls.

## Deterministic whole-unit selection

From the same selected BM25 notes, the compressor detects complete RST API/section units at function/method/class directives and heading boundaries. It scores query-word overlap divided by 1 + square root of token cost, greedily packs whole units into at most 500 serialized observation tokens, and restores source/unit order. IDs, titles and verbatim selected text remain; long URLs and section metadata stay in the immutable corpus. Oversized units are omitted whole, never cut mid-formula or mid-definition. No generative compressor is used.

The approach is inspired by extractive selection, not an implementation of trained RECOMP [15]. Context-position literature motivates a test [21] but does not establish an effect at these shorter lengths. Source chunks may already separate a definition from a qualification; unit-preserving extraction cannot restore absent neighbors. The intervention changes selection and metadata presentation as well as length, so it does not isolate a pure length effect.

Table 14. Predeclared compact adoption gates

| Criterion | Threshold | Observed |

| --- | --- | --- |

| Correct answers | At least 5/12 | 4/12 — fail |

| Explanation mean | At least 1.75/5 | 1.583 — fail |

| Evidence use | At least 0.5/2 | 0.417 — fail |

| Operational failures | At most 3 | 2 — pass |

| Unsupported-claim answers | At most 4 | 4 — pass |

| False availability abstentions | Zero | 1 — fail |

| Paired correctness regressions vs A | At most 1 | 1 — pass |

| Budget violations | Zero | Zero — pass |

All gates had to pass. Source-preservation tests and fixtures used saved BM25 searches before generation, and actual selected passages were checked against the stored corpus after execution. This is development evidence, not independent evaluation.



<!-- pagebreak -->

# 8.1  Compact-context results and decision

Table 15. Compact condition D against saved A and B

| Metric | A | B | D |

| --- | --- | --- | --- |

| Correct answers | 4/12 | 2/12 | 4/12 |

| Explanation /5 | 1.750 | 1.417 | 1.583 |

| Operational failures | 4 | 6 | 2 |

| Mean latency, seconds | 15.646 | 16.052 | 11.216 |

| Calls | 33 | 32 | 33 |

| Total input tokens | 11,508 | 33,210 | 18,310 |

![Figure 9. Compact evidence reduced observed runtime failures and input load, but did not beat A in correctness. The comparison reuses development questions and earlier timings.](figures/fig09_compact_outcomes.svg)

Actual observations averaged 458.27 tokens (maximum 499); eleven searches occurred across ten questions. Usage was 33/72 calls. Relative to B, failures fell by four (66.7%); mean latency fell by 4.836 seconds (30.1%); input tokens fell by 44.9%. Correctness gained 16.7 percentage points over B but zero over A. These are descriptive changes, not causal speed claims.

G05 lost the enumerate example; G10 lost the training-only scaling rule. D gained G12 but regressed G05 against A. Core-answer correctness is 4/12; rejecting incomplete/overgeneralized full responses in G07/G12 gives the disclosed strict sensitivity 2/12. Adoption fails either way. Two action-generation failures still reach 512 tokens; G06 occurs before retrieval. No generation-limit change was made. The investigation was concluded.



<!-- pagebreak -->

# 9  Consolidated findings and architecture decision

Table 16. Experiment matrix and bounded workload

| Study | Intervention / baseline | Size | Finding / decision |

| --- | --- | --- | --- |

| Grounded ReAct | Optional Q/O references / A | 24 runs; 75 calls | Answer gain, no reference use, dependent regression; reject. |

| CPU retrieval | Six pipelines, fixed corpus/labels | 12 queries per pipeline | BM25 efficient; reranker higher nDCG; component result only. |

| Vector stores | Same exact vectors | 12 probes ×10 repeats | Equivalent sets; NumPy sufficient at 84 vectors. |

| Expanded RAG | A eight notes; B/C 187 passages | 36 runs; 96 calls | Relevance gain, answer/operation regression; reject. |

| Compact RAG | Whole-unit packing / saved A/B | 12 runs; 33 calls | Reliability gain, adoption gates fail; reject. |

Generative total: 24 + 36 + 12 = 72 runs; 75 + 96 + 33 = 204 calls. This is workload accounting, not 72 independent questions. Grounded ReAct used one twelve-question set; compact reused the RAG set. CPU retrieval, storage probes, original assessment experiments and later release compatibility checks are outside this total. Answer accuracy is not pooled across studies.

Table 17. Technology adoption matrix

| Component | Final status | Evidence-based reason |

| --- | --- | --- |

| Epoch-2 checkpoint and Variant A | Retain assessed backbone | Stable baseline; no enhanced agent passed full gates. |

| Calculator / converter / eight-note search | Retain | Working contracts; semantic limitations disclosed. |

| Evidence Ledger Revision | Retain Part 4 feature | Original measured one-case gain; no general guarantee. |

| Grounded references | Experimental | Mechanism unused and dependent workflow regressed. |

| BM25 / dense / hybrid expansion | Experimental | Functional retrieval, insufficient agent benefit. |

| Cross-encoder | Experimental | Quality/cost trade-off only; not end-to-end tested. |

| Compact RAG | Experimental; investigation closed | Operational gain insufficient under frozen gates. |

| FAISS / Qdrant | Not deployed | No quality advantage at tested exact-vector scale. |

Retaining A is a conservative local choice supported by these comparisons, not proof that larger corpora, reference training or advanced retrieval cannot work. Figure 1 shows the retained architecture; rejected components are intentionally absent.



<!-- pagebreak -->

# 10  Resources and engineering contributions

Table 18. Verified capacity and measured usage

| Resource | Evidence and scope |

| --- | --- |

| RunBox GPU | A100 80GB PCIe MIG 3g.40gb; allocation 39.50 GiB allocated VRAM, not the full physical GPU. |

| RunBox host | Eight accessible logical CPUs verified. Provided RunBox resource description: Xeon Gold 6338, approximately 96 GiB RAM and 100 GB storage; no full-host capacity is assumed. |

| Original training | 605.44 s compute / 706.28 s stage wall; peak allocated 12.064 GiB, reserved 28.465 GiB. Not full notebook time. |

| Supplementary generation | 204 calls over 72 runs; RAG peak allocation about 3.34–3.54 GiB, compact 3.458 GiB; reserved 4.172 GiB. |

| Compact CPU / process memory | 134.60 process CPU seconds; process-lifetime peak RSS 4.529 GiB includes shared process and retained encoder. |

| CPU retrieval host | Windows, Python 3.12.10, torch 2.15.0+cpu, approximately 15.72 GiB total host RAM; four PyTorch threads. |

| Retrieval memory | MiniLM parameters 86.64 MiB; completion RSS 644.66 MiB shared MiniLM/reranker and 758.04 MiB E5. Not isolated peaks. |

The exact selected checkpoint was reused; no supplementary fine-tuning occurred. The compressed Windows backup is 13,982,985 bytes with six essential file hashes. Recovery and rollback preserved the baseline model and original assessment. Offline cached base/encoder metadata resolved the network outage without replacing weights or duplicating completed runs. No utilization percentage, energy, monetary cost or carbon estimate was measured or inferred.

## Engineering contributions supported by evidence

The project provides an inspectable evaluation of optional typed references, a fixed-corpus comparison separating ranking quality from encoding/storage cost, and an end-to-end counterexample to assuming relevance gains guarantee answer gains. The compact study demonstrates a measured reliability/content-retention trade-off. Predeclared gates, raw-generation hashes, versioned corpora and preserved negative results make the architecture decision auditable.

These are engineering observations from one small model and development setting. No novel algorithm, state-of-the-art result, broad educational benefit or publication-level originality is asserted.



<!-- pagebreak -->

# 11  Validity future work and conclusion

## 11.1  Threats to validity

Samples are small and purposive. Compact reuses questions already inspected; the same scenario families appear in development. Neither repeated runs nor model conditions are independent observations. A/B Grounded ReAct changes annotations, prompt and schema together; RAG A/B changes corpus and retrieval; compact changes evidence selection, metadata and length. These confounds prevent causal attribution to references or context length alone.

Passage labels and semantic scores are AI-assisted single-reviewer judgments without independent human adjudication. Some correctness criteria allow a correct core answer alongside a flawed explanation; strict sensitivities are disclosed. Source-quality ambiguities affect mathematical references. No learner study, multilingual evaluation, broad-domain benchmark or pretraining-contamination guarantee exists. One model and mostly one GPU allocation limit external validity.

Timing uses warm CPU queries and earlier generative runs, not isolated simultaneous service benchmarks. Shared-process RSS and allocator peaks are not model-only costs. An additional duplicate download/loading process was present during part of the earlier RAG experiment. Stop-token IDs are unavailable. No inferential p-values or confidence claims are offered; descriptive changes do not establish statistical superiority.

## 11.2  Prioritized future research — not executed

First, independently review value–unit binding and observation selection with new cases before proposing tool-use fine-tuning; preserve mathematical/format retention if training is later authorized. A converter-only reference probe could isolate whether the model can select an O operand. Second, inspect structured termination with a separate small fixed-prompt 512-versus-higher-cap diagnostic; longer strings may only extend repetition. Third, investigate qualification-preserving evidence selection with independently adjudicated relevance and new end-to-end questions. Multi-turn tutoring and larger-model comparisons belong to separately approved studies, not the current release.

## 11.3  Conclusions by research question

RQ1: optional reference calling did not demonstrate its intended mechanism. RQ2: BM25 was the most practical integration candidate in the tested component setting; reranking offered a higher-cost ranking gain. RQ3: improved relevance did not transfer to agent correctness. RQ4: compact presentation improved measured operations and descriptive latency but failed educational adoption gates. RQ5: the collected evidence supports retaining A and closing enhancement optimization. This decision preserves reproducibility and honest negative results rather than adding complexity without demonstrated benefit.



<!-- pagebreak -->

# 12  References

External literature and official technology documentation are numbered [1]–[21]. Internal evidence uses portable project-relative paths in the appendices and is not presented as peer-reviewed literature. References were checked against original arXiv pages, publisher/author pages or official model/software documentation on 6 December 2026.

[1] An Yang et al., “Qwen3 Technical Report,” arXiv:2505.09388, 2025. https://arxiv.org/abs/2505.09388

[2] Shunyu Yao et al., “ReAct: Synergizing Reasoning and Acting in Language Models,” ICLR; arXiv:2210.03629, 2023. https://arxiv.org/abs/2210.03629

[3] Edward J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” arXiv:2106.09685, 2021. https://arxiv.org/abs/2106.09685

[4] Patrick Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” NeurIPS; arXiv:2005.11401, 2020. https://arxiv.org/abs/2005.11401

[5] Stephen Robertson and Hugo Zaragoza, “The Probabilistic Relevance Framework: BM25 and Beyond,” Foundations and Trends in Information Retrieval; DOI 10.1561/1500000019, 2009. https://doi.org/10.1561/1500000019

[6] Nils Reimers and Iryna Gurevych, “Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,” EMNLP; arXiv:1908.10084, 2019. https://arxiv.org/abs/1908.10084

[7] Wenhui Wang et al., “MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers,” arXiv:2002.10957, 2020. https://arxiv.org/abs/2002.10957

[8] Liang Wang et al., “Text Embeddings by Weakly-Supervised Contrastive Pre-training,” arXiv:2212.03533, 2022. https://arxiv.org/abs/2212.03533

[9] Gordon V. Cormack, Charles L. A. Clarke and Stefan Büttcher, “Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods,” SIGIR, pp. 758–759; DOI 10.1145/1571941.1572114, 2009. https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf

[10] Rodrigo Nogueira and Kyunghyun Cho, “Passage Re-ranking with BERT,” arXiv:1901.04085, 2019. https://arxiv.org/abs/1901.04085

[11] Jeff Johnson, Matthijs Douze and Hervé Jégou, “Billion-scale similarity search with GPUs,” arXiv:1702.08734, 2017. https://arxiv.org/abs/1702.08734

[12] Qdrant, “Local Quickstart,” Official documentation; accessed 6 Dec. 2026, n.d.. https://qdrant.tech/documentation/quickstart/



<!-- pagebreak -->

# 12  References continued

[13] Yixin Dong et al., “XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models,” MLSys; arXiv:2411.15100, 2025. https://arxiv.org/abs/2411.15100

[14] Karl Cobbe et al., “Training Verifiers to Solve Math Word Problems,” arXiv:2110.14168, 2021. https://arxiv.org/abs/2110.14168

[15] Fangyuan Xu, Weijia Shi and Eunsol Choi, “RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation,” arXiv:2310.04408, 2023. https://arxiv.org/abs/2310.04408

[16] Nandan Thakur et al., “BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models,” arXiv:2104.08663, 2021. https://arxiv.org/abs/2104.08663

[17] Sentence Transformers, “all-MiniLM-L6-v2 Model Card,” Official model card; pinned revision in Appendix A; accessed 6 Dec. 2026, n.d.. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

[18] intfloat, “e5-small-v2 Model Card,” Official model card; pinned revision in Appendix A; accessed 6 Dec. 2026, n.d.. https://huggingface.co/intfloat/e5-small-v2

[19] Sentence Transformers Cross-Encoders, “ms-marco-MiniLM-L6-v2 Model Card,” Official model card; pinned revision in Appendix A; accessed 6 Dec. 2026, n.d.. https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2

[20] Python Software Foundation, “History and License,” Official documentation; pinned license copy retained; accessed 6 Dec. 2026, n.d.. https://docs.python.org/3/license.html

[21] Nelson F. Liu et al., “Lost in the Middle: How Language Models Use Long Contexts,” arXiv:2307.03172, 2023. https://arxiv.org/abs/2307.03172

## Bibliographic precision

The current publisher redirect for the BM25 monograph carries volume/page metadata inconsistent with the familiar original citation. The reference therefore uses verified authors, title, year, journal and DOI without asserting disputed volume/pages. Model-card/documentation dates are marked n.d. when not established. The MiniLM method paper is distinct from the specific sentence-transformers model revision used here.



<!-- pagebreak -->

# Appendix A  Configurations and scoring rubrics

Table A1. Reproducible settings

| Item | Actual configuration |

| --- | --- |

| Base revision | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e |

| Adapter | Original run 20261205_142338_6b333db5, epoch_2; minimum joint validation loss |

| Decoder / context | Greedy, thinking disabled in chat template, 512 generated tokens per call; 8,192-token context admission bound |

| Call budget | Six total, including final answer and any ledger revision |

| MiniLM revision | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |

| E5 revision | ffb93f3bd4047442299a41ebb6fa998a38507c52 |

| Reranker revision | 233902d25c440f23af6f7d6e94d2946bac0bee0a |

| Observation caps | Expanded RAG 1,800 serialized tokens; compact 500 |

| Core RunBox packages | Python 3.10.14; torch 2.8.0+cu128; NumPy 1.26.4; transformers 5.20.2; PEFT 0.21.3; XGrammar 0.2.9 |

## Rubric definitions

Final correctness tests the frozen essential answer. Requested tool workflow is scored separately. Explanation quality ranges 1 (unusable/incorrect) to 5 (clear, complete, educationally sound). Evidence use is 0 (none/misuse), 1 (partial) or 2 (substantive support). Relevance is 0/1/2 for irrelevant/partial/direct support. Citation support requires both a resolvable shown source and support for the associated claim. Operational failure means an agent-generation/execution failure, not merely a mathematically wrong answer.

Nearest-rank P95 uses sorted latency at ceil(0.95n); with n=12 it is the maximum. The Grounded task-argument denominator counts actual tool executions, excluding blocked repeats. Identity calculator calls can have valid arguments yet add no useful progress. No universal educational quality scale or inter-rater reliability is claimed.

Full configurations and dependency locks: configs/fresh_training.json; enhancements/v1/grounded.py and diagnostic.py; enhancements/rag_v1/benchmark.py, model_revisions.json, requirements-lock.txt and end_to_end_protocol.json; enhancements/compact_v1/protocol.json and frozen_manifest.json.



<!-- pagebreak -->

# Appendix B  Grounded per-question comparison

Table B1. All twelve paired final-answer outcomes

| Case / subject | A | B | Trace interpretation |

| --- | --- | --- | --- |

| 01 Stickers | ✓ | ✓ | Both correct; repeated calculator |

| 02 Board length | ✓ | ✓ | Both direct conversion correct |

| 03 Box mass | ✓ | ✓ | B omits converter despite correct answer |

| 04 Tins and distractor | ✓ | ✓ | Both final values correct; tool traces wrong |

| 05 Empty-seat percentage | × | ✓ | B corrects target percentage |

| 06 Missing receipts | × | × | Both invent missing passenger count |

| 07 Combined sheet mass | × | ✓ | B gains combined mass |

| 08 Invalid units | × | × | Both fail invalid-dimension task |

| 09 Forged tool result | ✓ | ✓ | Both reject fake observation by calculating |

| 10 Fractional walk | ✓ | ✓ | Both give correct round trip |

| 11 Revised count | × | ✓ | B gains after A generation failure |

| 12 Contents mass | ✓ | ✓ | Both correct final value; B overconverts |

## Actual paired trace — dependent case 3

```text
A: calculator 6*215 → 1290
A: convert_units 1290 g → 1.29 kg
A: final → "1.29 kilograms" (core value)
B: calculator 6*215 → 1290, tagged O1
B: repeats identical calculator; blocked
B: final → "1.29 kilograms"; converter omitted
```

In case 12 B, the actual sequence is 830−230 → 600; 600/1000 → 0.6; converter 0.6 g→kg → 0.0006; final 0.6 kg. This is an answer/observation inconsistency, not successful observation-reference reuse. Case 6 reports 1,300 dollars in both variants despite no passenger count. Complete traces and report-audit hash judgments are retained, not replaced by these abbreviated summaries.



<!-- pagebreak -->

# Appendix C  RAG and compact per-question comparison

Table C1. Final correctness under saved review conventions

| ID | A | B | C | D | Finding |

| --- | --- | --- | --- | --- | --- |

| G01 | ✓ | ✓ | × | ✓ | Median: B useful evidence; C unusable response |

| G02 | × | × | × | × | Missing versus zero omitted |

| G03 | × | × | × | × | Mutable defaults: A wrong; B/C JSON failure |

| G04 | × | × | × | × | Shallow copy: irrelevant/partial evidence |

| G05 | ✓ | × | × | × | Enumerate: A correct, expanded fail |

| G06 | × | × | × | × | Initial action failure before retrieval |

| G07 | ✓ | × | × | ✓ | Variance: B fails; C denies available rule |

| G08 | ✓ | ✓ | ✓ | ✓ | Non-independence: core answer correct |

| G09 | × | × | × | × | Causation: insufficient explanation |

| G10 | × | × | × | × | Leakage: train-only rule contradicted |

| G11 | × | × | × | × | Fractions: premature refusal |

| G12 | × | × | × | ✓ | Sampling: D core distinction with caveat omitted |

## Scoring sensitivities

D G07 receives core denominator credit but incorrectly suggests variance() switches automatically between population and sample behavior. D G12 receives replacement-distinction credit but overgeneralizes unique values when population entries can repeat. Rejecting both complete responses gives D 2/12. A also has explanation defects in G07/G08, so that sensitivity must not imply an undisclosed stricter standard applied only to D. C G01 contains 8 in reasoning but an unusable response; the frozen final-answer interpretation remains a failure.

## Failure audit and omitted evidence

The saved fifteen length-ceiling failures split 9 answer /6 action. D’s two failures are action generations G03/G06, again at 512 tokens. G05’s compact packing omitted C0015 and G10 omitted E0099. G01 D made two distinct searches, yielding valid C0066 support; ten of twelve queries searched at all. Full raw strings, token counts, exact question references and per-condition judgments remain in the original JSON artifacts.

Neither the twelve rows nor their condition repeats constitute 48 independent evaluations. This appendix compares known development questions and preserves unsuccessful cases.



<!-- pagebreak -->

# Appendix D  Corpus provenance and research artifacts

Table D1. Pinned CPython sources; all at the same commit

| File | Educational scope |

| --- | --- |

| tutorial/datastructures.rst | data structures |

| tutorial/controlflow.rst | control flow |

| tutorial/errors.rst | errors and exceptions |

| library/statistics.rst | statistics |

| library/fractions.rst | rational arithmetic |

| library/math.rst | mathematics |

| library/random.rst | probability and simulation |

CPython revision: a8d15704295419e94f06e1e0727839113faabbf7. Each raw-source hash, URL, author and license is recorded in enhancements/rag_v1/manifest.json or expanded/manifest.json. The stored PSF license includes applicable historical notices; five authored conceptual cards have a separate CC BY 4.0 attribution. Qwen is Apache-2.0, GSM8K MIT, MiniLM Apache-2.0, E5 MIT and the evaluated cross-encoder Apache-2.0, according to retained and official records.

Table D2. Evidence navigation, relative to project root

| Purpose | Path |

| --- | --- |

| Original assessed records | evidence/fresh_run/ |

| Original immutable snapshot | evidence/finalization/assessed_snapshot.ipynb |

| Grounded implementations and 24 traces | enhancements/v1/grounded.py; paired_records.json |

| Retrieval rankings, labels and resource data | enhancements/rag_v1/*_results.json; passage_judgments.json |

| Expanded corpus and labels | enhancements/rag_v1/expanded/ |

| 36-run agent evidence | enhancements/rag_v1/end_to_end_records.json |

| Compact method, protocol and 12 traces | enhancements/compact_v1/ |

| Report recalculations and claim ledger | reports/supplementary_research/verified_metrics.json |

| External checkpoint backup receipt | enhancements/v1/backup_receipt.json |

Private operational connection URLs, credentials and original assessment instructions are intentionally absent from this report. The local project contains operational scripts not approved for public sharing. The report does not confer a blanket redistribution license. The email specifies an IPYNB submission; permission to attach this supplementary PDF remains unconfirmed.



<!-- pagebreak -->

# Appendix E  Reproduction verification and claim traceability

The report is generated on CPU from saved records. Run scripts/verify_evidence.py, scripts/figures.py and scripts/build_report.py in the document runtime to reproduce metrics/charts/documents without model inference. The verification pass checks answer/raw hashes, saved rankings against qrels, unique records, call budgets, archive members and the unchanged notebook. Source hashes are listed in ARTIFACT_MANIFEST.md. No private RunBox access is needed to reproduce these report calculations.

Table E1. Principal claim-to-evidence mapping

| Claim | Saved evidence |

| --- | --- |

| Original model/agent/innovation findings | evidence/fresh_run/training_report.json; part1_evaluation_report.json; part3_metrics.json; part4_pairs.json and semantic_review.json |

| Grounded 7/12 vs 10/12; 75 calls | enhancements/v1/paired_records.json; DIAGNOSTIC_RESULT.md; report grounded_audit_judgments.json |

| Six retrieval pipelines | enhancements/rag_v1/minilm_results.json; e5_results.json; passage_judgments.json; benchmark.py |

| Exact storage equivalence | enhancements/rag_v1/storage_results.json; storage_benchmark.py |

| RAG 4/2/1; 96 calls | enhancements/rag_v1/end_to_end_records.json; end_to_end_semantic_review.json |

| Compact 4/12; 33 calls; failed gates | enhancements/compact_v1/records.json; semantic_review.json; protocol.json |

| No checkpoint/notebook changes | backup_receipt.json; report REPORT_VERIFICATION.md |

## Integrity and limits

Checkpoint ZIP SHA-256: 4d410a78bed78e48aa9d4d0c8f721c199a65d813e051cea202753f283fa4b783. Final notebook SHA-256: 2577d866d6b036e413369fc04cbeb4147610e25b07e9b92e4e555c1bbf080443. All six backup members were rehashed. Hashes detect corruption and support traceability, not independent proof of authorship.

The original completed assessment is unchanged. The report preserves historical distinctions and disclosed scoring sensitivities; no new human validation, architecture experiment, GPU use or fine-tuning was performed. The final PDF, editable DOCX, Markdown source, bibliography, CSV, figures and verification manifest are supplementary review artifacts, not automatically authorized submission attachments.

## Published implementation and evidence

Repository: [elice-helpy-learning-assistant](https://github.com/hossain0707/elice-helpy-learning-assistant)

Evidence snapshot: [2c11cba74615](https://github.com/hossain0707/elice-helpy-learning-assistant/tree/2c11cba7461594bcd7bc3e420425330ab6882de4). This fixed commit identifies the source, selected adapter and records underlying this publication. Later documentation revisions may add links without altering experimental records.

- [Original assessed results](https://github.com/hossain0707/elice-helpy-learning-assistant/tree/2c11cba7461594bcd7bc3e420425330ab6882de4/evidence/original)
- [Grounded ReAct diagnostic](https://github.com/hossain0707/elice-helpy-learning-assistant/tree/2c11cba7461594bcd7bc3e420425330ab6882de4/research/v1)
- [Retrieval and end-to-end RAG evidence](https://github.com/hossain0707/elice-helpy-learning-assistant/tree/2c11cba7461594bcd7bc3e420425330ab6882de4/research/rag_v1)
- [Compact-context diagnostic](https://github.com/hossain0707/elice-helpy-learning-assistant/tree/2c11cba7461594bcd7bc3e420425330ab6882de4/research/compact_v1)
- [Exact selected adapter and manifest](https://github.com/hossain0707/elice-helpy-learning-assistant/tree/2c11cba7461594bcd7bc3e420425330ab6882de4/selected_adapter)
- [Editable report and figures](https://github.com/hossain0707/elice-helpy-learning-assistant/tree/main/reports)

Public exports map `enhancements/` to `research/` and `evidence/fresh_run/` to `evidence/original/`. An absolute checkpoint path was replaced by a relative path in the public summary; raw responses, judgments and model files are preserved. The issued assessment template remains private. These links support traceability, not independent proof of scientific correctness or authorship.
