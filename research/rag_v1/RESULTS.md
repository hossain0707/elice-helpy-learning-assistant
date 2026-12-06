# CPU educational retrieval results

Completed on 6 December 2026. Twelve original queries,84 fixed passages, graded passage-level relevance and K=1,3,5. Full per-query rankings and metrics are in the result JSON files. Labels are single AI-assisted judgments prepared before neural rankings. They replace the retained provisional anchor labels. No independent human adjudication or held-out generalization claim.

| Pipeline | Recall@3 | MRR | nDCG@3 | Mean query ms |
|---|---:|---:|---:|---:|
| BM25 | 0.7681 | 0.9167 | 0.8482 | 0.999 |
| MiniLM dense | 0.6889 | 0.8750 | 0.7512 | 26.222 |
| MiniLM hybrid RRF | 0.6639 | 0.9583 | 0.8134 | 27.476 |
| Hybrid + MiniLM-L6 reranking | 0.7097 | 1.0000 | 0.8865 | 2560.454 |
| E5 dense | 0.3264 | 0.6731 | 0.4646 | 28.195 |
| E5 hybrid RRF | 0.6681 | 0.8611 | 0.7832 | 28.902 |

BM25 is the selected default for the next bounded agent comparison. It has the highest Recall@3, requires no query encoder, and avoids the reranker's approximately 2.56 second CPU cost. Reranking has the best graded nDCG@3 and MRR, so retain it as an optional higher-cost candidate. This is a development selection on 12 queries, with no statistical superiority claim. E5 underperforms on this protocol. Model-card benchmark results did not transfer automatically to these RST passages.

MiniLM and E5 use their documented pooling/configuration with the E5 query/passage prefixes. Long text is represented by normalized mean aggregation of overlapping token-window embeddings. Reranking uses the maximum score over windows. These choices avoid dropping passage tails but introduce dilution/max-score biases. They are not necessarily optimal settings for either model. The model tokenizer emitted long-input warnings while token IDs were enumerated before windowing; model forward passes used bounded windows and completed successfully.

## Separate corpus expansion

The expanded condition has187 passages. It retains the original 84 text-equivalent text records, adds 98 CPython mathematics/probability API/section blocks and five original attributed conceptual cards. The new documents cover rational arithmetic, mathematics, probability/simulation and introductory data-science concepts. This remains a compact introductory corpus, not comprehensive subject coverage. License notices, author/source/revision and raw hashes are retained. Initial 84 chunks preserve raw text but sometimes separate definitions and examples. Added chunks preserve complete API/section blocks; embedding windows do not change the stored source text.

| Query group | Method | Recall@3 | MRR | nDCG@3 |
|---|---|---:|---:|---:|
| Original12 | bm25 | 0.6931 | 0.9167 | 0.7794 |
| Original12 | dense | 0.6722 | 0.8750 | 0.7383 |
| Original12 | hybrid | 0.6139 | 0.9583 | 0.7529 |
| New coverage6 | bm25 | 0.9444 | 1.0000 | 0.9270 |
| New coverage6 | dense | 0.9444 | 1.0000 | 0.9609 |
| New coverage6 | hybrid | 1.0000 | 1.0000 | 1.0000 |

Expansion lowers original-query BM25 nDCG@3 from 0.8482 to 0.7794 as added mathematical material competes with relevant passages. Hybrid is strongest on the six added coverage queries, which are directly related to the new sources. Report these groups separately. The six queries were written after the expanded corpus was prepared and have no prior independent use. They are coverage probes rather than an unbiased sample of student questions.

## Storage and resource evidence

| Store | Vector/index bytes | Mean probe ms |
|---|---:|---:|
| numpy | 129024 | 0.0435 |
| faiss | 129069 | 0.0618 |
| qdrant | 356944 | 0.8374 |

All three stores returned the same top-three sets on 12 vector equivalence probes. NumPy exact cosine is selected if dense retrieval is used. The84 ? 384 float32 matrix requires129,024 bytes. FAISS FlatIP and local Qdrant provide no quality advantage on identical exact vectors here. Probe latency excludes text encoding, which dominates dense retrieval. Qdrant disk bytes are after close. The benchmark does not evaluate large-scale concurrency or approximate indexes.

BM25 is implemented with rank-bm25. MiniLM embedding build took20.47seconds, expanded build30.72seconds. MiniLM parameter storage is86.64MiB. Measured process resident memory at condition completion is644.66MiB for the shared MiniLM/reranker condition and758.04MiB for the E5 condition. These are shared-process snapshots rather than isolated per-model peaks. Four PyTorch threads, CPU execution. Full package versions and machine details are recorded in requirements-lock.txt and benchmark_environment.json. Model revisions are pinned in model_revisions.json. Downloads/cold load are excluded from query latency. Cross-encoder latency was measured once per query; other pipelines use median-of-three warm repetitions.

## Integration and next workload

The prepared KnowledgeSearch callable accepts query:str and returns at most three dictionaries containing id,title,text,source_url and section_identifier. BM25Index avoids a dense model in the live query path. Bind only the search tool in a supplementary Variant A instance. Use the real Qwen tokenizer and a1,800 token observation budget. Preserve complete passages and skip any that cannot fit. Action schema, calculator, converter, selected checkpoint and total six-call budget remain the existing ones. Citation metadata is evidence for later answer review, not automatic faithfulness certification.

Proposed generative comparison is 12 new retrieval-dependent questions across three conditions: original authored notes, expanded BM25 and expanded MiniLM hybrid. Total 36 runs, maximum 216 model calls, one loaded epoch-2 model, sequential on the allocated RunBox GPU. Prior diagnostic means imply roughly4–5minutes of generation if context/call patterns are similar; longer retrieved contexts can increase this. Expanded BM25 observed CPU query cost is about1–2ms and hybrid about 21 ms locally, not a RunBox timing guarantee. Freeze questions, references, answer/citation scoring and acceptance criteria before inference. Report correctness, tool workflow, citations, unsupported claims, false abstention, calls, latency and GPU memory. No generative experiment has been started.

## Compatibility and limitations

The existing selected fine-tuned model remains the proposed semantic decision/answer backbone. Three genuine tools and six total calls are maintained. Original notebook structure, assessed results, Variant B's 24 records and verified adapter backup are preserved. End-to-end improvements are untested. Before wider adoption, use new questions and review judgments, retain all failures, and re-run affected assessment demonstrations/evaluations if the assessed agent is ever replaced.

Integration preparation passed18actual pinned Qwen tokenizer checks. Maximum returned observation1796tokens within1800, all text identical to stored passages. This verifies context packaging, not live agent generation. Expanded BM25 standalone index serialized bytes170800, build0.297seconds, process RSS38604800bytes.
