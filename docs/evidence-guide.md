# Evidence guide

The completed assessment and supplementary studies are recorded evidence. This unpublished presentation proposal changes documentation, audit tooling and release metadata, not model behavior or experimental judgments.

## Start here

- [Research report PDF](../reports/Helpy_Supplementary_Engineering_Research_Report.pdf), [editable DOCX](../reports/Helpy_Supplementary_Engineering_Research_Report.docx) and [comparison CSV](../reports/EXPERIMENT_SUMMARY.csv).
- `evidence/original/`: original training, 80 paired model generations, 30 assessed/follow-up agent records, 10 innovation pairs and semantic review.
- `research/v1/`: 24 Grounded ReAct records on a 12-question set; optional evidence references were never exercised.
- `research/rag_v1/`: fixed-corpus passage judgments, six retrieval pipelines, three storage implementations and 36 end-to-end runs on another 12-question set.
- `research/compact_v1/`: 12 compact-context runs reusing the RAG questions. Not an independent evaluation.
- `selected_adapter/`: exact six original checkpoint members plus the original integrity record. The generated README is intentionally immutable; see the separate [publication model card](../model_card.md).

## Correct interpretation of conditions and counts

Grounded A/B uses one twelve-question development set. RAG A/B/C uses a different twelve-question set; compact D reuses RAG questions. Thus 72 supplementary runs and 204 calls are workload counts across conditions, not 72 independent questions, and not all repeats of one twelve-question set. Passage retrieval uses its own frozen relevance queries.

End-to-end retrieval conditions, as frozen in `research/rag_v1/end_to_end_protocol.json`:

| Condition | Retrieval and corpus |
|---|---|
| A | Original eight-note lexical retrieval |
| B | Expanded 187-passage corpus with BM25 |
| C | The same expanded corpus with MiniLM dense/BM25 hybrid RRF |
| D (later diagnostic) | Compact deterministic BM25 evidence presentation, reusing RAG questions |

A-to-B changes corpus and algorithm. B-to-C holds the corpus constant. D changes evidence selection/presentation and length; it does not isolate length alone. No cross-question-set correctness pool or claim of independent generalization is justified.

## Implemented verification coverage

`python scripts/verify_evidence.py` is read-only and CPU-only. It checks:

1. Every entry in the release manifest and all six original checkpoint hashes.
2. Unique supplementary record keys, per-query six-call bounds and study totals of 24/36/12 runs and 75/96/33 model calls.
3. Every saved supplementary raw-generation SHA-256; answer hashes where present.
4. Grounded whole-record judgment bindings; RAG and compact answer-to-judgment bindings.
5. The original corpus hash associated with passage labels, accounting explicitly for the documented CRLF-to-LF export.
6. All 72 saved ranking rows for six retrieval pipelines: Recall@3, MRR and nDCG@3 recomputed from the frozen grades. This verifies stored calculations, not the scientific correctness/completeness of the grades or ranking reproducibility from a model.
7. The 80 Part 1 output/review bindings, 30 Part 3 record/answer bindings and 10 Part 4 paired-review bindings.
8. Minimum joint-validation-loss selection, perplexity-from-loss and optimizer-update arithmetic.

It does **not** rerun inference, retrain, independently adjudicate semantics, recreate embeddings, recompute ROUGE from tokenization, reconstruct omitted private notebook snapshots, or establish sharing permission. Source prompt hashes cannot be independently reproduced where the full serialized prompt is absent.

`python scripts/verify_publication.py` checks links in the main documentation set, SVG XML, Mermaid source presence, notebook syntax/saved errors, source syntax, PDF header, DOCX structure and version consistency. It is not a full PDF accessibility certification or browser rendering test. The deterministic unittest suite separately covers tools, the shared call budget and integrity failures.

## Historical statuses and export provenance

Some original `status`, `manual_review` or `pending` strings describe the time when numerical outputs were first saved. They are frozen source evidence. The finalized judgments are in `evidence/original/semantic_review.json` and `part1_semantic_metrics.json`. These later records complete the review; the earlier strings must not be read as the current project status, nor rewritten for cosmetic reasons.

Historical report paths map `enhancements/` to `research/` and `evidence/fresh_run/` to `evidence/original/`. The private assessment notebook remains excluded. See `evidence/EXPORT_NOTES.json` for the original export note and [normalization supplement](PUBLICATION_NORMALIZATION.md) for the additional line-ending finding. No model-generated text or semantic judgment was improved during this proposal.

The report's pre-publication notebook checksum remains historical; the previously added publication-link cell has its own receipt in `docs/PUBLICATION_VERIFICATION.md`. The current refinement does not alter either notebook or report.
