# Helpy — Educational AI Research Prototype

**Proposed tag:** v1.0.0 · **Status:** unpublished proposal · **Candidate package:** 1.0.0rc1

Helpy brings together parameter-efficient fine-tuning, executable educational tools and controlled small-model agent research in a traceable Python project.

## Included

- Exact selected epoch-2 Qwen3-1.7B LoRA adapter and tokenizer, protected by six original SHA-256 hashes. Two completed training epochs, 786 updates and minimum joint-validation-loss selection are recorded.
- Retained Variant A ReAct agent with structured action/answer generation, three deterministic tools, complete traces and a six-total-model-call budget.
- Optional Evidence Ledger Revision constrained to the same remaining call budget.
- Explicit checkpoint-based inference, pinned public base revision, hardware-aware loading and intentionally opt-in training reproduction.
- Original training and evaluation evidence, editable research report and public review notebook.
- Grounded ReAct, six retrieval pipelines, NumPy/FAISS/Qdrant comparisons, expanded-corpus RAG and compact-context research, including unsuccessful results.
- Corrected research condition labels, question-set/workload distinctions, self-contained inference installation commands and stronger offline evidence verification.

## Results and limitations

Mathematical validation perplexity fell from 13.631514 to 1.719653; raw output-format compliance rose from 28/40 to 39/40. Strict source-answer agreement was 30/40 for the base and 29/40 for the adapter; the post-hoc resolved subset remained 29/37 for both. These validation results do not establish general mathematical improvement. Semantic judgments are AI-assisted and evaluation sizes are small.

Supplementary improvements did not satisfy the adoption criteria, so the selected agent remains unchanged. This is a research prototype, not a validated autonomous tutor or high-stakes system.

## Reproducibility

The repository provides deterministic tests, CPU-only evidence verification, an exact checkpoint manifest, explicit inference loading and intentionally opt-in training reproduction. The editable report and machine-readable records preserve successes, limitations and unsuccessful research directions.

The verification record distinguishes fresh installation and offline checks from historical CUDA/BF16 and CPU/FP32 compatibility evidence. No GPU inference or training was repeated for this documentation release. See [verification scope](REPRODUCIBILITY_REVIEW.md) and [third-party attribution](../licenses/PROJECT_NOTICES.md).
