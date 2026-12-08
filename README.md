# Helpy — Intelligent Educational AI Assistant

A research-driven educational assistant built around **Qwen3-1.7B LoRA fine-tuning**, bounded ReAct orchestration and executable tools. The project connects model adaptation, structured generation, controlled evaluation and resource-aware retrieval research in one inspectable Python repository.

![Python](https://img.shields.io/badge/Python-3.10_to_3.12-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c)
![PEFT](https://img.shields.io/badge/Adaptation-LoRA-007e87)
[![CPU checks](https://github.com/hossain0707/elice-helpy-learning-assistant/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/hossain0707/elice-helpy-learning-assistant/actions/workflows/verify.yml)
![Scope](https://img.shields.io/badge/Scope-research_prototype-56677d)

**[Model on Hugging Face](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA) · [Model card](model_card.md) · [Research report](reports/Helpy_Supplementary_Engineering_Research_Report.pdf) · [Evidence guide](docs/evidence-guide.md)**

**[Complete viewable notebook](notebook/Elice_Helpy_Learning_Assistant.ipynb) ? [Self-contained submission download](notebook/Elice_Helpy_Learning_Assistant_SELF_CONTAINED.ipynb)**

![Helpy workflow](assets/helpy-workflow-v2.gif)

## Engineering highlights

- **Parameter-efficient adaptation:** 3,211,264 trainable LoRA parameters; two completed epochs and 786 optimizer updates; best checkpoint selected by full joint validation loss.
- **Model-driven action selection:** the same fine-tuned model chooses tool actions and generates final answers, with schema-constrained JSON and explicit observations.
- **Deterministic tools:** restricted arithmetic, dimensional unit conversion and teaching-note search, with validated inputs and execution traces.
- **Bounded execution:** six shared model calls per query, duplicate-action protection and explicit operational-failure records.
- **Evidence-led research:** paired Grounded ReAct diagnostics, six retrieval pipelines, three vector-storage implementations and compact-context testing.
- **Portable artifacts:** exact adapter/tokenizer preservation, CPU-only integrity checks, a pinned public base revision and opt-in training reproduction.

## System architecture

```mermaid
flowchart LR
    Q[Educational question] --> M[Fine-tuned Qwen3-1.7B]
    M --> S[Validated action JSON]
    S --> T{Executable tools}
    T --> C[Restricted calculator]
    T --> U[Dimensional converter]
    T --> K[Eight-note lexical search]
    C --> O[Recorded observations]
    U --> O
    K --> O
    O --> M
    M --> A[Answer and complete trace]
    A -. optional remaining budget .-> E[Evidence Ledger Revision]
```

The selected controller (**Variant A** in the experimental records) allows at most five action generations plus a final answer within the six-call budget. The optional Evidence Ledger Revision uses only remaining calls. The model and tools are separate components: the adapter alone does not execute tools. See [architecture and boundaries](docs/architecture.md).

## Key verified achievements

| Measurement | Base Qwen3-1.7B | Selected LoRA checkpoint |
|---|---:|---:|
| Mathematical validation perplexity ↓ | 13.631514 | **1.719653** |
| ROUGE-L F1, mean ± sample SD | 0.419369 ± 0.103556 | **0.498389 ± 0.140386** |
| Raw target-format compliance | 28/40 | **39/40** |
| Strict source-answer agreement | **30/40** | 29/40 |
| Correct on resolved mathematical references | 29/37 | 29/37 |
| Explanation judged correct | 29/40 | 26/40 |

Perplexity uses all 1,495 mathematical validation records; generated metrics use 40 fixed validation cases. The 37-case result is a post-hoc source-ambiguity sensitivity, not a replacement for the full sample. Semantic judgments are AI-assisted. Fine-tuning improved loss, lexical overlap and formatting **without demonstrating improved mathematical correctness**. [Full definitions, denominators and limitations](model_card.md#recorded-evaluation).

## Quick start

From a fresh checkout:

```bash
git clone https://github.com/hossain0707/elice-helpy-learning-assistant.git
cd elice-helpy-learning-assistant
python -m venv .venv
# Activate: Windows PowerShell .venv\Scripts\Activate.ps1
# Activate: macOS/Linux source .venv/bin/activate
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
python scripts/verify_evidence.py
python scripts/verify_publication.py
```

These checks require no model download, inference or training. They verify software contracts and the integrity and consistency of recorded evidence, not independent semantic truth.

### Explicit live inference

This is a self-contained installation path; it does not rely on first running the audit commands:

```bash
# Install the PyTorch 2.8.0 wheel appropriate for your hardware first.
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m helpy "Calculate the total for 11 envelopes with 32 stickers each." --adapter selected_adapter --output trace.json
```

The loader verifies the adapter before use, downloads only the pinned public base if uncached, and selects CUDA/BF16, CUDA/FP16 or CPU/FP32 as supported. It checks free memory and supports `--device cpu`. No base-only substitution or automatic fine-tuning occurs. Original compatibility evidence covers CUDA/BF16 on A100 MIG and a CPU/FP32 smoke query; alternate-GPU FP16 fallback is implemented but unverified. See [hardware and reproduction](docs/reproduction.md).

## Actual inference demonstration

The following is an excerpt from **saved execution**, not a new run or a promised response to the quick-start command. Source: [Grounded diagnostic, retained Variant A, case 1](research/v1/paired_records.json).

```text
Question: We have 11 envelopes with 32 stickers each. Calculate the total.
Model action: calculator({"expression": "11*32"})
Executed observation: {"ok": true, "result": {"expression": "11*32", "value": 352}}
Next action: the model repeats the same call; the controller blocks execution.
Termination: repeat_guard
Final answer: <reasoning>The total number of stickers is 352</reasoning>
              <response>352</response>
Model calls: 3 | recorded latency: 5.085 seconds
```

This example demonstrates genuine tool execution and a correct final value while retaining the repeated-action defect. The raw record contains all action rationales, observations, generated strings and timing. New executions must be scored against their own outputs.

## Fine-tuned model

[**Helpy-Qwen3-1.7B-LoRA**](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA) adapts the pinned Qwen3-1.7B base using rank-16 LoRA on `q_proj` and `v_proj`. Training combines cleaned GSM8K mathematical examples and project-authored tool-use turns, with assistant-token masking, a 512-token limit and seeded grouped splitting.

The [model card](model_card.md) documents training data, benchmark definitions, model loading, hardware and limitations. The Hugging Face publication preserves the exact model/tokenizer files and retains the original checkpoint README separately for provenance. [Checkpoint packaging details](docs/evidence-guide.md).

## Research and experimental methodology

The supplementary investigations compare changes under controlled conditions, retain raw traces and hash-bound assisted judgments, and use predefined adoption criteria. The retained application remains Variant A.

| Study | Engineering contribution | Evidence |
|---|---|---|
| Grounded ReAct | Paired action/reference-protocol comparison | 24 runs / 75 calls on 12 questions |
| Retrieval pipelines | BM25, MiniLM dense/hybrid/reranked and E5 dense/hybrid | Six pipelines; fixed 84-passage corpus |
| Vector storage | NumPy exact search, FAISS and Qdrant local | Neighbor equivalence, index size and query cost |
| End-to-end RAG | Original eight-note lexical, expanded BM25 and expanded MiniLM hybrid | 36 runs / 96 calls on another 12 questions |
| Compact context | Deterministic evidence selection and token-budget control | 12 runs / 33 calls, reusing RAG questions |

The supplementary workload is **72 agent runs and 204 model calls across two distinct 12-question agent development sets**. Compact-context testing reuses the RAG set; neither condition repeats nor workload totals are independent evaluation questions. The separate passage-retrieval benchmark also has its own frozen queries. No pooled cross-set accuracy or general superiority is claimed.

The enhanced reference and retrieval conditions did not meet the educational adoption criteria; the selected agent remains unchanged. Detailed methods, results, regressions and unsuccessful approaches remain in the **[editable DOCX](reports/Helpy_Supplementary_Engineering_Research_Report.docx)**, [PDF](reports/Helpy_Supplementary_Engineering_Research_Report.pdf), [Markdown](reports/Helpy_Supplementary_Engineering_Research_Report.md), [comparison CSV](reports/EXPERIMENT_SUMMARY.csv) and [research directories](research/).

## Repository structure

```text
src/helpy/          # selected agent, tools, loader and optional ledger revision
selected_adapter/  # six immutable checkpoint files and original integrity record
training/          # explicit opt-in training reproduction
configs/           # measured training configuration
evidence/original/ # recorded experiments and semantic judgments
research/          # supplementary protocols, traces, corpora and comparisons
reports/           # editable report, PDF, charts and machine-readable summaries
notebook/          # viewable and self-contained public implementation notebooks
docs/              # architecture, model card, reproduction and audit documents
scripts/           # CPU-only integrity and publication checks
tests/             # deterministic application and verification tests
```

## Reproducibility and verification

- **Exact artifacts:** all six selected checkpoint members retain their original SHA-256 values; no full base weights are bundled.
- **Evidence audit:** file hashes, raw-generation hashes, answer/review bindings, supplementary call budgets, retrieval metric recomputation and checkpoint-selection arithmetic are checked by [verify_evidence.py](scripts/verify_evidence.py). [Exact coverage and exclusions](docs/evidence-guide.md).
- **Complete notebook:** [Elice_Helpy_Learning_Assistant.ipynb](notebook/Elice_Helpy_Learning_Assistant.ipynb) preserves recorded evidence and restores the exact adapter in default INFERENCE mode. REPORT avoids model loading; REPRODUCE requires intentional training authorization.
- **Self-contained download:** [embedded-adapter notebook](notebook/Elice_Helpy_Learning_Assistant_SELF_CONTAINED.ipynb). Both public copies contain setup fixes and reviewer guidance from the [8 December review](docs/SETUP_UPDATE_20261208.md); saved model outputs and scores are unchanged.
- **Training reproduction:** `training/reproduce.py` requires `--authorize-training`. New execution requires its own semantic review. No training starts during installation, import, tests, CI or inference.
- **Publication checks:** [verification report](docs/REPRODUCIBILITY_REVIEW.md) separates checks run for this proposal from historical GPU/CPU compatibility and published-main CI.

Package version: **1.0.0rc1**. The CI badge tracks the published `main` branch. [Verification scope](docs/REPRODUCIBILITY_REVIEW.md) ? [Release notes](docs/RELEASE_NOTES_v1.0.0.md).

## Limitations

This research prototype is not validated as an autonomous tutor, grading authority or high-stakes system. Quantity interpretation, missing inputs, tool planning, explanation correctness and grounding remain limitations. Better formatting and retrieval relevance do not imply better answers. Evaluation is small and assisted; pretraining contamination and broad generalization are unresolved. [Full limitations and failure analysis](reports/Helpy_Supplementary_Engineering_Research_Report.pdf).

## Author and citation

**MD NAJMUL HOSSAIN** · AI Research and LLM/Agent Engineering

Use [CITATION.cff](CITATION.cff) and cite the exact commit when discussing recorded experiments. AI-assisted implementation, research synthesis and semantic review are disclosed; no independent human adjudication is claimed.

```bibtex
@software{hossain_helpy,
  author = {Hossain, Md Najmul},
  title = {Helpy Intelligent Educational AI Assistant},
  year = {2026},
  url = {https://github.com/hossain0707/elice-helpy-learning-assistant},
  note = {Cite the exact reviewed repository commit}
}
```

## Licensing and attribution

Original project material has the terms in [LICENSE](LICENSE). The Qwen-derived adapter/tokenizer follows applicable Apache-2.0 terms; GSM8K is MIT; CPython documentation and authored educational cards retain their respective notices. See [third-party attribution](licenses/PROJECT_NOTICES.md) and [NOTICE.md](NOTICE.md).

**Elice** names and trademarks belong to Elice, Inc. Helpy is an independent research project and implies no endorsement. Third-party material retains its original rights. The [publication audit](docs/SECURITY_PUBLICATION_AUDIT.md) documents sharing constraints and verification limits.
