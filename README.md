# Helpy · Intelligent Educational Agent

An evidence-led educational assistant built with **Qwen3-1.7B + LoRA**, a bounded ReAct agent, and three executable tools. This repository contains the implementation, exact selected adapter, editable research report and inspectable experimental evidence.

![Python](https://img.shields.io/badge/Python-3.10–3.12-blue) ![Checkpoint](https://img.shields.io/badge/Checkpoint-SHA256_verified-008577) ![Status](https://img.shields.io/badge/Scope-research_prototype-orange)

> Independent candidate project. This is not an official Elice product. Experimental failures are preserved; a clean software structure does not establish production-level answer reliability.

## Workflow

![Animated workflow illustration](assets/workflow.gif)

*Architecture illustration, not live telemetry. No model or experimental results are simulated by this animation.*

```mermaid
flowchart LR
    U[Student question] --> A[Fine-tuned Qwen3 ReAct · Variant A]
    A --> V[Action schema validation]
    V --> T{Tool selection}
    T --> C[Restricted calculator]
    T --> K[Teaching-note search]
    T --> D[Dimensional unit conversion]
    C & K & D --> O[Actual observations]
    O --> A
    A --> F[Helpy answer + execution trace]
    F -. optional .-> E[Evidence Ledger Revision]
```

The complete workflow shares a maximum **six model calls**. The original assessed Variant A remains the selected agent. Grounded references and expanded RAG were investigated and **not adopted**.

## Start with the offline audit

```bash
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
python scripts/verify_evidence.py
```

These commands check deterministic tools, the controller budget, checkpoint integrity and saved-run evidence. They do not load a model, download weights or train.

## Run actual inference

```bash
python -m pip install -r requirements.txt
python -m helpy "Convert 1290 grams to kilograms using the unit tool." --adapter selected_adapter --output trace.json
```

The runtime verifies every adapter hash, downloads the pinned public base only if it is not cached, and selects CUDA/BF16, CUDA/FP16 or CPU/FP32 as supported. CPU loading requires at least 12 GiB available RAM. Use `--device cpu` to request CPU explicitly. Unsupported hardware fails clearly; the base model is never silently substituted for the adapter. See [reproduction instructions](docs/reproduction.md).

## Inspect the evidence

| Resource | Contents |
|---|---|
| [Review notebook](notebooks/Helpy_Review.ipynb) | Recorded evidence with optional explicit live execution |
| [Editable report](reports/Helpy_Supplementary_Engineering_Research_Report.docx) · [PDF](reports/Helpy_Supplementary_Engineering_Research_Report.pdf) · [Markdown](reports/Helpy_Supplementary_Engineering_Research_Report.md) | Methods, results, unsuccessful approaches, limitations and references |
| [Original results](evidence/original/) | Fresh assessed training, evaluation and semantic review |
| [Grounded ReAct](research/v1/) | 24 paired diagnostic records |
| [RAG comparison](research/rag_v1/) | Six retrieval pipelines, storage comparisons and 36 agent runs |
| [Compact context](research/compact_v1/) | Final 12-run development diagnostic |
| [Evidence guide](docs/evidence-guide.md) | Provenance, path mapping and interpretation |

### What the experiments established

| Development comparison | Correct answers | Decision |
|---|---:|---|
| Grounded A → B | 7/12 → 10/12 | Not adopted: reference mechanism unused; dependent workflows regressed |
| Original / initial BM25 / expanded BM25 | 4/12 / 2/12 / 1/12 | Better retrieval did not produce a better educational agent |
| Compact BM25 | 4/12 | Operational improvement; educational adoption criteria failed |

The supplementary studies contain **72 runs and 204 model calls**, reusing 12 development questions. These are not 72 independent evaluation questions. Semantic judgments are AI-assisted and not independent human ground truth. Full denominators, traces and retention results are available in the report.

## Repository layout

```text
src/helpy/          # importable assessed agent, tools, loader and innovation
selected_adapter/  # exact six selected files + integrity manifest
training/          # explicit, opt-in training reproduction
configs/           # reproducible training configuration
evidence/original/ # original experimental records
research/          # preserved supplementary investigations
reports/           # editable report, PDF, tables and source figures
notebooks/         # public evidence review notebook
docs/              # architecture, reproduction and evidence guide
scripts/           # CPU-only integrity verification
tests/             # deterministic contract checks
```

## Training and scope

Training reproduction is retained in `training/reproduce.py` and requires the explicit `--authorize-training` flag. It is never started by imports, tests, CI or inference. The measured training environment was an A100 MIG 3g.40gb allocation (39.5 GiB), eight accessible logical CPUs and 96 GiB RAM. Other training configurations are not claimed verified.

The selected epoch-2 LoRA checkpoint is immutable evidence. Training improved loss and formatting; it did not establish an aggregate mathematical-accuracy improvement. Retrieval, numerical grounding, missing inputs and tool planning remain limitations. See [model card](model_card.md), [architecture](docs/architecture.md), [security](SECURITY.md) and [license notices](NOTICE.md).

## Attribution and sharing

Created by **MD NAJMUL HOSSAIN**. AI-assisted engineering and review are disclosed in the report. Qwen3 is licensed under Apache 2.0; GSM8K and educational source licenses are retained in [licenses](licenses/) and the corpus manifests.

The issued assessment notebook, recruitment correspondence, private workspace addresses, credentials and full base-model weights are intentionally excluded. The separately submitted assessment notebook is the primary assessment deliverable; this repository supports evidence inspection.

**Elice** and its brand assets belong to Elice, Inc. ©2016–2026 Elice, Inc. All rights reserved for those assets. This notice does not assign ownership of independent project code to Elice. [Official brand resources](https://elice.io/en/resources/brand). Project reuse terms are in [LICENSE](LICENSE).
