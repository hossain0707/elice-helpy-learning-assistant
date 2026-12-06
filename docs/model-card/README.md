---
language:
- en
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model:
- Qwen/Qwen3-1.7B
base_model_relation: adapter
datasets:
- openai/gsm8k
tags:
- lora
- qwen3
- education
- tool-use
- research-prototype
- text-generation
model-index:
- name: Helpy-Qwen3-1.7B-LoRA
  results: []
---

# Helpy-Qwen3-1.7B-LoRA

**A Qwen3-1.7B LoRA fine-tuning checkpoint with recorded validation benchmarks.** Fine-tuned on worked mathematical explanations and project-authored tool-use trajectories. This is the exact selected **epoch-2 adapter**, not a merged model or a new training run.

[![Source and evidence](https://img.shields.io/badge/GitHub-source_and_evidence-172b4d)](https://github.com/hossain0707/elice-helpy-learning-assistant)
[![Architecture](https://img.shields.io/badge/Architecture-Qwen3_1.7B_%2B_LoRA-007e87)](https://huggingface.co/Qwen/Qwen3-1.7B)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA/blob/0b6586d6b997d0a26dc24440424c73116bdf2e41/LICENSE)

## Model at a glance

| Property | Value |
|---|---|
| Author | MD NAJMUL HOSSAIN |
| Base | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| Pinned base revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Artifact | PEFT LoRA adapter plus exact tokenizer; no base weights |
| Selected checkpoint | Epoch 2, minimum assistant-token-weighted joint validation loss |
| Trainable parameters | 3,211,264 |
| Adaptation | `q_proj`, `v_proj`; rank 16; alpha 32; dropout 0.05 |
| Language and scope | English; worked mathematics and authored action/answer supervision |
| Status | Research adapter; validation findings and limitations below |

**Main finding:** fine-tuning improved teacher-forced loss, lexical similarity and raw output formatting. It did **not** demonstrate improved mathematical answer accuracy or explanation correctness. These metrics do not establish mathematical reliability.

## Recorded evaluation

These are authentic saved results from run `20261205_142338_6b333db5`, not newly generated benchmarks, official GSM8K test scores or leaderboard claims. The unchanged base and selected adapter were evaluated under matched conditions. The 40 generated questions are a fixed seeded subset of the held-out **training-source validation split**.

| Metric | Unchanged Qwen3-1.7B | Selected Helpy adapter | Scope |
|---|---:|---:|---|
| Mathematical validation perplexity ↓ | 13.631514 | 1.719653 | All 1,495 math validation records; assistant tokens and EOS only |
| Joint validation loss ↓ | 2.613052 | 0.544973 | Assistant-token-weighted math and agent validation |
| ROUGE-L F1, mean ± sample SD ↑ | 0.419369 ± 0.103556 | 0.498389 ± 0.140386 | 40 complete cleaned explanation-and-answer targets |
| Raw target-format compliance ↑ | 28/40 (70.0%) | 39/40 (97.5%) | Raw generation, before application repair |
| Strict source-answer agreement ↑ | 30/40 (75.0%) | 29/40 (72.5%) | Source-referenced numerical review |
| Correct on resolved mathematical cases ↑ | 29/37 (78.4%) | 29/37 (78.4%) | Post-hoc source-ambiguity sensitivity; three reference cases excluded |
| Explanation judged correct ↑ | 29/40 | 26/40 | AI-assisted semantic review; conditional cases retained separately |
| Explanation incorrect / conditional | 8 / 3 | 12 / 2 | Not independent human ground truth |

The 37-case sensitivity analysis must not replace the full 40-case results. ROUGE measures lexical overlap, not proof correctness. Validation is used for checkpoint selection, so these results are not an untouched independent test. Pretraining overlap cannot be ruled out. No statistical significance or broad educational generalization is claimed.

The machine-readable fine-tuning metrics are in [evaluation/part1_evaluation_report.json](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA/blob/0b6586d6b997d0a26dc24440424c73116bdf2e41/evaluation/part1_evaluation_report.json) and the finalized semantic judgments in [evaluation/part1_semantic_metrics.json](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA/blob/0b6586d6b997d0a26dc24440424c73116bdf2e41/evaluation/part1_semantic_metrics.json). No new benchmark was run for publication.

## Training data and method

**External mathematical dataset:** GSM8K `main`, OpenAI grade-school-math, MIT license, pinned source revision `3101c7d5072418e28b9008a6636bde82a006892c` ([source](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)). Only its 7,473-record training source was acquired; the official test split was not used.

Two reviewed mathematical/ambiguity exclusions (source IDs 1073 and 5239) left 7,471 records. Grouped seeded splitting retained related reviewed templates within the same split: **5,976 training / 1,495 validation**, seed 42. Quality checks covered source format, arithmetic annotations, sampled explanation quality and investigated semantic overlaps. These checks do not establish that every example is correct or contamination-free.

**Additional agentic supervision:** 120 project-authored tool trajectories, serialized as 304 training and 76 validation assistant turns. These are not a second externally sourced benchmark dataset. Mixed totals: **6,280 training turns / 1,571 validation turns**. Count distinctions between source trajectories, mathematical records and serialized turns matter.

| Setting | Value |
|---|---|
| Epochs / optimizer updates | 2 / 786 |
| Learning rate | `1e-5` |
| Schedule / warmup | Cosine / 0.03 |
| Weight decay | 0.01 |
| Microbatch / accumulation / effective batch | 4 / 4 / 16 |
| Maximum serialized training length | 512 tokens |
| Loss masking | Assistant targets; prompt and padding excluded |
| Precision | BF16 |
| Selection | Minimum full joint validation loss across epoch checkpoints |
| Epoch-1 / epoch-2 joint loss | 0.555187 / 0.544973 |

Measured hardware: NVIDIA A100 80GB PCIe **MIG 3g.40gb allocation, 39.5 GiB usable VRAM**, eight accessible logical CPUs, 96 GiB RAM. This was not access to the entire physical GPU. Training was not repeated for this upload.

## Loading the exact adapter

Install the verified dependency versions from [requirements.txt](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA/blob/0b6586d6b997d0a26dc24440424c73116bdf2e41/requirements.txt), selecting the appropriate PyTorch wheel for your hardware. The verified environment used Python 3.10.14, PyTorch 2.8.0+cu128, Transformers 5.20.2, PEFT 0.21.3 and NumPy 1.26.4. Other combinations are not claimed verified.

```python
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

REPO = "hossain0909/Helpy-Qwen3-1.7B-LoRA"
# Resolve once and retain this value in your experimental record.
ADAPTER_REVISION = HfApi().model_info(REPO).sha
folder = snapshot_download(REPO, revision=ADAPTER_REVISION)

# Download verify_release.py from this same revision; verify hashes before loading.
from pathlib import Path
import runpy
runpy.run_path(str(Path(folder) / "verify_release.py"))["verify"](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA/blob/0b6586d6b997d0a26dc24440424c73116bdf2e41/folder)

if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    device, dtype = "cpu", torch.float32  # Ensure sufficient free RAM first.

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B",
    revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    dtype=dtype, trust_remote_code=False, attn_implementation="eager",
)
model = PeftModel.from_pretrained(base, folder, is_trainable=False)
model.to(device).eval()
tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
```

The example documents adapter loading. CUDA/BF16 and CPU/FP32 loading compatibility were tested in the original release. Alternate-GPU FP16 compatibility was not independently exercised. Ensure sufficient free device memory before loading; no model inference was repeated for this model-card update.

## Integrity and repository contents

- `adapter_model.safetensors`: exact selected weights; SHA-256 `bade9f65e35dada08041aa359808735c3af13d3e4b9957e1d7a05b7dd1af0eaf`.
- `adapter_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`: unchanged selected supporting files.
- `provenance/selected_checkpoint_README.md`: original checkpoint README, preserved separately because this root README is the new public model card.
- `provenance/original_checkpoint_manifest.json`: six-member original checkpoint manifest.
- `release_manifest.json`: exact publication-file hashes, including this model card.
- `verify_release.py`: CPU-only verification, no model loading or training.
- `evaluation/`: recorded benchmark sources; original source review status is historical, with finalized semantic metrics supplied separately.

The original six checkpoint members remain recoverable byte-for-byte. This repository does not include the base model, rejected checkpoints, optimizer state, credentials or issued assessment template. A manifest detects corruption; it does not independently prove authorship or scientific validity.

## Intended use and limitations

Intended for small-model fine-tuning research and supervised educational generation. The training scope is English worked mathematics and authored action/answer trajectories. This does not establish broad programming, STEM, multilingual, autonomous-tutoring or grading competence.

Fine-tuning reduced validation loss and improved lexical overlap and raw output formatting, while strict source-answer agreement fell from 30/40 to 29/40 and explanations judged correct fell from 29/40 to 26/40. The resolved-reference sensitivity remained 29/37 for both models. These are small, validation-based samples with AI-assisted semantic review, not independent human validation or an official GSM8K test benchmark.

Incorrect arithmetic, unsupported assumptions and malformed or incomplete structured outputs remain possible. Neither low perplexity nor formatting compliance proves mathematical reliability. Pretraining contamination cannot be excluded. No student-learning outcomes, fairness audit or high-stakes reliability validation is available.

## Attribution

Fine-tuning and engineering: **MD NAJMUL HOSSAIN**. Base model: Qwen team. GSM8K: OpenAI. AI-assisted engineering and semantic review are disclosed; judgments are not independent human annotations. See [NOTICE.md](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA/blob/0b6586d6b997d0a26dc24440424c73116bdf2e41/NOTICE.md) and [LICENSE](https://huggingface.co/hossain0909/Helpy-Qwen3-1.7B-LoRA/blob/0b6586d6b997d0a26dc24440424c73116bdf2e41/LICENSE).

Elice names and trademarks remain the property of Elice, Inc. No endorsement is implied.
