# Reproduction

## GPU-free audit

```bash
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
python scripts/verify_evidence.py
python scripts/verify_publication.py
```

No model download, inference or training occurs in these commands. The source checkout includes audit evidence and the selected adapter. Python 3.10–3.12 is the target.

## Explicit inference

Prepare the correct PyTorch 2.8.0 wheel for your hardware, then install requirements.txt and `pip install -e . --no-deps`.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m helpy "Use the calculator to evaluate 18+24." --adapter selected_adapter --device auto
```

The public pinned Qwen base is used cache-first or downloaded. The exact adapter is verified before loading; corruption fails, and no unfine-tuned fallback or automatic retraining exists. CUDA/BF16 on A100 MIG and one CPU FP32 query were verified in the original release. FP16 fallback is implemented but not verified on a different GPU. At least 5 GiB free VRAM or 12 GiB available CPU RAM is conservatively checked. CPU inference compatibility does not guarantee correct answers.

`--revise` enables the existing same-model Evidence Ledger Revision within the shared six-call budget. `--output trace.json` saves fresh records. Fresh outputs must not inherit old semantic judgments. All generation retains the original 512-token cap.

## Intentional full training

`python training/reproduce.py --authorize-training` performs real dataset download, preparation, two-epoch training and evaluation using the established implementation. Read configs/training.json first. The conservative admission check requires CUDA/BF16 and 30 GiB free VRAM, with at least 20 GiB disk. CPU training is blocked. Without the explicit flag the script exits before downloading or loading any model. No training was initiated for this repository release. New semantic review remains necessary after new generations.

The archived research implementations are inspectable experimental code, not supported alternate runtime backends. Some require their original diagnostic namespace. The public inference entry point uses only Variant A. This is a research prototype with known semantic failures, not a production reliability certification.

## Platform scope

The fresh-install check for this proposal covers the dependency-free audit package on Windows/Python 3.12. The recorded inference stack was verified in Elice Linux/Python 3.10.14. Full Windows inference dependency installation is not claimed verified; use the documented Linux environment or validate backend wheels separately. The example commands do not themselves certify cross-platform inference compatibility.
