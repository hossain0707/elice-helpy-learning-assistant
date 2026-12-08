# Public setup update — 8 December 2026

The public notebooks and training entry point now enforce every direct version in `requirements.txt`, including Hugging Face Hub, Safetensors, Psutil, IPykernel and IPython. Existing incompatible versions fail explicitly; mocked setup tests make no package changes.

The self-contained notebook now looks for its own published filename before the smaller viewable notebook. This prevents the self-contained version from accidentally reading the viewable version's metadata, which deliberately omits embedded adapter bytes. For a renamed notebook or a kernel started elsewhere, set `HELPY_NOTEBOOK` to the actual file path.

Reviewer prose now explains how to configure execution modes after restarting a kernel. Mode values set only inside the previous kernel do not survive a restart. The public notebooks retain candidate-authored implementation, analysis and recorded evidence; issued scaffold instructions, grading tables and prompt questions were omitted from these current copies. This current-tree cleanup does not remove earlier copies from Git history. The private assessment submission remains separate.

All saved output objects, execution counts and notebook-level model/evidence metadata remain unchanged. Core training, tool, agent and scoring ASTs are preserved; code changes are limited to dependency setup, self-contained filename selection and three corrected status messages. No weights, tokenizer files, benchmark judgments, recorded chats, model prompts or report artifacts were replaced.

## Checks

- Six setup/guard tests cover both notebooks and the training script, with installers mocked. They verify exact direct pins, missing-package arguments, rejection of a conflicting loader, training authorization and self-contained file selection.
- All published notebook code compiles with Python warnings treated as errors.
- CPU application contract tests, evidence integrity/recalculation and publication-link/structure checks passed locally. Updated artifact hashes are recorded in `RELEASE_MANIFEST.json`.
- The public dataset/license bytes matched the pinned SHA-256 values; the pinned base revision and all 15 direct package versions were publicly available during the associated local review. These checks are availability/integrity checks, not full installation or execution tests.

## Hugging Face check

The model repository was checked at revision `0b6586d6b997d0a26dc24440424c73116bdf2e41`. All 19 release-file hashes and all six original checkpoint members passed its published verifier. Its dependency list matches the local submission, and its model card retains the recorded metrics and limitations. No Hugging Face update was necessary.

## Verification scope

No new training, inference, model download for execution or browser widget rendering occurred. Downloaded checkpoint files were hashed only. New generated answers require fresh review; pinned direct dependencies are not a complete transitive lock or a guarantee of identical numerical results across hardware. The current update does not change earlier scientific findings or constitute an assessment submission.
