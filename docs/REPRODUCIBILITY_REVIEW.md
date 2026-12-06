# Reproducibility review

**Date:** 6 December 2026 ? **Candidate:** 1.0.0rc1 ? **Publication:** approved by the owner on 6 December 2026; the checks below describe the pre-publication review.

## Checks executed for this local proposal

A clean filesystem snapshot of the proposal was created without .git state, bytecode caches, installed package metadata or a prior environment. In a new isolated Python 3.12 Windows virtual environment, `pip install -e <snapshot> --no-deps` built and installed the 1.0.0rc1 editable wheel successfully. This is a fresh installation of the proposed tree, not a claim that an unpushed branch was remotely cloned.

| Check | Actual outcome |
|---|---|
| Isolated imports | `helpy`, agent, tools, loader, runtime and innovation import successfully; torch is not imported and no model initialization occurs |
| Deterministic tests | 7 tests passed: calculator, dimensional validation, search, shared budget, missing/corrupt checkpoint rejection, raw-generation corruption rejection and independent retrieval-score example |
| Offline evidence verification | Pass: release-file hashes, six checkpoint members, 72 supplementary runs / 204 calls, raw hashes, review bindings, 72 retrieval rankings and original training-selection arithmetic |
| Publication checks | 41 relative links in the primary documentation set; 10 SVG files parse; Mermaid source present; notebook/source syntax, saved-output errors, PDF header, DOCX ZIP/XML and version consistency pass |
| CLI help | Pass without loading a model |
| Default training command | Exits with code 1 and the expected ?Training is disabled? message, before model loading or downloading |
| Review notebook | Both code cells executed in a fresh namespace with RUN_LIVE=False; recorded evidence displayed; no torch import, model execution or training |
| Separate publication model card | Hugging Face metadata validation passed; no upload |
| Preserved scientific artifacts | 103 protected artifacts compared with the pre-review snapshot; all byte-identical, including every original checkpoint member, experimental record, report, figure and review notebook |
| Development question sets | Grounded and RAG sets each have 12 distinct questions and zero exact-query overlap; compact queries equal the RAG set |

The exact machine-readable outcomes are in [audit/reproducibility_results.json](audit/reproducibility_results.json). Final documentation-only edits were followed by manifest regeneration and another evidence/publication check. No experiment was rerun.

## Historical verification kept separate

Published main at b2f3b9190f33e14ab30df55fa443314f27ff13fc has a successful Linux CPU workflow: https://github.com/hossain0707/elice-helpy-learning-assistant/actions/runs/47606784678. At review time, the proposed branch had not run remote CI because it was unpushed. The approved publication includes the new publication checks; consult the workflow for the exact published commit.

Original release evidence covers CUDA/BF16 on A100 MIG and one CPU/FP32 inference smoke query. Those checks were not repeated. Alternate-GPU FP16 remains implemented but unverified. This review did not install the full GPU/inference dependency set or run an inference workload. The corrected installation commands include both requirements and the editable package, independent of the offline quick start. Full alternate-environment inference compatibility remains a release risk, not a newly passed check.

## Presentation and artifact checks

The PDF remains 31 pages with extractable text; the DOCX remains a native editable document with 25 tables and nine embedded figures. These files and their source figures were not changed. The publication addendum and original report were visually reviewed during their creation; this review inspected structure, metadata, links and preservation rather than re-rendering unchanged documents. This is not WCAG/PDF-UA certification.

The existing workflow animation and SVG figure assets are preserved. The new Mermaid architecture uses standard flowchart source and was checked for source presence and component consistency; rendered GitHub preview for the unpushed change has not been checked. Do not label the Mermaid layout browser-verified until previewed after approval.

## Reproduction boundaries

Offline checks validate consistency and provenance, not educational correctness or legal permission. Semantic scoring is assisted, source contamination cannot be ruled out, and the samples are small. The full explicit training pathway is retained but was not executed; a new run requires separate authorization and fresh semantic review. Publication permission and remaining compatibility risks are listed in the security audit and proposal summary.
