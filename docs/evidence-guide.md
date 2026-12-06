# Evidence review

Start with reports/Helpy_Supplementary_Engineering_Research_Report.pdf and the machine-readable reports/EXPERIMENT_SUMMARY.csv. The CSV separates agent runs from CPU retrieval/storage; only generative rows sum to 72 runs and 204 calls. Correctness is not pooled across question sets.

- evidence/original/: original executed model, evaluation and innovation records with assisted review ledgers. The issued assessment notebook itself is private and excluded.
- research/v1/: 24 Grounded ReAct traces; optional references were never exercised. Do not attribute the final-answer gain to reference resolution.
- research/rag_v1/: six retrieval pipelines, graded labels, pinned sources/licenses, vector storage and 36 end-to-end agent records.
- research/compact_v1/: 12 compact-context records, frozen gates, failure audit and negative adoption decision.
- selected_adapter/: exact selected model files and hash manifest.

Project-relative paths in the original report map as follows: enhancements/ → research/ and evidence/fresh_run/ → evidence/original/. The private original notebook snapshot is represented by its hash, not published. See evidence/EXPORT_NOTES.json for the one machine-path removal. No experimental judgments were improved for this export.

Run `python scripts/verify_evidence.py` for a GPU-free audit of file hashes, all saved supplementary generation hashes, retrieval rankings, call totals and review bindings. Run `python -m unittest discover -s tests -v` for application contracts. These checks do not establish independent semantic correctness.
