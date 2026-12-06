# Helpy supplementary engineering executive summary

Md Najmul Hossain · 6 December 2026

The retained architecture is the original fine-tuned Qwen3-1.7B Variant A with its restricted calculator, dimensional converter and eight-note lexical knowledge search. The existing Evidence Ledger Revision remains the assessed Part 4 feature; it is an optional bounded same-model review, not an independent verifier.

The engineering problem was semantic reliability: the model sometimes selected the wrong quantities or operation, reused results with incorrect units, invented missing inputs, contradicted evidence or stopped with incomplete JSON. Correct tool arithmetic and schema-constrained generation were necessary but insufficient. The investigation therefore separated numerical grounding, retrieval ranking and end-to-end evidence use.

Grounded ReAct made quantities and numeric observations addressable through Q/O identifiers. Its 24 paired runs yielded 7/12 versus 10/12 correct answers, but no reference use and a regression in requested dependent workflows. The predeclared mechanism-use gate failed. Improved answer counts alone did not justify adopting the interface or implementing Variant C.

Six CPU retrieval pipelines were evaluated with passage-level graded labels. BM25 offered the strongest Recall@3, 0.768, at about 1 ms. Reranking raised nDCG@3 to 0.887 but cost about 2,560 ms. Exact NumPy, FAISS and local Qdrant returned equivalent top-three sets over 84 vectors; the database added no measured quality benefit at that scale.

The 36-run agent comparison contradicted the assumption that stronger retrieval must produce stronger tutoring. Correct answers fell from 4/12 in original A to 2/12 with expanded BM25 and 1/12 with hybrid search, despite more relevant passages. A final compact-context diagnostic improved operational reliability and descriptive latency, but not correctness over A or evidence use enough to pass its frozen gates.

The supplementary generative workload totalled 72 runs and 204 calls, without retraining. Raw traces, protocols, labels, source licenses and the external checkpoint backup are preserved. Judgments were AI-assisted and single-reviewer; the diagnostic questions were small development sets, not independent benchmarks. Latency comparisons include shared-process and earlier-run confounds.

The practical decision is to stop these enhancement paths, preserve the negative results and complete the stable assessment deliverable. Future work would be justified only by targeted tests of value–unit binding, observation-reference selection, structured termination and independently reviewed educational cases. None is executed or authorized by this report.
