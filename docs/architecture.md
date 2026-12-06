# Architecture and boundaries

![Assessed architecture](../assets/architecture.svg)

The selected epoch-2 Qwen3-1.7B chooses actions and writes final responses. A restricted AST calculator, dimensional converter and original eight-note lexical search execute real calls. A schema-constrained generator and JSON validator enforce structure; they do not prove semantics. At most five action generations plus a final answer fit the six-call budget, with duplicate actions blocked. Existing ledger revision uses only remaining calls.

The importable package preserves the original controller, tool, generator and revision function bodies. A thin explicit loader/CLI replaces notebook-global initialization; it does not add prompt optimizations. CPU-only tests cover budgets, tool contracts and integrity handling. Actual model compatibility and known failures are described in the report; no new model inference was run to publish this repository.

The animated workflow is a labelled architectural illustration, not live model telemetry or fabricated inference. Grounded references, expanded BM25, dense/hybrid retrieval and cross-encoders are not imported into the final runtime. Their negative results remain in research/.
