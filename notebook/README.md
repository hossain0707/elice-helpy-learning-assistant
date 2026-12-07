# Complete Qwen3 assessment notebooks

- [Viewable notebook](Elice_Helpy_Learning_Assistant.ipynb): all code, recorded results, charts and reflections. Exact selected checkpoint files are downloaded from an immutable repository commit and SHA-256 checked before loading. Existing valid files are reused; corrupt files fail safely. No automatic retraining.
- [Self-contained submission download](Elice_Helpy_Learning_Assistant_SELF_CONTAINED.ipynb): identical original complete notebook, including its embedded checkpoint. Approximately 20.8 MB; download and open in Jupyter or VS Code because GitHub may not preview it.

The viewable notebook changes only checkpoint distribution. Its original displayed outputs are preserved historical results, not a fresh execution of the new download helper. That helper was tested separately on CPU, including corruption and network-failure handling. No new model training or inference was performed.

## Interactive Midnight chatbot

The final cell contains the local Qwen3 chat interface with session memory, header Inspection, Reset, animated waiting badge and a unified explanation-level/Evidence Ledger Revision menu beside Send. Input clears when Send is accepted. The original model and tools are unchanged. Run it with a live Qwen-compatible Python kernel in INFERENCE mode; GitHub cannot run interactive widgets. Interface-only CPU tests are not evidence of general answer correctness.
