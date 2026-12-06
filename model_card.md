# Selected model card

Base: Qwen/Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Apache-2.0.
Adapter: selected epoch 2 from the completed run, minimum full joint validation loss 0.5449730626. Rank 16, alpha 32, dropout 0.05, q_proj/v_proj. Two epochs, 786 updates; weights are unchanged.

Training: pinned GSM8K main (MIT), two documented source-quality exclusions, seeded grouped 80/20 split, 512-token serialization and 120 project-authored tool trajectories. Intended scope is introductory educational mathematics and tool-assisted reasoning, with transfer probes beyond that scope.

Recorded mathematical perplexity/ROUGE gains did not establish improved mathematical correctness. Primary agent accuracy was 6/15; the follow-up used different questions. No student-learning or production-reliability certification exists. See reports/ and evidence/.

The exact six files are verified by selected_adapter/integrity_manifest.json before loading. Only the public base may be downloaded. No private credentials or alternate-model fallback is used. The base model is not included. The adapter and tokenizer derive from the upstream Apache-2.0 model; upstream notices apply. This card does not license confidential assessment text.
