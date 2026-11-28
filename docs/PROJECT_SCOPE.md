# Q-Mini Light project scope

## Purpose

Maintain a small, text-only language-model research project with two independently implemented model lines: the legacy Q-Mini Light baseline and the experimental Q-Mini Add/Sub model. The project is not a Transformer, image model, multimodal model or third-party chatbot wrapper.

## Current implementations

| Implementation | Source | Configuration | Status |
|---|---|---|---|
| Q-Mini Light Legacy | `qmini/` | `configs/qmini_light_0.7m.json` | Preserved legacy baseline; keep its Q2-v2 checkpoints and tokenizer |
| Q-Mini Add/Sub | `qmini_addsub/` | `configs/qmini_addsub_2m.json` for active Colab training; compact `AddSubConfig()` defaults are development/reference only | Independent 2M-capped Colab training path; active initializer uses a 264-token byte tokenizer (1,887,644 parameters); full integer-only inference is incomplete |

The implementations must not share weights, tokenizers, optimizer state, datasets, source bundles or training outputs. Add/Sub Drive source snapshots must not contain the legacy `qmini/` package or legacy-only scripts/tests. They remain in one GitHub repository by design. Isolation is enforced at package, configuration, data, checkpoint, source-bundle and Drive-workspace boundaries; model-owned notebooks, scripts, docs and tests are named/mapped separately under the shared top-level directories.

## Architecture constraints

- Text-only causal sequence model.
- No Transformer self-attention or Q/K/V attention layers.
- Legacy production weights use the four-symbol Q2-v2 codebook.
- Add/Sub uses a separate five-symbol codebook and three-bit packed format.
- Optional WaveBit-HSRA remains experimental and disabled unless explicitly selected.
- Any new architecture must be introduced as a separately tested implementation, not as an unsupported capability claim.

## Out of scope

The active scope is limited to the two implementations listed above. Distributed multi-device training, complete integer-only Add/Sub inference and production Android deployment are not delivered features.

## Evidence standard

A feature is called implemented only when code and tests exist. Training capability requires reproducible training on approved data. Assistant quality requires independent held-out tasks, multi-turn evaluation and human review. Performance claims require actual measurements on named hardware. Unit tests and synthetic smoke reports are not language-quality benchmarks.
