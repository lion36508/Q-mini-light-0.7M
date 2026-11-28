# Q-Mini project scope

## Purpose

Maintain a small, English-first, text-only language-model research monorepo with exactly two independently implemented model lines: the preserved Q-Mini Light legacy baseline and the experimental Q-Mini Add/Sub model. The project is not a Transformer, image model, multimodal model or third-party chatbot wrapper.

## Canonical ownership

The machine-readable source of truth is in models/README.md, models/legacy/model.json and models/addsub/model.json.

| Implementation | Source package | Configuration | Status |
|---|---|---|---|
| Q-Mini Light Legacy | qmini/ | configs/qmini_light_0.7m.json | Preserved 705,742-parameter Q2-v2 baseline |
| Q-Mini Add/Sub | qmini_addsub/ | configs/qmini_addsub_2m.json | Independent experimental model; explicit 2M-capped Colab profile |

The packages keep their stable import paths for checkpoint, CLI and notebook compatibility. The Add/Sub source bundle is a separate distribution and must not include the legacy package or legacy CLI. The CI isolation test guards against cross-model imports and bundle contamination.

## Isolation constraints

- Do not share weights, tokenizers, optimizer state, datasets, manifests, run folders or checkpoints.
- No direct Python import from qmini into qmini_addsub or vice versa.
- Legacy production weights use the four-symbol Q2-v2 codebook.
- Add/Sub uses a separate five-symbol codebook and three-bit packed format.
- Optional WaveBit-HSRA remains experimental and disabled unless explicitly selected.
- A configuration profile is not a new model implementation; there are exactly two model package roots.

## Architecture constraints

- Text-only causal sequence models.
- No Transformer self-attention or Q/K/V attention layers.
- Any new architecture must be introduced as a separately tested implementation, not as an unsupported capability claim.

## Out of scope

Distributed multi-device training, complete integer-only Add/Sub inference and production Android deployment are not delivered features.

## Evidence standard

A feature is called implemented only when code and tests exist. Training capability requires reproducible training on approved data. Assistant quality requires independent held-out tasks, multi-turn evaluation and human review. Performance claims require actual measurements on named hardware. Unit tests and synthetic smoke reports are not language-quality benchmarks.
