# Model ownership and isolation

This repository is a two-model monorepo. It is not a collection of interchangeable checkpoints.

| Model line | Canonical Python source | Registry | Configuration | State |
|---|---|---|---|---|
| Q-Mini Light Legacy | qmini/ | models/legacy/model.json | configs/qmini_light_0.7m.json | Preserved Q2-v2 baseline |
| Q-Mini Add/Sub | qmini_addsub/ | models/addsub/model.json | configs/qmini_addsub_2m.json | Independent experimental line |

The two source packages are the only model implementation roots. This directory is the ownership registry and operator-facing entry point; it does not duplicate model code or weights.

## Non-negotiable isolation rules

1. Never load one model's checkpoint, tokenizer, optimizer state, dataset manifest or run directory with the other model.
2. Neither Python package may import the other package. Shared code must be moved into a neutral, model-agnostic utility with tests before either model can depend on it.
3. The Add/Sub Drive source bundle must contain only qmini_addsub/, Add/Sub tooling and Add/Sub tests. It must not vendor the legacy qmini/ package or legacy CLI.
4. A config with different dimensions is a profile of its owning implementation, not an additional model line. The Add/Sub compact dataclass defaults and explicit 2M Colab profile are documented separately in its package README and registry.
5. Shared repository infrastructure (CI, packaging metadata, generic test utilities) is allowed. Model-specific scripts, notebooks, configs, docs and data must identify their owner and must not silently fall back to the other model.
6. Preserve the legacy checkpoint/tokenizer/Drive lineage. Do not delete or overwrite existing artifacts as part of code cleanup.

## Why the package roots remain stable

The public import names qmini and qmini_addsub are kept stable to avoid breaking the legacy CLI, notebooks, existing checkpoints and Add/Sub Drive bootstrap. Their model-owned assets are explicitly indexed in the two manifests. Any later physical relocation must update every CLI, notebook, source-bundle, package-data and CI reference in one tested migration; do not make a cosmetic folder move that leaves broken paths behind.

## Verification

```bash
python -m pytest tests/test_model_isolation.py tests/test_addsub_model_initialization.py -q
python -m pytest -q
```

The isolation test rejects cross-model Python imports, missing model manifests, and an Add/Sub source-bundle contract that starts packaging legacy source again.
