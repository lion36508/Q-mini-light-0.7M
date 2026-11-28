# Q-Mini repository layout and model isolation

## Canonical model boundaries

This repository contains exactly two maintained model implementations. Their Python packages are the ownership boundaries; neither implementation is a plugin or wrapper around the other.

| Concern | Legacy Q-Mini Light | New Q-Mini Add/Sub |
|---|---|---|
| Canonical package | `qmini/` | `qmini_addsub/` |
| Configuration | `configs/qmini_light_0.7m.json`; `configs/qmini_smoke.json` (legacy CI smoke only) | `configs/qmini_addsub_2m.json` |
| Colab entry points | `colab/QMini_English_CPU_One_Click_Resume.ipynb`; `colab/QMini_Existing_Drive_Data_CPU_Chat.ipynb` | `colab/QMini_AddSub_2M_Model_First.ipynb`; `colab/QMini_AddSub_2M_One_Click.ipynb`; `colab/QMini_AddSub_V1_From_Scratch.ipynb` |
| Package documentation | `docs/LIGHT_MODEL_PROFILE.md`, `docs/Q2_QUANTIZATION_SPEC.md`, `docs/STRICT_2BIT_MIGRATION.md` | `qmini_addsub/README.md`, `docs/ADD_SUB_V1_SPEC.md`, `docs/WAVEBIT_HSRA_INTEGRATION.md` |
| Training/data tools | legacy CLI and legacy-prefixed scripts | Add/Sub-prefixed scripts importing `qmini_addsub` |
| Regression tests | `tests/test_*.py` legacy tests | `tests/test_addsub_*.py`, `tests/test_oxcore.py`, and Add/Sub WaveBit tests |

The root `docs/`, `configs/`, `colab/`, `scripts/`, and `tests/` directories currently hold model-specific files side-by-side, with model identity encoded in package paths and filenames. This is a deliberate compatibility arrangement while active Colab notebooks and open PRs still refer to these paths. Do not mass-move these files until every import, notebook link, CLI default, package-data rule, workflow command, and regression fixture has been migrated together.

## Hard isolation rules

1. **No cross-imports.** `qmini/` must not import `qmini_addsub`; `qmini_addsub/` must not import `qmini`. CI checks this by parsing package imports.
2. **No artifact sharing.** The models must not share weights, checkpoints, optimizer/scheduler state, tokenizers, token streams, dataset manifests, run directories, or export formats.
3. **No implicit checkpoint conversion.** A loader must reject the other model's checkpoint/export format. Conversions, if ever needed, must be explicit tools with their own parity tests.
4. **Independent source bundles.** The Add/Sub Drive source snapshot copies only the Add/Sub package, Add/Sub-specific tooling/tests, its selected profile, and OxCore tests. It must not copy the legacy package or legacy-only tooling. New snapshots use `qmini-addsub-source-snapshot-v2`; v1 snapshots remain readable for already-created Drive bundles.
5. **Tests remain model-scoped.** Test fixtures and synthetic learning proofs are development/CI assets, never implicit training data.
6. **Compatibility is explicit.** Keep legacy CLI/config/notebook paths until the relevant callers and tests are updated in the same reviewed change. Do not silently redirect a legacy path to Add/Sub.

## Checkpoint and data ownership

Legacy Q-Mini retains its existing Q2-v2 checkpoint/tokenizer/data lineage. Add/Sub owns its own five-symbol model graph, tokenizer fingerprint, dataset manifest, pretraining/SFT checkpoints, evaluation and export formats. The fact that both models live in one Git repository does not make their artifacts interchangeable.

The Add/Sub step-zero model initializer is not a training run. The Add/Sub PyTorch trainer uses floating-point autograd; its packed archive is not a completed integer-only inference engine. These capability boundaries are documented in the model-specific package documentation and must remain explicit.

## Review checklist for structural changes

- [ ] The change touches only the intended model package and its model-owned assets.
- [ ] No cross-import or checkpoint-format crossover is introduced.
- [ ] Config dimensions and parameter counts are tested against the instantiated model.
- [ ] Every supported notebook parses and points to the intended package/config/workspace.
- [ ] Source snapshots contain only the target model's allowlisted source.
- [ ] Legacy checkpoints, tokenizers, manifests, and Drive paths remain byte-for-byte untouched.
- [ ] Full CI passes before merge; green CI is not a claim of assistant quality.
