# Q-Mini Light 0.7M

A small, text-only language-model research repository. It currently contains **two model implementations**, not a family of trained 5M/150M/853M/5B models.

## Models in this repository

| Model implementation | Code | Current status |
|---|---|---|
| Q-Mini Light Legacy | `qmini/` | 705,742-parameter reference profile; Q2-v2 weights; preserve its existing checkpoints and tokenizer |
| Q-Mini Add/Sub | `qmini_addsub/` | Active Colab profile: 1,985,684 parameters at vocabulary size 1,024, with an enforced hard ceiling of 2,000,000; independent data/tokenizer/checkpoint format; real assistant quality remains unverified |

These are separate code paths and must not share checkpoints, tokenizers, datasets or training outputs. They are tracked by the independent model manifests under `models/`; the public Python package names remain stable for compatibility.

## Model ownership and separation

The authoritative two-model registry, artifact ownership rules and isolation requirements are maintained in [models/](models/README.md). The old and new Python packages remain independent; the Add/Sub Drive source bundle is built without the legacy qmini/ package.

## Legacy Q-Mini Light

The Light profile is `configs/qmini_light_0.7m.json`. It uses causal depthwise convolution, gated diagonal state-space memory, sparse Top-1 experts and shared refinement. Its production Q2-v2 weight alphabet is `{-1.0, -0.5, +0.5, +1.0}` (four symbols, two bits per symbol). The inference path includes multiplication/dot-product operations; it is not Add/Sub-only.

Legacy code, checkpoints and Drive data must be preserved during cleanup and migration.

## Q-Mini Add/Sub

The Add/Sub implementation is in `qmini_addsub/`. The active Colab profile is `configs/qmini_addsub_2m.json`: width 128, hidden width 448, four blocks, two Top-1 experts and a 512-token context. At vocabulary size 1,024 it has exactly 1,985,684 trainable parameters. The actual BPE vocabulary may be smaller, so the final count is recalculated after tokenizer construction. Config validation and model construction both reject a graph above 2,000,000 parameters. The model's five-symbol weight alphabet is `{-1.5, -0.5, 0, +0.5, +1.5}`, so fixed-width storage uses three bits per weight.

The training model uses PyTorch floating-point/autograd operations. The packed `.qma` archive is a verified weight container with float32 auxiliary tensors; it is **not** a complete integer-only inference engine. Optional WaveBit-HSRA is an experimental mode of this same Add/Sub model, disabled unless explicitly enabled. It is not a third model.

The Add/Sub data-preparation path uses hash-pinned Simple English Wikipedia text plus filtered OASST1 and human-authored Dolly instruction data. Review source licences before enabling downloads. User-selected local datasets can also be imported with provenance declarations.

## Supported Colab entry points

- `colab/QMini_English_CPU_One_Click_Resume.ipynb`: legacy Q-Mini Light training/resume.
- `colab/QMini_Existing_Drive_Data_CPU_Chat.ipynb`: chat using an existing legacy checkpoint.
- `colab/QMini_AddSub_2M_Model_First.ipynb`: creates the independent Add/Sub model bundle at step 0; no dataset download or training.
- `colab/QMini_AddSub_2M_One_Click.ipynb`: separate Add/Sub English training/resume workflow.
- `colab/QMini_AddSub_V1_From_Scratch.ipynb`: additional Add/Sub experimental pipeline; switches are off by default.

See [Colab entry points](colab/README.md) and [Add/Sub implementation notes](qmini_addsub/README.md).

## Scope and non-claims

The active Colab Add/Sub route uses the explicit 2M-capped profile and a separate Drive workspace (`trainability_addsub_2m_v1`) so earlier Add/Sub runs remain untouched. Parameter count alone does not establish training progress or assistant capability.

Do not claim general reasoning, factuality, Android deployment, complete integer-only inference or speed gains without independent held-out evaluation and measurements on the target device. CI does not launch full training.

## Development

```bash
python -m pip install -e ".[dev]"
pytest -q
```

CI also compiles the native C++ projection primitive and cross-compiles its AArch64 implementation. Cross-compilation is not a real-device benchmark.

