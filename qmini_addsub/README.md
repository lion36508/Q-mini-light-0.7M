# Q-Mini Add/Sub

Q-Mini Add/Sub is the repository's **one experimental new-model implementation**. It is not a separate third-party model and it must not load legacy Q2-v2 checkpoints.

## Model identity and profiles

There is one Add/Sub architecture/package (qmini_addsub/) with separately validated configuration profiles. A different width or parameter count is a profile of this implementation, not a third model line.

### Compact API default profile

The Python dataclass default is a compact reference profile:

- Vocabulary 1,024, width 96, hidden width 170, four blocks and two Top-1 experts.
- 512-token context and 760,340 configured parameters at vocabulary size 1,024.
- Causal depthwise convolution, gated diagonal state-space memory, sparse Top-1 SwiGLU experts, RMSNorm and residual branches.

This is the API default, not the repository's model-first Colab configuration.

### Current repository Colab profile

The checked-in configs/qmini_addsub_2m.json is the separate 2M-capped Colab profile:

- Vocabulary 1,024, width 128, hidden width 448, four blocks and two Top-1 experts.
- 512-token context and 1,985,684 configured parameters at vocabulary size 1,024.
- After the model-first byte tokenizer is built (264 IDs), the initialized model contains 1,887,644 parameters. The model initializer records the actual count in its manifest.

The profile and actual initialized count are both reported so that a configuration ceiling is not confused with the trained model's materialized parameter count.

## Quantization and runtime status

The five-symbol weight alphabet is {-1.5, -0.5, 0, +0.5, +1.5}; fixed-width storage therefore requires 3 bits per weight. The training model uses PyTorch floating-point/autograd operations. The packed .qma archive is a verified weight container with float32 auxiliary tensors; it is **not** a complete integer-only inference engine.

## Independent source and artifact boundary

- Python implementation: qmini_addsub/
- Colab profile: configs/qmini_addsub_2m.json
- Colab bootstrap/training entry points: colab/QMini_AddSub_2M_Model_First.ipynb and colab/QMini_AddSub_2M_One_Click.ipynb
- Additional experimental entry point: colab/QMini_AddSub_V1_From_Scratch.ipynb
- Model ownership manifest: models/addsub/model.json

The Add/Sub source bundle saved to Drive is an Add/Sub-only distribution. It contains qmini_addsub/, Add/Sub-specific scripts/tests and Add/Sub-only package metadata. It excludes the legacy qmini/ implementation and legacy CLI. It never imports or packages the legacy model. Add/Sub checkpoints, tokenizer, dataset, optimizer state and run directory must remain separate from the legacy model's artifacts.

The Add/Sub implementation has its own tokenizer, data manifest, pretraining checkpoints, SFT checkpoints, evaluation and export path. It must never load a legacy qmini/ checkpoint or legacy Drive folder.

## OxCore experimental native core

A standalone native CPU primitive layer for this same Add/Sub implementation lives under qmini_addsub/oxcore/. It provides a C++20 ABI, a caller-owned fixed-capacity arena, bounded tensor views, Mirror-63 packing and integer projection/convolution, a Q15 diagonal SSM scan, integer FWHT, Sinkhorn-4 and L2 normalization. Build and run its native sanitizer checks with:

```bash
bash scripts/build_oxcore.sh /tmp/libqmini_oxcore.so
bash scripts/test_oxcore_sanitizers.sh
```

OxCore is not yet wired into the Add/Sub model forward pass, trainer, checkpoint or export path. It does not replace the PyTorch reference graph, and it is not a complete integer-only model runtime.

## Training and data

The optional pinned data-preparation command uses Simple English Wikipedia text, filtered English OpenAssistant OASST1 conversations and human-authored Databricks Dolly instruction pairs. Review source licences before enabling downloads. User-selected local datasets can also be imported with provenance declarations.

The supported Colab training pipeline is CPU-first and keeps data preparation/training actions disabled until explicitly enabled. Keep each dataset, tokenizer, run directory and checkpoint lineage together.

## Optional WaveBit-HSRA

WaveBit-HSRA is an opt-in experimental mode inside this same Add/Sub implementation. It is off by default and is not a separately trained model. Its native projection primitives and archive format are not proof of full-model multiplication-free inference, higher quality or a speedup.

## Evaluation limits

A passing software test suite is not proof of conversational quality. Real-data pretraining/SFT and independent held-out evaluation are required before describing Add/Sub as a capable assistant.
