# Q-Mini architecture

This repository contains two implementations. They share broad research ideas but have separate code, configurations, tokenizers, checkpoint formats and training pipelines.

## Legacy Q-Mini Light

Source: `qmini/`  
Active configuration: `configs/qmini_light_0.7m.json`  
Documented reference size: 705,742 parameters.

The forward path is text-only and attention-free: causal depthwise convolution, gated content/control projection, a gated diagonal state-space path, sparse Top-1 expert routing, shared refinement and a tied output projection. The production matrix format is Q2-v2 with four symbols `{-1.0, -0.5, +0.5, +1.0}`. It uses two bits per weight symbol and has no exact-zero symbol for an individual weight in a non-zero row.

The legacy inference path uses multiplication/dot products and convolution. It must not be described as an Add/Sub-only engine.

## Q-Mini Add/Sub

Source: `qmini_addsub/`  
This is one implementation with multiple profiles, not multiple models:

- Compact API default: 760,340 configured parameters at vocabulary 1,024 (width 96, hidden width 170, four blocks, two experts).
- Explicit repository Colab profile: 1,985,684 configured parameters at vocabulary 1,024 (width 128, hidden width 448, four blocks, two experts).
- Model-first Colab bootstrap: with the 264-token byte tokenizer, the explicit Colab profile materializes 1,887,644 parameters. The initialized count is recorded in the model manifest.

Use the profile recorded in the run's config/manifest; do not treat these counts as interchangeable.

It uses causal depthwise convolution, gated diagonal state-space memory, sparse Top-1 experts, RMSNorm and residual branches. Its training code is independent of the legacy package. Its five-symbol weight alphabet is `{-1.5, -0.5, 0, +0.5, +1.5}`; five symbols require at least three bits in fixed-width storage.

The PyTorch training/reference path uses floating-point operations. The packed archive stores quantized weights plus float32 auxiliary tensors. The current integer reference primitives do not constitute a complete integer-only model graph.

Current Colab lifecycle: `colab/QMini_AddSub_2M_Model_First.ipynb` creates the untrained model bundle without datasets/training; `colab/QMini_AddSub_2M_One_Click.ipynb` is the separate training pipeline; `colab/QMini_AddSub_V1_From_Scratch.ipynb` remains an additional experimental entry point. All three operate on the same Add/Sub implementation and must use its isolated Drive workspace.

Optional WaveBit-HSRA is an opt-in experimental mode inside Add/Sub, disabled by default. It does not create another model family and has no verified end-to-end speed or quality claim.

## Isolation rules

- Never load a legacy Q2-v2 checkpoint into Add/Sub.
- Never reuse a tokenizer, dataset manifest, optimizer state or checkpoint across the two implementations.
- Keep Drive roots and output directories separate.
- Preserve legacy artifacts during any repository migration.
- Treat test fixtures and random-initialization smoke runs as software verification, not trained-model evidence.

## Runtime boundary

The legacy packed runtime and the Add/Sub reference runtime have different arithmetic contracts. Neither the current Add/Sub archive nor ARM64 cross-compilation proves a complete integer-only Android model. Real-device memory, speed and thermal behavior require measurements on the actual device.
