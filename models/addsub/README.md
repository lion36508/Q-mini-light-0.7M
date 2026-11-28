# Q-Mini Add/Sub

This directory is the ownership index for the independent experimental Add/Sub implementation. The canonical source remains at qmini_addsub/.

- Registry: models/addsub/model.json
- Explicit repository Colab profile: configs/qmini_addsub_2m.json
- Model-first bootstrap: colab/QMini_AddSub_2M_Model_First.ipynb
- One-click training: colab/QMini_AddSub_2M_One_Click.ipynb
- Additional from-scratch experiment: colab/QMini_AddSub_V1_From_Scratch.ipynb

This is one model implementation with multiple validated configuration/training entry points, not multiple Add/Sub models. The explicit 2M profile and compact Python dataclass default are not interchangeable: see qmini_addsub/README.md for configured-versus-initialized parameter counts.

Add/Sub owns its tokenizer, corpus manifest, pretraining/SFT checkpoints, optimizer state, run folders, generation/evaluation path and packed export. Its Drive source bundle excludes the legacy qmini/ package.
