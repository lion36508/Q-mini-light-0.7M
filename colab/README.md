# Supported Colab entry points

The repository has two model implementations. Their Drive folders, tokenizers, datasets and checkpoints are separate.

## Legacy Q-Mini Light

- Training/resume: [Q-Mini English CPU resume](QMini_English_CPU_One_Click_Resume.ipynb)
- Existing-checkpoint chat: [Q-Mini existing Drive data chat](QMini_Existing_Drive_Data_CPU_Chat.ipynb)
- Package: `qmini/`
- Configuration: `configs/qmini_light_0.7m.json`

These notebooks work with the legacy checkpoint/data lineage only. Preserve existing Drive artifacts.

## Q-Mini Add/Sub

- Model-first initializer (CPU; no dataset/training): [Q-Mini Add/Sub 2M — Model First](QMini_AddSub_2M_Model_First.ipynb)
- One-cell Drive training from that exact saved bundle: [Q-Mini Add/Sub 2M — One Click](QMini_AddSub_2M_One_Click.ipynb)
- Separate experimental from-scratch pipeline: [Q-Mini Add/Sub](QMini_AddSub_V1_From_Scratch.ipynb)
- Package: `qmini_addsub/`
- Separate tokenizer, dataset manifest, pretraining/SFT checkpoints and evaluation.

The 2M route builds the model first with a fixed 264-ID byte-level tokenizer, then trains from a separate versioned Drive workspace. The model-first cell does not download datasets or train. The training notebook requires explicit data/source approval and stage controls. Review the selected source licence and data manifest before enabling downloads or training.

## Archive

Historical notebook fixtures under `tests/fixtures/legacy_colab/` are used only by regression tests. They are not active training instructions or additional models.
