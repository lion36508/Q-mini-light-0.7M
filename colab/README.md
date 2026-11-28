# Supported Colab entry points

The repository contains exactly two model implementations. The notebooks below are workflow entry points for those two model lines; notebook count does not imply additional models. Their Drive folders, tokenizers, datasets, optimizer state and checkpoints must remain separate.

## Legacy Q-Mini Light

- Training/resume: [Q-Mini English CPU resume](QMini_English_CPU_One_Click_Resume.ipynb)
- Existing-checkpoint chat: [Q-Mini existing Drive data chat](QMini_Existing_Drive_Data_CPU_Chat.ipynb)
- Source package: qmini/
- Configuration: configs/qmini_light_0.7m.json
- Registry: models/legacy/model.json

These notebooks work with the legacy checkpoint/data lineage only. Preserve existing Drive artifacts.

## Q-Mini Add/Sub

- Dataset-free model bootstrap: [Add/Sub model first](QMini_AddSub_2M_Model_First.ipynb)
- One-click training/resume: [Add/Sub 2M one click](QMini_AddSub_2M_One_Click.ipynb)
- Additional from-scratch experiment: [Add/Sub v1](QMini_AddSub_V1_From_Scratch.ipynb)
- Source package: qmini_addsub/
- Configuration: configs/qmini_addsub_2m.json
- Registry: models/addsub/model.json

These are different workflow stages/experiments for the same Add/Sub implementation, not three independent models. The model-first notebook creates the step-zero model bundle before any dataset preparation. Data preparation and expensive training stages must remain opt-in.

## Archive and fixtures

Historical Colab fixtures under tests/fixtures/legacy_colab/ are regression-test inputs only. They are not active training instructions or additional models.
