# Q-Mini Light Legacy

This directory is the ownership index for the preserved Q-Mini Light baseline. The canonical implementation remains at qmini/ for import and checkpoint compatibility.

- Registry: models/legacy/model.json
- Production profile: configs/qmini_light_0.7m.json
- CI-only smoke profile: configs/qmini_smoke.json (not a third model)
- English CPU training/resume: colab/QMini_English_CPU_One_Click_Resume.ipynb
- Existing-checkpoint chat: colab/QMini_Existing_Drive_Data_CPU_Chat.ipynb

The legacy model keeps its own Q2-v2 codebook, tokenizer, checkpoints, datasets, optimizer state and Drive lineage. It is not the Add/Sub model and does not provide the Add/Sub five-symbol format or Add/Sub-only runtime.

Do not rename or overwrite this package as part of Add/Sub development.
