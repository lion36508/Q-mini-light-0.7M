from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _imported_top_level_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".", 1)[0])
    return modules


def test_legacy_and_addsub_packages_have_no_cross_imports() -> None:
    legacy_files = sorted((ROOT / "qmini").rglob("*.py"))
    addsub_files = sorted((ROOT / "qmini_addsub").rglob("*.py"))
    assert legacy_files and addsub_files

    legacy_cross_imports = {
        f"{path.relative_to(ROOT)} -> qmini_addsub"
        for path in legacy_files
        if "qmini_addsub" in _imported_top_level_modules(path)
    }
    addsub_cross_imports = {
        f"{path.relative_to(ROOT)} -> qmini"
        for path in addsub_files
        if "qmini" in _imported_top_level_modules(path)
    }

    assert not legacy_cross_imports, sorted(legacy_cross_imports)
    assert not addsub_cross_imports, sorted(addsub_cross_imports)


def test_model_profiles_and_notebooks_are_explicitly_owned() -> None:
    expected_paths = (
        "configs/qmini_light_0.7m.json",
        "configs/qmini_smoke.json",
        "configs/qmini_addsub_2m.json",
        "colab/QMini_English_CPU_One_Click_Resume.ipynb",
        "colab/QMini_Existing_Drive_Data_CPU_Chat.ipynb",
        "colab/QMini_AddSub_2M_Model_First.ipynb",
        "colab/QMini_AddSub_2M_One_Click.ipynb",
        "colab/QMini_AddSub_V1_From_Scratch.ipynb",
    )
    missing = [relative for relative in expected_paths if not (ROOT / relative).is_file()]
    assert not missing, f"Model-owned config/notebook paths are missing: {missing}"


def test_legacy_and_addsub_training_checkpoint_formats_are_distinct() -> None:
    legacy_source = (ROOT / "qmini" / "train.py").read_text(encoding="utf-8")
    addsub_source = (ROOT / "qmini_addsub" / "train.py").read_text(encoding="utf-8")
    assert "qmini-checkpoint-v2" in legacy_source
    assert "qmini-addsub-training-v5" in addsub_source
    assert "qmini-checkpoint-v2" not in addsub_source
    assert "qmini-addsub-training-v5" not in legacy_source


def test_addsub_source_bundle_is_not_allowed_to_include_legacy_assets() -> None:
    from qmini_addsub.initialize import SOURCE_DIRECTORIES, SOURCE_FILES

    assert SOURCE_DIRECTORIES == ("qmini_addsub",)
    assert "configs/qmini_addsub_2m.json" in SOURCE_FILES
    assert not any(
        relative.startswith(("qmini/", "configs/qmini_light", "colab/QMini_English"))
        for relative in SOURCE_FILES
    )
