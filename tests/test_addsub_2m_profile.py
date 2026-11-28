from __future__ import annotations

import json
from pathlib import Path

import pytest

from qmini_addsub.config import AddSubConfig, MAX_PARAMETER_BUDGET
from qmini_addsub.model import AddSubLanguageModel
from qmini_addsub.preflight import run_training_preflight


ROOT = Path(__file__).resolve().parents[1]


def test_parameter_estimator_matches_compact_reference_profile():
    config = AddSubConfig()
    model = AddSubLanguageModel(config, seed=7)
    assert config.estimated_parameter_count() == 760_340
    assert model.parameter_count() == config.estimated_parameter_count()


def test_active_two_million_profile_is_under_the_hard_cap():
    path = ROOT / "configs" / "qmini_addsub_2m.json"
    config = AddSubConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    model = AddSubLanguageModel(config, seed=7)
    assert config.d_model == 128
    assert config.d_hidden == 448
    assert config.n_layers == 4
    assert config.max_context == 512
    assert config.estimated_parameter_count() == 1_985_684
    assert model.parameter_count() == 1_985_684
    assert model.parameter_count() <= MAX_PARAMETER_BUDGET


def test_config_rejects_profiles_that_exceed_two_million_parameters():
    with pytest.raises(ValueError, match="parameter ceiling"):
        AddSubConfig(d_model=128, d_hidden=500, n_layers=4).validate()
    assert MAX_PARAMETER_BUDGET == 2_000_000


def test_active_two_million_profile_completes_a_real_cpu_optimizer_step():
    path = ROOT / "configs" / "qmini_addsub_2m.json"
    report = run_training_preflight(
        path,
        device_name="cpu",
        num_threads=2,
        batch_size=1,
        sequence_length=16,
    )
    assert report["status"] == "training_engine_preflight_passed"
    assert report["parameter_count"] == 1_985_684
    assert report["optimizer_step_completed"] is True
    assert report["device"] == "cpu"


def test_training_preflight_runs_a_real_optimizer_step_without_writing_artifacts(tmp_path):
    config = AddSubConfig(
        vocab_size=300,
        d_model=32,
        d_hidden=48,
        n_layers=1,
        n_experts=2,
        kernel_size=3,
        max_context=32,
        dropout=0.0,
    )
    config_path = tmp_path / "profile.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    report = run_training_preflight(
        config_path,
        device_name="cpu",
        num_threads=1,
        batch_size=1,
        sequence_length=8,
    )
    assert report["status"] == "training_engine_preflight_passed"
    assert report["optimizer_step_completed"] is True
    assert report["parameter_count"] == config.estimated_parameter_count()
    assert report["synthetic_preflight_tokens_are_not_training_data"] is True
    assert {path.name for path in tmp_path.iterdir()} == {"profile.json"}


def test_one_click_colab_notebook_is_single_cell_and_syntax_valid():
    import ast

    path = ROOT / "colab" / "QMini_AddSub_2M_One_Click.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    assert len(code_cells) == 1
    ast.parse(code_cells[0], filename=str(path))
    # The Drive model-first initializer and this training notebook must use
    # the same explicit 2M architecture profile. The smaller AddSubConfig
    # Python defaults are not the Colab 2M profile.
    assert "model_config.d_model != 128" in code_cells[0]
    assert "model_config.d_hidden != 448" in code_cells[0]
    assert "model_config.d_model != 96" not in code_cells[0]
    assert "model_config.d_hidden != 170" not in code_cells[0]
    assert "drive.mount(\"/content/drive\")" in code_cells[0]
    assert "trainability_addsub_2m_v1" in code_cells[0]
    assert "PRETRAIN_STEPS = 20_000" in code_cells[0]
    assert "SFT_STEPS = 2_000" in code_cells[0]
    assert 'approval == "I ACCEPT" or approval.startswith("I ACCEPT ")' in code_cells[0]
    assert "qmini-source-license-approval-v1" in code_cells[0]
    assert "approval_tmp.replace(LICENSE_APPROVAL_PATH)" in code_cells[0]
    assert "qmini_addsub.preflight" in code_cells[0]
    assert 'sys.path.insert(0, repo_import_path)' in code_cells[0]
    assert 'import qmini_addsub' in code_cells[0]
    assert 'package_origin' in code_cells[0]
    assert 'REPO_DIR not in package_origin.parents' in code_cells[0]


def test_addsub_readme_distinguishes_compact_and_active_colab_profiles():
    readme = (ROOT / "qmini_addsub" / "README.md").read_text(encoding="utf-8")
    assert "Compact reference profile (Python defaults)" in readme
    assert "Active Colab 2M training profile" in readme
    assert "760,340 parameters" in readme
    assert "1,887,644 parameters" in readme
    assert "not a third model" in readme
