from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_PACKAGES = {
    "qmini": "qmini_addsub",
    "qmini_addsub": "qmini",
}


def _cross_package_imports(package_name: str, forbidden_package: str) -> list[str]:
    package_root = ROOT / package_name
    findings: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            imported = None
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported = [node.module]
            if imported and any(
                item == forbidden_package or item.startswith(forbidden_package + ".")
                for item in imported
            ):
                findings.append(f"{path.relative_to(ROOT)}:{node.lineno}: {imported}")
    return findings


def test_registry_declares_exactly_two_independent_model_lines() -> None:
    legacy = json.loads((ROOT / "models/legacy/model.json").read_text(encoding="utf-8"))
    addsub = json.loads((ROOT / "models/addsub/model.json").read_text(encoding="utf-8"))
    assert legacy["model_id"] == "qmini-light-legacy"
    assert addsub["model_id"] == "qmini-addsub-v1"
    assert legacy["source_package"] == "qmini"
    assert addsub["source_package"] == "qmini_addsub"
    assert legacy["forbidden_dependency"] == "qmini_addsub"
    assert addsub["forbidden_dependency"] == "qmini"
    assert legacy["configured_parameter_count"] == 705742
    assert addsub["configured_parameter_count_at_vocab_1024"] == 1985684
    assert addsub["initialized_parameter_count_at_vocab_264"] == 1887644
    assert addsub["api_default_profile"]["configured_parameter_count"] == 760340


def test_python_model_packages_do_not_import_each_other() -> None:
    for package_name, forbidden_package in MODEL_PACKAGES.items():
        findings = _cross_package_imports(package_name, forbidden_package)
        assert not findings, "\n".join(findings)


def test_addsub_drive_source_snapshot_is_not_configured_to_vendor_legacy() -> None:
    source = (ROOT / "qmini_addsub/initialize.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "SOURCE_DIRECTORIES"
                for target in node.targets)
    )
    assert ast.literal_eval(assignment.value) == ("qmini_addsub",)
    assert 'source_root / "qmini" / "__init__.py"' not in source
    assert 'include = ["qmini_addsub*", "scripts*"]' in source
    assert '"qmini-addsub-source-snapshot-v1"' in source
    assert "MODEL_PROJECT_README.md" in source


def test_registry_paths_resolve_to_existing_model_owned_assets() -> None:
    for manifest_path in ("models/legacy/model.json", "models/addsub/model.json"):
        manifest = json.loads((ROOT / manifest_path).read_text(encoding="utf-8"))
        assert (ROOT / manifest["source_package"]).is_dir()
        assert (ROOT / manifest["primary_config"]).is_file()
        assert all((ROOT / path).is_file() for path in manifest["owned_colab_entrypoints"])


def test_ci_derives_active_notebook_syntax_checks_from_model_registry() -> None:
    workflow = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert 'Path("models/legacy/model.json")' in workflow
    assert 'Path("models/addsub/model.json")' in workflow
    for manifest_path in ("models/legacy/model.json", "models/addsub/model.json"):
        manifest = json.loads((ROOT / manifest_path).read_text(encoding="utf-8"))
        for notebook in manifest["owned_colab_entrypoints"]:
            assert (ROOT / notebook).is_file()


def test_legacy_master_cli_is_explicitly_scoped_to_legacy_model() -> None:
    master = (ROOT / "QMINI_MASTER.py").read_text(encoding="utf-8")
    assert "Legacy Q-Mini Light master entry point" in master
    assert "qmini/ only" in master
    assert "separate qmini-addsub-* commands" in master


def test_legacy_drive_knowledge_index_excludes_addsub_workspace() -> None:
    notebook = json.loads(
        (ROOT / "colab/QMini_Existing_Drive_Data_CPU_Chat.ipynb").read_text(encoding="utf-8")
    )
    source = "\n".join(
        cell.get("source", "") if isinstance(cell.get("source", ""), str)
        else "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert 'ADD_SUB_DRIVE_ROOT = MYDRIVE / "Q mini 2 light"' in source
    assert "EXCLUDED_MODEL_ROOTS = (ADD_SUB_DRIVE_ROOT.resolve(),)" in source
    assert "is_excluded_model_path(resolved)" in source
    assert "SELECT path FROM indexed_files" in source
    assert "DELETE FROM chunks WHERE source=?" in source
    assert "DELETE FROM indexed_files WHERE path=?" in source
