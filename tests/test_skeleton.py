"""工程骨架、项目代理指南与验收清单契约烟雾测试。"""

import importlib
import json
from pathlib import Path

import pytest

from lf_mask_annotator import __version__

pytestmark = pytest.mark.smoke


def test_all_skeleton_modules_importable() -> None:
    """验证所有规划模块均可正常导入且版本号已声明。"""
    module_names = [
        "lf_mask_annotator.cli",
        "lf_mask_annotator.models",
        "lf_mask_annotator.pipeline",
        "lf_mask_annotator.ingest",
        "lf_mask_annotator.center_annotator",
        "lf_mask_annotator.review_handoff",
        "lf_mask_annotator.propagator",
        "lf_mask_annotator.qa_exporter",
    ]
    for name in module_names:
        module = importlib.import_module(name)
        assert module is not None
    assert __version__ == "0.1.0"


def test_agents_md_strictly_within_30_lines(project_root: Path) -> None:
    """验证项目代理指南 .agents/rules/AGENTS.md 存在且行数严格不超过 30 行。"""
    agents_path = project_root / ".agents" / "rules" / "AGENTS.md"
    lines = agents_path.read_text(encoding="utf-8").splitlines()
    assert 0 < len(lines) <= 30


def test_acceptance_json_contract(project_root: Path) -> None:
    """验证 acceptance.json 非空、编号连续、红线-11归属终检且 passes 为布尔值。"""
    acceptance_path = project_root / "acceptance.json"
    data = json.loads(acceptance_path.read_text(encoding="utf-8"))
    items = data["items"]

    assert len(items) > 0
    assert [item["id"] for item in items] == [
        f"AC-{idx:02d}" for idx in range(1, len(items) + 1)
    ]

    ac11 = next(item for item in items if item["id"] == "AC-11")
    assert ac11["step"] == "业务步骤 7"
    assert ac11["redline"] == "红线-11"
    assert ac11["file"] == "qa_exporter.py"

    for item in items:
        assert item["verify_cmd"]
        assert isinstance(item["passes"], bool)
