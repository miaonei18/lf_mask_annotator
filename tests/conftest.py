"""公共测试夹具：提供项目根目录、临时合成光场场景与模拟工作目录。"""

from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture()
def project_root() -> Path:
    """返回仓库根目录路径。"""
    return Path(__file__).resolve().parent.parent


@pytest.fixture()
def dummy_scene_dir(tmp_path: Path) -> Path:
    """在临时目录生成最小 3x3 合成子孔径图像目录。"""
    scene_dir = tmp_path / "scene_3x3"
    scene_dir.mkdir(parents=True, exist_ok=True)
    for row in range(3):
        for col in range(3):
            image = Image.new("RGB", (32, 24), color=(row * 40, col * 40, 120))
            image.save(scene_dir / f"{row:02d}_{col:02d}.png")
    return scene_dir


@pytest.fixture()
def dummy_work_dir(tmp_path: Path) -> Path:
    """在临时目录生成模拟的批次工作目录。"""
    work_dir = tmp_path / "work_batch"
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir
