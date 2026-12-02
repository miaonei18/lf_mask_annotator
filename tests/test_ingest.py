"""业务步骤 1（ingest.py）自动化验收测试：覆盖正常、边界阵列及红线-01 至红线-04。"""

import re
from pathlib import Path

import pytest
from PIL import Image

from lf_mask_annotator.ingest import discover_and_validate_batch
from lf_mask_annotator.models import BatchManifest, PipelineError, ViewCoord


def _save_synthetic_image(
    path: Path,
    *,
    size: tuple[int, int] = (32, 24),
    mode: str = "RGB",
    color: int | tuple[int, int, int] | tuple[int, int, int, int] | None = None,
) -> Path:
    """在指定路径生成一张极简合成测试图像。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if color is None:
        if mode == "L":
            fill: int | tuple[int, ...] = 128
        elif mode == "RGBA":
            fill = (40, 100, 180, 255)
        else:
            fill = (40, 100, 180)
    else:
        fill = color

    image = Image.new(mode, size, color=fill)
    image.save(path)
    return path


def _build_grid_scene(
    scene_dir: Path,
    *,
    rows: int,
    cols: int,
    size: tuple[int, int] = (32, 24),
    mode: str = "RGB",
    row_start: int = 0,
    col_start: int = 0,
    name_template: str = "{row:02d}_{col:02d}.png",
) -> Path:
    """生成完整 R×C 矩形合成子孔径图像目录。"""
    scene_dir.mkdir(parents=True, exist_ok=True)
    for r_offset in range(rows):
        for c_offset in range(cols):
            row = row_start + r_offset
            col = col_start + c_offset
            if mode == "L":
                color: int | tuple[int, int, int] = (
                    r_offset * 30 + c_offset * 15
                ) % 256
            else:
                color = ((r_offset * 40) % 256, (c_offset * 40) % 256, 120)
            filename = name_template.format(row=row, col=col)
            _save_synthetic_image(
                scene_dir / filename,
                size=size,
                mode=mode,
                color=color,
            )
    return scene_dir


def _details_for_scene(details: tuple[str, ...], scene_name: str) -> list[str]:
    """筛选报错明细中归属指定场景的条目。"""
    return [item for item in details if scene_name in item]


def _mentions_coord(text: str, row: int, col: int) -> bool:
    """检查报错文本是否明确包含指定 (row, col) 坐标。"""
    r_pat = rf"0*{row}"
    c_pat = rf"0*{col}"
    patterns = (
        rf"\(\s*{r_pat}\s*,\s*{c_pat}\s*\)",
        rf"\b(?:row|r)\s*=\s*{r_pat}\s*[,;\s]+\s*(?:col|c)\s*=\s*{c_pat}\b",
        rf"(?<!\d){r_pat}_{c_pat}(?!\d)",
        rf"第\s*{r_pat}(?!\d)\s*行[\s,，]*第?\s*{c_pat}(?!\d)\s*列",
    )
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def test_single_scene_odd_square_grid_manifest(tmp_path: Path) -> None:
    """单场景奇数方阵应解析为单条 SceneSpec，中心视角与路径一一对应。"""
    scene_dir = _build_grid_scene(
        tmp_path / "scene_3x3",
        rows=3,
        cols=3,
        size=(32, 24),
        mode="RGB",
    )

    manifest = discover_and_validate_batch(scene_dir)

    assert isinstance(manifest, BatchManifest)
    assert manifest.input_dir.resolve() == scene_dir.resolve()
    assert len(manifest.scenes) == 1

    scene = manifest.scenes[0]
    assert scene.scene_id == "scene_3x3"
    assert scene.source_dir.resolve() == scene_dir.resolve()
    assert (scene.rows, scene.cols) == (3, 3)
    assert scene.center == ViewCoord(1, 1)
    assert (scene.width, scene.height) == (32, 24)
    assert scene.color_mode == "RGB"
    assert len(scene.views) == 9
    assert scene.views[scene.center].name == "01_01.png"

    for row in range(3):
        for col in range(3):
            coord = ViewCoord(row, col)
            assert coord in scene.views
            assert (
                scene.views[coord].resolve()
                == (scene_dir / f"{row:02d}_{col:02d}.png").resolve()
            )


def test_multi_scene_batch_heterogeneous_grids_and_modes(tmp_path: Path) -> None:
    """多场景批量应支持任意矩形尺寸、不同宽高与纯灰度/彩色场景，并稳定排序。"""
    batch_root = tmp_path / "batch_valid"
    # 故意乱序创建子场景，验证输出按 scene_id 稳定排序。
    _build_grid_scene(
        batch_root / "scene_b",
        rows=3,
        cols=5,
        size=(40, 28),
        mode="RGB",
    )
    _build_grid_scene(
        batch_root / "scene_a",
        rows=5,
        cols=3,
        size=(24, 24),
        mode="L",
    )
    _build_grid_scene(
        batch_root / "scene_c",
        rows=1,
        cols=3,
        size=(16, 12),
        mode="RGB",
        name_template="{row:02d}_{col:02d}.jpg",
    )

    manifest = discover_and_validate_batch(batch_root)

    assert manifest.input_dir.resolve() == batch_root.resolve()
    assert [scene.scene_id for scene in manifest.scenes] == [
        "scene_a",
        "scene_b",
        "scene_c",
    ]

    scene_a, scene_b, scene_c = manifest.scenes
    assert (scene_a.rows, scene_a.cols) == (5, 3)
    assert scene_a.center == ViewCoord(2, 1)
    assert (scene_a.width, scene_a.height) == (24, 24)
    assert scene_a.color_mode == "L"
    assert len(scene_a.views) == 15
    assert scene_a.views[scene_a.center].name == "02_01.png"

    assert (scene_b.rows, scene_b.cols) == (3, 5)
    assert scene_b.center == ViewCoord(1, 2)
    assert (scene_b.width, scene_b.height) == (40, 28)
    assert scene_b.color_mode == "RGB"
    assert len(scene_b.views) == 15
    assert scene_b.views[scene_b.center].name == "01_02.png"

    assert (scene_c.rows, scene_c.cols) == (1, 3)
    assert scene_c.center == ViewCoord(0, 1)
    assert (scene_c.width, scene_c.height) == (16, 12)
    assert scene_c.color_mode == "RGB"
    assert len(scene_c.views) == 3
    assert scene_c.views[scene_c.center].name == "00_01.jpg"


def test_boundary_even_grid_determines_consistent_center(tmp_path: Path) -> None:
    """偶数行列阵列应合法通过，并按左上中心约定确定唯一中心视角。"""
    scene_2x4 = _build_grid_scene(
        tmp_path / "scene_even_2x4",
        rows=2,
        cols=4,
        size=(20, 16),
    )
    scene_4x4 = _build_grid_scene(
        tmp_path / "scene_even_4x4",
        rows=4,
        cols=4,
        size=(20, 16),
    )

    manifest_2x4 = discover_and_validate_batch(scene_2x4)
    spec_2x4 = manifest_2x4.scenes[0]
    assert (spec_2x4.rows, spec_2x4.cols) == (2, 4)
    assert spec_2x4.center == ViewCoord(0, 1)
    assert spec_2x4.views[spec_2x4.center].name == "00_01.png"
    assert len(spec_2x4.views) == 8

    manifest_4x4 = discover_and_validate_batch(scene_4x4)
    spec_4x4 = manifest_4x4.scenes[0]
    assert (spec_4x4.rows, spec_4x4.cols) == (4, 4)
    assert spec_4x4.center == ViewCoord(1, 1)
    assert spec_4x4.views[spec_4x4.center].name == "01_01.png"
    assert len(spec_4x4.views) == 16


def test_boundary_nonzero_start_and_prefixed_naming(tmp_path: Path) -> None:
    """非零起始坐标与显式前缀行列命名应归一化为 0 基坐标并保留原文件映射。"""
    batch_root = tmp_path / "batch_boundary_names"
    _build_grid_scene(
        batch_root / "scene_one_based",
        rows=3,
        cols=5,
        row_start=1,
        col_start=1,
        name_template="{row:02d}_{col:02d}.png",
    )
    _build_grid_scene(
        batch_root / "scene_rc_prefixed",
        rows=3,
        cols=3,
        row_start=2,
        col_start=10,
        name_template="view_r{row:02d}_c{col:02d}.png",
    )

    manifest = discover_and_validate_batch(batch_root)
    by_id = {scene.scene_id: scene for scene in manifest.scenes}

    one_based = by_id["scene_one_based"]
    assert (one_based.rows, one_based.cols) == (3, 5)
    assert one_based.center == ViewCoord(1, 2)
    assert len(one_based.views) == 15
    assert one_based.views[ViewCoord(0, 0)].name == "01_01.png"
    assert one_based.views[one_based.center].name == "02_03.png"
    assert one_based.views[ViewCoord(2, 4)].name == "03_05.png"

    rc_prefixed = by_id["scene_rc_prefixed"]
    assert (rc_prefixed.rows, rc_prefixed.cols) == (3, 3)
    assert rc_prefixed.center == ViewCoord(1, 1)
    assert len(rc_prefixed.views) == 9
    assert rc_prefixed.views[ViewCoord(0, 0)].name == "view_r02_c10.png"
    assert rc_prefixed.views[rc_prefixed.center].name == "view_r03_c11.png"
    assert rc_prefixed.views[ViewCoord(2, 2)].name == "view_r04_c12.png"


def test_redline_01_blocks_empty_corrupt_and_non_image_with_full_batch_report(
    tmp_path: Path,
) -> None:
    """红线-01：空目录、空场景、损坏图或非图片文件必须扫完全批一次性报全错并拦停。"""
    # 1. 空批次目录与不存在目录均应立即拦停。
    empty_batch = tmp_path / "empty_batch"
    empty_batch.mkdir()
    with pytest.raises(PipelineError) as empty_exc:
        discover_and_validate_batch(empty_batch)
    assert empty_exc.value.details

    missing_batch = tmp_path / "does_not_exist"
    with pytest.raises(PipelineError) as missing_exc:
        discover_and_validate_batch(missing_batch)
    assert missing_exc.value.details

    # 2. 多场景复合违规批次：必须一次性扫完并报出全部 3 个异常场景与具体非法文件。
    faulty_batch = tmp_path / "faulty_batch"
    (faulty_batch / "scene_empty").mkdir(parents=True)

    corrupt_scene = _build_grid_scene(faulty_batch / "scene_corrupt", rows=2, cols=2)
    (corrupt_scene / "01_01.png").write_bytes(b"corrupted-not-a-valid-png")

    non_image_scene = _build_grid_scene(
        faulty_batch / "scene_non_image",
        rows=2,
        cols=2,
    )
    (non_image_scene / "notes.txt").write_text("stray note", encoding="utf-8")
    (non_image_scene / "raw_capture.lfr").write_bytes(b"\x00\x01RAW_LF")

    _build_grid_scene(faulty_batch / "scene_ok", rows=2, cols=2)

    with pytest.raises(PipelineError) as batch_exc:
        discover_and_validate_batch(faulty_batch)

    details = batch_exc.value.details
    assert _details_for_scene(details, "scene_empty")
    corrupt_lines = _details_for_scene(details, "scene_corrupt")
    assert any("01_01.png" in line for line in corrupt_lines)

    non_image_lines = _details_for_scene(details, "scene_non_image")
    assert any("notes.txt" in line for line in non_image_lines)
    assert any("raw_capture.lfr" in line for line in non_image_lines)
    assert not _details_for_scene(details, "scene_ok")

    # 3. 单场景输入同时含损坏图与非图片时，同样应一次性列出全部问题文件。
    single_bad = _build_grid_scene(tmp_path / "single_bad_scene", rows=2, cols=2)
    (single_bad / "01_00.png").write_bytes(b"broken-image-bytes")
    (single_bad / "extra.txt").write_text("junk", encoding="utf-8")

    with pytest.raises(PipelineError) as single_exc:
        discover_and_validate_batch(single_bad)

    single_details = single_exc.value.details
    assert any("01_00.png" in line for line in single_details)
    assert any("extra.txt" in line for line in single_details)


def test_redline_02_blocks_missing_duplicate_and_non_rectangular_grids(
    tmp_path: Path,
) -> None:
    """红线-02：缺角少张、重复视角或拼不成完整矩形必须拦停并报场景与具体位置。"""
    batch_root = tmp_path / "grid_faults"

    # 场景 1：3×3 阵列删除右上角 (0, 2)。
    missing_corner = _build_grid_scene(
        batch_root / "scene_missing_corner",
        rows=3,
        cols=3,
    )
    (missing_corner / "00_02.png").unlink()

    # 场景 2：2×2 阵列存在坐标 (0, 1) 的重复文件（PNG 与 JPG 冲突）。
    dup_scene = _build_grid_scene(batch_root / "scene_duplicate_view", rows=2, cols=2)
    _save_synthetic_image(dup_scene / "00_01.jpg", size=(32, 24), mode="RGB")

    # 场景 3：仅有第 0 行与第 2 行，缺失整个第 1 行的 (1, 0) 与 (1, 1)。
    skipped_row = batch_root / "scene_skipped_row"
    for row in (0, 2):
        for col in (0, 1):
            _save_synthetic_image(skipped_row / f"{row:02d}_{col:02d}.png")

    # 场景 4：第 0 行有 3 列、第 1 行仅有 2 列，缺失 (1, 2)。
    ragged_scene = batch_root / "scene_ragged"
    for col in range(3):
        _save_synthetic_image(ragged_scene / f"00_{col:02d}.png")
    for col in range(2):
        _save_synthetic_image(ragged_scene / f"01_{col:02d}.png")

    with pytest.raises(PipelineError) as exc_info:
        discover_and_validate_batch(batch_root)

    details = exc_info.value.details

    corner_text = "\n".join(_details_for_scene(details, "scene_missing_corner"))
    assert corner_text
    assert _mentions_coord(corner_text, 0, 2)

    dup_text = "\n".join(_details_for_scene(details, "scene_duplicate_view"))
    assert dup_text
    assert _mentions_coord(dup_text, 0, 1)
    assert "重复" in dup_text or ("00_01.png" in dup_text and "00_01.jpg" in dup_text)

    skipped_text = "\n".join(_details_for_scene(details, "scene_skipped_row"))
    assert skipped_text
    assert _mentions_coord(skipped_text, 1, 0)
    assert _mentions_coord(skipped_text, 1, 1)

    ragged_text = "\n".join(_details_for_scene(details, "scene_ragged"))
    assert ragged_text
    assert _mentions_coord(ragged_text, 1, 2)


def test_redline_03_blocks_inconsistent_dimensions_and_mixed_color_modes(
    tmp_path: Path,
) -> None:
    """红线-03：同场景宽高不一或黑白彩色混杂必须拦停定位图片，且不修改原图。"""
    batch_root = tmp_path / "image_prop_faults"

    # 场景 1：2×3 阵列中 4 张为 32×24，另两张分别宽不一致与高不一致。
    size_scene = _build_grid_scene(
        batch_root / "scene_size_mismatch",
        rows=2,
        cols=3,
        size=(32, 24),
        mode="RGB",
    )
    bad_width_path = _save_synthetic_image(
        size_scene / "01_01.png",
        size=(40, 24),
        mode="RGB",
    )
    bad_height_path = _save_synthetic_image(
        size_scene / "01_02.png",
        size=(32, 20),
        mode="RGB",
    )

    # 场景 2：2×2 同尺寸阵列中 3 张为 RGB，1 张为灰度 L。
    mode_scene = _build_grid_scene(
        batch_root / "scene_mode_mismatch",
        rows=2,
        cols=2,
        size=(32, 24),
        mode="RGB",
    )
    bad_mode_path = _save_synthetic_image(
        mode_scene / "01_00.png",
        size=(32, 24),
        mode="L",
    )

    with pytest.raises(PipelineError) as exc_info:
        discover_and_validate_batch(batch_root)

    details = exc_info.value.details
    size_lines = _details_for_scene(details, "scene_size_mismatch")
    assert any("01_01.png" in line for line in size_lines)
    assert any("01_02.png" in line for line in size_lines)

    mode_lines = _details_for_scene(details, "scene_mode_mismatch")
    assert any("01_00.png" in line for line in mode_lines)

    # 确认拦截过程中绝未私自拉伸、裁切或转换通道。
    with Image.open(bad_width_path) as img_w:
        assert img_w.size == (40, 24)
    with Image.open(bad_height_path) as img_h:
        assert img_h.size == (32, 20)
    with Image.open(bad_mode_path) as img_m:
        assert img_m.mode == "L"


def test_redline_04_blocks_unparseable_and_order_guessing_filenames(
    tmp_path: Path,
) -> None:
    """红线-04：文件名无法解析行列位置时必须拦停并提示核对命名，绝不按顺序硬猜。"""
    batch_root = tmp_path / "naming_faults"

    # 场景 1：9 张一维顺序编号（平方数），专门防止按字典序硬猜 3×3。
    seq_scene = batch_root / "scene_seq_1d"
    for idx in range(9):
        _save_synthetic_image(seq_scene / f"frame_{idx:03d}.png")

    # 场景 2：纯文字命名，无任何行列数字。
    text_scene = batch_root / "scene_no_coords"
    for name in (
        "top_left.png",
        "top_right.png",
        "bottom_left.png",
        "bottom_right.png",
    ):
        _save_synthetic_image(text_scene / name)

    # 场景 3：3 张合规命名混入 1 张无法解析的文件，防止硬猜补位到 (1, 1)。
    partial_scene = batch_root / "scene_partial_unparseable"
    for coord_name in ("00_00.png", "00_01.png", "01_00.png", "unknown_view.png"):
        _save_synthetic_image(partial_scene / coord_name)

    with pytest.raises(PipelineError) as exc_info:
        discover_and_validate_batch(batch_root)

    details = exc_info.value.details
    assert _details_for_scene(details, "scene_seq_1d")
    assert _details_for_scene(details, "scene_no_coords")

    partial_lines = _details_for_scene(details, "scene_partial_unparseable")
    assert any("unknown_view.png" in line for line in partial_lines)

    combined = f"{exc_info.value}\n" + "\n".join(details)
    assert "命名" in combined or "行列" in combined


def test_batch_aggregates_errors_across_all_redlines_in_single_pass(
    tmp_path: Path,
) -> None:
    """跨红线复合异常批次必须扫完全批，在单次拦停中报齐全部 4 类异常场景。"""
    batch_root = tmp_path / "cross_redline_faults"

    # 红线-01：混入非图片文件
    r1_scene = _build_grid_scene(batch_root / "scene_r1_non_image", rows=2, cols=2)
    (r1_scene / "readme.txt").write_text("unexpected", encoding="utf-8")

    # 红线-02：缺角
    r2_scene = _build_grid_scene(batch_root / "scene_r2_missing", rows=2, cols=2)
    (r2_scene / "01_01.png").unlink()

    # 红线-03：宽高不一
    r3_scene = _build_grid_scene(batch_root / "scene_r3_size", rows=2, cols=2)
    _save_synthetic_image(r3_scene / "01_01.png", size=(40, 24), mode="RGB")

    # 红线-04：一维命名不可解析
    r4_scene = batch_root / "scene_r4_naming"
    for idx in range(4):
        _save_synthetic_image(r4_scene / f"img_{idx}.png")

    # 合法对照场景：不应出现在报错明细中
    _build_grid_scene(batch_root / "scene_valid", rows=2, cols=2)

    with pytest.raises(PipelineError) as exc_info:
        discover_and_validate_batch(batch_root)

    details = exc_info.value.details
    assert _details_for_scene(details, "scene_r1_non_image")
    assert _details_for_scene(details, "scene_r2_missing")
    assert _details_for_scene(details, "scene_r3_size")
    assert _details_for_scene(details, "scene_r4_naming")
    assert not _details_for_scene(details, "scene_valid")


def test_regression_resolves_relative_input_and_blocks_reserved_scene_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """高-1/高-2 回归：相对路径输入须解析为绝对路径，保留目录名作场景名必须拦停。"""
    scene_dir = _build_grid_scene(tmp_path / "scene_rel_ok", rows=2, cols=2)
    monkeypatch.chdir(scene_dir)

    manifest = discover_and_validate_batch(Path("."))
    assert manifest.input_dir.is_absolute()
    assert len(manifest.scenes) == 1
    scene = manifest.scenes[0]
    assert scene.scene_id == "scene_rel_ok"
    assert scene.source_dir.is_absolute()
    assert all(path.is_absolute() for path in scene.views.values())

    bad_batch = tmp_path / "reserved_names_batch"
    _build_grid_scene(bad_batch / "_work", rows=2, cols=2)
    _build_grid_scene(bad_batch / "_quarantine", rows=2, cols=2)
    _build_grid_scene(bad_batch / "scene_valid", rows=2, cols=2)

    with pytest.raises(PipelineError) as exc_info:
        discover_and_validate_batch(bad_batch)

    details_text = "\n".join(exc_info.value.details)
    assert "_work" in details_text
    assert "_quarantine" in details_text
    assert "scene_valid" not in details_text
