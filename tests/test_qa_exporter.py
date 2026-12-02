"""业务步骤 7-8（qa_exporter.py）考题：覆盖红线-11 至 红线-15 与 AC-18。"""

import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lf_mask_annotator.models import (
    BatchManifest,
    BatchReport,
    PipelineError,
    SceneSpec,
    ViewCoord,
)
from lf_mask_annotator.qa_exporter import (
    check_output_safety,
    verify_and_export_batch,
)


def _create_scene_spec(
    root_dir: Path,
    scene_id: str,
    *,
    rows: int = 3,
    cols: int = 3,
    width: int = 64,
    height: int = 64,
    row_start: int = 0,
    col_start: int = 0,
    name_template: str = "{row:02d}_{col:02d}.png",
) -> SceneSpec:
    """生成极简合成场景目录与对应 SceneSpec。"""
    scene_dir = root_dir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    views: dict[ViewCoord, Path] = {}
    for r_off in range(rows):
        for c_off in range(cols):
            name = name_template.format(row=row_start + r_off, col=col_start + c_off)
            img_path = scene_dir / name
            Image.new("RGB", (width, height), color=(40, 80, 120)).save(img_path)
            views[ViewCoord(row=r_off, col=c_off)] = img_path

    center = ViewCoord(row=(rows - 1) // 2, col=(cols - 1) // 2)
    return SceneSpec(
        scene_id=scene_id,
        source_dir=scene_dir,
        rows=rows,
        cols=cols,
        center=center,
        width=width,
        height=height,
        color_mode="RGB",
        views=views,
    )


def _write_smooth_binary_scene_masks(
    raw_mask_dir: Path,
    scene: SceneSpec,
    *,
    box_w: int = 20,
    box_h: int = 20,
    step_px: int = 2,
) -> Path:
    """生成平滑视差移动、严格单通道 {0, 255} 的合格全视角合成掩码。"""
    scene_mask_dir = raw_mask_dir / scene.scene_id
    scene_mask_dir.mkdir(parents=True, exist_ok=True)
    cx = scene.width // 2
    cy = scene.height // 2

    for coord, orig_path in scene.views.items():
        dx = (coord.col - scene.center.col) * step_px
        dy = (coord.row - scene.center.row) * step_px
        x0 = max(0, cx - box_w // 2 + dx)
        y0 = max(0, cy - box_h // 2 + dy)
        x1 = min(scene.width, x0 + box_w)
        y1 = min(scene.height, y0 + box_h)

        arr = np.zeros((scene.height, scene.width), dtype=np.uint8)
        arr[y0:y1, x0:x1] = 255
        Image.fromarray(arr, mode="L").save(scene_mask_dir / f"{orig_path.stem}.png")

    return scene_mask_dir


def test_redline_11_blocks_non_binary_gray_rgba_and_rgb_masks(tmp_path: Path) -> None:
    """红线-11：任意视角出现灰边、透明通道或彩色通道必须拦截隔离，绝不混入成品。"""
    input_dir = tmp_path / "in"
    raw_dir = tmp_path / "raw_masks"
    output_dir = tmp_path / "out_masks"

    scene_gray = _create_scene_spec(input_dir, "scene_gray_pixels")
    scene_rgba = _create_scene_spec(input_dir, "scene_rgba_alpha")
    scene_rgb = _create_scene_spec(input_dir, "scene_rgb_color")
    scene_ok = _create_scene_spec(input_dir, "scene_valid_binary")
    manifest = BatchManifest(
        input_dir=input_dir,
        scenes=(scene_gray, scene_rgba, scene_rgb, scene_ok),
    )

    for scene in manifest.scenes:
        _write_smooth_binary_scene_masks(raw_dir, scene)

    # 1. 混入灰色过渡像素（值 128）
    gray_path = raw_dir / "scene_gray_pixels" / "01_02.png"
    with Image.open(gray_path) as img:
        gray_arr = np.asarray(img).copy()
    gray_arr[10:14, 10:14] = 128
    Image.fromarray(gray_arr, mode="L").save(gray_path)

    # 2. 混入透明通道 RGBA
    rgba_path = raw_dir / "scene_rgba_alpha" / "00_01.png"
    with Image.open(rgba_path) as img:
        rgba_img = img.convert("RGBA")
    rgba_img.save(rgba_path)

    # 3. 混入三通道彩色 RGB
    rgb_path = raw_dir / "scene_rgb_color" / "02_00.png"
    with Image.open(rgb_path) as img:
        rgb_img = img.convert("RGB")
    rgb_img.save(rgb_path)

    report = verify_and_export_batch(
        manifest,
        raw_dir,
        output_dir,
        overwrite=False,
    )

    assert report.total_scenes == 4
    assert report.exported_scenes == 1
    assert len(report.quarantined) == 3

    q_map = {item.scene_id: item for item in report.quarantined}
    assert ViewCoord(1, 2) in q_map["scene_gray_pixels"].flagged_views
    assert ViewCoord(0, 1) in q_map["scene_rgba_alpha"].flagged_views
    assert ViewCoord(2, 0) in q_map["scene_rgb_color"].flagged_views

    # 3 个非法场景绝不可出现在合格成品目录，且物理隔离在 _quarantine 下。
    for bad_id in ("scene_gray_pixels", "scene_rgba_alpha", "scene_rgb_color"):
        assert not (output_dir / bad_id).exists()
        assert (output_dir / "_quarantine" / bad_id).is_dir()

    # 合格对照场景正常导出。
    assert (output_dir / "scene_valid_binary").is_dir()
    assert len(list((output_dir / "scene_valid_binary").glob("*.png"))) == 9

    # 核对质检总报告文本确实记录了全部 3 个被隔离场景。
    report_text = (output_dir / "batch_qa_report.md").read_text(encoding="utf-8")
    assert "scene_gray_pixels" in report_text
    assert "scene_rgba_alpha" in report_text
    assert "scene_rgb_color" in report_text


def test_redline_12_isolates_noisy_speckles_and_wrong_dimensions(
    tmp_path: Path,
) -> None:
    """红线-12：任意视角孤立碎点过多或宽高不符必须物理隔离并在总报告标红出错视角。"""
    input_dir = tmp_path / "in"
    raw_dir = tmp_path / "raw_masks"
    output_dir = tmp_path / "out_masks"

    scene_noisy = _create_scene_spec(
        input_dir, "scene_noisy_speckles", width=64, height=48
    )
    scene_size = _create_scene_spec(input_dir, "scene_wrong_size", width=64, height=48)
    scene_clean = _create_scene_spec(input_dir, "scene_clean", width=64, height=48)
    manifest = BatchManifest(
        input_dir=input_dir,
        scenes=(scene_noisy, scene_size, scene_clean),
    )

    for scene in manifest.scenes:
        _write_smooth_binary_scene_masks(raw_dir, scene, box_w=16, box_h=16, step_px=1)

    # 1. 在视角 (0, 2) 散布 25 个孤立 1×1 碎点
    noisy_path = raw_dir / "scene_noisy_speckles" / "00_02.png"
    with Image.open(noisy_path) as img:
        noisy_arr = np.asarray(img).copy()
    for r_idx in range(5):
        for c_idx in range(5):
            noisy_arr[2 + r_idx * 9, 2 + c_idx * 12] = 255
    Image.fromarray(noisy_arr, mode="L").save(noisy_path)

    # 2. 将视角 (2, 1) 的掩码宽高改为 40×32（与原图 64×48 不符）
    wrong_size_path = raw_dir / "scene_wrong_size" / "02_01.png"
    wrong_arr = np.zeros((32, 40), dtype=np.uint8)
    wrong_arr[8:24, 10:30] = 255
    Image.fromarray(wrong_arr, mode="L").save(wrong_size_path)

    report = verify_and_export_batch(
        manifest,
        raw_dir,
        output_dir,
        overwrite=False,
    )

    assert report.exported_scenes == 1
    q_map = {item.scene_id: item for item in report.quarantined}
    assert set(q_map) == {"scene_noisy_speckles", "scene_wrong_size"}
    assert ViewCoord(0, 2) in q_map["scene_noisy_speckles"].flagged_views
    assert ViewCoord(2, 1) in q_map["scene_wrong_size"].flagged_views

    assert not (output_dir / "scene_noisy_speckles").exists()
    assert not (output_dir / "scene_wrong_size").exists()
    assert (output_dir / "_quarantine" / "scene_noisy_speckles").is_dir()
    assert (output_dir / "_quarantine" / "scene_wrong_size").is_dir()
    assert (output_dir / "scene_clean").is_dir()

    report_text = (output_dir / "batch_qa_report.md").read_text(encoding="utf-8")
    assert "scene_noisy_speckles" in report_text
    assert "scene_wrong_size" in report_text


def test_redline_13_isolates_area_jump_position_jump_and_edge_loss(
    tmp_path: Path,
) -> None:
    """红线-13：相邻视角面积突变、位置跳变或边缘失靶必须隔离并标红记入总报告。"""
    input_dir = tmp_path / "in"
    raw_dir = tmp_path / "raw_masks"
    output_dir = tmp_path / "out_masks"

    scene_area = _create_scene_spec(input_dir, "scene_area_jump", width=64, height=64)
    scene_pos = _create_scene_spec(input_dir, "scene_pos_jump", width=64, height=64)
    scene_edge = _create_scene_spec(input_dir, "scene_edge_lost", width=64, height=64)
    scene_smooth = _create_scene_spec(input_dir, "scene_smooth_ok", width=64, height=64)
    manifest = BatchManifest(
        input_dir=input_dir,
        scenes=(scene_area, scene_pos, scene_edge, scene_smooth),
    )

    for scene in manifest.scenes:
        _write_smooth_binary_scene_masks(raw_dir, scene, box_w=16, box_h=16, step_px=2)

    # 1. 视角 (0, 2) 面积暴涨为 44×44（较相邻 16×16 突变数倍）
    area_arr = np.zeros((64, 64), dtype=np.uint8)
    area_arr[10:54, 10:54] = 255
    Image.fromarray(area_arr, mode="L").save(raw_dir / "scene_area_jump" / "00_02.png")

    # 2. 视角 (2, 0) 目标位置突然瞬移到右上角（质心跳变远超图像边长 15%）
    pos_arr = np.zeros((64, 64), dtype=np.uint8)
    pos_arr[2:18, 46:62] = 255
    Image.fromarray(pos_arr, mode="L").save(raw_dir / "scene_pos_jump" / "02_00.png")

    # 3. 边缘角视角 (2, 2) 突然丢失目标变成全黑
    edge_arr = np.zeros((64, 64), dtype=np.uint8)
    Image.fromarray(edge_arr, mode="L").save(raw_dir / "scene_edge_lost" / "02_02.png")

    report = verify_and_export_batch(
        manifest,
        raw_dir,
        output_dir,
        overwrite=False,
    )

    assert report.exported_scenes == 1
    q_map = {item.scene_id: item for item in report.quarantined}
    assert set(q_map) == {"scene_area_jump", "scene_pos_jump", "scene_edge_lost"}
    assert ViewCoord(0, 2) in q_map["scene_area_jump"].flagged_views
    assert ViewCoord(2, 0) in q_map["scene_pos_jump"].flagged_views
    assert ViewCoord(2, 2) in q_map["scene_edge_lost"].flagged_views

    for bad_id in ("scene_area_jump", "scene_pos_jump", "scene_edge_lost"):
        assert not (output_dir / bad_id).exists()
        assert (output_dir / "_quarantine" / bad_id).is_dir()

    # 正常连续平移场景顺利导出。
    assert (output_dir / "scene_smooth_ok").is_dir()
    report_text = (output_dir / "batch_qa_report.md").read_text(encoding="utf-8")
    assert "scene_area_jump" in report_text
    assert "scene_pos_jump" in report_text
    assert "scene_edge_lost" in report_text


def test_redline_14_blocks_overwrite_unless_explicitly_confirmed(
    tmp_path: Path,
) -> None:
    """红线-14：输出目录存在旧版成品掩码时默认拦停，人工确认允许覆盖后才写入。"""
    input_dir = tmp_path / "in"
    raw_dir = tmp_path / "raw_masks"
    output_dir = tmp_path / "out_masks"

    scene = _create_scene_spec(input_dir, "scene_target", width=48, height=48)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene,))
    _write_smooth_binary_scene_masks(raw_dir, scene, box_w=16, box_h=16, step_px=1)

    # 1. 空目录或尚不存在的目录允许写入。
    check_output_safety(output_dir, overwrite=False)

    # 2. 在输出目录预置旧版成品掩码（写入特征哨兵像素用于核验未被误毁）。
    old_mask_path = output_dir / "scene_target" / "00_00.png"
    old_mask_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel_arr = np.zeros((48, 48), dtype=np.uint8)
    sentinel_arr[0:6, 0:6] = 255
    Image.fromarray(sentinel_arr, mode="L").save(old_mask_path)

    with pytest.raises(PipelineError):
        check_output_safety(output_dir, overwrite=False)

    with pytest.raises(PipelineError):
        verify_and_export_batch(manifest, raw_dir, output_dir, overwrite=False)

    # 确认默认拦停后旧版成品丝毫未损。
    with Image.open(old_mask_path) as untouched_img:
        assert np.array_equal(np.asarray(untouched_img), sentinel_arr)

    # 3. 显式确认允许覆盖（overwrite=True）后顺利通过并写入新成品。
    check_output_safety(output_dir, overwrite=True)
    report = verify_and_export_batch(manifest, raw_dir, output_dir, overwrite=True)
    assert report.exported_scenes == 1
    assert len(list((output_dir / "scene_target").glob("*.png"))) == 9
    with Image.open(old_mask_path) as updated_img:
        assert not np.array_equal(np.asarray(updated_img), sentinel_arr)


def test_redline_15_revokes_qualification_on_short_export_or_empty_file(
    tmp_path: Path,
) -> None:
    """红线-15：单场景导出少张或出现 0 字节空文件时必须撤销合格标记并清理残缺目录。"""
    input_dir = tmp_path / "in"
    raw_dir = tmp_path / "raw_masks"
    output_dir = tmp_path / "out_masks"

    scene_short = _create_scene_spec(
        input_dir, "scene_short_export", width=48, height=48
    )
    scene_empty = _create_scene_spec(input_dir, "scene_empty_file", width=48, height=48)
    scene_full = _create_scene_spec(input_dir, "scene_full_export", width=48, height=48)
    manifest = BatchManifest(
        input_dir=input_dir,
        scenes=(scene_short, scene_empty, scene_full),
    )

    for scene in manifest.scenes:
        _write_smooth_binary_scene_masks(raw_dir, scene, box_w=16, box_h=16, step_px=1)

    def _faulty_export_writer(
        scene: SceneSpec,
        src_scene_dir: Path,
        dst_scene_dir: Path,
    ) -> None:
        """模拟落盘异常：分别制造少写 1 张图与写出 0 字节空文件两种故障。"""
        dst_scene_dir.mkdir(parents=True, exist_ok=True)
        for idx, src_file in enumerate(sorted(src_scene_dir.glob("*.png"))):
            if scene.scene_id == "scene_short_export" and idx == 0:
                continue
            dst_file = dst_scene_dir / src_file.name
            if scene.scene_id == "scene_empty_file" and src_file.name == "01_02.png":
                dst_file.write_bytes(b"")
            else:
                shutil.copy2(src_file, dst_file)

    report = verify_and_export_batch(
        manifest,
        raw_dir,
        output_dir,
        overwrite=False,
        export_writer=_faulty_export_writer,
    )

    assert report.total_scenes == 3
    assert report.exported_scenes == 1
    q_map = {item.scene_id: item for item in report.quarantined}
    assert set(q_map) == {"scene_short_export", "scene_empty_file"}
    assert not q_map["scene_short_export"].passed
    assert not q_map["scene_empty_file"].passed

    # 绝不放行残缺成品目录。
    assert not (output_dir / "scene_short_export").exists()
    assert not (output_dir / "scene_empty_file").exists()
    assert (output_dir / "scene_full_export").is_dir()
    assert len(list((output_dir / "scene_full_export").glob("*.png"))) == 9

    report_text = (output_dir / "batch_qa_report.md").read_text(encoding="utf-8")
    assert "scene_short_export" in report_text
    assert "scene_empty_file" in report_text


def test_ac18_full_qualified_export_and_batch_qa_report(tmp_path: Path) -> None:
    """AC-18：合格场景全视角黑白掩码完整按原名导出并生成人类可读的整批质检总报告。"""
    input_dir = tmp_path / "in"
    raw_dir = tmp_path / "raw_masks"
    output_dir = tmp_path / "out_masks"

    scene_a = _create_scene_spec(
        input_dir, "scene_a", rows=3, cols=3, width=48, height=36
    )
    scene_b = _create_scene_spec(
        input_dir,
        "scene_b",
        rows=2,
        cols=4,
        width=32,
        height=24,
        row_start=1,
        col_start=1,
        name_template="view_r{row:02d}_c{col:02d}.png",
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_a, scene_b))

    _write_smooth_binary_scene_masks(raw_dir, scene_a, box_w=16, box_h=14, step_px=1)
    _write_smooth_binary_scene_masks(raw_dir, scene_b, box_w=12, box_h=10, step_px=1)

    report = verify_and_export_batch(
        manifest,
        raw_dir,
        output_dir,
        overwrite=False,
        auto_passed=1,
        human_reviewed=1,
    )

    assert isinstance(report, BatchReport)
    assert report.total_scenes == 2
    assert report.auto_passed == 1
    assert report.human_reviewed == 1
    assert report.exported_scenes == 2
    assert report.quarantined == ()

    for scene in (scene_a, scene_b):
        exported_dir = output_dir / scene.scene_id
        assert exported_dir.is_dir()
        exported_names = sorted(p.name for p in exported_dir.glob("*.png"))
        expected_names = sorted(f"{p.stem}.png" for p in scene.views.values())
        assert exported_names == expected_names
        for name in exported_names:
            mask_path = exported_dir / name
            assert mask_path.stat().st_size > 0
            with Image.open(mask_path) as img:
                assert img.mode == "L"
                assert img.size == (scene.width, scene.height)
                values = set(np.unique(np.asarray(img)).tolist())
            assert values == {0, 255}

    report_path = output_dir / "batch_qa_report.md"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "总场景数" in report_text and "2" in report_text
    assert "自动通过数" in report_text and "1" in report_text
    assert "人工修正数" in report_text and "1" in report_text
    assert "合格导出数" in report_text and "2" in report_text


def test_regression_qa_blocks_all_black_and_near_white_but_keeps_large_and_tiny_fg(
    tmp_path: Path,
) -> None:
    """高-4/中-1 回归：隔离全黑与近全白(>=98%)，放行 90% 大遮挡物与单块干净小前景。"""
    input_dir = tmp_path / "in"
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "out"

    scene_black = _create_scene_spec(input_dir, "scene_all_black", width=64, height=64)
    scene_white = _create_scene_spec(input_dir, "scene_near_white", width=64, height=64)
    scene_large = _create_scene_spec(input_dir, "scene_large_90", width=64, height=64)
    scene_tiny = _create_scene_spec(input_dir, "scene_tiny_clean", width=64, height=64)
    manifest = BatchManifest(
        input_dir=input_dir,
        scenes=(scene_black, scene_white, scene_large, scene_tiny),
    )

    for scene in manifest.scenes:
        sdir = raw_dir / scene.scene_id
        sdir.mkdir(parents=True, exist_ok=True)
        for coord, orig_path in scene.views.items():
            arr = np.zeros((64, 64), dtype=np.uint8)
            if scene.scene_id == "scene_near_white":
                # 约 99.1% 前景（几乎无背景）应被拦截。
                arr[:, :] = 255
                arr[:6, :6] = 0
            elif scene.scene_id == "scene_large_90":
                # 约 90% 大面积前景遮挡物（61×61 区域）应正常放行，绝不误杀。
                dx = coord.col - scene.center.col
                dy = coord.row - scene.center.row
                arr[2 + dy : 62 + dy, 2 + dx : 62 + dx] = 255
            elif scene.scene_id == "scene_tiny_clean":
                # 单一连通 4×3（12 像素，占比 0.29%）干净小前景应放行，不判碎点。
                dx = coord.col - scene.center.col
                dy = coord.row - scene.center.row
                arr[30 + dy : 33 + dy, 30 + dx : 34 + dx] = 255
            Image.fromarray(arr, mode="L").save(sdir / f"{orig_path.stem}.png")

    report = verify_and_export_batch(manifest, raw_dir, output_dir, overwrite=False)

    assert report.exported_scenes == 2
    q_ids = {item.scene_id for item in report.quarantined}
    assert q_ids == {"scene_all_black", "scene_near_white"}
    assert not (output_dir / "scene_all_black").exists()
    assert not (output_dir / "scene_near_white").exists()
    assert (output_dir / "scene_large_90").is_dir()
    assert (output_dir / "scene_tiny_clean").is_dir()


def test_regression_safe_scene_guard_file_output_path_and_custom_work_dir(
    tmp_path: Path,
) -> None:
    """高-1/高-6/中-5 回归：防非法场景名误删、拦普通文件输出并排除自定义工作目录。"""
    # 1. 输出路径指向普通文件时，即使 overwrite=True 也必须拦停。
    file_out = tmp_path / "not_a_dir.txt"
    file_out.write_text("occupied", encoding="utf-8")
    with pytest.raises(PipelineError):
        check_output_safety(file_out, overwrite=True)

    # 2. 内嵌工作目录放行；与输出目录相同、为其父目录或落入隔离区均须拦停。
    out_dir = tmp_path / "out_custom_work"
    custom_work = out_dir / "my_custom_work"
    (custom_work / "locked_centers").mkdir(parents=True, exist_ok=True)
    Image.new("L", (16, 16), color=255).save(
        custom_work / "locked_centers" / "scene_a.png"
    )
    check_output_safety(out_dir, overwrite=False, work_dir=custom_work)
    for illegal_work in (out_dir, tmp_path, out_dir / "_quarantine"):
        with pytest.raises(PipelineError):
            check_output_safety(out_dir, overwrite=True, work_dir=illegal_work)

    # 3. 直接传入非法场景名（空名/上级目录/保留名）不得删除输出目录或上级目录。
    parent_sentinel = tmp_path / "parent_keep.txt"
    parent_sentinel.write_text("must survive", encoding="utf-8")
    for bad_id in ("", "..", "_work", "_quarantine"):
        bad_scene = SceneSpec(
            scene_id=bad_id,
            source_dir=tmp_path,
            rows=1,
            cols=1,
            center=ViewCoord(0, 0),
            width=16,
            height=16,
            color_mode="RGB",
            views={ViewCoord(0, 0): tmp_path / "00_00.png"},
        )
        bad_manifest = BatchManifest(input_dir=tmp_path, scenes=(bad_scene,))
        with pytest.raises(PipelineError):
            verify_and_export_batch(
                bad_manifest,
                tmp_path / "raw_empty",
                out_dir,
                overwrite=True,
                work_dir=custom_work,
            )
    assert out_dir.is_dir()
    assert custom_work.is_dir()
    assert parent_sentinel.exists()


def test_regression_export_oserror_revokes_and_cleans_partial_output(
    tmp_path: Path,
) -> None:
    """中-2 回归：导出写盘中途抛 OSError 时须清理半截成品、撤销合格并写入总报告。"""
    input_dir = tmp_path / "in"
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "out"

    scene_io = _create_scene_spec(input_dir, "scene_io_fail", width=32, height=32)
    scene_ok = _create_scene_spec(input_dir, "scene_io_ok", width=32, height=32)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_io, scene_ok))
    for scene in manifest.scenes:
        _write_smooth_binary_scene_masks(raw_dir, scene, box_w=12, box_h=12, step_px=1)

    def _failing_writer(
        scene: SceneSpec,
        src_scene_dir: Path,
        dst_scene_dir: Path,
    ) -> None:
        dst_scene_dir.mkdir(parents=True, exist_ok=True)
        for idx, src_file in enumerate(sorted(src_scene_dir.glob("*.png"))):
            shutil.copy2(src_file, dst_scene_dir / src_file.name)
            if scene.scene_id == "scene_io_fail" and idx == 1:
                raise OSError("模拟磁盘已满")

    report = verify_and_export_batch(
        manifest,
        raw_dir,
        output_dir,
        overwrite=False,
        export_writer=_failing_writer,
    )

    assert report.exported_scenes == 1
    assert [item.scene_id for item in report.quarantined] == ["scene_io_fail"]
    assert not (output_dir / "scene_io_fail").exists()
    assert (output_dir / "_quarantine" / "scene_io_fail").is_dir()
    assert (output_dir / "scene_io_ok").is_dir()
    report_text = (output_dir / "batch_qa_report.md").read_text(encoding="utf-8")
    assert "scene_io_fail" in report_text
    assert "模拟磁盘已满" in report_text
