"""业务步骤 4-5（review_handoff.py）考题：覆盖人工交接与红线-08 至 红线-10。"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lf_mask_annotator.models import (
    BatchManifest,
    CenterReviewItem,
    PipelineError,
    SceneSpec,
    ViewCoord,
)
from lf_mask_annotator.review_handoff import (
    export_review_queue,
    validate_and_merge_reviews,
    validate_reviews_readonly,
)

# 唯一合法前景遮挡物标签名约定（供 X-AnyLabeling 人工微调使用）。
_VALID_LABEL = "occluder"


def _create_scene_spec(
    root_dir: Path,
    scene_id: str,
    *,
    rows: int = 3,
    cols: int = 3,
    width: int = 64,
    height: int = 48,
) -> SceneSpec:
    """生成极简合成光场场景及对应 SceneSpec。"""
    scene_dir = root_dir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    views: dict[ViewCoord, Path] = {}
    for row in range(rows):
        for col in range(cols):
            img_path = scene_dir / f"{row:02d}_{col:02d}.png"
            image = Image.new("RGB", (width, height), color=(50, 90, 140))
            image.save(img_path)
            views[ViewCoord(row=row, col=col)] = img_path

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


def _save_binary_mask(
    mask_path: Path,
    *,
    width: int = 64,
    height: int = 48,
    box: tuple[int, int, int, int] = (16, 12, 48, 36),
) -> Path:
    """在指定路径写入单通道 {0, 255} 矩形合成前景掩码。"""
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 255
    Image.fromarray(arr, mode="L").save(mask_path)
    return mask_path


def _write_xanylabeling_json(
    json_path: Path,
    *,
    image_name: str,
    width: int,
    height: int,
    shapes: list[dict[str, object]],
) -> None:
    """按 X-AnyLabeling（LabelMe 兼容）格式写入 UTF-8 标注 JSON。"""
    payload = {
        "version": "2.4.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _rect_polygon_shape(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    label: str = _VALID_LABEL,
) -> dict[str, object]:
    """构造矩形闭合多边形标注对象。"""
    return {
        "label": label,
        "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "group_id": None,
        "description": "",
        "shape_type": "polygon",
        "flags": {},
    }


def test_export_and_merge_valid_review_roundtrip(tmp_path: Path) -> None:
    """正常交接闭环：仅打包低置信度正中心，人工修改保存后正确栅格化并汇合全批。"""
    input_dir = tmp_path / "batch_in"
    work_dir = tmp_path / "work"
    scene_auto = _create_scene_spec(input_dir, "scene_auto", width=64, height=48)
    scene_low = _create_scene_spec(input_dir, "scene_low", width=64, height=48)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_auto, scene_low))

    auto_mask_path = _save_binary_mask(
        work_dir / "locked_centers" / "scene_auto.png",
        width=64,
        height=48,
        box=(10, 10, 30, 30),
    )
    draft_mask_path = _save_binary_mask(
        work_dir / "draft_centers" / "scene_low.png",
        width=64,
        height=48,
        box=(4, 4, 20, 20),
    )

    items = [
        CenterReviewItem(
            scene_id="scene_auto",
            center=scene_auto.center,
            image_path=scene_auto.views[scene_auto.center],
            mask_path=auto_mask_path,
            low_confidence=False,
        ),
        CenterReviewItem(
            scene_id="scene_low",
            center=scene_low.center,
            image_path=scene_low.views[scene_low.center],
            mask_path=draft_mask_path,
            low_confidence=True,
            reason="前后景深度区分模糊",
        ),
    ]

    # 步骤 4：打包待人工微调清单，自动通过场景严禁混入。
    review_dir = export_review_queue(items, work_dir, manifest=manifest)
    assert review_dir.is_dir()
    exported_images = sorted(p.name for p in review_dir.glob("*.png"))
    exported_jsons = sorted(p.name for p in review_dir.glob("*.json"))
    assert exported_images == ["scene_low.png"]
    assert exported_jsons == ["scene_low.json"]

    draft_json = json.loads((review_dir / "scene_low.json").read_text(encoding="utf-8"))
    assert draft_json["imageWidth"] == 64
    assert draft_json["imageHeight"] == 48
    assert draft_json["shapes"]
    assert all(shape["label"] == _VALID_LABEL for shape in draft_json["shapes"])

    # 模拟人工在 X-AnyLabeling 中将遮挡物轮廓修正到右下区域 [32, 20, 56, 40] 并保存。
    _write_xanylabeling_json(
        review_dir / "scene_low.json",
        image_name="scene_low.png",
        width=64,
        height=48,
        shapes=[_rect_polygon_shape(32, 20, 56, 40)],
    )

    # 步骤 5：校验人工回传结果并汇合全批已锁定中心视角。
    merged_manifest = validate_and_merge_reviews(work_dir)
    assert [scene.scene_id for scene in merged_manifest.scenes] == [
        "scene_auto",
        "scene_low",
    ]

    # 核验人工修正已落盘为严格单通道 {0, 255} 掩码且新位置生效，旧草稿位置为黑。
    locked_low_path = work_dir / "locked_centers" / "scene_low.png"
    assert locked_low_path.exists()
    with Image.open(locked_low_path) as img:
        assert img.mode == "L"
        assert img.size == (64, 48)
        arr = np.asarray(img)
    assert set(np.unique(arr).tolist()) == {0, 255}
    assert arr[30, 44] == 255
    assert arr[10, 10] == 0

    # 核验原本自动通过的 scene_auto 锁定掩码保持完好。
    assert (work_dir / "locked_centers" / "scene_auto.png").exists()


def test_boundary_zero_low_confidence_exports_empty_queue_and_merges(
    tmp_path: Path,
) -> None:
    """全批高置信度零待修时，打包不混入任何图片且可直接汇合全批。"""
    input_dir = tmp_path / "all_pass_in"
    work_dir = tmp_path / "work"
    scene_1 = _create_scene_spec(input_dir, "scene_1", width=32, height=32)
    scene_2 = _create_scene_spec(input_dir, "scene_2", width=32, height=32)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_1, scene_2))

    mask_1 = _save_binary_mask(
        work_dir / "locked_centers" / "scene_1.png",
        width=32,
        height=32,
        box=(8, 8, 24, 24),
    )
    mask_2 = _save_binary_mask(
        work_dir / "locked_centers" / "scene_2.png",
        width=32,
        height=32,
        box=(6, 6, 22, 22),
    )
    items = [
        CenterReviewItem(
            scene_id="scene_1",
            center=scene_1.center,
            image_path=scene_1.views[scene_1.center],
            mask_path=mask_1,
            low_confidence=False,
        ),
        CenterReviewItem(
            scene_id="scene_2",
            center=scene_2.center,
            image_path=scene_2.views[scene_2.center],
            mask_path=mask_2,
            low_confidence=False,
        ),
    ]

    review_dir = export_review_queue(items, work_dir, manifest=manifest)
    assert not list(review_dir.glob("*.png"))
    assert not list(review_dir.glob("*.json"))

    merged = validate_and_merge_reviews(work_dir)
    assert [scene.scene_id for scene in merged.scenes] == ["scene_1", "scene_2"]


def test_boundary_multi_polygon_and_no_draft_review_succeeds(tmp_path: Path) -> None:
    """无初始草稿的场景应能空轮廓打包，人工补画多块独立前景后全部合入锁定掩码。"""
    input_dir = tmp_path / "multi_poly_in"
    work_dir = tmp_path / "work"
    scene = _create_scene_spec(input_dir, "scene_multi", width=64, height=48)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene,))

    items = [
        CenterReviewItem(
            scene_id="scene_multi",
            center=scene.center,
            image_path=scene.views[scene.center],
            mask_path=None,
            low_confidence=True,
            reason="中心视角全黑，未找到遮挡物",
        )
    ]

    review_dir = export_review_queue(items, work_dir, manifest=manifest)
    initial_json = json.loads(
        (review_dir / "scene_multi.json").read_text(encoding="utf-8")
    )
    assert initial_json["shapes"] == []

    # 人工补画左右两块互不相连的前景遮挡物。
    _write_xanylabeling_json(
        review_dir / "scene_multi.json",
        image_name="scene_multi.png",
        width=64,
        height=48,
        shapes=[
            _rect_polygon_shape(6, 8, 22, 36),
            _rect_polygon_shape(40, 10, 58, 38),
        ],
    )

    merged = validate_and_merge_reviews(work_dir)
    assert [s.scene_id for s in merged.scenes] == ["scene_multi"]

    with Image.open(work_dir / "locked_centers" / "scene_multi.png") as img:
        assert img.mode == "L"
        assert img.size == (64, 48)
        arr = np.asarray(img)
    assert set(np.unique(arr).tolist()) == {0, 255}
    assert arr[20, 14] == 255
    assert arr[20, 48] == 255
    assert arr[20, 30] == 0


def test_redline_08_blocks_unsaved_missing_and_emptied_reviews(tmp_path: Path) -> None:
    """红线-08：待修清单存在未保存、缺标注文件或误删全空时必须拦停并列出全部问题场景。"""
    input_dir = tmp_path / "redline08_in"
    work_dir = tmp_path / "work"

    names = (
        "scene_missing_json",
        "scene_untouched",
        "scene_deleted_all",
        "scene_done_ok",
    )
    scenes = tuple(_create_scene_spec(input_dir, name) for name in names)
    manifest = BatchManifest(input_dir=input_dir, scenes=scenes)

    items: list[CenterReviewItem] = []
    for scene in scenes:
        draft_path = _save_binary_mask(
            work_dir / "draft_centers" / f"{scene.scene_id}.png"
        )
        items.append(
            CenterReviewItem(
                scene_id=scene.scene_id,
                center=scene.center,
                image_path=scene.views[scene.center],
                mask_path=draft_path,
                low_confidence=True,
                reason="待人工微调",
            )
        )

    review_dir = export_review_queue(items, work_dir, manifest=manifest)

    # 1. 删除 scene_missing_json.json（缺少标注文件）
    (review_dir / "scene_missing_json.json").unlink()

    # 2. scene_untouched.json 保持导出原样，未做任何保存

    # 3. scene_deleted_all.json 虽已保存但把遮挡物轮廓全部删空
    _write_xanylabeling_json(
        review_dir / "scene_deleted_all.json",
        image_name="scene_deleted_all.png",
        width=64,
        height=48,
        shapes=[],
    )

    # 4. scene_done_ok.json 正常修正并保存
    _write_xanylabeling_json(
        review_dir / "scene_done_ok.json",
        image_name="scene_done_ok.png",
        width=64,
        height=48,
        shapes=[_rect_polygon_shape(18, 14, 50, 34)],
    )

    with pytest.raises(PipelineError) as exc_info:
        validate_and_merge_reviews(work_dir)

    details = exc_info.value.details
    assert any("scene_missing_json" in line for line in details)
    assert any("scene_untouched" in line for line in details)
    assert any("scene_deleted_all" in line for line in details)
    assert not any("scene_done_ok" in line for line in details)


def test_redline_09_blocks_wrong_dimensions_and_unexpected_labels_precisely(
    tmp_path: Path,
) -> None:
    """红线-09：回传尺寸不符或含约定外多余标签时仅指出出错张，修好后可一次通过。"""
    input_dir = tmp_path / "redline09_in"
    work_dir = tmp_path / "work"

    scene_size = _create_scene_spec(input_dir, "scene_wrong_size", width=64, height=48)
    scene_label = _create_scene_spec(
        input_dir,
        "scene_extra_label",
        width=64,
        height=48,
    )
    scene_clean = _create_scene_spec(input_dir, "scene_clean_ok", width=64, height=48)
    manifest = BatchManifest(
        input_dir=input_dir,
        scenes=(scene_size, scene_label, scene_clean),
    )

    items = [
        CenterReviewItem(
            scene_id=scene.scene_id,
            center=scene.center,
            image_path=scene.views[scene.center],
            mask_path=_save_binary_mask(
                work_dir / "draft_centers" / f"{scene.scene_id}.png"
            ),
            low_confidence=True,
            reason="待人工微调",
        )
        for scene in manifest.scenes
    ]
    review_dir = export_review_queue(items, work_dir, manifest=manifest)

    # 1. 标注尺寸与原图 (64×48) 不符
    _write_xanylabeling_json(
        review_dir / "scene_wrong_size.json",
        image_name="scene_wrong_size.png",
        width=128,
        height=96,
        shapes=[_rect_polygon_shape(10, 10, 40, 30)],
    )

    # 2. 出现约定之外的多余标签（混入 background）
    _write_xanylabeling_json(
        review_dir / "scene_extra_label.json",
        image_name="scene_extra_label.png",
        width=64,
        height=48,
        shapes=[
            _rect_polygon_shape(10, 10, 30, 30, label=_VALID_LABEL),
            _rect_polygon_shape(35, 10, 55, 30, label="background"),
        ],
    )

    # 3. 完全合规的对照场景
    _write_xanylabeling_json(
        review_dir / "scene_clean_ok.json",
        image_name="scene_clean_ok.png",
        width=64,
        height=48,
        shapes=[_rect_polygon_shape(12, 12, 52, 36)],
    )

    with pytest.raises(PipelineError) as exc_info:
        validate_and_merge_reviews(work_dir)

    details = exc_info.value.details
    assert any("scene_wrong_size" in line for line in details)
    extra_lines = [line for line in details if "scene_extra_label" in line]
    assert extra_lines
    assert any("background" in line for line in extra_lines)
    # 严禁误报合规场景。
    assert not any("scene_clean_ok" in line for line in details)

    # 修好两张出错标注后再次续跑，应顺利通过校验并完成汇合。
    _write_xanylabeling_json(
        review_dir / "scene_wrong_size.json",
        image_name="scene_wrong_size.png",
        width=64,
        height=48,
        shapes=[_rect_polygon_shape(10, 10, 40, 30)],
    )
    _write_xanylabeling_json(
        review_dir / "scene_extra_label.json",
        image_name="scene_extra_label.png",
        width=64,
        height=48,
        shapes=[_rect_polygon_shape(10, 10, 30, 30, label=_VALID_LABEL)],
    )

    merged = validate_and_merge_reviews(work_dir)
    assert [scene.scene_id for scene in merged.scenes] == [
        "scene_wrong_size",
        "scene_extra_label",
        "scene_clean_ok",
    ]


def test_redline_10_forbids_non_center_views_in_review_queue(tmp_path: Path) -> None:
    """红线-10：待人工修正清单严禁混入非中心视角，仅允许正中心视角进入打包目录。"""
    input_dir = tmp_path / "redline10_in"
    scene = _create_scene_spec(input_dir, "scene_grid", rows=3, cols=3)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene,))

    # 场景 1：坐标标着正中心 (1, 1)，但图片路径偷偷指向角落非中心视角 00_00.png。
    work_bad_path = tmp_path / "work_bad_path"
    item_bad_path = CenterReviewItem(
        scene_id="scene_grid",
        center=scene.center,
        image_path=scene.views[ViewCoord(row=0, col=0)],
        mask_path=None,
        low_confidence=True,
        reason="低置信度",
    )
    with pytest.raises(PipelineError) as exc_path:
        export_review_queue([item_bad_path], work_bad_path, manifest=manifest)
    assert any("scene_grid" in line for line in exc_path.value.details)
    assert not list((work_bad_path / "review_queue").glob("*.png"))

    # 场景 2：坐标与路径均指向非中心视角 (0, 2)。
    work_bad_coord = tmp_path / "work_bad_coord"
    item_bad_coord = CenterReviewItem(
        scene_id="scene_grid",
        center=ViewCoord(row=0, col=2),
        image_path=scene.views[ViewCoord(row=0, col=2)],
        mask_path=None,
        low_confidence=True,
        reason="低置信度",
    )
    with pytest.raises(PipelineError) as exc_coord:
        export_review_queue([item_bad_coord], work_bad_coord, manifest=manifest)
    assert any("scene_grid" in line for line in exc_coord.value.details)
    assert not list((work_bad_coord / "review_queue").glob("*.png"))

    # 场景 3：同一场景除正中心外额外混入一张非中心视角。
    work_mixed = tmp_path / "work_mixed"
    center_item = CenterReviewItem(
        scene_id="scene_grid",
        center=scene.center,
        image_path=scene.views[scene.center],
        mask_path=None,
        low_confidence=True,
        reason="低置信度",
    )
    with pytest.raises(PipelineError) as exc_mixed:
        export_review_queue(
            [center_item, item_bad_coord],
            work_mixed,
            manifest=manifest,
        )
    assert any("scene_grid" in line for line in exc_mixed.value.details)
    assert not list((work_mixed / "review_queue").glob("*.png"))


def test_regression_corrupt_state_and_readonly_review_validation(
    tmp_path: Path,
) -> None:
    """中-2/中-6 回归：损坏状态文件须抛红线异常，只读预检拦截错标且绝不落盘。"""
    bad_work = tmp_path / "corrupt_work"
    bad_work.mkdir(parents=True, exist_ok=True)
    (bad_work / "review_state.json").write_text("{broken json", encoding="utf-8")
    with pytest.raises(PipelineError):
        validate_and_merge_reviews(bad_work)

    (bad_work / "review_state.json").write_text(
        json.dumps({"manifest": {"scenes": "bad"}}),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError):
        validate_reviews_readonly(bad_work)

    input_dir = tmp_path / "ro_in"
    work_dir = tmp_path / "ro_work"
    scene_low = _create_scene_spec(input_dir, "scene_low", width=64, height=48)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_low,))
    draft = _save_binary_mask(work_dir / "draft_centers" / "scene_low.png")
    review_dir = export_review_queue(
        [
            CenterReviewItem(
                scene_id="scene_low",
                center=scene_low.center,
                image_path=scene_low.views[scene_low.center],
                mask_path=draft,
                low_confidence=True,
                reason="待修",
            )
        ],
        work_dir,
        manifest=manifest,
    )

    # 未保存草稿时只读预检必须拦停。
    with pytest.raises(PipelineError):
        validate_reviews_readonly(work_dir)

    # 保存合规标注后只读预检通过，且不向 locked_centers 落盘。
    _write_xanylabeling_json(
        review_dir / "scene_low.json",
        image_name="scene_low.png",
        width=64,
        height=48,
        shapes=[_rect_polygon_shape(16, 12, 48, 36)],
    )
    ro_manifest = validate_reviews_readonly(work_dir)
    assert [s.scene_id for s in ro_manifest.scenes] == ["scene_low"]
    assert not (work_dir / "locked_centers" / "scene_low.png").exists()
