"""业务步骤 4-5：低置信度中心视角人工微调交接与回传校验（红线-08 至 红线-10）。"""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from lf_mask_annotator.center_annotator import (
    BATCH_STATE_FILENAME,
    LOCKED_CENTERS_DIRNAME,
    serialize_manifest,
)
from lf_mask_annotator.models import (
    BatchManifest,
    CenterReviewItem,
    PipelineError,
    SceneSpec,
    ViewCoord,
)

# 对接 X-AnyLabeling 的约定常量。
VALID_FOREGROUND_LABEL: str = "occluder"
REVIEW_QUEUE_DIRNAME: str = "review_queue"
REVIEW_STATE_FILENAME: str = "review_state.json"
_XANYLABELING_VERSION: str = "2.4.0"
_SUPPORTED_SHAPE_TYPES: frozenset[str] = frozenset({"polygon", "rectangle"})


def _load_json_dict(
    state_path: Path,
    *,
    missing_code: str,
    missing_message: str,
    corrupt_code: str,
    corrupt_message: str,
) -> dict[str, Any]:
    """读取并校验 UTF-8 JSON 字典状态文件，异常统一包装为 PipelineError。"""
    if not state_path.exists():
        raise PipelineError(
            f"{missing_message}：{state_path}",
            code=missing_code,
            details=(f"{missing_message}：{state_path}",),
        )
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PipelineError(
            f"{corrupt_message}：{state_path}",
            code=corrupt_code,
            details=(f"{corrupt_message}（{state_path}）：{exc}",),
        ) from exc
    if not isinstance(data, dict):
        raise PipelineError(
            f"{corrupt_message}：{state_path}",
            code=corrupt_code,
            details=(f"状态文件顶层结构不是 JSON 对象：{state_path}",),
        )
    return data


def _deserialize_manifest(payload: Any, *, source_path: Path) -> BatchManifest:
    """从保存的 JSON 字典还原 BatchManifest 对象，缺字段或类型损坏统一报红线异常。"""
    if not isinstance(payload, dict):
        raise PipelineError(
            f"批次清单状态结构非法：{source_path}",
            code="CORRUPT_BATCH_STATE",
            details=(f"批次清单不是字典结构：{source_path}",),
        )
    try:
        raw_input_dir = payload["input_dir"]
        raw_scenes = payload["scenes"]
        if not isinstance(raw_input_dir, str) or not isinstance(raw_scenes, list):
            raise TypeError("input_dir 必须为字符串且 scenes 必须为列表")

        scenes: list[SceneSpec] = []
        for raw_scene in raw_scenes:
            if not isinstance(raw_scene, dict):
                raise TypeError("场景条目必须为字典")
            center_raw = raw_scene["center"]
            if not isinstance(center_raw, list) or len(center_raw) != 2:
                raise ValueError("center 必须为长度为 2 的列表")
            center_row, center_col = center_raw
            raw_views = raw_scene["views"]
            if not isinstance(raw_views, list):
                raise TypeError("views 必须为列表")
            views = {
                ViewCoord(row=int(v["row"]), col=int(v["col"])): Path(str(v["path"]))
                for v in raw_views
            }
            scenes.append(
                SceneSpec(
                    scene_id=str(raw_scene["scene_id"]),
                    source_dir=Path(str(raw_scene["source_dir"])),
                    rows=int(raw_scene["rows"]),
                    cols=int(raw_scene["cols"]),
                    center=ViewCoord(row=int(center_row), col=int(center_col)),
                    width=int(raw_scene["width"]),
                    height=int(raw_scene["height"]),
                    color_mode=str(raw_scene["color_mode"]),
                    views=views,
                )
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineError(
            f"批次状态文件内容损坏或缺字段：{source_path}",
            code="CORRUPT_BATCH_STATE",
            details=(f"无法还原批次清单（{source_path}）：{exc}",),
        ) from exc

    return BatchManifest(
        input_dir=Path(raw_input_dir),
        scenes=tuple(scenes),
    )


def _load_manifest_from_work_dir(work_dir: Path) -> BatchManifest:
    """从工作目录读取已保存的批次清单快照。"""
    state_path = work_dir / BATCH_STATE_FILENAME
    data = _load_json_dict(
        state_path,
        missing_code="MISSING_BATCH_STATE",
        missing_message="工作目录缺少批次状态文件，无法核对正中心视角",
        corrupt_code="CORRUPT_BATCH_STATE",
        corrupt_message="批次状态文件损坏无法解析",
    )
    return _deserialize_manifest(data, source_path=state_path)


def _extract_initial_polygons(mask_path: Path | None) -> list[dict[str, Any]]:
    """将初始二值草稿掩码转为 X-AnyLabeling 可直接编辑的多边形列表。"""
    if mask_path is None or not mask_path.exists():
        return []

    try:
        with Image.open(mask_path) as mask_img:
            mask_img.load()
            gray = np.asarray(mask_img.convert("L"))
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError) as exc:
        raise PipelineError(
            f"中心草稿掩码损坏无法读取：{mask_path}",
            code="CORRUPT_DRAFT_MASK",
            details=(f"读取中心草稿掩码失败（{mask_path}）：{exc}",),
        ) from exc
    binary = np.where(gray > 127, 255, 0).astype(np.uint8)
    if not np.any(binary):
        return []

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    shapes: list[dict[str, Any]] = []
    for contour in contours:
        if contour.shape[0] < 3 or cv2.contourArea(contour) < 1.0:
            continue
        points = [[float(pt[0][0]), float(pt[0][1])] for pt in contour]
        shapes.append(
            {
                "label": VALID_FOREGROUND_LABEL,
                "points": points,
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
            }
        )
    return shapes


def _rasterize_shapes(
    shapes: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    scene_id: str,
) -> tuple[np.ndarray | None, list[str]]:
    """将人工标注的多边形与矩形形状栅格化为单通道 {0, 255} 黑白掩码。"""
    mask = np.zeros((height, width), dtype=np.uint8)
    errors: list[str] = []

    for idx, shape in enumerate(shapes, start=1):
        if not isinstance(shape, dict):
            errors.append(f"场景 {scene_id}：第 {idx} 个标注对象结构非法")
            continue

        shape_type = str(shape.get("shape_type", "polygon")).lower()
        points = shape.get("points")
        if shape_type not in _SUPPORTED_SHAPE_TYPES:
            errors.append(
                f"场景 {scene_id}：不支持的标注形状 {shape_type}，"
                "仅支持多边形（polygon）与矩形（rectangle）"
            )
            continue

        if not isinstance(points, list):
            errors.append(f"场景 {scene_id}：第 {idx} 个标注缺少合法坐标点列表")
            continue

        try:
            pts_arr = np.asarray(points, dtype=np.float64)
        except (TypeError, ValueError):
            errors.append(f"场景 {scene_id}：第 {idx} 个标注坐标点包含非法数值")
            continue

        if (
            pts_arr.ndim != 2
            or pts_arr.shape[1] != 2
            or not np.all(np.isfinite(pts_arr))
        ):
            errors.append(f"场景 {scene_id}：第 {idx} 个标注坐标点格式无效")
            continue

        if shape_type == "polygon":
            if pts_arr.shape[0] < 3:
                errors.append(f"场景 {scene_id}：第 {idx} 个多边形顶点数少于 3 个")
                continue
            poly_pts = np.round(pts_arr).astype(np.int32)
            cv2.fillPoly(mask, [poly_pts], 255)
        elif shape_type == "rectangle":
            if pts_arr.shape[0] == 2:
                x0, y0 = np.round(pts_arr[0]).astype(int)
                x1, y1 = np.round(pts_arr[1]).astype(int)
                x_min, x_max = (int(min(x0, x1)), int(max(x0, x1)))
                y_min, y_max = (int(min(y0, y1)), int(max(y0, y1)))
                cv2.rectangle(
                    mask,
                    (x_min, y_min),
                    (x_max, y_max),
                    255,
                    thickness=-1,
                )
            elif pts_arr.shape[0] == 4:
                rect_pts = np.round(pts_arr).astype(np.int32)
                # 通过凸包规范角点顺序，同时兼容顺时针、逆时针或乱序 4 点矩形。
                hull = cv2.convexHull(rect_pts)
                cv2.fillPoly(mask, [hull], 255)
            else:
                errors.append(
                    f"场景 {scene_id}：第 {idx} 个矩形标注"
                    "必须包含 2 个对角点或 4 个角点"
                )
                continue

    if errors:
        return None, errors
    return mask, []


def export_review_queue(
    items: list[CenterReviewItem],
    work_dir: Path,
    *,
    manifest: BatchManifest | None = None,
) -> Path:
    """打包低置信度正中心视角供 X-AnyLabeling 集中微调（严格守住红线-10）。"""
    active_manifest = (
        manifest if manifest is not None else _load_manifest_from_work_dir(work_dir)
    )
    scenes_by_id = {scene.scene_id: scene for scene in active_manifest.scenes}

    # 红线-10：打包前先全量核对每个条目，严禁混入任何非中心视角或重复场景。
    redline10_errors: list[str] = []
    seen_scenes: set[str] = set()
    for item in items:
        if item.scene_id in seen_scenes:
            redline10_errors.append(
                f"场景 {item.scene_id}：待处理清单重复出现多张视角，"
                "人工修正仅允许正中心视角"
            )
            continue
        seen_scenes.add(item.scene_id)

        scene = scenes_by_id.get(item.scene_id)
        if scene is None:
            redline10_errors.append(
                f"场景 {item.scene_id}：不在当前批次清单中，无法验证是否为正中心视角"
            )
            continue

        expected_center_path = scene.views[scene.center].resolve()
        actual_path = item.image_path.resolve()
        if item.center != scene.center or actual_path != expected_center_path:
            redline10_errors.append(
                f"场景 {item.scene_id}：严禁混入非中心视角（收到坐标 {item.center}、"
                f"文件 {item.image_path.name}，应为正中心 {scene.center}、"
                f"文件 {expected_center_path.name}）"
            )

    if redline10_errors:
        detail_lines = "\n".join(f"- {err}" for err in redline10_errors)
        raise PipelineError(
            f"待人工修正清单检测到非中心视角，已拦停：\n{detail_lines}",
            code="REDLINE_10_NON_CENTER_VIEW",
            details=tuple(redline10_errors),
        )

    review_dir = work_dir / REVIEW_QUEUE_DIRNAME
    if review_dir.exists():
        shutil.rmtree(review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)

    auto_passed_ids: list[str] = []
    pending_records: list[dict[str, Any]] = []

    for item in items:
        if not item.low_confidence:
            auto_passed_ids.append(item.scene_id)
            continue

        scene = scenes_by_id[item.scene_id]
        ext = item.image_path.suffix.lower() or ".png"
        exported_image_name = f"{item.scene_id}{ext}"
        exported_json_name = f"{item.scene_id}.json"

        shutil.copy2(item.image_path, review_dir / exported_image_name)

        initial_shapes = _extract_initial_polygons(item.mask_path)
        json_payload = {
            "version": _XANYLABELING_VERSION,
            "flags": {},
            "shapes": initial_shapes,
            "imagePath": exported_image_name,
            "imageData": None,
            "imageHeight": scene.height,
            "imageWidth": scene.width,
        }
        json_path = review_dir / exported_json_name
        json_text = json.dumps(json_payload, ensure_ascii=False, indent=2)
        json_path.write_text(json_text, encoding="utf-8")

        draft_sha256 = hashlib.sha256(json_path.read_bytes()).hexdigest()
        draft_mtime_ns = json_path.stat().st_mtime_ns

        pending_records.append(
            {
                "scene_id": item.scene_id,
                "image_name": exported_image_name,
                "json_name": exported_json_name,
                "expected_width": scene.width,
                "expected_height": scene.height,
                "draft_sha256": draft_sha256,
                "draft_mtime_ns": draft_mtime_ns,
            }
        )

    review_state = {
        "manifest": serialize_manifest(active_manifest),
        "auto_passed_scene_ids": auto_passed_ids,
        "pending_reviews": pending_records,
    }
    state_path = work_dir / REVIEW_STATE_FILENAME
    state_path.write_text(
        json.dumps(review_state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return review_dir


def _validate_review_records(
    work_dir: Path,
) -> tuple[BatchManifest, list[tuple[str, np.ndarray]], set[str]]:
    """只读校验全部待修人工回传标注（守住红线-08 与 红线-09），不写入磁盘。"""
    state_path = work_dir / REVIEW_STATE_FILENAME
    state = _load_json_dict(
        state_path,
        missing_code="MISSING_REVIEW_STATE",
        missing_message="工作目录缺少待修正交接状态文件",
        corrupt_code="CORRUPT_REVIEW_STATE",
        corrupt_message="待修正交接状态文件损坏无法解析",
    )
    if "manifest" not in state:
        raise PipelineError(
            f"待修正交接状态文件缺少批次清单字段：{state_path}",
            code="CORRUPT_REVIEW_STATE",
            details=(f"交接状态文件缺少 manifest 字段：{state_path}",),
        )
    manifest = _deserialize_manifest(state["manifest"], source_path=state_path)

    raw_pending = state.get("pending_reviews", [])
    if not isinstance(raw_pending, list):
        raise PipelineError(
            f"待修正交接状态文件的待修清单结构非法：{state_path}",
            code="CORRUPT_REVIEW_STATE",
            details=(f"pending_reviews 必须为列表：{state_path}",),
        )

    review_dir = work_dir / REVIEW_QUEUE_DIRNAME
    all_errors: list[str] = []
    validated_masks: list[tuple[str, np.ndarray]] = []
    pending_scene_ids: set[str] = set()

    for record in raw_pending:
        if not isinstance(record, dict):
            raise PipelineError(
                f"待修正交接状态文件包含非法条目：{state_path}",
                code="CORRUPT_REVIEW_STATE",
                details=(f"pending_reviews 条目不是字典：{state_path}",),
            )
        try:
            scene_id = str(record["scene_id"])
            json_name = str(record["json_name"])
            expected_w = int(record["expected_width"])
            expected_h = int(record["expected_height"])
            draft_sha256 = str(record["draft_sha256"])
            draft_mtime_ns = int(record["draft_mtime_ns"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PipelineError(
                f"待修正交接状态文件记录缺字段或类型非法：{state_path}",
                code="CORRUPT_REVIEW_STATE",
                details=(f"交接记录字段异常（{state_path}）：{exc}",),
            ) from exc

        pending_scene_ids.add(scene_id)
        json_path = review_dir / json_name
        # 红线-08：缺少标注文件视为未保存。
        if not json_path.exists():
            all_errors.append(
                f"场景 {scene_id}：缺少人工标注文件 {json_name}（尚未保存）"
            )
            continue

        try:
            raw_bytes = json_path.read_bytes()
            current_mtime_ns = json_path.stat().st_mtime_ns
        except OSError as exc:
            all_errors.append(
                f"场景 {scene_id}：无法读取人工标注文件 {json_name}：{exc}"
            )
            continue

        current_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        # 红线-08：文件内容变化或修改时间刷新，满足其一即算已保存；均未变则判未保存。
        is_saved = current_sha256 != draft_sha256 or current_mtime_ns > draft_mtime_ns
        if not is_saved:
            all_errors.append(
                f"场景 {scene_id}：标注文件 {json_name} 仍为初始草稿，"
                "未保存人工确认结果"
            )
            continue

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            all_errors.append(f"场景 {scene_id}：标注文件 {json_name} 解析失败：{exc}")
            continue

        if not isinstance(payload, dict):
            all_errors.append(f"场景 {scene_id}：标注文件 {json_name} 顶层结构非法")
            continue

        scene_errors: list[str] = []

        # 红线-09：校验标注声明尺寸与原图宽高是否一致。
        ann_w = payload.get("imageWidth")
        ann_h = payload.get("imageHeight")
        if ann_w != expected_w or ann_h != expected_h:
            scene_errors.append(
                f"场景 {scene_id}：回传标注尺寸为 {ann_w}×{ann_h}，"
                f"与原图 {expected_w}×{expected_h} 不符"
            )

        shapes = payload.get("shapes")
        if not isinstance(shapes, list):
            scene_errors.append(f"场景 {scene_id}：标注文件缺少合法的形状列表")
            all_errors.extend(scene_errors)
            continue

        # 红线-09：严禁出现唯一合法前景标签之外的多余标签。
        extra_labels: list[str] = []
        for shape in shapes:
            if not isinstance(shape, dict):
                continue
            label = str(shape.get("label", ""))
            if label != VALID_FOREGROUND_LABEL and label not in extra_labels:
                extra_labels.append(label)
        if extra_labels:
            bad_labels_str = "、".join(extra_labels)
            scene_errors.append(
                f"场景 {scene_id}：出现约定之外的多余标签（{bad_labels_str}），"
                f"仅允许唯一前景标签 {VALID_FOREGROUND_LABEL}"
            )

        # 红线-08：误把遮挡物轮廓删空。
        if len(shapes) == 0:
            scene_errors.append(
                f"场景 {scene_id}：遮挡物标注为空（疑似误删全黑），请补改后重新保存"
            )

        if scene_errors:
            all_errors.extend(scene_errors)
            continue

        mask, raster_errors = _rasterize_shapes(
            shapes,
            width=expected_w,
            height=expected_h,
            scene_id=scene_id,
        )
        if raster_errors:
            all_errors.extend(raster_errors)
            continue

        if mask is None or not np.any(mask == 255):
            all_errors.append(
                f"场景 {scene_id}：标注转为黑白掩码后前景全黑，请补画有效遮挡物轮廓"
            )
            continue

        validated_masks.append((scene_id, mask))

    if all_errors:
        detail_lines = "\n".join(f"- {err}" for err in all_errors)
        raise PipelineError(
            f"人工回传标注校验未通过，共 {len(all_errors)} 处问题，已拦停：\n"
            f"{detail_lines}",
            code="REVIEW_VALIDATION_FAILED",
            details=tuple(all_errors),
        )

    return manifest, validated_masks, pending_scene_ids


def validate_reviews_readonly(work_dir: Path) -> BatchManifest:
    """只读预检人工回传标注与自动锁定掩码，不向工作目录写入任何文件。"""
    manifest, _, pending_scene_ids = _validate_review_records(work_dir)
    locked_dir = work_dir / LOCKED_CENTERS_DIRNAME
    missing_locked = [
        f"场景 {scene.scene_id}：自动通过部分缺少已锁定中心掩码"
        for scene in manifest.scenes
        if scene.scene_id not in pending_scene_ids
        and not (locked_dir / f"{scene.scene_id}.png").exists()
    ]
    if missing_locked:
        detail_lines = "\n".join(f"- {item}" for item in missing_locked)
        raise PipelineError(
            f"全批已锁定中心视角汇合不完整，已拦停：\n{detail_lines}",
            code="MISSING_LOCKED_CENTER_MASK",
            details=tuple(missing_locked),
        )
    return manifest


def validate_and_merge_reviews(work_dir: Path) -> BatchManifest:
    """校验全部人工回传标注并汇合全批已锁定中心视角（守住红线-08 与 红线-09）。"""
    manifest, validated_masks, _ = _validate_review_records(work_dir)
    locked_dir = work_dir / LOCKED_CENTERS_DIRNAME

    # 全部人工回传通过后，统一落盘为严格单通道 {0, 255} 锁定中心掩码。
    locked_dir.mkdir(parents=True, exist_ok=True)
    for scene_id, mask in validated_masks:
        Image.fromarray(mask, mode="L").save(locked_dir / f"{scene_id}.png")

    # 最终汇合核对：确保自动通过与人工修正两部分中心掩码全部就位。
    missing_locked = [
        f"场景 {scene.scene_id}：汇合时缺少已锁定中心掩码"
        for scene in manifest.scenes
        if not (locked_dir / f"{scene.scene_id}.png").exists()
    ]
    if missing_locked:
        detail_lines = "\n".join(f"- {item}" for item in missing_locked)
        raise PipelineError(
            f"全批已锁定中心视角汇合不完整，已拦停：\n{detail_lines}",
            code="MISSING_LOCKED_CENTER_MASK",
            details=tuple(missing_locked),
        )

    return manifest
