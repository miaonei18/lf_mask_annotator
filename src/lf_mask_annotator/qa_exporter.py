"""业务步骤 7-8：全视角终检、异常隔离、防覆盖导出与总报告（红线-11 至 红线-15）。"""

import contextlib
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from lf_mask_annotator.models import (
    BatchManifest,
    BatchReport,
    PipelineError,
    SceneQAResult,
    SceneSpec,
    ViewCoord,
)

# 隔离目录、内部工作目录及质检总报告文件名约定。
QUARANTINE_DIRNAME: str = "_quarantine"
WORK_DIRNAME: str = "_work"
REPORT_FILENAME: str = "batch_qa_report.md"

_MASK_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)

ExportWriter = Callable[[SceneSpec, Path, Path], None]


@dataclass(frozen=True, slots=True)
class QAThresholds:
    """终检三项核心判定阈值配置，支持按遮挡物疏密形态灵活调整。"""

    # 红线-12：孤立碎点与像素散乱判定阈值
    speckle_max_area_ratio: float = 0.002
    speckle_min_pixels: int = 16
    max_speckle_count: int = 10
    max_connected_components: int = 15
    max_speckle_area_share: float = 0.15

    # 红线-13：相邻视角面积突变阈值（相对较大者的变化幅度上限）
    max_adjacent_area_change_ratio: float = 0.35

    # 红线-13：相邻视角位置跳变、边缘视角失靶与彻底全白（几乎无背景）阈值
    max_adjacent_centroid_shift_ratio: float = 0.15
    min_edge_foreground_ratio: float = 0.001
    max_foreground_ratio: float = 0.98


@dataclass(frozen=True, slots=True)
class _ViewStats:
    """单个视角掩码的基础前景面积与质心统计。"""

    area: int
    area_ratio: float
    centroid_x: float
    centroid_y: float


_RESERVED_SCENE_NAMES: frozenset[str] = frozenset(
    {
        WORK_DIRNAME.lower(),
        QUARANTINE_DIRNAME.lower(),
        REPORT_FILENAME.lower(),
    }
)


def _resolve_safe_scene_dir(
    output_dir: Path,
    scene_id: str,
    *,
    work_dir: Path | None = None,
) -> Path:
    """校验场景名合法性并确认目标目录严格位于输出目录下，杜绝误删输出或父目录。"""
    if (
        not scene_id
        or scene_id in {".", ".."}
        or "/" in scene_id
        or "\\" in scene_id
        or ":" in scene_id
        or scene_id.lower() in _RESERVED_SCENE_NAMES
    ):
        reason = (
            f"场景名称非法或与系统保留名冲突（{scene_id!r}），"
            "已拦截写入与清理操作以保护输出目录"
        )
        raise PipelineError(
            reason,
            code="INVALID_SCENE_ID",
            details=(reason,),
        )

    base = output_dir.resolve()
    target = (base / scene_id).resolve()
    if target == base or target.parent != base:
        reason = f"场景输出路径越界（{scene_id!r}），已拦截操作"
        raise PipelineError(
            reason,
            code="INVALID_SCENE_ID",
            details=(reason,),
        )

    if work_dir is not None:
        resolved_work = work_dir.resolve()
        if (
            target == resolved_work
            or target in resolved_work.parents
            or resolved_work in target.parents
        ):
            reason = f"场景 {scene_id} 的输出目录与当前工作目录重叠，已拦截操作"
            raise PipelineError(
                reason,
                code="INVALID_SCENE_ID",
                details=(reason,),
            )

    return target


def check_output_safety(
    output_dir: Path,
    overwrite: bool,
    *,
    work_dir: Path | None = None,
) -> None:
    """红线-14：校验目标输出路径合法性与旧版成品掩码，默认拦截覆盖。"""
    resolved_output = output_dir.resolve()
    # 无论是否开启覆盖开关，先拦停“输出路径指向普通文件”及工作目录非法重叠情况。
    if resolved_output.exists() and not resolved_output.is_dir():
        raise PipelineError(
            f"目标输出路径已存在且不是目录：{resolved_output}",
            code="REDLINE_14_INVALID_OUTPUT_PATH",
            details=(f"非法输出路径：{resolved_output}",),
        )

    resolved_work = work_dir.resolve() if work_dir is not None else None
    if resolved_work is not None:
        quarantine_root = (resolved_output / QUARANTINE_DIRNAME).resolve()
        if (
            resolved_work in (resolved_output, quarantine_root)
            or resolved_work in resolved_output.parents
            or quarantine_root in resolved_work.parents
        ):
            reason = (
                f"工作目录 {resolved_work} 不能与输出目录 {resolved_output} "
                "相同、作为其父目录或位于隔离目录内部"
            )
            raise PipelineError(
                reason,
                code="INVALID_WORK_DIR_OVERLAP",
                details=(reason,),
            )

    if overwrite or not resolved_output.exists():
        return

    existing_masks: list[str] = []

    # 惰性遍历成品区，跳过默认保留目录及当前生效工作目录，命中上限立即停止。
    for dirpath, dirnames, filenames in os.walk(resolved_output):
        current_dir = Path(dirpath)
        is_root = current_dir == resolved_output
        kept_dirs: list[str] = []
        for dirname in dirnames:
            if is_root and dirname.lower() in (
                WORK_DIRNAME.lower(),
                QUARANTINE_DIRNAME.lower(),
            ):
                continue
            child_resolved = (current_dir / dirname).resolve()
            if resolved_work is not None and child_resolved == resolved_work:
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in filenames:
            if Path(filename).suffix.lower() in _MASK_IMAGE_EXTENSIONS:
                rel_path = (current_dir / filename).relative_to(resolved_output)
                existing_masks.append(str(rel_path))
                if len(existing_masks) >= 10:
                    break
        if len(existing_masks) >= 10:
            break

    if existing_masks:
        preview = "、".join(existing_masks[:5])
        reason = (
            f"目标输出目录 {resolved_output} 已存在旧版成品掩码（如 {preview}），"
            "已默认拦截覆盖；如需覆盖请人工明确确认后开启覆盖选项"
        )
        raise PipelineError(
            reason,
            code="REDLINE_14_OUTPUT_EXISTS",
            details=(reason,),
        )


def _is_edge_coord(coord: ViewCoord, rows: int, cols: int) -> bool:
    """判断视角坐标是否位于阵列外圈边缘。"""
    return (
        coord.row == 0
        or coord.row == rows - 1
        or coord.col == 0
        or coord.col == cols - 1
    )


def _inspect_scene_masks(
    scene: SceneSpec,
    scene_raw_dir: Path,
    thresholds: QAThresholds,
) -> SceneQAResult:
    """对单个场景的全部视角执行红线-11、红线-12 与 红线-13 终检。"""
    reasons: list[str] = []
    flagged: set[ViewCoord] = set()
    view_stats: dict[ViewCoord, _ViewStats] = {}

    if not scene_raw_dir.is_dir():
        return SceneQAResult(
            scene_id=scene.scene_id,
            passed=False,
            reasons=(f"场景 {scene.scene_id} 缺少扩散后的掩码目录：{scene_raw_dir}",),
            flagged_views=(),
        )

    sorted_views = sorted(
        scene.views.items(),
        key=lambda pair: (pair[0].row, pair[0].col),
    )

    for coord, orig_path in sorted_views:
        mask_name = f"{orig_path.stem}.png"
        mask_path = scene_raw_dir / mask_name
        if not mask_path.exists() or mask_path.stat().st_size == 0:
            flagged.add(coord)
            reasons.append(
                f"视角 ({coord.row}, {coord.col}) 缺少掩码文件或文件为空：{mask_name}"
            )
            continue

        try:
            with Image.open(mask_path) as img:
                img.load()
                mode = img.mode
                size = img.size
                arr = np.asarray(img)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError):
            flagged.add(coord)
            reasons.append(
                f"视角 ({coord.row}, {coord.col}) 掩码文件损坏无法读取：{mask_name}"
            )
            continue

        # 红线-11：严格校验单通道灰度模式且像素值仅允许 {0, 255}。
        non_binary = False
        if mode != "L":
            non_binary = True
            flagged.add(coord)
            reasons.append(
                f"红线-11：视角 ({coord.row}, {coord.col}) 为非单通道图"
                f"（当前通道模式 {mode}，严禁彩色或透明通道）"
            )
        else:
            unique_vals = set(np.unique(arr).tolist())
            if not unique_vals.issubset({0, 255}):
                non_binary = True
                flagged.add(coord)
                reasons.append(
                    f"红线-11：视角 ({coord.row}, {coord.col}) 混入非二值灰色像素"
                )

        # 红线-12：校验宽高与原图完全一致。
        if size != (scene.width, scene.height):
            flagged.add(coord)
            reasons.append(
                f"红线-12：视角 ({coord.row}, {coord.col}) "
                f"掩码尺寸 {size[0]}×{size[1]} "
                f"与原图 {scene.width}×{scene.height} 不符"
            )
            continue

        if non_binary:
            continue

        binary_u8 = arr.astype(np.uint8, copy=False)
        fg_bool = binary_u8 == 255
        fg_area = int(np.count_nonzero(fg_bool))
        area_ratio = float(fg_area) / float(binary_u8.size)

        # 拦截彻底全白或几乎无背景（>=98%），不搬入初审 85% 上限避免误杀大遮挡物。
        if area_ratio >= thresholds.max_foreground_ratio:
            flagged.add(coord)
            reasons.append(
                f"红线-13：视角 ({coord.row}, {coord.col}) 掩码全白或几乎无背景"
                f"（前景占比 {area_ratio:.1%}）"
            )

        # 红线-12：校验孤立碎点数量、连通块总数与非主目标碎点面积占比。
        if fg_area > 0:
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
                binary_u8,
                connectivity=8,
            )
            num_components = num_labels - 1
            areas = stats[1:, cv2.CC_STAT_AREA]
            speckle_limit = max(
                thresholds.speckle_min_pixels,
                int(thresholds.speckle_max_area_ratio * binary_u8.size),
            )
            # 排除最大连通块，防止单块干净的小遮挡物（如细杆、小叶片）被误判为碎点。
            if num_components > 1:
                largest_idx = int(np.argmax(areas))
                non_primary_areas = np.delete(areas, largest_idx)
                speckle_mask = non_primary_areas <= speckle_limit
                speckle_count = int(np.sum(speckle_mask))
                speckle_share = float(non_primary_areas[speckle_mask].sum()) / float(
                    fg_area
                )
            else:
                speckle_count = 0
                speckle_share = 0.0
            if (
                speckle_count > thresholds.max_speckle_count
                or num_components > thresholds.max_connected_components
                or speckle_share > thresholds.max_speckle_area_share
            ):
                flagged.add(coord)
                reasons.append(
                    f"红线-12：视角 ({coord.row}, {coord.col}) 像素散乱或孤立碎点过多"
                    f"（碎点 {speckle_count} 个、连通块 {num_components} 个）"
                )

            ys, xs = np.nonzero(fg_bool)
            cx = float(xs.mean())
            cy = float(ys.mean())
        else:
            cx = -1.0
            cy = -1.0

        view_stats[coord] = _ViewStats(
            area=fg_area,
            area_ratio=area_ratio,
            centroid_x=cx,
            centroid_y=cy,
        )

    # 红线-13：检查全场景全黑失靶、边缘视角失靶与相邻视角面积突变、位置跳变。
    if view_stats:
        non_empty_areas = [st.area for st in view_stats.values() if st.area > 0]
        if not non_empty_areas:
            for coord in sorted(view_stats, key=lambda c: (c.row, c.col)):
                flagged.add(coord)
            reasons.append(
                f"红线-13：场景 {scene.scene_id} 全部视角前景全黑，丢失遮挡物目标"
            )
        median_area = float(np.median(non_empty_areas)) if non_empty_areas else 0.0
        non_empty_cx = [st.centroid_x for st in view_stats.values() if st.area > 0]
        non_empty_cy = [st.centroid_y for st in view_stats.values() if st.area > 0]
        median_cx = float(np.median(non_empty_cx)) if non_empty_cx else 0.0
        median_cy = float(np.median(non_empty_cy)) if non_empty_cy else 0.0

        center_stat = view_stats.get(scene.center)
        has_reference_fg = (
            center_stat is not None
            and center_stat.area_ratio >= thresholds.min_edge_foreground_ratio * 2.0
        ) or (median_area > 0)

        for coord, st in sorted(
            view_stats.items(),
            key=lambda pair: (pair[0].row, pair[0].col),
        ):
            if (
                has_reference_fg
                and _is_edge_coord(coord, scene.rows, scene.cols)
                and st.area_ratio < thresholds.min_edge_foreground_ratio
            ):
                flagged.add(coord)
                reasons.append(
                    f"红线-13：边缘视角 ({coord.row}, {coord.col}) 丢失前景目标"
                )

        # 遍历全部 4 邻域相邻视角对（向右与向下避免重复比较）。
        for coord, st_a in sorted(
            view_stats.items(),
            key=lambda pair: (pair[0].row, pair[0].col),
        ):
            for dr, dc in ((0, 1), (1, 0)):
                nbr = ViewCoord(row=coord.row + dr, col=coord.col + dc)
                st_b = view_stats.get(nbr)
                if st_b is None:
                    continue

                if st_a.area == 0 and st_b.area == 0:
                    continue

                if st_a.area == 0 or st_b.area == 0:
                    lost = coord if st_a.area == 0 else nbr
                    flagged.add(lost)
                    reasons.append(
                        f"红线-13：视角 ({lost.row}, {lost.col}) "
                        "相对相邻视角突然丢失目标"
                    )
                    continue

                # 面积突变检测：挑出偏离场景中位面积更远的视角标红。
                area_change = abs(st_b.area - st_a.area) / float(
                    max(st_a.area, st_b.area)
                )
                if area_change > thresholds.max_adjacent_area_change_ratio:
                    diff_a = abs(st_a.area - median_area)
                    diff_b = abs(st_b.area - median_area)
                    outlier = coord if diff_a > diff_b else nbr
                    flagged.add(outlier)
                    reasons.append(
                        f"红线-13：视角 ({coord.row}, {coord.col}) 与 "
                        f"({nbr.row}, {nbr.col}) 之间前景面积突变"
                        f"（变化幅度 {area_change:.1%}）"
                    )

                # 位置跳变检测：按质心水平/垂直相对位移判断并定位离群视角。
                dx_ratio = abs(st_b.centroid_x - st_a.centroid_x) / float(scene.width)
                dy_ratio = abs(st_b.centroid_y - st_a.centroid_y) / float(scene.height)
                max_shift = max(dx_ratio, dy_ratio)
                if max_shift > thresholds.max_adjacent_centroid_shift_ratio:
                    dist_a = (st_a.centroid_x - median_cx) ** 2 + (
                        st_a.centroid_y - median_cy
                    ) ** 2
                    dist_b = (st_b.centroid_x - median_cx) ** 2 + (
                        st_b.centroid_y - median_cy
                    ) ** 2
                    outlier = coord if dist_a > dist_b else nbr
                    flagged.add(outlier)
                    reasons.append(
                        f"红线-13：视角 ({coord.row}, {coord.col}) 与 "
                        f"({nbr.row}, {nbr.col}) 之间前景位置跳变"
                        f"（相对位移 {max_shift:.1%}）"
                    )

    unique_reasons = tuple(dict.fromkeys(reasons))
    ordered_flagged = tuple(sorted(flagged, key=lambda c: (c.row, c.col)))
    return SceneQAResult(
        scene_id=scene.scene_id,
        passed=len(unique_reasons) == 0,
        reasons=unique_reasons,
        flagged_views=ordered_flagged,
    )


def _default_export_writer(
    scene: SceneSpec,
    src_scene_dir: Path,
    dst_scene_dir: Path,
) -> None:
    """默认安全导出器：将合格场景的全部视角掩码按原名复制到成品目录。"""
    dst_scene_dir.mkdir(parents=True, exist_ok=True)
    for orig_path in scene.views.values():
        file_name = f"{orig_path.stem}.png"
        shutil.copy2(src_scene_dir / file_name, dst_scene_dir / file_name)


def _verify_exported_scene(
    scene: SceneSpec,
    dst_scene_dir: Path,
) -> tuple[bool, tuple[str, ...], tuple[ViewCoord, ...]]:
    """红线-15：复核单场景成品导出张数完整性与是否存在 0 字节空文件。"""
    errors: list[str] = []
    bad_coords: list[ViewCoord] = []

    if not dst_scene_dir.is_dir():
        return (
            False,
            (f"红线-15：场景 {scene.scene_id} 成品导出目录不存在，已撤销合格标记",),
            (),
        )

    expected_count = scene.rows * scene.cols
    actual_pngs = list(dst_scene_dir.glob("*.png"))
    if len(actual_pngs) < expected_count:
        errors.append(
            f"红线-15：场景 {scene.scene_id} 导出掩码张数不足"
            f"（实得 {len(actual_pngs)} 张，应有 {expected_count} 张），已撤销合格标记"
        )

    for coord, orig_path in sorted(
        scene.views.items(),
        key=lambda pair: (pair[0].row, pair[0].col),
    ):
        exported_path = dst_scene_dir / f"{orig_path.stem}.png"
        if not exported_path.exists():
            bad_coords.append(coord)
            errors.append(
                f"红线-15：场景 {scene.scene_id} 缺少导出文件 {exported_path.name}"
            )
        elif exported_path.stat().st_size == 0:
            bad_coords.append(coord)
            errors.append(
                f"红线-15：场景 {scene.scene_id} 存在 0 字节空文件 "
                f"{exported_path.name}，已撤销合格标记"
            )

    return len(errors) == 0, tuple(dict.fromkeys(errors)), tuple(bad_coords)


def _quarantine_scene(
    scene_id: str,
    src_scene_dir: Path,
    output_dir: Path,
    *,
    work_dir: Path | None = None,
) -> None:
    """将异常场景物理隔离到独立隔离区，并确保其不存在于成品目录。"""
    finished_dir = _resolve_safe_scene_dir(output_dir, scene_id, work_dir=work_dir)
    if finished_dir.exists():
        shutil.rmtree(finished_dir)

    quarantine_root = (output_dir.resolve() / QUARANTINE_DIRNAME).resolve()
    quarantine_scene_dir = (quarantine_root / scene_id).resolve()
    if quarantine_scene_dir.parent != quarantine_root:
        reason = f"场景 {scene_id} 隔离路径越界，已拦截操作"
        raise PipelineError(reason, code="INVALID_SCENE_ID", details=(reason,))
    if work_dir is not None:
        resolved_work = work_dir.resolve()
        if (
            quarantine_scene_dir == resolved_work
            or quarantine_scene_dir in resolved_work.parents
            or resolved_work in quarantine_scene_dir.parents
        ):
            reason = f"场景 {scene_id} 隔离路径与工作目录重叠，已拦截操作"
            raise PipelineError(
                reason,
                code="INVALID_WORK_DIR_OVERLAP",
                details=(reason,),
            )

    if quarantine_scene_dir.exists():
        shutil.rmtree(quarantine_scene_dir)
    quarantine_scene_dir.mkdir(parents=True, exist_ok=True)

    if src_scene_dir.is_dir():
        for src_file in sorted(src_scene_dir.iterdir(), key=lambda p: p.name):
            if src_file.is_file():
                shutil.copy2(src_file, quarantine_scene_dir / src_file.name)


def _write_batch_qa_report(report: BatchReport, output_dir: Path) -> Path:
    """在输出目录生成人类可直接阅读的中文整批质检总报告。"""
    lines = [
        "# 整批光场前景掩码质检总报告",
        "",
        "## 汇总统计",
        "",
        "| 统计项 | 数量 |",
        "| --- | --- |",
        f"| 总场景数 | {report.total_scenes} |",
        f"| 自动通过数 | {report.auto_passed} |",
        f"| 人工修正数 | {report.human_reviewed} |",
        f"| 合格导出数 | {report.exported_scenes} |",
        f"| 拦截隔离数 | {len(report.quarantined)} |",
        "",
    ]

    if report.quarantined:
        lines.extend(["## 被拦截隔离的异常场景清单", ""])
        for item in report.quarantined:
            views_str = (
                "、".join(f"({c.row}, {c.col})" for c in item.flagged_views)
                if item.flagged_views
                else "全场景"
            )
            lines.append(f"### [异常隔离] {item.scene_id}")
            lines.append(f"- 标红出错视角：{views_str}")
            for reason in item.reasons:
                lines.append(f"- 出错原因：{reason}")
            lines.append("")
    else:
        lines.append("全部场景均通过终检并已完整导出，无异常隔离场景。")
        lines.append("")

    report_path = output_dir / REPORT_FILENAME
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def verify_and_export_batch(
    manifest: BatchManifest,
    raw_mask_dir: Path,
    output_dir: Path,
    overwrite: bool,
    *,
    auto_passed: int | None = None,
    human_reviewed: int = 0,
    thresholds: QAThresholds | None = None,
    export_writer: ExportWriter | None = None,
    work_dir: Path | None = None,
) -> BatchReport:
    """执行全视角终检、隔离异常场景、安全导出成品并生成整批质检总报告。"""
    resolved_output = output_dir.resolve()
    # 红线-14：写入任何文件前先执行旧成品覆盖保护检查（跳过当前生效工作目录）。
    check_output_safety(resolved_output, overwrite=overwrite, work_dir=work_dir)
    resolved_output.mkdir(parents=True, exist_ok=True)

    active_thresholds = thresholds if thresholds is not None else QAThresholds()
    writer = export_writer if export_writer is not None else _default_export_writer

    exported_count = 0
    quarantined_results: list[SceneQAResult] = []

    for scene in manifest.scenes:
        dst_scene_dir = _resolve_safe_scene_dir(
            resolved_output,
            scene.scene_id,
            work_dir=work_dir,
        )
        src_scene_dir = raw_mask_dir / scene.scene_id
        qa_result = _inspect_scene_masks(scene, src_scene_dir, active_thresholds)

        if not qa_result.passed:
            _quarantine_scene(
                scene.scene_id,
                src_scene_dir,
                resolved_output,
                work_dir=work_dir,
            )
            quarantined_results.append(qa_result)
            continue

        if dst_scene_dir.exists():
            shutil.rmtree(dst_scene_dir)

        # 红线-15：写盘中途异常须立即撤销合格标记、清理残缺成品并记入隔离与总报告。
        try:
            writer(scene, src_scene_dir, dst_scene_dir)
        except OSError as exc:
            if dst_scene_dir.exists():
                shutil.rmtree(dst_scene_dir, ignore_errors=True)
            with contextlib.suppress(OSError):
                _quarantine_scene(
                    scene.scene_id,
                    src_scene_dir,
                    resolved_output,
                    work_dir=work_dir,
                )
            quarantined_results.append(
                SceneQAResult(
                    scene_id=scene.scene_id,
                    passed=False,
                    reasons=(
                        f"红线-15：场景 {scene.scene_id} 导出写盘失败（{exc}），"
                        "已撤销合格标记并清理残缺成品目录",
                    ),
                    flagged_views=(),
                )
            )
            continue

        # 红线-15：导完立即复核张数与空文件；残缺即撤销合格标记并清理残缺成品。
        export_ok, export_errors, bad_coords = _verify_exported_scene(
            scene,
            dst_scene_dir,
        )
        if not export_ok:
            _quarantine_scene(
                scene.scene_id,
                src_scene_dir,
                resolved_output,
                work_dir=work_dir,
            )
            quarantined_results.append(
                SceneQAResult(
                    scene_id=scene.scene_id,
                    passed=False,
                    reasons=export_errors,
                    flagged_views=bad_coords,
                )
            )
            continue

        exported_count += 1

    total_scenes = len(manifest.scenes)
    resolved_auto_passed = (
        auto_passed
        if auto_passed is not None
        else max(0, total_scenes - human_reviewed)
    )
    report = BatchReport(
        total_scenes=total_scenes,
        auto_passed=resolved_auto_passed,
        human_reviewed=human_reviewed,
        exported_scenes=exported_count,
        quarantined=tuple(quarantined_results),
    )
    _write_batch_qa_report(report, resolved_output)
    return report
