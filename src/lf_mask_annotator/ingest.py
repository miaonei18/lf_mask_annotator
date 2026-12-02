"""业务步骤 1：整批读入与子孔径输入合规校验（覆盖红线-01 至 红线-04）。"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from lf_mask_annotator.models import BatchManifest, PipelineError, SceneSpec, ViewCoord
from lf_mask_annotator.qa_exporter import (
    QUARANTINE_DIRNAME,
    REPORT_FILENAME,
    WORK_DIRNAME,
)

# 系统内部保留目录或文件名，严禁作为场景名以免与工作区、隔离区或总报告冲突。
_RESERVED_SCENE_NAMES: frozenset[str] = frozenset(
    {
        WORK_DIRNAME.lower(),
        QUARANTINE_DIRNAME.lower(),
        REPORT_FILENAME.lower(),
    }
)

# 允许识别的已解包常见图像格式；原始光场硬件文件（如 .lfr/.lfp）不在此列。
_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)

# 显式行列轴标记模式：兼容 r/c、row/col、u/v、y/x 等命名。
_EXPLICIT_COORD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^|[^a-zA-Z0-9])(?:row|r)[_-]?(\d+)[_-]*(?:col|c)[_-]?(\d+)"
        r"(?:$|[^a-zA-Z0-9])",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[^a-zA-Z0-9])u[_-]?(\d+)[_-]*v[_-]?(\d+)(?:$|[^a-zA-Z0-9])",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[^a-zA-Z0-9])y[_-]?(\d+)[_-]*x[_-]?(\d+)(?:$|[^a-zA-Z0-9])",
        flags=re.IGNORECASE,
    ),
)

# 通用双数字行列命名模式：如 00_00、01-05、view_02_03、00_01_rgb。
_PAIR_COORD_PATTERN: re.Pattern[str] = re.compile(
    r"^(?:[a-zA-Z]+[_-])?(\d+)[_-](\d+)(?:[_-][a-zA-Z]+)?$"
)

# 单条错误明细中最多直接展开的文件或缺失坐标数量，防止超大批次日志刷屏。
_MAX_DETAIL_ITEMS: int = 20


@dataclass(frozen=True, slots=True)
class _ReadableImage:
    """已成功打开并解码校验的图像元信息。"""

    path: Path
    width: int
    height: int
    mode: str


def _parse_view_coord(stem: str) -> tuple[int, int] | None:
    """从图像文件名主干解析二维 (row, col) 坐标；无法唯一判定时返回 None。"""
    for pattern in _EXPLICIT_COORD_PATTERNS:
        matches = pattern.findall(stem)
        if len(matches) == 1:
            row_str, col_str = matches[0]
            return int(row_str), int(col_str)
        if len(matches) > 1:
            return None

    pair_match = _PAIR_COORD_PATTERN.match(stem)
    if pair_match is not None:
        return int(pair_match.group(1)), int(pair_match.group(2))

    return None


def _format_preview_list(items: list[str], *, limit: int = _MAX_DETAIL_ITEMS) -> str:
    """将错误条目列表拼接为易读摘要，超出上限时附带总数。"""
    if len(items) <= limit:
        return "、".join(items)
    shown = "、".join(items[:limit])
    return f"{shown} 等共 {len(items)} 项"


def _discover_scene_dirs(input_dir: Path) -> tuple[list[Path], list[str]]:
    """识别输入目录属于单场景还是多场景批次，并收集根目录级非法条目。"""
    if not input_dir.exists():
        return [], [f"输入目录不存在：{input_dir}"]
    if not input_dir.is_dir():
        return [], [f"输入路径不是目录：{input_dir}"]

    entries = sorted(input_dir.iterdir(), key=lambda p: p.name)
    if not entries:
        return [], [f"批次输入目录为空：{input_dir}"]

    child_dirs = [entry for entry in entries if entry.is_dir()]
    child_files = [entry for entry in entries if not entry.is_dir()]

    # 根目录直接放图像文件且无子目录：按单场景目录处理。
    if not child_dirs:
        return [input_dir], []

    # 根目录包含子目录：按多场景批次处理；若同时混入零散文件则一并记录红线-01。
    root_errors = [
        f"批次根目录混入非场景零散文件：{file_path.name}" for file_path in child_files
    ]
    return child_dirs, root_errors


def _validate_scene(scene_dir: Path) -> tuple[SceneSpec | None, list[str]]:
    """对单个场景目录执行完整红线校验，返回规范场景描述与全部错误明细。"""
    resolved_scene_dir = scene_dir.resolve()
    scene_id = resolved_scene_dir.name
    errors: list[str] = []

    if (
        not scene_id
        or scene_id in {".", ".."}
        or "/" in scene_id
        or "\\" in scene_id
        or ":" in scene_id
        or scene_id.lower() in _RESERVED_SCENE_NAMES
    ):
        errors.append(
            f"场景目录 {resolved_scene_dir} 的场景名称非法或与系统保留名冲突"
            f"（{scene_id!r}），禁止使用空名、上级目录标记或保留目录名"
        )
        return None, errors

    entries = sorted(resolved_scene_dir.iterdir(), key=lambda p: p.name)
    if not entries:
        errors.append(f"场景 {scene_id}：文件夹为空，未找到任何子孔径图片")
        return None, errors

    readable_images: list[_ReadableImage] = []
    image_files: list[Path] = []

    # 红线-01：逐个检查子目录混入、非图片文件与损坏无法解码的图像。
    for entry in entries:
        if entry.is_dir():
            errors.append(f"场景 {scene_id}：混入非图片子目录 {entry.name}")
            continue

        if entry.suffix.lower() not in _IMAGE_EXTENSIONS:
            errors.append(f"场景 {scene_id}：混入非图片文件 {entry.name}")
            continue

        image_files.append(entry)
        try:
            with Image.open(entry) as img:
                # 强制读取像素数据，确保识别截断或内容损坏的假图片。
                img.load()
                width, height = img.size
                mode = img.mode
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError):
            errors.append(f"场景 {scene_id}：图片损坏无法打开 {entry.name}")
            continue

        readable_images.append(
            _ReadableImage(path=entry, width=width, height=height, mode=mode)
        )

    # 红线-03：以场景内占多数（平票取首张）的尺寸与色彩模式为基准核对全部可读图像。
    canonical_width = 0
    canonical_height = 0
    canonical_mode = ""
    if readable_images:
        size_counts = Counter((img.width, img.height) for img in readable_images)
        canonical_width, canonical_height = size_counts.most_common(1)[0][0]

        mode_counts = Counter(img.mode for img in readable_images)
        canonical_mode = mode_counts.most_common(1)[0][0]

        for img in readable_images:
            if (img.width, img.height) != (canonical_width, canonical_height):
                errors.append(
                    f"场景 {scene_id}：图片 {img.path.name} 尺寸为 "
                    f"{img.width}×{img.height}，与场景基准 "
                    f"{canonical_width}×{canonical_height} 不一致"
                )
            if img.mode != canonical_mode:
                errors.append(
                    f"场景 {scene_id}：图片 {img.path.name} 色彩模式为 {img.mode}，"
                    f"与场景基准 {canonical_mode} 不一致（黑白与彩色混杂或通道不统一）"
                )

    if not image_files:
        return None, errors

    # 红线-04：解析每张图片文件名的二维行列坐标，严禁按顺序硬猜。
    coord_to_paths: dict[tuple[int, int], list[Path]] = {}
    unparseable_names: list[str] = []
    for image_path in image_files:
        parsed = _parse_view_coord(image_path.stem)
        if parsed is None:
            unparseable_names.append(image_path.name)
        else:
            coord_to_paths.setdefault(parsed, []).append(image_path)

    if unparseable_names:
        preview = _format_preview_list(unparseable_names)
        errors.append(
            f"场景 {scene_id}：无法从文件名解析行列位置（{preview}），"
            "请核对命名规律，程序不会按顺序硬猜"
        )
        return None, errors

    # 红线-02：校验视角坐标是否重复，以及行列范围是否拼成完整无缺角的连续矩形。
    for (raw_row, raw_col), paths in sorted(coord_to_paths.items()):
        if len(paths) > 1:
            conflict_names = "、".join(p.name for p in paths)
            errors.append(
                f"场景 {scene_id}：视角坐标 ({raw_row}, {raw_col}) 重复，"
                f"冲突文件：{conflict_names}"
            )

    min_row = min(row for row, _ in coord_to_paths)
    max_row = max(row for row, _ in coord_to_paths)
    min_col = min(col for _, col in coord_to_paths)
    max_col = max(col for _, col in coord_to_paths)

    missing_coords = [
        f"({row}, {col})"
        for row in range(min_row, max_row + 1)
        for col in range(min_col, max_col + 1)
        if (row, col) not in coord_to_paths
    ]
    if missing_coords:
        missing_preview = _format_preview_list(missing_coords)
        errors.append(
            f"场景 {scene_id}：视角阵列不完整（拼不成完整矩形），"
            f"缺失坐标：{missing_preview}"
        )

    if errors:
        return None, errors

    rows = max_row - min_row + 1
    cols = max_col - min_col + 1
    # 偶数阵列采用偏左上中心约定 ((rows - 1) // 2, (cols - 1) // 2)，奇数阵列结果不变。
    center = ViewCoord(row=(rows - 1) // 2, col=(cols - 1) // 2)
    # 内部统一归一化为 0 基坐标，同时保留绝对文件路径映射以支持跨目录续跑与按原名导出。
    views = {
        ViewCoord(row=raw_row - min_row, col=raw_col - min_col): paths[0].resolve()
        for (raw_row, raw_col), paths in sorted(coord_to_paths.items())
    }

    scene_spec = SceneSpec(
        scene_id=scene_id,
        source_dir=resolved_scene_dir,
        rows=rows,
        cols=cols,
        center=center,
        width=canonical_width,
        height=canonical_height,
        color_mode=canonical_mode,
        views=views,
    )
    return scene_spec, []


def discover_and_validate_batch(input_dir: Path) -> BatchManifest:
    """扫描输入目录并执行整批子孔径阵列校验，扫完全批后一次性报全错。"""
    resolved_input = input_dir.resolve()
    scene_dirs, all_errors = _discover_scene_dirs(resolved_input)
    validated_scenes: list[SceneSpec] = []

    for scene_dir in scene_dirs:
        scene_spec, scene_errors = _validate_scene(scene_dir)
        if scene_errors:
            all_errors.extend(scene_errors)
        elif scene_spec is not None:
            validated_scenes.append(scene_spec)

    if all_errors:
        detail_lines = "\n".join(f"- {item}" for item in all_errors)
        message = (
            f"整批输入校验未通过，共发现 {len(all_errors)} 处异常，已拦停：\n"
            f"{detail_lines}"
        )
        raise PipelineError(
            message,
            code="INGEST_VALIDATION_FAILED",
            details=tuple(all_errors),
        )

    return BatchManifest(
        input_dir=resolved_input,
        scenes=tuple(validated_scenes),
    )
