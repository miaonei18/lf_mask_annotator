"""业务步骤 2-3：中心视角预标注、深度筛选与自动初审（红线-05 至 红线-07）。"""

import contextlib
import gc
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image

from lf_mask_annotator.models import (
    BatchManifest,
    CenterReviewItem,
    ModelTier,
    PipelineError,
    SceneSpec,
    ViewCoord,
)

# 工作目录内固定子目录与状态文件名约定。
LOCKED_CENTERS_DIRNAME: str = "locked_centers"
DRAFT_CENTERS_DIRNAME: str = "draft_centers"
BATCH_STATE_FILENAME: str = "batch_state.json"

# 自动初审默认阈值：保守过滤低质量预标注，宁可转人工也不放行坏图。
_MIN_FG_AREA_RATIO: float = 0.005
_MAX_FG_AREA_RATIO: float = 0.85
_MAX_CONNECTED_COMPONENTS: int = 15
_MIN_LARGEST_COMPONENT_SHARE: float = 0.25
_MAX_TINY_SPECKLES: int = 10
_MIN_DEPTH_SEPARATION: float = 0.12
# 多视角光场视差有效信号下限（99.5% 分位与中位差，单位像素），低于该值回退单目深度。
_MIN_LF_DISPARITY_SIGNAL: float = 0.25


@dataclass(frozen=True, slots=True)
class TierModelSpec:
    """单档真实模型的深度估计与前景分割权重标识配置。"""

    tier: ModelTier
    depth_model_id: str
    sam_model_id: str
    prompt_points_per_class: int


# 三档真实模型配置表：均对应 Hugging Face 官方可加载权重。
MODEL_TIER_SPECS: dict[ModelTier, TierModelSpec] = {
    ModelTier.LITE: TierModelSpec(
        tier=ModelTier.LITE,
        depth_model_id="depth-anything/Depth-Anything-V2-Small-hf",
        sam_model_id="facebook/sam2.1-hiera-tiny",
        prompt_points_per_class=4,
    ),
    ModelTier.STANDARD: TierModelSpec(
        tier=ModelTier.STANDARD,
        depth_model_id="depth-anything/Depth-Anything-V2-Base-hf",
        sam_model_id="facebook/sam2.1-hiera-base-plus",
        prompt_points_per_class=6,
    ),
    ModelTier.LARGE: TierModelSpec(
        tier=ModelTier.LARGE,
        depth_model_id="depth-anything/Depth-Anything-V2-Large-hf",
        sam_model_id="facebook/sam2.1-hiera-large",
        prompt_points_per_class=8,
    ),
}


class CenterModelBackend(Protocol):
    """中心视角预标注模型后端协议（支持真实大模型与单测替身无痛切换）。"""

    def load(self, model_tier: ModelTier) -> None:
        """按指定规格档位加载模型权重并准备推理设备。"""

    def predict(self, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        """对单张正中心视角图推理，返回二值前景掩码与相对深度图。"""


CenterScreener = Callable[[str, np.ndarray, np.ndarray], tuple[bool, str]]


def _collect_center_neighbor_paths(scene: SceneSpec) -> tuple[Path, ...]:
    """收集正中心视角紧邻的上下左右子孔径图像路径（1×1 单视角返回空元组）。"""
    r_c, c_c = scene.center.row, scene.center.col
    neighbors: list[Path] = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        coord = ViewCoord(row=r_c + dr, col=c_c + dc)
        if coord in scene.views:
            neighbors.append(scene.views[coord])
    return tuple(neighbors)


def _compute_lightfield_disparity(
    center_path: Path,
    neighbor_paths: Sequence[Path],
) -> np.ndarray | None:
    """用正中心与紧邻视角的稠密光流聚合多视角光场视差图，退化无信号时返回 None。"""
    if not neighbor_paths:
        return None

    with Image.open(center_path) as center_img:
        center_gray = np.asarray(center_img.convert("L"), dtype=np.uint8)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    mags: list[np.ndarray] = []
    for neighbor_path in neighbor_paths:
        with Image.open(neighbor_path) as nbr_img:
            nbr_gray = np.asarray(nbr_img.convert("L"), dtype=np.uint8)
        if nbr_gray.shape != center_gray.shape:
            continue
        flow = dis.calc(center_gray, nbr_gray, None)
        if not np.all(np.isfinite(flow)):
            continue
        # 扣除每对相邻视角的背景主导位移向量，再取欧氏幅值聚合，避免写死行列轴向。
        bg_u = float(np.median(flow[..., 0]))
        bg_v = float(np.median(flow[..., 1]))
        residual_mag = np.hypot(
            flow[..., 0] - bg_u,
            flow[..., 1] - bg_v,
        ).astype(np.float32)
        mags.append(residual_mag)

    if not mags:
        return None

    # 跨紧邻视角逐像素取中位数，抑制单方向遮挡边缘光流毛刺并保留前景主体视差。
    agg = np.median(np.stack(mags, axis=0), axis=0).astype(np.float32)
    p50 = float(np.percentile(agg, 50.0))
    p995 = float(np.percentile(agg, 99.5))
    if (
        not np.isfinite(p50)
        or not np.isfinite(p995)
        or (p995 - p50) < _MIN_LF_DISPARITY_SIGNAL
    ):
        return None

    p05 = float(np.percentile(agg, 5.0))
    if p995 - p05 < 1e-6:
        return None

    return np.clip((agg - p05) / (p995 - p05), 0.0, 1.0).astype(np.float32)


def _sample_prompt_points(
    region_mask: np.ndarray,
    depth_map: np.ndarray,
    *,
    count: int,
    prefer_high: bool,
) -> list[list[float]]:
    """从近景或远景候选区域按深度极值均匀采样提示点坐标 [x, y]。"""
    ys, xs = np.nonzero(region_mask)
    if ys.size == 0:
        return []

    scores = depth_map[ys, xs]
    order = np.argsort(-scores if prefer_high else scores)
    top_limit = max(count, int(order.size * 0.25))
    candidates = order[:top_limit]

    sample_n = min(count, candidates.size)
    pick_positions = np.linspace(0, candidates.size - 1, num=sample_n, dtype=int)
    chosen = candidates[pick_positions]
    return [[float(xs[idx]), float(ys[idx])] for idx in chosen]


def _extract_depth_guided_prompts(
    depth_norm: np.ndarray,
    points_per_class: int,
) -> tuple[list[list[float]], list[int], list[float]] | None:
    """利用归一化相对深度图做近远景分离，提取前景/背景提示点与候选框。"""
    depth_u8 = np.clip(depth_norm * 255.0, 0, 255).astype(np.uint8)
    _, otsu_mask = cv2.threshold(
        depth_u8,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    fg_candidate = otsu_mask > 0
    bg_candidate = ~fg_candidate

    fg_ratio = float(fg_candidate.mean())
    if fg_ratio < _MIN_FG_AREA_RATIO or fg_ratio > _MAX_FG_AREA_RATIO:
        return None

    # 形态学开运算去除深度边缘孤立噪点，确保提示点落在稳定近景主体上。
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_clean = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel) > 0
    if not np.any(fg_clean):
        fg_clean = fg_candidate

    fg_points = _sample_prompt_points(
        fg_clean,
        depth_norm,
        count=points_per_class,
        prefer_high=True,
    )
    bg_points = _sample_prompt_points(
        bg_candidate,
        depth_norm,
        count=points_per_class,
        prefer_high=False,
    )
    if not fg_points or not bg_points:
        return None

    ys, xs = np.nonzero(fg_clean)
    bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    all_points = fg_points + bg_points
    all_labels = [1] * len(fg_points) + [0] * len(bg_points)
    return all_points, all_labels, bbox


# 深度模型与分割模型前向推理允许传入的字段白名单，过滤掉仅用于后处理的尺寸元数据。
_DEPTH_FORWARD_KEYS: frozenset[str] = frozenset({"pixel_values"})
_SAM_FORWARD_KEYS: frozenset[str] = frozenset(
    {
        "pixel_values",
        "input_points",
        "input_labels",
        "input_boxes",
        "input_masks",
    }
)


def _prepare_model_inputs(
    inputs: dict[str, Any],
    *,
    device: str,
    dtype: Any,
    allowed_keys: frozenset[str],
) -> dict[str, Any]:
    """筛选模型前向接收字段，并将浮点张量对齐到模型设备与精度。"""
    prepared: dict[str, Any] = {}
    for key, val in inputs.items():
        if key not in allowed_keys:
            continue
        if hasattr(val, "is_floating_point") and val.is_floating_point():
            prepared[key] = val.to(device=device, dtype=dtype)
        elif hasattr(val, "to"):
            prepared[key] = val.to(device=device)
        else:
            prepared[key] = val
    return prepared


class DepthSamCenterBackend:
    """基于 Depth Anything V2 与 SAM 2.1 的三档真实大模型推理后端。"""

    def __init__(self, *, device: str | None = None) -> None:
        self._requested_device = device
        self._device: str = "cpu"
        self._dtype: Any = None
        self._torch: Any = None
        self._spec: TierModelSpec | None = None
        self._depth_processor: Any = None
        self._depth_model: Any = None
        self._sam_processor: Any = None
        self._sam_model: Any = None

    def load(self, model_tier: ModelTier) -> None:
        """按所选档位加载 Depth Anything V2 与 SAM 2.1 真实权重。"""
        spec = MODEL_TIER_SPECS[model_tier]
        try:
            import torch
            from transformers import (
                AutoImageProcessor,
                AutoModelForDepthEstimation,
                Sam2Model,
                Sam2Processor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "未安装深度学习模型可选依赖组，请先执行 "
                "`uv sync --extra models` 安装后再运行正式预标注"
            ) from exc

        device = self._requested_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

        depth_processor = AutoImageProcessor.from_pretrained(spec.depth_model_id)
        depth_model = AutoModelForDepthEstimation.from_pretrained(
            spec.depth_model_id,
            dtype=dtype,
        )
        depth_model.to(device)
        depth_model.eval()

        sam_processor = Sam2Processor.from_pretrained(spec.sam_model_id)
        sam_model = Sam2Model.from_pretrained(
            spec.sam_model_id,
            dtype=dtype,
        )
        sam_model.to(device)
        sam_model.eval()

        self._torch = torch
        self._device = device
        self._dtype = dtype
        self._spec = spec
        self._depth_processor = depth_processor
        self._depth_model = depth_model
        self._sam_processor = sam_processor
        self._sam_model = sam_model

    def unload(self) -> None:
        """卸载已加载的深度与分割模型并回收显卡显存缓存。"""
        torch_mod = self._torch
        was_cuda = self._device.startswith("cuda")
        self._depth_processor = None
        self._depth_model = None
        self._sam_processor = None
        self._sam_model = None
        self._spec = None
        self._dtype = None
        self._torch = None
        gc.collect()
        if (
            was_cuda
            and torch_mod is not None
            and hasattr(torch_mod, "cuda")
            and callable(getattr(torch_mod.cuda, "empty_cache", None))
        ):
            torch_mod.cuda.empty_cache()

    def _predict_monocular_depth(
        self,
        rgb_image: Image.Image,
    ) -> tuple[np.ndarray, bool]:
        """运行单目深度估计模型并归一化，返回深度图及是否具备有效分离信号。"""
        torch = self._torch
        width, height = rgb_image.size
        use_cuda_autocast = self._device.startswith("cuda")
        dtype = self._dtype if self._dtype is not None else torch.float32

        depth_inputs = self._depth_processor(images=rgb_image, return_tensors="pt")
        depth_forward_inputs = _prepare_model_inputs(
            depth_inputs,
            device=self._device,
            dtype=dtype,
            allowed_keys=_DEPTH_FORWARD_KEYS,
        )
        autocast_depth = (
            torch.autocast(device_type="cuda", dtype=dtype)
            if use_cuda_autocast
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast_depth:
            depth_outputs = self._depth_model(**depth_forward_inputs)
            predicted_depth = depth_outputs.predicted_depth
            resized_depth = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1).float(),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).squeeze(1)[0]

        depth_raw = resized_depth.detach().cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(depth_raw)):
            return depth_raw, False

        d_min = float(np.min(depth_raw))
        d_max = float(np.max(depth_raw))
        if d_max - d_min < 1e-6:
            return np.zeros((height, width), dtype=np.float32), False

        depth_norm = ((depth_raw - d_min) / (d_max - d_min)).astype(np.float32)
        return depth_norm, True

    def predict(
        self,
        image_path: Path,
        *,
        neighbor_paths: Sequence[Path] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """优先用多视角光场视差驱动 SAM 2.1，单视角或无信号时回退单目深度。"""
        if (
            self._torch is None
            or self._spec is None
            or self._depth_model is None
            or self._sam_model is None
        ):
            raise RuntimeError("模型尚未加载，请先调用加载流程再执行推理")

        torch = self._torch
        with Image.open(image_path) as raw_img:
            rgb_image = raw_img.convert("RGB")
            width, height = rgb_image.size

        use_cuda_autocast = self._device.startswith("cuda")
        dtype = self._dtype if self._dtype is not None else torch.float32

        # 第一步：多视角光场优先用相邻视角稠密光流聚合视差图，规避单目地面误判。
        depth_norm = _compute_lightfield_disparity(image_path, neighbor_paths)
        if depth_norm is None:
            # 1×1 单视角或光场视差退化无信号时，自动回退单目相对深度估计模型。
            depth_norm, depth_valid = self._predict_monocular_depth(rgb_image)
            if not depth_valid:
                return np.zeros((height, width), dtype=np.uint8), depth_norm

        # 第二步：依据光场视差或单目深度图自动抽取提示点与外接框，驱动 SAM 2.1 分割。
        prompt_bundle = _extract_depth_guided_prompts(
            depth_norm,
            points_per_class=self._spec.prompt_points_per_class,
        )
        if prompt_bundle is None:
            return np.zeros((height, width), dtype=np.uint8), depth_norm

        all_points, all_labels, bbox = prompt_bundle
        sam_inputs = self._sam_processor(
            images=rgb_image,
            input_points=[[all_points]],
            input_labels=[[all_labels]],
            input_boxes=[[bbox]],
            return_tensors="pt",
        )
        # 仅传入 SAM 2.1 模型接收字段，剔除 original_sizes 等仅用于后处理的元数据。
        sam_forward_inputs = _prepare_model_inputs(
            sam_inputs,
            device=self._device,
            dtype=dtype,
            allowed_keys=_SAM_FORWARD_KEYS,
        )
        autocast_sam = (
            torch.autocast(device_type="cuda", dtype=dtype)
            if use_cuda_autocast
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast_sam:
            sam_outputs = self._sam_model(**sam_forward_inputs)

        post_masks = self._sam_processor.post_process_masks(
            sam_outputs.pred_masks.detach().float().cpu(),
            sam_inputs["original_sizes"],
        )[0]

        # 选取 SAM 2.1 预测质量分最高的一张候选掩码。
        iou_scores = sam_outputs.iou_scores.detach().float().cpu().numpy().reshape(-1)
        best_idx = int(np.argmax(iou_scores)) if iou_scores.size > 0 else 0
        mask_tensor = post_masks[0] if post_masks.ndim == 4 else post_masks
        selected = mask_tensor[best_idx].numpy()
        binary_mask = np.where(selected > 0, 255, 0).astype(np.uint8)
        return binary_mask, depth_norm

    def predict_scene(self, scene: SceneSpec) -> tuple[np.ndarray, np.ndarray]:
        """结合正中心与紧邻上下左右子孔径视角，对单个场景执行中心视角预标注。"""
        center_path = scene.views[scene.center]
        neighbor_paths = _collect_center_neighbor_paths(scene)
        return self.predict(center_path, neighbor_paths=neighbor_paths)


def _is_oom_error(exc: Exception) -> bool:
    """判断异常是否属于显存不足或内存耗尽错误。"""
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return (
        "out of memory" in msg or ("cuda" in msg and "memory" in msg) or "显存" in msg
    )


def _default_screen_center(
    scene_id: str,
    mask: np.ndarray,
    depth: np.ndarray,
) -> tuple[bool, str]:
    """内置自动初审规则：检查全黑、近全白、轮廓碎裂、深度模糊与异常数值。"""
    _ = scene_id
    mask_arr = np.asarray(mask)
    depth_arr = np.asarray(depth)

    # 红线-07：数组维度异常、空数组或存在非有限数值（NaN/Inf），无法可靠判断。
    if (
        mask_arr.ndim != 2
        or depth_arr.ndim != 2
        or mask_arr.shape != depth_arr.shape
        or mask_arr.size == 0
    ):
        return True, "自动初审无法给出可靠判断：掩码与深度图尺寸不匹配或为空"

    if not np.all(np.isfinite(depth_arr)) or not np.all(np.isfinite(mask_arr)):
        return True, "自动初审无法给出可靠判断：深度图或掩码包含无效数值"

    fg_bool = mask_arr > 127
    bg_bool = ~fg_bool
    fg_ratio = float(fg_bool.mean())

    # 红线-06（全黑）：未找到遮挡物或面积过小。
    if fg_ratio < _MIN_FG_AREA_RATIO:
        return True, "中心视角掩码全黑或前景面积过小，未找到有效遮挡物"

    # 红线-06（近全白）：疑似把大片背景卷入前景。
    if fg_ratio > _MAX_FG_AREA_RATIO:
        return True, "中心视角掩码几乎全白，疑似卷入背景"

    # 红线-06（轮廓碎裂）：连通域过多、主目标占比过低或孤立碎点密集。
    binary_u8 = np.where(fg_bool, 255, 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        binary_u8,
        connectivity=8,
    )
    num_components = num_labels - 1
    if num_components > 0:
        areas = stats[1:, cv2.CC_STAT_AREA]
        total_fg_pixels = int(areas.sum())
        largest_share = float(areas.max()) / max(total_fg_pixels, 1)
        tiny_threshold = max(16, int(0.002 * mask_arr.size))
        tiny_count = int(np.sum(areas <= tiny_threshold))
        if (
            num_components > _MAX_CONNECTED_COMPONENTS
            or (num_components >= 6 and largest_share < _MIN_LARGEST_COMPONENT_SHARE)
            or tiny_count >= _MAX_TINY_SPECKLES
        ):
            return True, "中心视角掩码轮廓碎裂、孤立碎点过多"

    # 红线-06（深度方向与区分度）：前景相对逆深度须明确高于背景，防反转与模糊。
    fg_depth_med = float(np.median(depth_arr[fg_bool]))
    bg_depth_med = float(np.median(depth_arr[bg_bool]))
    depth_margin = fg_depth_med - bg_depth_med
    if depth_margin < 0.0:
        return True, "中心视角前景深度低于背景，疑似前后景反转"
    if depth_margin < _MIN_DEPTH_SEPARATION:
        return True, "中心视角前景与背景深度区分模糊"

    return False, ""


def _save_binary_mask_png(mask: np.ndarray, output_path: Path) -> None:
    """严格以单通道 {0, 255} 黑白图格式写入磁盘。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    strict_u8 = np.where(mask > 127, 255, 0).astype(np.uint8)
    Image.fromarray(strict_u8, mode="L").save(output_path)


def _serialize_scene_spec(scene: SceneSpec) -> dict[str, Any]:
    """将 SceneSpec 转为可落盘的 UTF-8 JSON 字典，统一持久化绝对路径。"""
    return {
        "scene_id": scene.scene_id,
        "source_dir": str(scene.source_dir.resolve()),
        "rows": scene.rows,
        "cols": scene.cols,
        "center": [scene.center.row, scene.center.col],
        "width": scene.width,
        "height": scene.height,
        "color_mode": scene.color_mode,
        "views": [
            {"row": coord.row, "col": coord.col, "path": str(path.resolve())}
            for coord, path in sorted(
                scene.views.items(),
                key=lambda pair: (pair[0].row, pair[0].col),
            )
        ],
    }


def serialize_manifest(manifest: BatchManifest) -> dict[str, Any]:
    """将批次清单转为可落盘的 UTF-8 JSON 字典，供状态保存与人工交接复用。"""
    return {
        "input_dir": str(manifest.input_dir.resolve()),
        "scenes": [_serialize_scene_spec(scene) for scene in manifest.scenes],
    }


def _persist_batch_state(manifest: BatchManifest, work_dir: Path) -> None:
    """将批次清单快照写入工作目录，供后续人工交接与续跑读取。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    payload = serialize_manifest(manifest)
    state_path = work_dir / BATCH_STATE_FILENAME
    state_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def annotate_and_screen_centers(
    manifest: BatchManifest,
    model_tier: ModelTier,
    work_dir: Path,
    *,
    backend: CenterModelBackend | None = None,
    screener: CenterScreener | None = None,
) -> list[CenterReviewItem]:
    """对全部场景的正中心视角执行预标注、深度筛选与置信度初审。"""
    active_backend: CenterModelBackend = (
        backend if backend is not None else DepthSamCenterBackend()
    )
    active_screener: CenterScreener = (
        screener if screener is not None else _default_screen_center
    )

    results: list[CenterReviewItem] = []
    locked_dir = work_dir / LOCKED_CENTERS_DIRNAME
    draft_dir = work_dir / DRAFT_CENTERS_DIRNAME

    try:
        # 红线-05：加载阶段失败立即拦停并说明原因，绝不写出任何空白图。
        try:
            active_backend.load(model_tier)
        except Exception as exc:
            reason = (
                f"模型加载阶段显存不足（档位 {model_tier.value}）：{exc}"
                if _is_oom_error(exc)
                else f"大模型加载失败（档位 {model_tier.value}）：{exc}"
            )
            raise PipelineError(
                reason,
                code="REDLINE_05_MODEL_LOAD_FAILED",
                details=(reason,),
            ) from exc

        for scene in manifest.scenes:
            center_image_path = scene.views[scene.center]

            # 红线-05：推理报错或显存不足立即拦停，绝不为故障场景输出空白图。
            try:
                predict_scene_fn = getattr(active_backend, "predict_scene", None)
                if callable(predict_scene_fn):
                    raw_mask, depth_map = predict_scene_fn(scene)
                else:
                    raw_mask, depth_map = active_backend.predict(center_image_path)
            except Exception as exc:
                if _is_oom_error(exc):
                    reason = (
                        f"场景 {scene.scene_id} 中心视角推理显存不足"
                        f"（档位 {model_tier.value}）：{exc}"
                    )
                else:
                    reason = f"场景 {scene.scene_id} 中心视角推理报错：{exc}"
                raise PipelineError(
                    reason,
                    code="REDLINE_05_INFERENCE_FAILED",
                    details=(reason,),
                ) from exc

            mask_arr = np.asarray(raw_mask)
            depth_arr = np.asarray(depth_map)

            # 红线-07：自动初审本身发生任何异常，一律保守判低置信度转人工，绝不放行。
            try:
                if mask_arr.shape != (scene.height, scene.width):
                    low_confidence = True
                    reason = (
                        f"自动初审无法给出可靠判断：预测掩码尺寸 {mask_arr.shape} "
                        f"与原图 ({scene.height}, {scene.width}) 不符"
                    )
                else:
                    low_confidence, reason = active_screener(
                        scene.scene_id,
                        mask_arr,
                        depth_arr,
                    )
                    if low_confidence and not reason.strip():
                        reason = "自动初审判定为低置信度，转人工复核"
            except Exception as exc:
                low_confidence = True
                reason = f"自动初审发生异常，已保守转交人工：{exc}"

            if not low_confidence:
                locked_path = locked_dir / f"{scene.scene_id}.png"
                _save_binary_mask_png(mask_arr, locked_path)
                results.append(
                    CenterReviewItem(
                        scene_id=scene.scene_id,
                        center=scene.center,
                        image_path=center_image_path,
                        mask_path=locked_path,
                        low_confidence=False,
                        reason="",
                    )
                )
            else:
                draft_path: Path | None = None
                if mask_arr.ndim == 2 and mask_arr.shape == (scene.height, scene.width):
                    draft_path = draft_dir / f"{scene.scene_id}.png"
                    _save_binary_mask_png(mask_arr, draft_path)
                results.append(
                    CenterReviewItem(
                        scene_id=scene.scene_id,
                        center=scene.center,
                        image_path=center_image_path,
                        mask_path=draft_path,
                        low_confidence=True,
                        reason=reason,
                    )
                )
    finally:
        # 无论直通步骤 6、暂停或报错，均主动卸载前段模型并回收显存。
        unload_fn = getattr(active_backend, "unload", None)
        if callable(unload_fn):
            unload_fn()

    _persist_batch_state(manifest, work_dir)
    return results
