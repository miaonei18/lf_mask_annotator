"""业务步骤 6：已锁定中心视角向其余视角自动扩散（默认 SAM 2.1 追踪 + 光流备选）。"""

import contextlib
import gc
import inspect
import shutil
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from lf_mask_annotator.center_annotator import (
    LOCKED_CENTERS_DIRNAME,
    MODEL_TIER_SPECS,
)
from lf_mask_annotator.models import (
    BatchManifest,
    ModelTier,
    PipelineError,
    SceneSpec,
    ViewCoord,
)

# 扩散阶段原始掩码输出子目录名。
RAW_MASKS_DIRNAME: str = "raw_masks"


class PropagationBackend(Protocol):
    """全视角自动扩散后端协议（支持 SAM 2.1 追踪、光流备选与单测替身替换）。"""

    def propagate_scene(
        self,
        scene: SceneSpec,
        center_mask: np.ndarray,
    ) -> dict[ViewCoord, np.ndarray]:
        """根据单场景结构与已锁定中心掩码，生成其余全部视角的掩码字典。"""


def _build_center_outward_sweeps(
    scene: SceneSpec,
) -> tuple[list[list[ViewCoord]], list[list[ViewCoord]]]:
    """构建从正中心出发的两阶段十字扫描轨迹（先中心行左右、再各列上下）。"""
    r_c = scene.center.row
    c_c = scene.center.col

    row_sweeps: list[list[ViewCoord]] = []
    if c_c < scene.cols - 1:
        row_sweeps.append([ViewCoord(r_c, c) for c in range(c_c, scene.cols)])
    if c_c > 0:
        row_sweeps.append([ViewCoord(r_c, c) for c in range(c_c, -1, -1)])

    col_sweeps: list[list[ViewCoord]] = []
    for col in range(scene.cols):
        if r_c < scene.rows - 1:
            col_sweeps.append([ViewCoord(r, col) for r in range(r_c, scene.rows)])
        if r_c > 0:
            col_sweeps.append([ViewCoord(r, col) for r in range(r_c, -1, -1)])

    return row_sweeps, col_sweeps


def _sample_mask_prompts(
    anchor_mask: np.ndarray,
    *,
    points_per_class: int = 6,
) -> tuple[list[list[float]], list[int], list[float]]:
    """从已知锚点掩码均匀采样前景/背景提示点与外接框，供追踪首帧初始化。"""
    fg_bool = anchor_mask > 127
    bg_bool = ~fg_bool

    fg_ys, fg_xs = np.nonzero(fg_bool)
    bg_ys, bg_xs = np.nonzero(bg_bool)
    if fg_ys.size == 0:
        raise RuntimeError("锚点中心掩码为空，无法初始化多视角追踪")

    fg_idx = np.linspace(
        0, fg_ys.size - 1, num=min(points_per_class, fg_ys.size), dtype=int
    )
    fg_pts = [[float(fg_xs[i]), float(fg_ys[i])] for i in fg_idx]

    bg_pts: list[list[float]] = []
    if bg_ys.size > 0:
        bg_idx = np.linspace(
            0, bg_ys.size - 1, num=min(points_per_class, bg_ys.size), dtype=int
        )
        bg_pts = [[float(bg_xs[i]), float(bg_ys[i])] for i in bg_idx]

    bbox = [
        float(fg_xs.min()),
        float(fg_ys.min()),
        float(fg_xs.max()),
        float(fg_ys.max()),
    ]
    points = fg_pts + bg_pts
    labels = [1] * len(fg_pts) + [0] * len(bg_pts)
    return points, labels, bbox


class Sam2VideoPropagationBackend:
    """默认正式扩散后端：复用步骤 2-3 同档 SAM 2.1 权重执行十字轨迹多视角追踪。"""

    def __init__(
        self,
        *,
        model_tier: ModelTier = ModelTier.LITE,
        device: str | None = None,
    ) -> None:
        self._model_tier = model_tier
        self._requested_device = device
        self._device: str = "cpu"
        self._dtype: Any = None
        self._torch: Any = None
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        """按所选档位加载同套 SAM 2.1 视频追踪模型权重。"""
        if self._model is not None:
            return

        spec = MODEL_TIER_SPECS[self._model_tier]
        try:
            import torch
            from transformers import Sam2VideoModel, Sam2VideoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "未安装深度学习模型可选依赖组，无法启动默认 SAM 2.1 多视角追踪；"
                "请先执行 `uv sync --extra models` 安装，或改用光流备选后端"
            ) from exc

        device = self._requested_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

        processor = Sam2VideoProcessor.from_pretrained(spec.sam_model_id)
        model = Sam2VideoModel.from_pretrained(
            spec.sam_model_id,
            dtype=dtype,
        )
        model.to(device)
        model.eval()

        self._torch = torch
        self._device = device
        self._dtype = dtype
        self._processor = processor
        self._model = model

    def unload(self) -> None:
        """卸载已加载的 SAM 2.1 视频追踪模型并回收显卡显存缓存。"""
        torch_mod = self._torch
        was_cuda = self._device.startswith("cuda")
        self._processor = None
        self._model = None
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

    def _track_sweep(
        self,
        scene: SceneSpec,
        sweep: list[ViewCoord],
        anchor_mask: np.ndarray,
    ) -> dict[ViewCoord, np.ndarray]:
        """沿单条连续 1 维子孔径序列从首帧锚点掩码向前追踪扩散。"""
        if len(sweep) <= 1:
            return {sweep[0]: anchor_mask.copy()}

        # 若某列起始锚点已全黑（例如中心行扩散在边缘列丢靶），不抛错连累整批，
        # 直接将该列其余视角输出全黑掩码，交由步骤 7 终检精准隔离该单场景。
        if not np.any(anchor_mask > 127):
            return {
                coord: np.zeros((scene.height, scene.width), dtype=np.uint8)
                for coord in sweep
            }

        torch = self._torch
        frames: list[Image.Image] = []
        for coord in sweep:
            with Image.open(scene.views[coord]) as raw_img:
                frames.append(raw_img.convert("RGB"))

        init_sig = inspect.signature(self._processor.init_video_session)
        init_kwargs: dict[str, Any] = {
            "video": frames,
            "inference_device": self._device,
        }
        # 将视频帧与追踪状态卸载至 CPU 内存，降低消费级显卡峰值显存占用。
        if "video_storage_device" in init_sig.parameters:
            init_kwargs["video_storage_device"] = "cpu"
        if "inference_state_device" in init_sig.parameters:
            init_kwargs["inference_state_device"] = "cpu"
        if "dtype" in init_sig.parameters:
            init_kwargs["dtype"] = self._dtype
        elif "torch_dtype" in init_sig.parameters:
            init_kwargs["torch_dtype"] = self._dtype
        inference_session = self._processor.init_video_session(**init_kwargs)
        use_cuda = self._device.startswith("cuda")

        try:
            add_sig = inspect.signature(self._processor.add_inputs_to_inference_session)
            add_kwargs: dict[str, Any] = {
                "inference_session": inference_session,
                "frame_idx": 0,
                "obj_ids": [1],
            }
            if "original_size" in add_sig.parameters:
                add_kwargs["original_size"] = (scene.height, scene.width)

            if "input_masks" in add_sig.parameters:
                mask_tensor = torch.from_numpy((anchor_mask > 127).astype(np.float32))
                add_kwargs["input_masks"] = [mask_tensor]
            else:
                # 按官方维度约定：input_points 为 4D [1, 1, N, 2]，
                # input_labels 为 3D [1, 1, N]，input_boxes 为 3D [1, 1, 4]。
                pts, labels, bbox = _sample_mask_prompts(anchor_mask)
                add_kwargs["input_points"] = [[pts]]
                add_kwargs["input_labels"] = [[labels]]
                if "input_boxes" in add_sig.parameters:
                    add_kwargs["input_boxes"] = [[bbox]]

            self._processor.add_inputs_to_inference_session(**add_kwargs)

            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=self._dtype)
                if use_cuda
                else contextlib.nullcontext()
            )
            tracked: dict[ViewCoord, np.ndarray] = {sweep[0]: anchor_mask.copy()}

            with torch.inference_mode(), autocast_ctx:
                # 必须先执行第 0 帧前向推理，使追踪记忆库真正建立后再逐帧扩散。
                self._model(inference_session=inference_session, frame_idx=0)
                for video_output in self._model.propagate_in_video_iterator(
                    inference_session
                ):
                    frame_idx = int(video_output.frame_idx)
                    if frame_idx <= 0 or frame_idx >= len(sweep):
                        continue
                    pred_masks = video_output.pred_masks.detach().float().cpu()
                    video_res_masks = self._processor.post_process_masks(
                        [pred_masks],
                        original_sizes=[[scene.height, scene.width]],
                        binarize=False,
                    )[0]
                    mask_np = video_res_masks[0, 0].numpy()
                    tracked[sweep[frame_idx]] = np.where(mask_np > 0.0, 255, 0).astype(
                        np.uint8
                    )

            return tracked
        finally:
            # 单条轨迹结束后立即重置会话并释放缓存，避免多条轨迹显存持续累积。
            reset_fn = getattr(inference_session, "reset_inference_session", None)
            if callable(reset_fn):
                reset_fn()
            frames.clear()
            if (
                use_cuda
                and hasattr(torch, "cuda")
                and callable(getattr(torch.cuda, "empty_cache", None))
            ):
                torch.cuda.empty_cache()

    def propagate_scene(
        self,
        scene: SceneSpec,
        center_mask: np.ndarray,
    ) -> dict[ViewCoord, np.ndarray]:
        """先沿中心行左右追踪，再沿每一列上下追踪，覆盖全部 R×C 子孔径视角。"""
        self.load()
        row_sweeps, col_sweeps = _build_center_outward_sweeps(scene)

        results: dict[ViewCoord, np.ndarray] = {scene.center: center_mask.copy()}
        for sweep in row_sweeps:
            results.update(self._track_sweep(scene, sweep, center_mask))

        for sweep in col_sweeps:
            anchor = results[sweep[0]]
            results.update(self._track_sweep(scene, sweep, anchor))

        return results


class OpticalFlowPropagationBackend:
    """轻量备选扩散后端：基于相邻视角稠密光流反向形变与形态学净化。"""

    def __init__(self) -> None:
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _warp_step(
        self,
        src_gray: np.ndarray,
        dst_gray: np.ndarray,
        src_mask: np.ndarray,
    ) -> np.ndarray:
        """计算目标到源视角的反向光流并密集重采样形变掩码，避免前向映射空洞。"""
        flow_dst_to_src = self._dis.calc(dst_gray, src_gray, None)
        height, width = src_mask.shape
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        map_x = grid_x + flow_dst_to_src[..., 0]
        map_y = grid_y + flow_dst_to_src[..., 1]

        warped = cv2.remap(
            src_mask.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        binary = np.where(warped >= 127.5, 255, 0).astype(np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, self._kernel)
        return np.where(cleaned > 127, 255, 0).astype(np.uint8)

    def propagate_scene(
        self,
        scene: SceneSpec,
        center_mask: np.ndarray,
    ) -> dict[ViewCoord, np.ndarray]:
        """按中心出发两阶段十字路径逐格计算光流并形变扩散全视角掩码。"""
        gray_cache: dict[ViewCoord, np.ndarray] = {}
        for coord, img_path in scene.views.items():
            with Image.open(img_path) as img:
                gray_cache[coord] = np.asarray(img.convert("L"), dtype=np.uint8)

        row_sweeps, col_sweeps = _build_center_outward_sweeps(scene)
        results: dict[ViewCoord, np.ndarray] = {scene.center: center_mask.copy()}

        for sweep in row_sweeps + col_sweeps:
            for prev_coord, curr_coord in zip(sweep, sweep[1:], strict=False):
                results[curr_coord] = self._warp_step(
                    gray_cache[prev_coord],
                    gray_cache[curr_coord],
                    results[prev_coord],
                )

        return results


def _resolve_backend(
    backend: PropagationBackend | str | None,
    model_tier: ModelTier,
) -> PropagationBackend:
    """将后端参数解析为具体的扩散后端实例。"""
    if backend is None or backend == "sam2":
        return Sam2VideoPropagationBackend(model_tier=model_tier)
    if backend == "optical_flow":
        return OpticalFlowPropagationBackend()
    if isinstance(backend, str):
        raise PipelineError(
            f"未知的全视角扩散后端名称：{backend}",
            code="INVALID_PROPAGATION_BACKEND",
            details=(f"仅支持 sam2、optical_flow 或自定义后端，收到：{backend}",),
        )
    return backend


def _validate_locked_center_mask_metadata(scene: SceneSpec, work_dir: Path) -> None:
    """仅核验已锁定中心掩码的存在性、文件完整性与尺寸，不把像素数组常驻内存。"""
    locked_path = work_dir / LOCKED_CENTERS_DIRNAME / f"{scene.scene_id}.png"
    if not locked_path.exists():
        reason = f"场景 {scene.scene_id} 缺少已锁定中心掩码：{locked_path}"
        raise PipelineError(
            reason,
            code="MISSING_LOCKED_CENTER_MASK",
            details=(reason,),
        )
    try:
        with Image.open(locked_path) as img:
            size = img.size
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError) as exc:
        reason = f"场景 {scene.scene_id} 已锁定中心掩码损坏无法读取：{locked_path}"
        raise PipelineError(
            reason,
            code="CORRUPT_LOCKED_CENTER_MASK",
            details=(f"{reason}（{exc}）",),
        ) from exc

    if size != (scene.width, scene.height):
        reason = (
            f"场景 {scene.scene_id} 已锁定中心掩码尺寸为 {size}，"
            f"原图应为 {(scene.width, scene.height)}"
        )
        raise PipelineError(
            reason,
            code="INVALID_LOCKED_CENTER_SIZE",
            details=(reason,),
        )


def _load_locked_center_mask(scene: SceneSpec, work_dir: Path) -> np.ndarray:
    """按需读取并校验单个场景的已锁定中心视角二值掩码。"""
    locked_path = work_dir / LOCKED_CENTERS_DIRNAME / f"{scene.scene_id}.png"
    if not locked_path.exists():
        reason = f"场景 {scene.scene_id} 缺少已锁定中心掩码：{locked_path}"
        raise PipelineError(
            reason,
            code="MISSING_LOCKED_CENTER_MASK",
            details=(reason,),
        )
    try:
        with Image.open(locked_path) as img:
            img.load()
            if img.size != (scene.width, scene.height):
                reason = (
                    f"场景 {scene.scene_id} 已锁定中心掩码尺寸为 {img.size}，"
                    f"原图应为 {(scene.width, scene.height)}"
                )
                raise PipelineError(
                    reason,
                    code="INVALID_LOCKED_CENTER_SIZE",
                    details=(reason,),
                )
            arr = np.asarray(img.convert("L"))
    except PipelineError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError) as exc:
        reason = f"场景 {scene.scene_id} 已锁定中心掩码损坏无法读取：{locked_path}"
        raise PipelineError(
            reason,
            code="CORRUPT_LOCKED_CENTER_MASK",
            details=(f"{reason}（{exc}）",),
        ) from exc
    return np.where(arr > 127, 255, 0).astype(np.uint8)


def propagate_batch_masks(
    manifest: BatchManifest,
    work_dir: Path,
    *,
    model_tier: ModelTier = ModelTier.LITE,
    backend: PropagationBackend | str | None = None,
) -> Path:
    """根据各场景已锁定中心视角掩码自动生成其余视角掩码，并锁死中心不被改坏。"""
    # 先一次性核验全部场景已锁定中心掩码元数据，避免跑一半中途缺件且不常驻全批像素。
    missing_errors: list[str] = []
    for scene in manifest.scenes:
        try:
            _validate_locked_center_mask_metadata(scene, work_dir)
        except PipelineError as exc:
            missing_errors.extend(exc.details or (str(exc),))

    if missing_errors:
        detail_lines = "\n".join(f"- {item}" for item in missing_errors)
        raise PipelineError(
            f"全批扩散前置检查失败，存在缺少或异常的已锁定中心掩码：\n{detail_lines}",
            code="MISSING_LOCKED_CENTER_MASK",
            details=tuple(missing_errors),
        )

    active_backend = _resolve_backend(backend, model_tier)
    raw_mask_dir = (work_dir / RAW_MASKS_DIRNAME).resolve()

    try:
        for scene in manifest.scenes:
            # 逐场景按需解码读取锁定中心图，避免大批量场景内存持续膨胀。
            locked_center = _load_locked_center_mask(scene, work_dir)
            try:
                # 传入副本，防止扩散后端原地修改已锁定中心掩码数组。
                propagated = active_backend.propagate_scene(scene, locked_center.copy())
            except PipelineError:
                raise
            except Exception as exc:
                reason = f"场景 {scene.scene_id} 全视角扩散失败：{exc}"
                raise PipelineError(
                    reason,
                    code="PROPAGATION_FAILED",
                    details=(reason,),
                ) from exc

            # 校验除正中心外的所有视角均已生成且尺寸一致，绝不静默漏张。
            missing_coords = [
                coord
                for coord in scene.views
                if coord != scene.center and coord not in propagated
            ]
            if missing_coords:
                missing_str = "、".join(f"({c.row}, {c.col})" for c in missing_coords)
                reason = f"场景 {scene.scene_id} 扩散结果遗漏视角：{missing_str}"
                raise PipelineError(
                    reason,
                    code="INCOMPLETE_PROPAGATION",
                    details=(reason,),
                )

            scene_out_dir = (raw_mask_dir / scene.scene_id).resolve()
            if scene_out_dir.parent != raw_mask_dir:
                reason = f"场景 {scene.scene_id} 扩散输出路径越界，已拦截写入"
                raise PipelineError(reason, code="INVALID_SCENE_ID", details=(reason,))
            if scene_out_dir.exists():
                shutil.rmtree(scene_out_dir)
            scene_out_dir.mkdir(parents=True, exist_ok=True)

            for coord, orig_path in sorted(
                scene.views.items(),
                key=lambda pair: (pair[0].row, pair[0].col),
            ):
                # 正中心视角强制直接落盘已锁定原件，彻底杜绝扩散改坏中心视角。
                if coord == scene.center:
                    mask_u8 = locked_center
                else:
                    raw_arr = np.asarray(propagated[coord])
                    if raw_arr.shape != (scene.height, scene.width):
                        reason = (
                            f"场景 {scene.scene_id} 视角 ({coord.row}, {coord.col}) "
                            f"扩散掩码尺寸 {raw_arr.shape} 与原图 "
                            f"({scene.height}, {scene.width}) 不符"
                        )
                        raise PipelineError(
                            reason,
                            code="PROPAGATION_SIZE_MISMATCH",
                            details=(reason,),
                        )
                    mask_u8 = np.where(raw_arr > 127, 255, 0).astype(np.uint8)

                out_path = scene_out_dir / f"{orig_path.stem}.png"
                Image.fromarray(mask_u8, mode="L").save(out_path)
    finally:
        unload_fn = getattr(active_backend, "unload", None)
        if callable(unload_fn):
            unload_fn()

    return raw_mask_dir
