"""业务步骤 2-3（center_annotator.py）考题：覆盖正常、切档与红线-05 至 红线-07。"""

import contextlib
import sys
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from lf_mask_annotator.center_annotator import (
    DepthSamCenterBackend,
    annotate_and_screen_centers,
)
from lf_mask_annotator.models import (
    BatchManifest,
    CenterReviewItem,
    ModelTier,
    PipelineError,
    SceneSpec,
    ViewCoord,
)


def _create_scene_spec(
    root_dir: Path,
    scene_id: str,
    *,
    rows: int = 3,
    cols: int = 3,
    width: int = 64,
    height: int = 64,
) -> SceneSpec:
    """生成极简合成光场场景及对应 SceneSpec（不依赖真实数据集）。"""
    scene_dir = root_dir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    views: dict[ViewCoord, Path] = {}
    for row in range(rows):
        for col in range(cols):
            img_path = scene_dir / f"{row:02d}_{col:02d}.png"
            image = Image.new(
                "RGB",
                (width, height),
                color=((row * 35) % 256, (col * 35) % 256, 120),
            )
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


def _make_clean_mask_and_depth(
    width: int,
    height: int,
    *,
    fg_depth: float = 0.90,
    bg_depth: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """构造单一连通、面积适中的清晰居中前景掩码及对应深度图。"""
    mask = np.zeros((height, width), dtype=np.uint8)
    y0, y1 = height // 4, (height * 3) // 4
    x0, x1 = width // 4, (width * 3) // 4
    mask[y0:y1, x0:x1] = 255

    depth = np.full((height, width), bg_depth, dtype=np.float32)
    depth[y0:y1, x0:x1] = fg_depth
    return mask, depth


def _make_fragmented_mask(width: int, height: int) -> np.ndarray:
    """构造总面积适中但严重碎裂的 36 个孤立 2×2 碎点掩码。"""
    mask = np.zeros((height, width), dtype=np.uint8)
    for row_idx in range(6):
        for col_idx in range(6):
            y = 4 + row_idx * 10
            x = 4 + col_idx * 10
            mask[y : y + 2, x : x + 2] = 255
    return mask


class _FakeCenterBackend:
    """可替换替身模型后端：不下载真实权重，按场景路径返回合成掩码与深度图。"""

    def __init__(
        self,
        outputs_by_scene: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        load_error: Exception | None = None,
        predict_errors_by_scene: dict[str, Exception] | None = None,
    ) -> None:
        self.outputs_by_scene = outputs_by_scene or {}
        self.load_error = load_error
        self.predict_errors_by_scene = predict_errors_by_scene or {}
        self.loaded_tiers: list[ModelTier] = []
        self.predicted_paths: list[Path] = []

    def load(self, model_tier: ModelTier) -> None:
        """记录被请求加载的模型规格，并在配置故障时抛出异常。"""
        self.loaded_tiers.append(model_tier)
        if self.load_error is not None:
            raise self.load_error

    def predict(self, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        """记录被推理的图像路径并返回对应的合成前景掩码与深度图。"""
        self.predicted_paths.append(image_path)
        scene_id = image_path.parent.name
        if scene_id in self.predict_errors_by_scene:
            raise self.predict_errors_by_scene[scene_id]
        return self.outputs_by_scene[scene_id]


def _assert_valid_binary_mask_file(
    mask_path: Path | None,
    expected_size: tuple[int, int],
) -> None:
    """断言保存的中心掩码文件存在、尺寸匹配且严格为单通道 {0, 255}。"""
    assert mask_path is not None
    assert mask_path.exists()
    with Image.open(mask_path) as img:
        assert img.mode == "L"
        assert img.size == expected_size
        values = set(np.unique(np.asarray(img)).tolist())
    assert values.issubset({0, 255})
    assert 255 in values and 0 in values


def test_high_confidence_batch_locks_center_masks_only(tmp_path: Path) -> None:
    """全批高置信度场景应仅推理正中心视角，并直接锁定保存严格黑白中心掩码。"""
    input_dir = tmp_path / "batch_in"
    work_dir = tmp_path / "work"
    scene_a = _create_scene_spec(
        input_dir, "scene_a", rows=3, cols=3, width=64, height=48
    )
    scene_b = _create_scene_spec(
        input_dir, "scene_b", rows=3, cols=3, width=48, height=48
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_a, scene_b))

    backend = _FakeCenterBackend(
        {
            "scene_a": _make_clean_mask_and_depth(64, 48),
            "scene_b": _make_clean_mask_and_depth(48, 48),
        }
    )

    items = annotate_and_screen_centers(
        manifest,
        ModelTier.LITE,
        work_dir,
        backend=backend,
    )

    assert len(items) == 2
    assert all(isinstance(item, CenterReviewItem) for item in items)
    # 严禁对非中心视角执行推理：推理路径必须与两个正中心视角完全一致。
    expected_centers = [
        scene_a.views[scene_a.center].resolve(),
        scene_b.views[scene_b.center].resolve(),
    ]
    assert [path.resolve() for path in backend.predicted_paths] == expected_centers

    by_id = {item.scene_id: item for item in items}
    for scene in (scene_a, scene_b):
        item = by_id[scene.scene_id]
        assert item.center == scene.center
        assert item.image_path.resolve() == scene.views[scene.center].resolve()
        assert item.low_confidence is False
        assert item.reason == ""
        _assert_valid_binary_mask_file(item.mask_path, (scene.width, scene.height))


def test_model_tier_switching_passes_selected_tier_to_backend(tmp_path: Path) -> None:
    """切换三档模型规格时，应把选定档位准确传给模型后端并正常完成预标注。"""
    input_dir = tmp_path / "single_in"
    scene = _create_scene_spec(
        input_dir, "scene_tier", rows=3, cols=3, width=48, height=48
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene,))

    for tier in (ModelTier.LITE, ModelTier.STANDARD, ModelTier.LARGE):
        backend = _FakeCenterBackend({"scene_tier": _make_clean_mask_and_depth(48, 48)})
        work_dir = tmp_path / f"work_{tier.value}"
        items = annotate_and_screen_centers(
            manifest,
            tier,
            work_dir,
            backend=backend,
        )
        assert backend.loaded_tiers == [tier]
        assert len(items) == 1
        assert items[0].low_confidence is False
        _assert_valid_binary_mask_file(items[0].mask_path, (48, 48))


def test_boundary_even_grid_and_mixed_confidence_batch(tmp_path: Path) -> None:
    """偶数阵列应按偏左上中心提取，同批高低置信度场景应互不干扰并准确分流。"""
    input_dir = tmp_path / "mixed_in"
    work_dir = tmp_path / "work"
    scene_even = _create_scene_spec(
        input_dir,
        "scene_even_high",
        rows=2,
        cols=4,
        width=64,
        height=64,
    )
    scene_low = _create_scene_spec(
        input_dir,
        "scene_odd_low",
        rows=3,
        cols=3,
        width=64,
        height=64,
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_even, scene_low))

    black_mask = np.zeros((64, 64), dtype=np.uint8)
    flat_depth = np.full((64, 64), 0.2, dtype=np.float32)
    backend = _FakeCenterBackend(
        {
            "scene_even_high": _make_clean_mask_and_depth(64, 64),
            "scene_odd_low": (black_mask, flat_depth),
        }
    )

    items = annotate_and_screen_centers(
        manifest,
        ModelTier.STANDARD,
        work_dir,
        backend=backend,
    )

    by_id = {item.scene_id: item for item in items}
    high_item = by_id["scene_even_high"]
    assert high_item.center == ViewCoord(row=0, col=1)
    assert high_item.image_path.name == "00_01.png"
    assert high_item.low_confidence is False
    _assert_valid_binary_mask_file(high_item.mask_path, (64, 64))

    low_item = by_id["scene_odd_low"]
    assert low_item.center == ViewCoord(row=1, col=1)
    assert low_item.low_confidence is True
    assert low_item.reason


def test_redline_05_blocks_model_load_oom_and_inference_errors(tmp_path: Path) -> None:
    """红线-05：模型加载失败、显存不足或推理报错必须立即拦停说明原因，绝不落空白图。"""
    input_dir = tmp_path / "redline05_in"
    scene_1 = _create_scene_spec(input_dir, "scene_ok", width=48, height=48)
    scene_2 = _create_scene_spec(input_dir, "scene_crash", width=48, height=48)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_1, scene_2))

    # 1. 模型加载失败
    work_load = tmp_path / "work_load_fail"
    backend_load_fail = _FakeCenterBackend(
        load_error=RuntimeError("权重文件损坏或无法加载")
    )
    with pytest.raises(PipelineError) as load_exc:
        annotate_and_screen_centers(
            manifest,
            ModelTier.LARGE,
            work_load,
            backend=backend_load_fail,
        )
    assert str(load_exc.value)
    assert not list(work_load.rglob("*.png"))

    # 2. 显存不足（CUDA out of memory）
    work_oom = tmp_path / "work_oom"
    backend_oom = _FakeCenterBackend(
        predict_errors_by_scene={
            "scene_ok": RuntimeError("CUDA out of memory while allocating tensor")
        }
    )
    with pytest.raises(PipelineError) as oom_exc:
        annotate_and_screen_centers(
            manifest,
            ModelTier.LARGE,
            work_oom,
            backend=backend_oom,
        )
    oom_text = f"{oom_exc.value}\n" + "\n".join(oom_exc.value.details)
    assert "显存" in oom_text or "out of memory" in oom_text.lower()
    assert not list(work_oom.rglob("*.png"))

    # 3. 批量中途推理报错：故障场景绝不可输出空白图冒充完成
    work_infer = tmp_path / "work_infer_err"
    backend_infer_err = _FakeCenterBackend(
        outputs_by_scene={"scene_ok": _make_clean_mask_and_depth(48, 48)},
        predict_errors_by_scene={"scene_crash": ValueError("模型前向推理张量异常")},
    )
    with pytest.raises(PipelineError) as infer_exc:
        annotate_and_screen_centers(
            manifest,
            ModelTier.LITE,
            work_infer,
            backend=backend_infer_err,
        )
    infer_text = f"{infer_exc.value}\n" + "\n".join(infer_exc.value.details)
    assert "scene_crash" in infer_text
    assert not any("scene_crash" in path.name for path in work_infer.rglob("*.png"))


def test_redline_06_routes_black_white_fragmented_and_blurry_depth_to_review(
    tmp_path: Path,
) -> None:
    """红线-06：全黑、近全白、碎裂或深度区分模糊必须强制转低置信度，对照组正常通过。"""
    input_dir = tmp_path / "redline06_in"
    work_dir = tmp_path / "work"

    scene_names = (
        "scene_all_black",
        "scene_nearly_white",
        "scene_fragmented",
        "scene_depth_blurry",
        "scene_good",
    )
    scenes = tuple(
        _create_scene_spec(input_dir, name, rows=3, cols=3, width=64, height=64)
        for name in scene_names
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=scenes)

    # 1. 全黑（未找到遮挡物）
    all_black_mask = np.zeros((64, 64), dtype=np.uint8)
    all_black_depth = np.full((64, 64), 0.2, dtype=np.float32)

    # 2. 几乎全白（卷入背景，仅留极小黑角约 1.5%）
    nearly_white_mask = np.full((64, 64), 255, dtype=np.uint8)
    nearly_white_mask[:8, :8] = 0
    nearly_white_depth = np.full((64, 64), 0.85, dtype=np.float32)
    nearly_white_depth[:8, :8] = 0.15

    # 3. 轮廓碎裂（36 个孤立小碎点，深度清晰但形态散乱）
    frag_mask = _make_fragmented_mask(64, 64)
    frag_depth = np.where(frag_mask > 0, 0.90, 0.15).astype(np.float32)

    # 4. 前后景深度区分模糊（形状完整但前景 0.50 与背景 0.49 几乎贴合）
    blurry_mask, blurry_depth = _make_clean_mask_and_depth(
        64,
        64,
        fg_depth=0.50,
        bg_depth=0.49,
    )

    # 5. 合格对照组
    good_mask, good_depth = _make_clean_mask_and_depth(64, 64)

    backend = _FakeCenterBackend(
        {
            "scene_all_black": (all_black_mask, all_black_depth),
            "scene_nearly_white": (nearly_white_mask, nearly_white_depth),
            "scene_fragmented": (frag_mask, frag_depth),
            "scene_depth_blurry": (blurry_mask, blurry_depth),
            "scene_good": (good_mask, good_depth),
        }
    )

    items = annotate_and_screen_centers(
        manifest,
        ModelTier.LITE,
        work_dir,
        backend=backend,
    )
    by_id = {item.scene_id: item for item in items}

    for bad_name in (
        "scene_all_black",
        "scene_nearly_white",
        "scene_fragmented",
        "scene_depth_blurry",
    ):
        bad_item = by_id[bad_name]
        assert bad_item.low_confidence is True
        assert bad_item.reason
        assert not (work_dir / "locked_centers" / f"{bad_name}.png").exists()

    good_item = by_id["scene_good"]
    assert good_item.low_confidence is False
    assert good_item.reason == ""
    _assert_valid_binary_mask_file(good_item.mask_path, (64, 64))


def test_redline_07_conservatively_routes_screening_failures_to_review(
    tmp_path: Path,
) -> None:
    """红线-07：自动初审本身异常或无法给出可靠判断时必须保守转人工，绝不默认放行。"""
    input_dir = tmp_path / "redline07_in"
    scene_nan = _create_scene_spec(input_dir, "scene_nan_depth", width=64, height=64)
    scene_crash = _create_scene_spec(
        input_dir,
        "scene_screener_crash",
        width=64,
        height=64,
    )
    scene_normal = _create_scene_spec(input_dir, "scene_normal", width=64, height=64)

    # 子场景 A：深度图含 NaN，内置初审无法可靠判断，必须保守判低置信度。
    nan_mask, _ = _make_clean_mask_and_depth(64, 64)
    nan_depth = np.full((64, 64), np.nan, dtype=np.float32)
    normal_mask, normal_depth = _make_clean_mask_and_depth(64, 64)

    manifest_a = BatchManifest(input_dir=input_dir, scenes=(scene_nan, scene_normal))
    backend_a = _FakeCenterBackend(
        {
            "scene_nan_depth": (nan_mask, nan_depth),
            "scene_normal": (normal_mask, normal_depth),
        }
    )
    work_a = tmp_path / "work_nan"
    items_a = annotate_and_screen_centers(
        manifest_a,
        ModelTier.LITE,
        work_a,
        backend=backend_a,
    )
    by_id_a = {item.scene_id: item for item in items_a}
    assert by_id_a["scene_nan_depth"].low_confidence is True
    assert by_id_a["scene_nan_depth"].reason
    assert not (work_a / "locked_centers" / "scene_nan_depth.png").exists()
    assert by_id_a["scene_normal"].low_confidence is False

    # 子场景 B：自动初审函数自身抛出内部异常，同样必须保守转人工，严禁放行。
    def _faulty_screener(
        scene_id: str,
        mask: np.ndarray,
        depth: np.ndarray,
    ) -> tuple[bool, str]:
        _ = (mask, depth)
        if scene_id == "scene_screener_crash":
            raise RuntimeError("自动初审指标计算除零异常")
        return False, ""

    manifest_b = BatchManifest(input_dir=input_dir, scenes=(scene_crash, scene_normal))
    backend_b = _FakeCenterBackend(
        {
            "scene_screener_crash": _make_clean_mask_and_depth(64, 64),
            "scene_normal": _make_clean_mask_and_depth(64, 64),
        }
    )
    work_b = tmp_path / "work_screener_err"
    items_b = annotate_and_screen_centers(
        manifest_b,
        ModelTier.LITE,
        work_b,
        backend=backend_b,
        screener=_faulty_screener,
    )
    by_id_b = {item.scene_id: item for item in items_b}
    assert by_id_b["scene_screener_crash"].low_confidence is True
    assert by_id_b["scene_screener_crash"].reason
    assert not (work_b / "locked_centers" / "scene_screener_crash.png").exists()
    assert by_id_b["scene_normal"].low_confidence is False


def test_regression_inverted_depth_routes_to_human_review(tmp_path: Path) -> None:
    """高-5 回归：前景相对深度低于背景（前后景反转）必须保守判低置信度转人工。"""
    input_dir = tmp_path / "invert_in"
    work_dir = tmp_path / "work"
    scene_inv = _create_scene_spec(input_dir, "scene_inverted", width=64, height=64)
    scene_ok = _create_scene_spec(input_dir, "scene_normal", width=64, height=64)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_inv, scene_ok))

    inv_mask, inv_depth = _make_clean_mask_and_depth(
        64,
        64,
        fg_depth=0.15,
        bg_depth=0.90,
    )
    backend = _FakeCenterBackend(
        {
            "scene_inverted": (inv_mask, inv_depth),
            "scene_normal": _make_clean_mask_and_depth(64, 64),
        }
    )

    items = annotate_and_screen_centers(
        manifest,
        ModelTier.LITE,
        work_dir,
        backend=backend,
    )
    by_id = {item.scene_id: item for item in items}
    assert by_id["scene_inverted"].low_confidence is True
    assert "反转" in by_id["scene_inverted"].reason
    assert not (work_dir / "locked_centers" / "scene_inverted.png").exists()
    assert by_id["scene_normal"].low_confidence is False


def test_regression_depth_sam_dtype_non_finite_guard_and_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """中-4/低-1 回归：加载使用 dtype 参数、非有限深度提前拦截且结束后卸载释放显存。"""
    load_kwargs_log: list[dict[str, object]] = []
    empty_cache_calls: list[int] = []
    sam_processor_calls: list[int] = []

    class _FakeDepthTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def unsqueeze(self, dim: int) -> "_FakeDepthTensor":
            _ = dim
            return self

        def float(self) -> "_FakeDepthTensor":
            return self

        def squeeze(self, dim: int) -> "_FakeDepthTensor":
            _ = dim
            return self

        def detach(self) -> "_FakeDepthTensor":
            return self

        def cpu(self) -> "_FakeDepthTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def __getitem__(self, idx: int) -> "_FakeDepthTensor":
            _ = idx
            return self

    class _FakeModel:
        def to(self, device: str) -> "_FakeModel":
            _ = device
            return self

        def eval(self) -> "_FakeModel":
            return self

        def __call__(self, **kwargs: object) -> SimpleNamespace:
            _ = kwargs
            bad_depth = np.full((16, 20), np.nan, dtype=np.float32)
            bad_depth[0, 0] = np.inf
            return SimpleNamespace(predicted_depth=_FakeDepthTensor(bad_depth))

    class _FakeLoader:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: object) -> _FakeModel:
            load_kwargs_log.append({"model_id": model_id, **kwargs})
            return _FakeModel()

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str) -> "_FakeProcessor":
            _ = model_id
            return cls()

        def __call__(self, **kwargs: object) -> dict[str, object]:
            _ = kwargs
            return {"pixel_values": np.zeros((1, 3, 16, 20), dtype=np.float32)}

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: empty_cache_calls.append(1),
    )
    fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_torch.autocast = (  # type: ignore[attr-defined]
        lambda device_type, dtype: contextlib.nullcontext()
    )
    fake_torch.nn = SimpleNamespace(  # type: ignore[attr-defined]
        functional=SimpleNamespace(
            interpolate=lambda tensor, **kwargs: tensor,
        )
    )

    class _FakeSamProcessor(_FakeProcessor):
        def __call__(self, **kwargs: object) -> dict[str, object]:
            _ = kwargs
            sam_processor_calls.append(1)
            return {}

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoImageProcessor = _FakeProcessor  # type: ignore[attr-defined]
    fake_transformers.AutoModelForDepthEstimation = _FakeLoader  # type: ignore[attr-defined]
    fake_transformers.Sam2Model = _FakeLoader  # type: ignore[attr-defined]
    fake_transformers.Sam2Processor = _FakeSamProcessor  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    scene = _create_scene_spec(
        tmp_path / "in",
        "scene_nan_real",
        rows=2,
        cols=2,
        width=20,
        height=16,
    )
    manifest = BatchManifest(input_dir=tmp_path / "in", scenes=(scene,))
    work_dir = tmp_path / "work"
    backend = DepthSamCenterBackend(device="cuda")

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        items = annotate_and_screen_centers(
            manifest,
            ModelTier.LITE,
            work_dir,
            backend=backend,
        )

    assert len(load_kwargs_log) == 2
    assert all("dtype" in entry for entry in load_kwargs_log)
    assert all("torch_dtype" not in entry for entry in load_kwargs_log)
    assert sam_processor_calls == []
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught_warnings)
    assert items[0].low_confidence is True
    assert backend._depth_model is None
    assert backend._sam_model is None
    assert len(empty_cache_calls) == 1


def test_regression_lightfield_disparity_locks_foreground_over_floor_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """7-3A 回归：底边地砖单目更近而前景视差更大时，须由光场视差锁定真前景。"""
    width, height = 96, 96
    fg_x0, fg_y0, fg_x1, fg_y1 = 36, 18, 60, 42
    floor_y0 = 64

    # 构造 3×3 合成光场：墙面与底边地砖保持静止，真前景按转置轴每步平移 3 像素。
    scene_dir = tmp_path / "in" / "scene_floor_trap"
    scene_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    bg_canvas = rng.integers(20, 65, size=(height, width, 3), dtype=np.uint8)
    bg_canvas[floor_y0:, :, :] = rng.integers(
        80, 125, size=(height - floor_y0, width, 3), dtype=np.uint8
    )
    fg_patch = rng.integers(195, 250, size=(fg_y1 - fg_y0, fg_x1 - fg_x0, 3)).astype(
        np.uint8
    )

    views: dict[ViewCoord, Path] = {}
    for row in range(3):
        for col in range(3):
            # 刻意将行号映射到水平位移、列号映射到垂直位移，检验不写死轴向方向。
            dx = (row - 1) * 3
            dy = (col - 1) * 3
            frame = bg_canvas.copy()
            frame[fg_y0 + dy : fg_y1 + dy, fg_x0 + dx : fg_x1 + dx] = fg_patch
            img_path = scene_dir / f"{row:02d}_{col:02d}.png"
            Image.fromarray(frame, mode="RGB").save(img_path)
            views[ViewCoord(row=row, col=col)] = img_path

    multi_scene = SceneSpec(
        scene_id="scene_floor_trap",
        source_dir=scene_dir,
        rows=3,
        cols=3,
        center=ViewCoord(row=1, col=1),
        width=width,
        height=height,
        color_mode="RGB",
        views=views,
    )

    # 同时构造 1×1 单视角场景，验证缺少相邻视角时自动回退单目深度模型。
    single_dir = tmp_path / "in" / "scene_single_fallback"
    single_dir.mkdir(parents=True, exist_ok=True)
    single_img = single_dir / "00_00.png"
    Image.fromarray(bg_canvas, mode="RGB").save(single_img)
    single_scene = SceneSpec(
        scene_id="scene_single_fallback",
        source_dir=single_dir,
        rows=1,
        cols=1,
        center=ViewCoord(row=0, col=0),
        width=width,
        height=height,
        color_mode="RGB",
        views={ViewCoord(row=0, col=0): single_img},
    )

    depth_forward_calls: list[int] = []
    recorded_boxes: list[list[float]] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def unsqueeze(self, dim: int) -> "_FakeTensor":
            _ = dim
            return self

        def float(self) -> "_FakeTensor":
            return self

        def squeeze(self, dim: int) -> "_FakeTensor":
            _ = dim
            return self

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        @property
        def ndim(self) -> int:
            return self.arr.ndim

        def __getitem__(self, idx: object) -> "_FakeTensor":
            return _FakeTensor(self.arr[idx])  # type: ignore[index]

    class _FakeFloorBiasedDepthModel:
        """模拟单目深度误判：底边整片地砖深度偏高，真正前景所在区域深度偏低。"""

        @classmethod
        def from_pretrained(
            cls,
            model_id: str,
            **kwargs: object,
        ) -> "_FakeFloorBiasedDepthModel":
            _ = (model_id, kwargs)
            return cls()

        def to(self, device: str) -> "_FakeFloorBiasedDepthModel":
            _ = device
            return self

        def eval(self) -> "_FakeFloorBiasedDepthModel":
            return self

        def __call__(self, **kwargs: object) -> SimpleNamespace:
            _ = kwargs
            depth_forward_calls.append(1)
            biased = np.full((1, height, width), 0.15, dtype=np.float32)
            biased[0, floor_y0:, :] = 0.95
            return SimpleNamespace(predicted_depth=_FakeTensor(biased))

    class _FakeDepthProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str) -> "_FakeDepthProcessor":
            _ = model_id
            return cls()

        def __call__(self, **kwargs: object) -> dict[str, object]:
            _ = kwargs
            return {"pixel_values": np.zeros((1, 3, height, width), dtype=np.float32)}

    class _FakeBoxDrivenSamModel:
        """按接收到的候选框生成预测掩码，真实反映提示框定位是否正确。"""

        @classmethod
        def from_pretrained(
            cls,
            model_id: str,
            **kwargs: object,
        ) -> "_FakeBoxDrivenSamModel":
            _ = (model_id, kwargs)
            return cls()

        def to(self, device: str) -> "_FakeBoxDrivenSamModel":
            _ = device
            return self

        def eval(self) -> "_FakeBoxDrivenSamModel":
            return self

        def __call__(self, **kwargs: object) -> SimpleNamespace:
            box = kwargs["input_boxes"][0][0]  # type: ignore[index]
            recorded_boxes.append([float(v) for v in box])
            x0, y0, x1, y1 = (int(round(float(v))) for v in box)
            logits = np.full((1, 1, height, width), -2.0, dtype=np.float32)
            logits[
                0, 0, max(0, y0) : min(height, y1 + 1), max(0, x0) : min(width, x1 + 1)
            ] = 2.0
            return SimpleNamespace(
                pred_masks=_FakeTensor(logits),
                iou_scores=_FakeTensor(np.array([0.95], dtype=np.float32)),
            )

    class _FakeSamProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str) -> "_FakeSamProcessor":
            _ = model_id
            return cls()

        def __call__(self, **kwargs: object) -> dict[str, object]:
            return {
                "pixel_values": np.zeros((1, 3, height, width), dtype=np.float32),
                "input_points": kwargs["input_points"],
                "input_labels": kwargs["input_labels"],
                "input_boxes": kwargs["input_boxes"],
                "original_sizes": [[height, width]],
            }

        def post_process_masks(
            self,
            pred_masks: _FakeTensor,
            original_sizes: list[list[int]],
        ) -> list[_FakeTensor]:
            _ = original_sizes
            return [pred_masks]

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_torch.autocast = (  # type: ignore[attr-defined]
        lambda device_type, dtype: contextlib.nullcontext()
    )
    fake_torch.nn = SimpleNamespace(  # type: ignore[attr-defined]
        functional=SimpleNamespace(
            interpolate=lambda tensor, **kwargs: tensor,
        )
    )

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoImageProcessor = _FakeDepthProcessor  # type: ignore[attr-defined]
    fake_transformers.AutoModelForDepthEstimation = _FakeFloorBiasedDepthModel  # type: ignore[attr-defined]
    fake_transformers.Sam2Model = _FakeBoxDrivenSamModel  # type: ignore[attr-defined]
    fake_transformers.Sam2Processor = _FakeSamProcessor  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    manifest = BatchManifest(
        input_dir=tmp_path / "in",
        scenes=(multi_scene, single_scene),
    )
    work_dir = tmp_path / "work"
    items = annotate_and_screen_centers(
        manifest,
        ModelTier.LITE,
        work_dir,
        backend=DepthSamCenterBackend(device="cpu"),
    )
    by_id = {item.scene_id: item for item in items}

    # 多视角场景须绕开单目地砖误判，靠光场视差准确锁定真前景并通过初审。
    multi_item = by_id["scene_floor_trap"]
    assert multi_item.low_confidence is False
    assert multi_item.mask_path is not None and multi_item.mask_path.exists()
    with Image.open(multi_item.mask_path) as mask_img:
        pred_fg = np.asarray(mask_img) == 255

    gt_fg = np.zeros((height, width), dtype=bool)
    gt_fg[fg_y0:fg_y1, fg_x0:fg_x1] = True
    floor_region = np.zeros((height, width), dtype=bool)
    floor_region[floor_y0:, :] = True

    iou_fg = float(np.logical_and(pred_fg, gt_fg).sum()) / float(
        np.logical_or(pred_fg, gt_fg).sum()
    )
    floor_overlap = float(np.logical_and(pred_fg, floor_region).sum()) / float(
        max(1, pred_fg.sum())
    )
    assert iou_fg >= 0.70
    assert floor_overlap < 0.05

    # 仅 1×1 单视角场景回退调用了 1 次单目深度前向推理，多视角场景未依赖单目深度。
    assert len(depth_forward_calls) == 1
    assert len(recorded_boxes) == 2
    assert recorded_boxes[0][3] < floor_y0
    assert recorded_boxes[1][1] >= floor_y0 - 2
