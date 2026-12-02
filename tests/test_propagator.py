"""业务步骤 6（propagator.py）考题：覆盖人工衔接扩散、任意矩形与中心防改坏。"""

import contextlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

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
from lf_mask_annotator.propagator import (
    Sam2VideoPropagationBackend,
    propagate_batch_masks,
)
from lf_mask_annotator.review_handoff import (
    export_review_queue,
    validate_and_merge_reviews,
)


def _create_scene_spec(
    root_dir: Path,
    scene_id: str,
    *,
    rows: int = 3,
    cols: int = 3,
    width: int = 48,
    height: int = 36,
    row_start: int = 0,
    col_start: int = 0,
    name_template: str = "{row:02d}_{col:02d}.png",
) -> SceneSpec:
    """生成极简合成矩形子孔径图像场景与对应 SceneSpec。"""
    scene_dir = root_dir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    views: dict[ViewCoord, Path] = {}
    for r_off in range(rows):
        for c_off in range(cols):
            img_name = name_template.format(
                row=row_start + r_off,
                col=col_start + c_off,
            )
            img_path = scene_dir / img_name
            img = Image.new(
                "RGB",
                (width, height),
                color=((r_off * 30) % 256, (c_off * 30) % 256, 120),
            )
            img.save(img_path)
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


def _save_binary_mask(
    mask_path: Path,
    *,
    width: int,
    height: int,
    box: tuple[int, int, int, int],
) -> np.ndarray:
    """保存单通道 {0, 255} 矩形合成掩码并返回数组。"""
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 255
    Image.fromarray(arr, mode="L").save(mask_path)
    return arr


def _shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """将二值掩码做轻量平移，模拟光场相邻视角的连续视差移动。"""
    h, w = mask.shape
    shifted = np.zeros_like(mask)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    if dst_y1 > dst_y0 and dst_x1 > dst_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return shifted


class _FakeShiftPropagationBackend:
    """可替换扩散替身后端：按视角与中心的网格偏移做确定性平滑平移。"""

    def __init__(
        self,
        *,
        corrupt_center_output: bool = False,
        mutate_input_in_place: bool = False,
        omit_coord: ViewCoord | None = None,
    ) -> None:
        self.corrupt_center_output = corrupt_center_output
        self.mutate_input_in_place = mutate_input_in_place
        self.omit_coord = omit_coord
        self.called_scene_ids: list[str] = []

    def propagate_scene(
        self,
        scene: SceneSpec,
        center_mask: np.ndarray,
    ) -> dict[ViewCoord, np.ndarray]:
        """按相对中心偏移生成各视角合成掩码，可选注入异常行为验证保护逻辑。"""
        self.called_scene_ids.append(scene.scene_id)
        base = center_mask.copy()
        if self.mutate_input_in_place:
            center_mask[:, :] = 0

        outputs: dict[ViewCoord, np.ndarray] = {}
        for coord in scene.views:
            if self.omit_coord is not None and coord == self.omit_coord:
                continue
            if coord == scene.center and self.corrupt_center_output:
                outputs[coord] = np.full_like(base, 255)
                continue
            dx = coord.col - scene.center.col
            dy = coord.row - scene.center.row
            outputs[coord] = _shift_mask(base, dx=dx, dy=dy)
        return outputs


def _assert_scene_propagated_masks(
    raw_mask_dir: Path,
    scene: SceneSpec,
    expected_center_arr: np.ndarray,
) -> None:
    """验证单场景所有视角掩码张数、宽高、原名对应及中心视角零改坏。"""
    scene_out_dir = raw_mask_dir / scene.scene_id
    assert scene_out_dir.is_dir()

    actual_names = sorted(path.name for path in scene_out_dir.glob("*.png"))
    expected_names = sorted(f"{path.stem}.png" for path in scene.views.values())
    assert actual_names == expected_names
    assert len(actual_names) == scene.rows * scene.cols

    for coord, orig_path in scene.views.items():
        mask_path = scene_out_dir / f"{orig_path.stem}.png"
        assert mask_path.exists()
        with Image.open(mask_path) as img:
            assert img.mode == "L"
            assert img.size == (scene.width, scene.height)
            arr = np.asarray(img)
        assert set(np.unique(arr).tolist()).issubset({0, 255})
        if coord == scene.center:
            assert np.array_equal(arr, expected_center_arr)


def test_ac17_human_review_handoff_and_full_view_propagation(tmp_path: Path) -> None:
    """AC-17：低置信度整批单次暂停、人工微调回传汇合后完成全视角扩散。"""
    input_dir = tmp_path / "batch_in"
    work_dir = tmp_path / "work"

    scene_auto = _create_scene_spec(
        input_dir, "scene_auto", rows=3, cols=3, width=48, height=36
    )
    scene_low = _create_scene_spec(
        input_dir, "scene_low", rows=2, cols=4, width=64, height=48
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_auto, scene_low))

    auto_center_arr = _save_binary_mask(
        work_dir / "locked_centers" / "scene_auto.png",
        width=48,
        height=36,
        box=(12, 8, 32, 26),
    )
    _save_binary_mask(
        work_dir / "draft_centers" / "scene_low.png",
        width=64,
        height=48,
        box=(4, 4, 16, 16),
    )

    review_items = [
        CenterReviewItem(
            scene_id="scene_auto",
            center=scene_auto.center,
            image_path=scene_auto.views[scene_auto.center],
            mask_path=work_dir / "locked_centers" / "scene_auto.png",
            low_confidence=False,
        ),
        CenterReviewItem(
            scene_id="scene_low",
            center=scene_low.center,
            image_path=scene_low.views[scene_low.center],
            mask_path=work_dir / "draft_centers" / "scene_low.png",
            low_confidence=True,
            reason="深度区分模糊",
        ),
    ]

    # 步骤 4：整批唯一暂停，仅打包低置信度正中心视角。
    review_dir = export_review_queue(review_items, work_dir, manifest=manifest)
    assert sorted(p.name for p in review_dir.glob("*.png")) == ["scene_low.png"]

    # 模拟人工在 X-AnyLabeling 中将遮挡物修到 [28, 16, 48, 34] 并保存。
    edited_payload = {
        "version": "2.4.0",
        "flags": {},
        "shapes": [
            {
                "label": "occluder",
                "points": [[28.0, 16.0], [48.0, 16.0], [48.0, 34.0], [28.0, 34.0]],
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
            }
        ],
        "imagePath": "scene_low.png",
        "imageData": None,
        "imageHeight": 48,
        "imageWidth": 64,
    }
    (review_dir / "scene_low.json").write_text(
        json.dumps(edited_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 步骤 5：校验人工回传并汇合全批已锁定中心视角。
    merged_manifest = validate_and_merge_reviews(work_dir)
    with Image.open(work_dir / "locked_centers" / "scene_low.png") as edited_img:
        human_center_arr = np.asarray(edited_img)

    # 步骤 6：使用替身后端完成全批全视角扩散。
    backend = _FakeShiftPropagationBackend()
    raw_mask_dir = propagate_batch_masks(merged_manifest, work_dir, backend=backend)

    assert raw_mask_dir.is_dir()
    assert backend.called_scene_ids == ["scene_auto", "scene_low"]
    _assert_scene_propagated_masks(raw_mask_dir, scene_auto, auto_center_arr)
    _assert_scene_propagated_masks(raw_mask_dir, scene_low, human_center_arr)

    # 确认扩散结果使用的是人工修正后的新区域，而非过期旧草稿。
    neighbor_name = f"{scene_low.views[ViewCoord(row=0, col=2)].stem}.png"
    with Image.open(raw_mask_dir / "scene_low" / neighbor_name) as nbr_img:
        nbr_arr = np.asarray(nbr_img)
    assert nbr_arr[24, 38] == 255
    assert nbr_arr[8, 8] == 0


def test_arbitrary_rectangular_grids_and_original_filenames(tmp_path: Path) -> None:
    """任意矩形阵列与非零带前缀/JPG 命名扩散后应张数、宽高、原名一一对应。"""
    input_dir = tmp_path / "rect_in"
    work_dir = tmp_path / "work"

    scene_rect = _create_scene_spec(
        input_dir,
        "scene_3x5_prefixed",
        rows=3,
        cols=5,
        width=40,
        height=28,
        row_start=1,
        col_start=1,
        name_template="view_r{row:02d}_c{col:02d}.png",
    )
    scene_row = _create_scene_spec(
        input_dir,
        "scene_1x4_jpg",
        rows=1,
        cols=4,
        width=32,
        height=24,
        name_template="{row:02d}_{col:02d}.jpg",
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene_rect, scene_row))

    center_rect = _save_binary_mask(
        work_dir / "locked_centers" / "scene_3x5_prefixed.png",
        width=40,
        height=28,
        box=(12, 8, 28, 20),
    )
    center_row = _save_binary_mask(
        work_dir / "locked_centers" / "scene_1x4_jpg.png",
        width=32,
        height=24,
        box=(10, 6, 22, 18),
    )

    backend = _FakeShiftPropagationBackend()
    raw_mask_dir = propagate_batch_masks(manifest, work_dir, backend=backend)

    _assert_scene_propagated_masks(raw_mask_dir, scene_rect, center_rect)
    _assert_scene_propagated_masks(raw_mask_dir, scene_row, center_row)


def test_locked_center_view_is_never_altered_by_propagation(tmp_path: Path) -> None:
    """即使扩散后端试图篡改输入或中心输出，已锁定中心视角必须原样保持像素一致。"""
    input_dir = tmp_path / "center_lock_in"
    work_dir = tmp_path / "work"
    scene = _create_scene_spec(input_dir, "scene_locked", rows=3, cols=3)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene,))

    locked_path = work_dir / "locked_centers" / "scene_locked.png"
    original_center = _save_binary_mask(
        locked_path,
        width=48,
        height=36,
        box=(14, 10, 34, 26),
    )

    adversarial_backend = _FakeShiftPropagationBackend(
        corrupt_center_output=True,
        mutate_input_in_place=True,
    )
    raw_mask_dir = propagate_batch_masks(
        manifest,
        work_dir,
        backend=adversarial_backend,
    )

    # 1. 工作目录下原锁定中心掩码文件未被篡改。
    with Image.open(locked_path) as locked_after:
        assert np.array_equal(np.asarray(locked_after), original_center)

    # 2. 扩散输出目录中的正中心视角必须与原锁定中心掩码逐像素一致。
    center_out_name = f"{scene.views[scene.center].stem}.png"
    with Image.open(raw_mask_dir / "scene_locked" / center_out_name) as out_center:
        assert np.array_equal(np.asarray(out_center), original_center)


def test_missing_locked_center_or_incomplete_backend_output_raises(
    tmp_path: Path,
) -> None:
    """缺少已锁定中心掩码或扩散后端漏出视角时必须拦停，绝不静默跳过。"""
    input_dir = tmp_path / "err_in"
    scene = _create_scene_spec(input_dir, "scene_err", rows=3, cols=3)
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene,))

    # 1. 缺少已锁定中心掩码
    work_missing_center = tmp_path / "work_missing_center"
    with pytest.raises(PipelineError) as exc_missing:
        propagate_batch_masks(
            manifest,
            work_missing_center,
            backend=_FakeShiftPropagationBackend(),
        )
    assert "scene_err" in (
        f"{exc_missing.value}\n" + "\n".join(exc_missing.value.details)
    )

    # 2. 扩散后端漏生成非中心视角 (0, 2)
    work_incomplete = tmp_path / "work_incomplete"
    _save_binary_mask(
        work_incomplete / "locked_centers" / "scene_err.png",
        width=48,
        height=36,
        box=(14, 10, 34, 26),
    )
    incomplete_backend = _FakeShiftPropagationBackend(
        omit_coord=ViewCoord(row=0, col=2)
    )
    with pytest.raises(PipelineError) as exc_incomplete:
        propagate_batch_masks(
            manifest,
            work_incomplete,
            backend=incomplete_backend,
        )
    assert "scene_err" in (
        f"{exc_incomplete.value}\n" + "\n".join(exc_incomplete.value.details)
    )


def test_default_and_fallback_propagation_backends_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """轻量冒烟：默认追踪后端缺依赖时应红线拦停，光流备选后端应满足平移方向与面积守恒。"""
    input_dir = tmp_path / "smoke_in"
    scene_dir = input_dir / "scene_shift"
    scene_dir.mkdir(parents=True, exist_ok=True)
    width, height = 48, 48
    views: dict[ViewCoord, Path] = {}

    # 构造带纹理背景与平滑移动亮块前景的极简 3×3 光场，便于光流准确追踪。
    rng = np.random.default_rng(42)
    bg_texture = rng.integers(15, 45, size=(height, width, 3), dtype=np.uint8)
    for row in range(3):
        for col in range(3):
            dx = (col - 1) * 2
            dy = (row - 1) * 2
            frame = bg_texture.copy()
            x0, y0 = 16 + dx, 16 + dy
            frame[y0 : y0 + 16, x0 : x0 + 16] = (230, 230, 230)
            img_path = scene_dir / f"{row:02d}_{col:02d}.png"
            Image.fromarray(frame, mode="RGB").save(img_path)
            views[ViewCoord(row=row, col=col)] = img_path

    scene = SceneSpec(
        scene_id="scene_shift",
        source_dir=scene_dir,
        rows=3,
        cols=3,
        center=ViewCoord(row=1, col=1),
        width=width,
        height=height,
        color_mode="RGB",
        views=views,
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene,))

    # 1. 使用环境隔离模拟缺深度学习依赖：即使宿主机装了模型包也绝不联网，必抛红线异常。
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    work_default = tmp_path / "work_default"
    _save_binary_mask(
        work_default / "locked_centers" / "scene_shift.png",
        width=width,
        height=height,
        box=(16, 16, 32, 32),
    )
    with pytest.raises(PipelineError) as exc_default:
        propagate_batch_masks(manifest, work_default)
    assert str(exc_default.value)
    assert not list((work_default / "raw_masks").glob("**/*.png"))

    # 2. 内置光流备选后端应产出全 9 张严格黑白掩码，且满足平移方向与面积守恒。
    work_flow = tmp_path / "work_flow"
    center_arr = _save_binary_mask(
        work_flow / "locked_centers" / "scene_shift.png",
        width=width,
        height=height,
        box=(16, 16, 32, 32),
    )
    raw_mask_dir = propagate_batch_masks(
        manifest,
        work_flow,
        backend="optical_flow",
    )
    _assert_scene_propagated_masks(raw_mask_dir, scene, center_arr)
    center_area = int(np.count_nonzero(center_arr == 255))
    center_ys, center_xs = np.nonzero(center_arr == 255)
    center_cx, center_cy = float(center_xs.mean()), float(center_ys.mean())

    centroids: dict[ViewCoord, tuple[float, float]] = {}
    for coord, orig_path in scene.views.items():
        if coord == scene.center:
            continue
        with Image.open(raw_mask_dir / "scene_shift" / f"{orig_path.stem}.png") as img:
            arr = np.asarray(img)
        fg_area = int(np.count_nonzero(arr == 255))
        assert fg_area > 0
        assert 0.6 * center_area <= fg_area <= 1.4 * center_area
        ys, xs = np.nonzero(arr == 255)
        centroids[coord] = (float(xs.mean()), float(ys.mean()))

    assert centroids[ViewCoord(1, 2)][0] > center_cx
    assert centroids[ViewCoord(1, 0)][0] < center_cx
    assert centroids[ViewCoord(2, 1)][1] > center_cy
    assert centroids[ViewCoord(0, 1)][1] < center_cy


def test_sam2_fake_session_init_prompt_shapes_and_empty_column_fallback(
    tmp_path: Path,
) -> None:
    """假会话冒烟：核验第 0 帧前向初始化、提示嵌套维度与全黑列平稳输出不崩整批。"""
    input_dir = tmp_path / "sam2_smoke_in"
    work_dir = tmp_path / "work"
    scene = _create_scene_spec(
        input_dir, "scene_sam2", rows=3, cols=3, width=40, height=32
    )
    manifest = BatchManifest(input_dir=input_dir, scenes=(scene,))
    center_arr = _save_binary_mask(
        work_dir / "locked_centers" / "scene_sam2.png",
        width=40,
        height=32,
        box=(10, 8, 30, 24),
    )

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)

        def detach(self) -> "_FakeTensor":
            return self

        def float(self) -> "_FakeTensor":
            return _FakeTensor(self.arr.astype(np.float32))

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def __getitem__(self, idx: object) -> "_FakeTensor":
            return _FakeTensor(self.arr[idx])  # type: ignore[index]

    class _FakeTorch:
        float16 = "float16"
        float32 = "float32"

        @staticmethod
        def from_numpy(arr: np.ndarray) -> _FakeTensor:
            return _FakeTensor(arr)

        @staticmethod
        def inference_mode() -> contextlib.AbstractContextManager[None]:
            return contextlib.nullcontext()

        @staticmethod
        def autocast(
            device_type: str,
            dtype: str,
        ) -> contextlib.AbstractContextManager[None]:
            _ = (device_type, dtype)
            return contextlib.nullcontext()

    # 1. 验证点/框提示路径：无多余中括号、先跑第 0 帧前向初始化、右侧丢靶列不崩整批。
    recorded_prompts: list[dict[str, object]] = []
    session_events: list[tuple[str, int]] = []
    sweep_counter = 0

    class _PointPromptProcessor:
        def init_video_session(
            self,
            video: list[Image.Image],
            inference_device: str,
            dtype: str | None = None,
        ) -> dict[str, object]:
            nonlocal sweep_counter
            sweep_counter += 1
            _ = (inference_device, dtype)
            return {"id": sweep_counter, "len": len(video), "initialized": False}

        def add_inputs_to_inference_session(
            self,
            inference_session: dict[str, object],
            frame_idx: int,
            obj_ids: list[int],
            input_points: list[object],
            input_labels: list[object],
            input_boxes: list[object],
            original_size: tuple[int, int],
        ) -> None:
            _ = inference_session
            recorded_prompts.append(
                {
                    "frame_idx": frame_idx,
                    "obj_ids": obj_ids,
                    "points": input_points,
                    "labels": input_labels,
                    "boxes": input_boxes,
                    "original_size": original_size,
                }
            )

        def post_process_masks(
            self,
            pred_masks: list[_FakeTensor],
            original_sizes: list[list[int]],
            binarize: bool = False,
        ) -> list[_FakeTensor]:
            _ = binarize
            h, w = original_sizes[0]
            flag = float(pred_masks[0].numpy().flat[0])
            out = np.full((1, 1, h, w), -2.0, dtype=np.float32)
            if flag > 0.0:
                out[0, 0, 8:24, 10:30] = 2.0
            return [_FakeTensor(out)]

    class _FakeVideoModel:
        def __call__(
            self,
            *,
            inference_session: dict[str, object],
            frame_idx: int,
        ) -> SimpleNamespace:
            assert frame_idx == 0
            inference_session["initialized"] = True
            session_events.append(("init", int(inference_session["id"])))  # type: ignore[arg-type]
            return SimpleNamespace(pred_masks=_FakeTensor(np.ones((1, 1, 4, 4))))

        def propagate_in_video_iterator(
            self,
            inference_session: dict[str, object],
        ) -> list[SimpleNamespace]:
            # 必须先完成第 0 帧前向初始化才能开始逐帧扩散。
            assert inference_session["initialized"] is True
            sid = int(inference_session["id"])  # type: ignore[arg-type]
            session_events.append(("propagate", sid))
            # 第 1 条轨迹为中心行向右 (1, 1) -> (1, 2)，模拟边缘列 (1, 2) 丢靶全黑。
            val = -1.0 if sid == 1 else 1.0
            return [
                SimpleNamespace(
                    frame_idx=idx,
                    pred_masks=_FakeTensor(np.full((1, 1, 4, 4), val)),
                )
                for idx in range(int(inference_session["len"]))  # type: ignore[arg-type]
            ]

    point_backend = Sam2VideoPropagationBackend(device="cuda")
    point_backend._torch = _FakeTorch
    point_backend._device = "cuda"
    point_backend._dtype = _FakeTorch.float16
    point_backend._processor = _PointPromptProcessor()
    point_backend._model = _FakeVideoModel()

    raw_dir = propagate_batch_masks(manifest, work_dir, backend=point_backend)
    _assert_scene_propagated_masks(raw_dir, scene, center_arr)

    # 验证每个非空轨迹都严格先执行了第 0 帧初始化，再逐帧扩散（共 6 条，列 2 跳过）。
    assert len(recorded_prompts) == 6
    assert [ev[0] for ev in session_events] == ["init", "propagate"] * 6

    # 验证提示点 4D [1, 1, N, 2]、标签 3D [1, 1, N]、外接框 3D [1, 1, 4] 无多余嵌套。
    first_prompt = recorded_prompts[0]
    pts_arr = np.asarray(first_prompt["points"], dtype=np.float32)
    lbl_arr = np.asarray(first_prompt["labels"], dtype=np.int64)
    box_arr = np.asarray(first_prompt["boxes"], dtype=np.float32)
    assert pts_arr.ndim == 4 and pts_arr.shape[:2] == (1, 1) and pts_arr.shape[3] == 2
    assert lbl_arr.ndim == 3 and lbl_arr.shape == (1, 1, pts_arr.shape[2])
    assert box_arr.ndim == 3 and box_arr.shape == (1, 1, 4)

    # 验证列 2 因锚点全黑平稳产出全黑掩码不崩整批，其余列仍有正常前景。
    for row in range(3):
        with Image.open(raw_dir / "scene_sam2" / f"{row:02d}_02.png") as black_img:
            assert int(np.count_nonzero(np.asarray(black_img))) == 0
    with Image.open(raw_dir / "scene_sam2" / "00_00.png") as ok_img:
        assert int(np.count_nonzero(np.asarray(ok_img) == 255)) > 0

    # 2. 验证掩码提示路径：单对象 2D 掩码维度合规且同样执行第 0 帧前向初始化。
    mask_prompt_shapes: list[tuple[int, ...]] = []
    mask_init_count = 0

    class _MaskPromptProcessor(_PointPromptProcessor):
        def add_inputs_to_inference_session(  # type: ignore[override]
            self,
            inference_session: dict[str, object],
            frame_idx: int,
            obj_ids: list[int],
            input_masks: list[_FakeTensor],
            original_size: tuple[int, int],
        ) -> None:
            _ = (inference_session, frame_idx, original_size)
            assert obj_ids == [1]
            assert len(input_masks) == 1
            mask_prompt_shapes.append(input_masks[0].arr.shape)

    class _MaskVideoModel(_FakeVideoModel):
        def __call__(
            self,
            *,
            inference_session: dict[str, object],
            frame_idx: int,
        ) -> SimpleNamespace:
            nonlocal mask_init_count
            mask_init_count += 1
            return super().__call__(
                inference_session=inference_session,
                frame_idx=frame_idx,
            )

    work_dir_mask = tmp_path / "work_mask_prompt"
    _save_binary_mask(
        work_dir_mask / "locked_centers" / "scene_sam2.png",
        width=40,
        height=32,
        box=(10, 8, 30, 24),
    )
    mask_backend = Sam2VideoPropagationBackend(device="cpu")
    mask_backend._torch = _FakeTorch
    mask_backend._device = "cpu"
    mask_backend._dtype = _FakeTorch.float32
    mask_backend._processor = _MaskPromptProcessor()
    mask_backend._model = _MaskVideoModel()

    raw_dir_mask = propagate_batch_masks(manifest, work_dir_mask, backend=mask_backend)
    _assert_scene_propagated_masks(raw_dir_mask, scene, center_arr)
    assert mask_init_count == 8
    assert all(shape == (32, 40) for shape in mask_prompt_shapes)


def test_regression_corrupt_locked_center_raises_and_cleans_stale_raw_masks(
    tmp_path: Path,
) -> None:
    """中-2/中-5 回归：损坏锁定图须抛红线异常，逐场景按需扩散并清理旧残留视角图。"""
    input_dir = tmp_path / "corrupt_in"
    scene_bad = _create_scene_spec(input_dir, "scene_corrupt", rows=2, cols=2)
    manifest_bad = BatchManifest(input_dir=input_dir, scenes=(scene_bad,))
    work_bad = tmp_path / "work_bad"
    corrupt_path = work_bad / "locked_centers" / "scene_corrupt.png"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"not-a-valid-png")

    with pytest.raises(PipelineError) as exc_info:
        propagate_batch_masks(
            manifest_bad,
            work_bad,
            backend=_FakeShiftPropagationBackend(),
        )
    assert "scene_corrupt" in str(exc_info.value)

    # 正常扩散前应清理 raw_masks/{scene_id} 中历史残留的过期视角图。
    scene_ok = _create_scene_spec(input_dir, "scene_ok", rows=2, cols=2)
    manifest_ok = BatchManifest(input_dir=input_dir, scenes=(scene_ok,))
    work_ok = tmp_path / "work_ok"
    _save_binary_mask(
        work_ok / "locked_centers" / "scene_ok.png",
        width=48,
        height=36,
        box=(12, 8, 36, 28),
    )
    stale_file = work_ok / "raw_masks" / "scene_ok" / "99_99.png"
    stale_file.parent.mkdir(parents=True, exist_ok=True)
    stale_file.write_bytes(b"stale")

    raw_dir = propagate_batch_masks(
        manifest_ok,
        work_ok,
        backend=_FakeShiftPropagationBackend(),
    )
    assert not (raw_dir / "scene_ok" / "99_99.png").exists()
    assert len(list((raw_dir / "scene_ok").glob("*.png"))) == 4


def test_regression_sam2_uses_dtype_cpu_offload_and_releases_vram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """中-4/低-1 回归：SAM 2.1 加载用 dtype、开启 CPU 卸载、轨迹后重置会话并清显存。"""
    load_kwargs_log: list[dict[str, object]] = []
    init_kwargs_log: list[dict[str, object]] = []
    reset_calls: list[int] = []
    empty_cache_calls: list[int] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def detach(self) -> "_FakeTensor":
            return self

        def float(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def __getitem__(self, idx: object) -> "_FakeTensor":
            return _FakeTensor(self.arr[idx])  # type: ignore[index]

    class _FakeSession:
        def __init__(self, length: int) -> None:
            self.length = length

        def reset_inference_session(self) -> None:
            reset_calls.append(1)

    class _FakeVideoProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str) -> "_FakeVideoProcessor":
            _ = model_id
            return cls()

        def init_video_session(
            self,
            video: list[Image.Image],
            inference_device: str,
            video_storage_device: str | None = None,
            inference_state_device: str | None = None,
            dtype: str | None = None,
        ) -> _FakeSession:
            init_kwargs_log.append(
                {
                    "inference_device": inference_device,
                    "video_storage_device": video_storage_device,
                    "inference_state_device": inference_state_device,
                    "dtype": dtype,
                }
            )
            return _FakeSession(len(video))

        def add_inputs_to_inference_session(
            self,
            inference_session: _FakeSession,
            frame_idx: int,
            obj_ids: list[int],
            input_masks: list[_FakeTensor],
            original_size: tuple[int, int],
        ) -> None:
            _ = (inference_session, frame_idx, obj_ids, input_masks, original_size)

        def post_process_masks(
            self,
            pred_masks: list[_FakeTensor],
            original_sizes: list[list[int]],
            binarize: bool = False,
        ) -> list[_FakeTensor]:
            _ = (pred_masks, binarize)
            h, w = original_sizes[0]
            out = np.full((1, 1, h, w), -2.0, dtype=np.float32)
            out[0, 0, 6:18, 8:24] = 2.0
            return [_FakeTensor(out)]

    class _FakeVideoModel:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: object) -> "_FakeVideoModel":
            load_kwargs_log.append({"model_id": model_id, **kwargs})
            return cls()

        def to(self, device: str) -> "_FakeVideoModel":
            _ = device
            return self

        def eval(self) -> "_FakeVideoModel":
            return self

        def __call__(
            self,
            *,
            inference_session: _FakeSession,
            frame_idx: int,
        ) -> SimpleNamespace:
            _ = (inference_session, frame_idx)
            return SimpleNamespace(pred_masks=_FakeTensor(np.ones((1, 1, 4, 4))))

        def propagate_in_video_iterator(
            self,
            inference_session: _FakeSession,
        ) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    frame_idx=idx,
                    pred_masks=_FakeTensor(np.ones((1, 1, 4, 4))),
                )
                for idx in range(inference_session.length)
            ]

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: empty_cache_calls.append(1),
    )
    fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_torch.autocast = (  # type: ignore[attr-defined]
        lambda device_type, dtype: contextlib.nullcontext()
    )

    fake_transformers = ModuleType("transformers")
    fake_transformers.Sam2VideoModel = _FakeVideoModel  # type: ignore[attr-defined]
    fake_transformers.Sam2VideoProcessor = _FakeVideoProcessor  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    scene = _create_scene_spec(
        tmp_path / "in",
        "scene_vram",
        rows=2,
        cols=2,
        width=32,
        height=24,
    )
    manifest = BatchManifest(input_dir=tmp_path / "in", scenes=(scene,))
    work_dir = tmp_path / "work"
    _save_binary_mask(
        work_dir / "locked_centers" / "scene_vram.png",
        width=32,
        height=24,
        box=(8, 6, 24, 18),
    )

    backend = Sam2VideoPropagationBackend(device="cuda")
    propagate_batch_masks(manifest, work_dir, backend=backend)

    assert len(load_kwargs_log) == 1
    assert "dtype" in load_kwargs_log[0]
    assert "torch_dtype" not in load_kwargs_log[0]
    assert len(init_kwargs_log) == 3
    assert all(cfg["video_storage_device"] == "cpu" for cfg in init_kwargs_log)
    assert all(cfg["inference_state_device"] == "cpu" for cfg in init_kwargs_log)
    assert len(reset_calls) == 3
    assert len(empty_cache_calls) == 4
    assert backend._model is None
