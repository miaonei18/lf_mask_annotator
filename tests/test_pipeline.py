"""业务步骤 1-8（pipeline.py）全流程端到端考题：覆盖退出码 0/1/2/3 与 AC-16。"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lf_mask_annotator.cli import main as cli_main
from lf_mask_annotator.models import (
    ExitCode,
    ModelTier,
    PipelineError,
    SceneSpec,
    ViewCoord,
)
from lf_mask_annotator.pipeline import resume_pipeline, run_pipeline


def _build_synthetic_scene_dir(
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
) -> Path:
    """在磁盘创建极简合成光场场景目录。"""
    scene_dir = root_dir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    for r_off in range(rows):
        for c_off in range(cols):
            img_name = name_template.format(
                row=row_start + r_off,
                col=col_start + c_off,
            )
            image = Image.new(
                "RGB",
                (width, height),
                color=((r_off * 35) % 256, (c_off * 35) % 256, 120),
            )
            image.save(scene_dir / img_name)
    return scene_dir


def _make_clean_mask_and_depth(
    width: int,
    height: int,
    *,
    fg_depth: float = 0.90,
    bg_depth: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """构造单连通清晰前景中心掩码与高区分度深度图。"""
    mask = np.zeros((height, width), dtype=np.uint8)
    y0, y1 = height // 4, (height * 3) // 4
    x0, x1 = width // 4, (width * 3) // 4
    mask[y0:y1, x0:x1] = 255

    depth = np.full((height, width), bg_depth, dtype=np.float32)
    depth[y0:y1, x0:x1] = fg_depth
    return mask, depth


def _shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """将二值掩码做轻量平移，模拟连续光场相邻视角视差。"""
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


class _FakeCenterBackend:
    """轻量替身中心预标注后端：不下载权重，按场景返回可控掩码与深度图。"""

    def __init__(
        self,
        outputs_by_scene: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.outputs_by_scene = outputs_by_scene
        self.loaded_tiers: list[ModelTier] = []
        self.predicted_paths: list[Path] = []

    def load(self, model_tier: ModelTier) -> None:
        self.loaded_tiers.append(model_tier)

    def predict(self, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        self.predicted_paths.append(image_path)
        return self.outputs_by_scene[image_path.parent.name]


class _FakePropagationBackend:
    """轻量替身全视角扩散后端：支持平滑扩散或对指定场景注入边缘失靶。"""

    def __init__(self, *, drop_edge_scenes: set[str] | None = None) -> None:
        self.drop_edge_scenes = drop_edge_scenes or set()
        self.called_scene_ids: list[str] = []

    def propagate_scene(
        self,
        scene: SceneSpec,
        center_mask: np.ndarray,
    ) -> dict[ViewCoord, np.ndarray]:
        self.called_scene_ids.append(scene.scene_id)
        outputs: dict[ViewCoord, np.ndarray] = {}
        for coord in scene.views:
            if scene.scene_id in self.drop_edge_scenes and coord == ViewCoord(
                row=scene.rows - 1, col=scene.cols - 1
            ):
                outputs[coord] = np.zeros_like(center_mask)
                continue
            dx = coord.col - scene.center.col
            dy = coord.row - scene.center.row
            outputs[coord] = _shift_mask(center_mask, dx=dx, dy=dy)
        return outputs


def test_ac16_all_high_confidence_runs_end_to_end_without_pause(
    tmp_path: Path,
) -> None:
    """AC-16：全批高置信度零暂停自动贯通步骤 1-8，返回退出码 0 并导出成品与总报告。"""
    input_dir = tmp_path / "batch_high_in"
    output_dir = tmp_path / "out_masks"
    work_dir = tmp_path / "work"

    _build_synthetic_scene_dir(
        input_dir, "scene_a", rows=3, cols=3, width=48, height=36
    )
    _build_synthetic_scene_dir(
        input_dir,
        "scene_b",
        rows=2,
        cols=4,
        width=40,
        height=32,
        row_start=1,
        col_start=1,
        name_template="view_r{row:02d}_c{col:02d}.png",
    )

    center_backend = _FakeCenterBackend(
        {
            "scene_a": _make_clean_mask_and_depth(48, 36),
            "scene_b": _make_clean_mask_and_depth(40, 32),
        }
    )
    prop_backend = _FakePropagationBackend()

    exit_code = run_pipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        model_tier=ModelTier.STANDARD,
        overwrite=False,
        dry_run=False,
        center_backend=center_backend,
        propagation_backend=prop_backend,
    )

    assert exit_code is ExitCode.OK
    assert center_backend.loaded_tiers == [ModelTier.STANDARD]
    assert len(center_backend.predicted_paths) == 2
    assert prop_backend.called_scene_ids == ["scene_a", "scene_b"]
    # 全批高置信度直通，不应打包待人工微调图片。
    assert not list((work_dir / "review_queue").glob("*.png"))

    # 校验两个场景全视角单通道 {0, 255} 掩码完整按原名导出。
    assert len(list((output_dir / "scene_a").glob("*.png"))) == 9
    scene_b_files = sorted(p.name for p in (output_dir / "scene_b").glob("*.png"))
    assert len(scene_b_files) == 8
    assert scene_b_files[0] == "view_r01_c01.png"
    assert scene_b_files[-1] == "view_r02_c04.png"

    for mask_path in (output_dir / "scene_a").glob("*.png"):
        with Image.open(mask_path) as img:
            assert img.mode == "L"
            assert img.size == (48, 36)
            assert set(np.unique(np.asarray(img)).tolist()) == {0, 255}

    assert not (output_dir / "_quarantine").exists()
    report_text = (output_dir / "batch_qa_report.md").read_text(encoding="utf-8")
    assert "| 总场景数 | 2 |" in report_text
    assert "| 自动通过数 | 2 |" in report_text
    assert "| 人工修正数 | 0 |" in report_text
    assert "| 合格导出数 | 2 |" in report_text
    assert "| 拦截隔离数 | 0 |" in report_text


def test_low_confidence_pauses_once_persists_state_and_resumes_to_export(
    tmp_path: Path,
) -> None:
    """低置信度整批仅暂停一次返回 2，保存运行上下文，人工修好续跑后返回 0 并导出。"""
    input_dir = tmp_path / "batch_pause_in"
    output_dir = tmp_path / "out_masks"
    work_dir = tmp_path / "work"

    _build_synthetic_scene_dir(
        input_dir, "scene_auto", rows=3, cols=3, width=48, height=48
    )
    _build_synthetic_scene_dir(
        input_dir, "scene_low", rows=3, cols=3, width=48, height=48
    )

    black_mask = np.zeros((48, 48), dtype=np.uint8)
    flat_depth = np.full((48, 48), 0.2, dtype=np.float32)
    center_backend = _FakeCenterBackend(
        {
            "scene_auto": _make_clean_mask_and_depth(48, 48),
            "scene_low": (black_mask, flat_depth),
        }
    )
    prop_backend = _FakePropagationBackend()

    # 第一段运行：发现低置信度后立即暂停，返回退出码 2。
    first_exit = run_pipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        model_tier=ModelTier.LARGE,
        overwrite=False,
        dry_run=False,
        center_backend=center_backend,
        propagation_backend=prop_backend,
    )

    assert first_exit is ExitCode.AWAITING_REVIEW
    assert prop_backend.called_scene_ids == []
    assert not (output_dir / "scene_auto").exists()
    assert not (output_dir / "scene_low").exists()

    # 核对仅低置信度正中心进入待修目录，且工作目录保存了输出路径、档位与初审统计。
    review_dir = work_dir / "review_queue"
    assert sorted(p.name for p in review_dir.glob("*.png")) == ["scene_low.png"]
    state_files = list(work_dir.glob("*state*.json"))
    assert state_files
    combined_state = "\n".join(path.read_text(encoding="utf-8") for path in state_files)
    assert "out_masks" in combined_state
    assert "large" in combined_state

    # 模拟人工在 X-AnyLabeling 中补画 scene_low 前景遮挡物 [14, 14, 34, 34] 并保存。
    edited_json = {
        "version": "2.4.0",
        "flags": {},
        "shapes": [
            {
                "label": "occluder",
                "points": [[14.0, 14.0], [34.0, 14.0], [34.0, 34.0], [14.0, 34.0]],
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
            }
        ],
        "imagePath": "scene_low.png",
        "imageData": None,
        "imageHeight": 48,
        "imageWidth": 48,
    }
    (review_dir / "scene_low.json").write_text(
        json.dumps(edited_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 第二段续跑：仅传 work_dir，自动读取暂停前保存的输出目录、档位与统计并完成导出。
    resume_exit = resume_pipeline(
        work_dir=work_dir,
        overwrite=False,
        dry_run=False,
        propagation_backend=prop_backend,
    )

    assert resume_exit is ExitCode.OK
    assert prop_backend.called_scene_ids == ["scene_auto", "scene_low"]
    assert len(list((output_dir / "scene_auto").glob("*.png"))) == 9
    assert len(list((output_dir / "scene_low").glob("*.png"))) == 9

    # 核验 scene_low 导出掩码确实体现人工补画区域。
    with Image.open(output_dir / "scene_low" / "01_01.png") as center_out:
        arr = np.asarray(center_out)
    assert set(np.unique(arr).tolist()) == {0, 255}
    assert arr[24, 24] == 255
    assert arr[4, 4] == 0

    report_text = (output_dir / "batch_qa_report.md").read_text(encoding="utf-8")
    assert "| 总场景数 | 2 |" in report_text
    assert "| 自动通过数 | 1 |" in report_text
    assert "| 人工修正数 | 1 |" in report_text
    assert "| 合格导出数 | 2 |" in report_text
    assert "| 拦截隔离数 | 0 |" in report_text


def test_redline_input_or_overwrite_blocks_with_exit_code_1_and_clean_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """前置输入校验或旧成品防覆盖踩红线时返回退出码 1，且绝不污染目标输出目录。"""
    # 子场景 A：输入含损坏图，走命令行正式入口返回退出码 1 且不创建输出目录。
    bad_input = tmp_path / "bad_batch"
    bad_scene = _build_synthetic_scene_dir(bad_input, "scene_corrupt", rows=2, cols=2)
    (bad_scene / "01_01.png").write_bytes(b"corrupt-bytes")
    clean_output = tmp_path / "should_not_exist_out"

    cli_code = cli_main(
        [
            "run",
            "--input",
            str(bad_input),
            "--output",
            str(clean_output),
        ]
    )
    captured = capsys.readouterr()

    assert cli_code == int(ExitCode.BLOCKED_ERROR)
    assert "scene_corrupt" in captured.err
    assert "01_01.png" in captured.err
    assert not clean_output.exists()

    # 子场景 B：输出目录已存在旧版成品掩码，默认不覆盖模式必须拦停且旧文件丝毫未损。
    good_input = tmp_path / "good_batch"
    _build_synthetic_scene_dir(good_input, "scene_ok", rows=2, cols=2)
    existing_output = tmp_path / "existing_out"
    sentinel_path = existing_output / "scene_ok" / "00_00.png"
    sentinel_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel_arr = np.zeros((36, 48), dtype=np.uint8)
    sentinel_arr[0:5, 0:5] = 255
    Image.fromarray(sentinel_arr, mode="L").save(sentinel_path)

    center_backend = _FakeCenterBackend(
        {"scene_ok": _make_clean_mask_and_depth(48, 36)}
    )
    prop_backend = _FakePropagationBackend()

    with pytest.raises(PipelineError) as overwrite_exc:
        run_pipeline(
            input_dir=good_input,
            output_dir=existing_output,
            work_dir=tmp_path / "work_overwrite",
            overwrite=False,
            dry_run=False,
            center_backend=center_backend,
            propagation_backend=prop_backend,
        )
    assert "覆盖" in str(overwrite_exc.value) or "旧版" in str(overwrite_exc.value)
    assert center_backend.predicted_paths == []
    assert prop_backend.called_scene_ids == []
    with Image.open(sentinel_path) as untouched:
        assert np.array_equal(np.asarray(untouched), sentinel_arr)
    assert not (existing_output / "batch_qa_report.md").exists()


def test_partial_qa_quarantine_exports_valid_isolates_bad_and_returns_exit_code_3(
    tmp_path: Path,
) -> None:
    """终检触发部分场景隔离时，合格场景正常导出、异常场景隔离进总报告，返回退出码 3。"""
    input_dir = tmp_path / "quarantine_in"
    output_dir = tmp_path / "out_masks"
    work_dir = tmp_path / "work"

    _build_synthetic_scene_dir(
        input_dir, "scene_good", rows=3, cols=3, width=48, height=48
    )
    _build_synthetic_scene_dir(
        input_dir, "scene_bad", rows=3, cols=3, width=48, height=48
    )

    center_backend = _FakeCenterBackend(
        {
            "scene_good": _make_clean_mask_and_depth(48, 48),
            "scene_bad": _make_clean_mask_and_depth(48, 48),
        }
    )
    prop_backend = _FakePropagationBackend(drop_edge_scenes={"scene_bad"})

    exit_code = run_pipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        model_tier=ModelTier.LITE,
        overwrite=False,
        dry_run=False,
        center_backend=center_backend,
        propagation_backend=prop_backend,
    )

    assert exit_code is ExitCode.COMPLETED_WITH_QUARANTINE
    assert len(list((output_dir / "scene_good").glob("*.png"))) == 9
    assert not (output_dir / "scene_bad").exists()
    assert (output_dir / "_quarantine" / "scene_bad").is_dir()

    report_text = (output_dir / "batch_qa_report.md").read_text(encoding="utf-8")
    assert "scene_bad" in report_text
    assert "| 总场景数 | 2 |" in report_text
    assert "| 自动通过数 | 2 |" in report_text
    assert "| 人工修正数 | 0 |" in report_text
    assert "| 合格导出数 | 1 |" in report_text
    assert "| 拦截隔离数 | 1 |" in report_text


def test_regression_cross_dir_relative_resume_and_embedded_custom_work_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """高-2/高-6 回归：相对路径跨目录续跑准确定位，内嵌自定义工作目录不触发自锁。"""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    _build_synthetic_scene_dir(
        dir_a / "rel_in", "scene_auto", rows=2, cols=2, width=48, height=48
    )
    _build_synthetic_scene_dir(
        dir_a / "rel_in", "scene_low", rows=2, cols=2, width=48, height=48
    )

    # 1. 在 dir_a 使用相对路径 + 输出目录内嵌自定义 work_dir 启动并暂停。
    monkeypatch.chdir(dir_a)
    center_backend = _FakeCenterBackend(
        {
            "scene_auto": _make_clean_mask_and_depth(48, 48),
            "scene_low": (
                np.zeros((48, 48), dtype=np.uint8),
                np.full((48, 48), 0.2, dtype=np.float32),
            ),
        }
    )
    first_code = run_pipeline(
        input_dir=Path("rel_in"),
        output_dir=Path("rel_out"),
        work_dir=Path("rel_out/custom_work"),
        center_backend=center_backend,
        propagation_backend=_FakePropagationBackend(),
    )
    assert first_code is ExitCode.AWAITING_REVIEW

    abs_work = (dir_a / "rel_out" / "custom_work").resolve()
    edited_json = {
        "version": "2.4.0",
        "flags": {},
        "shapes": [
            {
                "label": "occluder",
                "points": [[12.0, 12.0], [36.0, 12.0], [36.0, 36.0], [12.0, 36.0]],
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
            }
        ],
        "imagePath": "scene_low.png",
        "imageData": None,
        "imageHeight": 48,
        "imageWidth": 48,
    }
    (abs_work / "review_queue" / "scene_low.json").write_text(
        json.dumps(edited_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. 切换当前目录到 dir_b 发起续跑，必须准确写回 dir_a/rel_out 且不污染 dir_b。
    monkeypatch.chdir(dir_b)
    resume_code = resume_pipeline(
        work_dir=abs_work,
        overwrite=False,
        propagation_backend=_FakePropagationBackend(),
    )
    assert resume_code is ExitCode.OK
    assert len(list((dir_a / "rel_out" / "scene_auto").glob("*.png"))) == 4
    assert len(list((dir_a / "rel_out" / "scene_low").glob("*.png"))) == 4
    assert not (dir_b / "rel_out").exists()

    # 3. 零暂停直通配合内嵌自定义 work_dir 同样不得触发防覆盖自锁。
    zero_pause_out = tmp_path / "zero_out"
    zero_code = run_pipeline(
        input_dir=dir_a / "rel_in",
        output_dir=zero_pause_out,
        work_dir=zero_pause_out / "embedded_work",
        center_backend=_FakeCenterBackend(
            {
                "scene_auto": _make_clean_mask_and_depth(48, 48),
                "scene_low": _make_clean_mask_and_depth(48, 48),
            }
        ),
        propagation_backend=_FakePropagationBackend(),
    )
    assert zero_code is ExitCode.OK
    assert (zero_pause_out / "scene_auto").is_dir()
    assert (zero_pause_out / "scene_low").is_dir()


def test_regression_rerun_cleans_work_dir_only_after_prechecks_and_unloads_center(
    tmp_path: Path,
) -> None:
    """高-3/中-4 回归：前置失败不毁暂停现场，重跑通过后清旧缓存且直通前卸载前段模型。"""
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    work_dir = tmp_path / "shared_work"
    _build_synthetic_scene_dir(
        input_dir, "scene_low", rows=2, cols=2, width=48, height=48
    )

    # 第 1 轮暂停产生待修队列与交接状态。
    code_1 = run_pipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        center_backend=_FakeCenterBackend(
            {
                "scene_low": (
                    np.zeros((48, 48), dtype=np.uint8),
                    np.full((48, 48), 0.2, dtype=np.float32),
                )
            }
        ),
        propagation_backend=_FakePropagationBackend(),
    )
    assert code_1 is ExitCode.AWAITING_REVIEW
    assert (work_dir / "review_queue" / "scene_low.png").exists()
    assert (work_dir / "review_state.json").exists()

    # 第 2 轮故意给损坏输入：前置校验拦停，必须保全原有暂停现场。
    bad_in = tmp_path / "bad_in"
    bad_in.mkdir()
    with pytest.raises(PipelineError):
        run_pipeline(
            input_dir=bad_in,
            output_dir=output_dir,
            work_dir=work_dir,
            center_backend=_FakeCenterBackend({}),
            propagation_backend=_FakePropagationBackend(),
        )
    assert (work_dir / "review_queue" / "scene_low.png").exists()
    assert (work_dir / "review_state.json").exists()

    # 第 3 轮同工作目录重跑且变为高置信度直通：清掉旧待修缓存并在扩散前卸载中心模型。
    lifecycle: list[str] = []

    class _TrackingCenterBackend(_FakeCenterBackend):
        def unload(self) -> None:
            lifecycle.append("center_unloaded")

    class _TrackingPropBackend(_FakePropagationBackend):
        def propagate_scene(
            self,
            scene: SceneSpec,
            center_mask: np.ndarray,
        ) -> dict[ViewCoord, np.ndarray]:
            lifecycle.append("prop_started")
            return super().propagate_scene(scene, center_mask)

    code_3 = run_pipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        center_backend=_TrackingCenterBackend(
            {"scene_low": _make_clean_mask_and_depth(48, 48)}
        ),
        propagation_backend=_TrackingPropBackend(),
    )
    assert code_3 is ExitCode.OK
    assert not (work_dir / "review_queue").exists()
    assert not (work_dir / "review_state.json").exists()
    assert lifecycle == ["center_unloaded", "prop_started"]


def test_regression_resume_dry_run_checks_paused_reviews_and_corrupt_pipeline_state(
    tmp_path: Path,
) -> None:
    """中-2/中-6 回归：暂停态续跑试跑只读预检人工标注不落盘，损坏流程状态抛红线异常。"""
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    _build_synthetic_scene_dir(
        input_dir, "scene_low", rows=2, cols=2, width=48, height=48
    )

    code_pause = run_pipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        center_backend=_FakeCenterBackend(
            {
                "scene_low": (
                    np.zeros((48, 48), dtype=np.uint8),
                    np.full((48, 48), 0.2, dtype=np.float32),
                )
            }
        ),
        propagation_backend=_FakePropagationBackend(),
    )
    assert code_pause is ExitCode.AWAITING_REVIEW

    # 暂停态尚未修改草稿时，resume --dry-run 必须拦截。
    with pytest.raises(PipelineError):
        resume_pipeline(work_dir=work_dir, dry_run=True)

    # 补画保存合规轮廓后，resume --dry-run 通过且严禁提前落盘 locked_centers。
    edited_json = {
        "version": "2.4.0",
        "flags": {},
        "shapes": [
            {
                "label": "occluder",
                "points": [[10.0, 10.0], [34.0, 10.0], [34.0, 34.0], [10.0, 34.0]],
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
            }
        ],
        "imagePath": "scene_low.png",
        "imageData": None,
        "imageHeight": 48,
        "imageWidth": 48,
    }
    (work_dir / "review_queue" / "scene_low.json").write_text(
        json.dumps(edited_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    assert resume_pipeline(work_dir=work_dir, dry_run=True) is ExitCode.OK
    assert not (work_dir / "locked_centers" / "scene_low.png").exists()

    # 流程状态文件字段损坏（非法模型档位）时必须抛 PipelineError。
    (work_dir / "pipeline_state.json").write_text(
        json.dumps({"output_dir": str(output_dir), "model_tier": "invalid_tier"}),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError):
        resume_pipeline(work_dir=work_dir, dry_run=True)
