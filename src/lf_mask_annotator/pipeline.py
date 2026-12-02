"""业务步骤 1-8 全流程编排：输入校验、中心初审、单次暂停续跑、全视角扩散与终检导出。"""

import json
import shutil
from pathlib import Path
from typing import Any

from lf_mask_annotator.center_annotator import (
    BATCH_STATE_FILENAME,
    DRAFT_CENTERS_DIRNAME,
    LOCKED_CENTERS_DIRNAME,
    CenterModelBackend,
    annotate_and_screen_centers,
)
from lf_mask_annotator.ingest import discover_and_validate_batch
from lf_mask_annotator.models import ExitCode, ModelTier, PipelineError
from lf_mask_annotator.propagator import (
    RAW_MASKS_DIRNAME,
    PropagationBackend,
    propagate_batch_masks,
)
from lf_mask_annotator.qa_exporter import (
    WORK_DIRNAME,
    QAThresholds,
    check_output_safety,
    verify_and_export_batch,
)
from lf_mask_annotator.review_handoff import (
    REVIEW_QUEUE_DIRNAME,
    REVIEW_STATE_FILENAME,
    export_review_queue,
    validate_and_merge_reviews,
    validate_reviews_readonly,
)

# 暂停与续跑期间保存在工作目录中的运行上下文文件名。
PIPELINE_STATE_FILENAME: str = "pipeline_state.json"

# 由主流程统一管理的内部工作子目录与状态文件清单。
_MANAGED_WORK_DIRS: tuple[str, ...] = (
    LOCKED_CENTERS_DIRNAME,
    DRAFT_CENTERS_DIRNAME,
    REVIEW_QUEUE_DIRNAME,
    RAW_MASKS_DIRNAME,
)
_MANAGED_WORK_FILES: tuple[str, ...] = (
    BATCH_STATE_FILENAME,
    REVIEW_STATE_FILENAME,
    PIPELINE_STATE_FILENAME,
)


def _reset_work_dir(work_dir: Path) -> None:
    """仅清理当前工作目录下本流程受管的旧缓存与旧状态，防止同目录重跑串批污染。"""
    if not work_dir.exists():
        return
    for dirname in _MANAGED_WORK_DIRS:
        sub_dir = work_dir / dirname
        if sub_dir.is_dir():
            shutil.rmtree(sub_dir)
    for filename in _MANAGED_WORK_FILES:
        state_file = work_dir / filename
        if state_file.is_file():
            state_file.unlink()


def _save_pipeline_state(
    work_dir: Path,
    *,
    output_dir: Path,
    model_tier: ModelTier,
    propagation_backend_name: str,
    auto_passed: int,
    human_reviewed: int,
) -> Path:
    """将输出目录绝对路径、模型档位、扩散后端选择与初审统计持久化到工作目录。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "output_dir": str(output_dir.resolve()),
        "model_tier": model_tier.value,
        "propagation_backend": propagation_backend_name,
        "auto_passed": auto_passed,
        "human_reviewed": human_reviewed,
    }
    state_path = work_dir / PIPELINE_STATE_FILENAME
    state_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return state_path


def _parse_non_negative_int(value: Any, *, field_name: str, state_path: Path) -> int:
    """校验状态文件中的计数字段必须为非负整数（排除布尔值与非法字符串）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PipelineError(
            f"流程状态文件字段 {field_name} 非法：{state_path}",
            code="INVALID_PIPELINE_STATE",
            details=(f"字段 {field_name} 必须为非负整数，实际为 {value!r}",),
        )
    return value


def _load_pipeline_state(work_dir: Path) -> dict[str, Any]:
    """从工作目录读取并校验暂停阶段保存的流程运行上下文。"""
    state_path = work_dir / PIPELINE_STATE_FILENAME
    if not state_path.exists():
        raise PipelineError(
            f"工作目录缺少流程状态文件，无法续跑：{state_path}",
            code="MISSING_PIPELINE_STATE",
            details=(f"未找到流程状态文件：{state_path}",),
        )
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PipelineError(
            f"流程状态文件损坏无法解析：{state_path}",
            code="CORRUPT_PIPELINE_STATE",
            details=(f"状态文件解析失败：{exc}",),
        ) from exc

    if not isinstance(data, dict):
        raise PipelineError(
            f"流程状态文件顶层结构非法：{state_path}",
            code="INVALID_PIPELINE_STATE",
            details=(f"状态文件不是 JSON 对象：{state_path}",),
        )

    raw_output_dir = data.get("output_dir")
    if not isinstance(raw_output_dir, str) or not raw_output_dir.strip():
        raise PipelineError(
            f"流程状态文件缺少合法输出目录字段：{state_path}",
            code="INVALID_PIPELINE_STATE",
            details=(f"状态文件 output_dir 字段缺失或非法：{state_path}",),
        )

    raw_tier = data.get("model_tier", ModelTier.LITE.value)
    if not isinstance(raw_tier, str):
        raise PipelineError(
            f"流程状态文件模型档位字段类型非法：{state_path}",
            code="INVALID_PIPELINE_STATE",
            details=(f"model_tier 必须为字符串：{raw_tier!r}",),
        )
    try:
        ModelTier(raw_tier)
    except ValueError as exc:
        raise PipelineError(
            f"流程状态文件包含未知模型档位（{raw_tier}）：{state_path}",
            code="INVALID_PIPELINE_STATE",
            details=(f"非法模型档位：{raw_tier}",),
        ) from exc

    raw_backend = data.get("propagation_backend", "sam2")
    if not isinstance(raw_backend, str) or not raw_backend.strip():
        raise PipelineError(
            f"流程状态文件扩散后端字段非法：{state_path}",
            code="INVALID_PIPELINE_STATE",
            details=(f"propagation_backend 必须为非空字符串：{raw_backend!r}",),
        )

    _parse_non_negative_int(
        data.get("auto_passed", 0),
        field_name="auto_passed",
        state_path=state_path,
    )
    _parse_non_negative_int(
        data.get("human_reviewed", 0),
        field_name="human_reviewed",
        state_path=state_path,
    )
    return data


def run_pipeline(
    input_dir: Path,
    output_dir: Path,
    *,
    work_dir: Path | None = None,
    model_tier: ModelTier = ModelTier.LITE,
    overwrite: bool = False,
    dry_run: bool = False,
    center_backend: CenterModelBackend | None = None,
    propagation_backend: PropagationBackend | str | None = None,
    qa_thresholds: QAThresholds | None = None,
) -> ExitCode:
    """编排整批光场标注主流程；试跑模式下只读校验输入与防覆盖，绝不落盘。"""
    resolved_input = input_dir.resolve()
    resolved_output = output_dir.resolve()
    effective_work_dir = (
        work_dir if work_dir is not None else (resolved_output / WORK_DIRNAME)
    ).resolve()

    # 步骤 1：整批读入与输入合规校验（红线-01 至 红线-04），扫完全批一次性报全错。
    manifest = discover_and_validate_batch(resolved_input)

    # 前置输出覆盖保护（红线-14）：排除当前实际生效的工作目录，提前拦截旧成品覆盖风险。
    check_output_safety(
        resolved_output,
        overwrite=overwrite,
        work_dir=effective_work_dir,
    )

    # 试跑开关：保持严格只读，不创建或清理任何目录，也不加载大模型。
    if dry_run:
        return ExitCode.OK

    # 仅在前置校验全部通过并正式进入步骤 2 时清理旧工作缓存，避免拦停时误毁暂停现场。
    _reset_work_dir(effective_work_dir)

    # 步骤 2-3：提取正中心视角，执行预标注、深度筛选与自动初审（红线-05 至 红线-07）。
    review_items = annotate_and_screen_centers(
        manifest,
        model_tier,
        effective_work_dir,
        backend=center_backend,
    )

    low_confidence_items = [item for item in review_items if item.low_confidence]
    auto_passed_count = len(review_items) - len(low_confidence_items)
    human_reviewed_count = len(low_confidence_items)
    prop_backend_name = (
        propagation_backend if isinstance(propagation_backend, str) else "sam2"
    )

    _save_pipeline_state(
        effective_work_dir,
        output_dir=resolved_output,
        model_tier=model_tier,
        propagation_backend_name=prop_backend_name,
        auto_passed=auto_passed_count,
        human_reviewed=human_reviewed_count,
    )

    # 步骤 4：若存在低置信度中心视角，打包待修清单并整批唯一暂停一次（退出码 2）。
    if low_confidence_items:
        export_review_queue(
            review_items,
            effective_work_dir,
            manifest=manifest,
        )
        return ExitCode.AWAITING_REVIEW

    # 全批通过自动初审：零暂停直通步骤 6-8。
    raw_mask_dir = propagate_batch_masks(
        manifest,
        effective_work_dir,
        model_tier=model_tier,
        backend=propagation_backend,
    )
    report = verify_and_export_batch(
        manifest,
        raw_mask_dir,
        resolved_output,
        overwrite=overwrite,
        auto_passed=auto_passed_count,
        human_reviewed=0,
        thresholds=qa_thresholds,
        work_dir=effective_work_dir,
    )
    if report.quarantined:
        return ExitCode.COMPLETED_WITH_QUARANTINE
    return ExitCode.OK


def resume_pipeline(
    work_dir: Path,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
    propagation_backend: PropagationBackend | str | None = None,
    qa_thresholds: QAThresholds | None = None,
) -> ExitCode:
    """编排人工微调后的单次续跑流程：校验回传、全视角扩散、终检导出与总报告。"""
    resolved_work_dir = work_dir.resolve()
    if not resolved_work_dir.exists() or not resolved_work_dir.is_dir():
        raise PipelineError(
            f"工作目录不存在或非目录：{resolved_work_dir}",
            code="INVALID_WORK_DIR",
            details=(f"工作目录不可用：{resolved_work_dir}",),
        )

    # 试跑开关：保持严格只读；空目录沿用原有放行行为，暂停态则顺带只读预检人工标注。
    if dry_run:
        state_path = resolved_work_dir / PIPELINE_STATE_FILENAME
        if state_path.exists():
            state = _load_pipeline_state(resolved_work_dir)
            check_output_safety(
                Path(state["output_dir"]),
                overwrite=overwrite,
                work_dir=resolved_work_dir,
            )
            if (resolved_work_dir / REVIEW_STATE_FILENAME).exists():
                validate_reviews_readonly(resolved_work_dir)
        return ExitCode.OK

    state = _load_pipeline_state(resolved_work_dir)
    output_dir = Path(state["output_dir"]).resolve()
    model_tier = ModelTier(str(state.get("model_tier", ModelTier.LITE.value)))
    saved_backend = str(state.get("propagation_backend", "sam2"))
    auto_passed_count = int(state.get("auto_passed", 0))
    human_reviewed_count = int(state.get("human_reviewed", 0))

    # 续跑前再次检查目标输出目录防覆盖（红线-14），并排除当前工作目录。
    check_output_safety(
        output_dir,
        overwrite=overwrite,
        work_dir=resolved_work_dir,
    )

    # 步骤 5：校验全部人工回传标注并汇合全批已锁定中心视角（红线-08 与 红线-09）。
    merged_manifest = validate_and_merge_reviews(resolved_work_dir)

    # 步骤 6：向各场景其余视角执行全视角自动扩散。
    active_prop_backend: PropagationBackend | str = (
        propagation_backend if propagation_backend is not None else saved_backend
    )
    raw_mask_dir = propagate_batch_masks(
        merged_manifest,
        resolved_work_dir,
        model_tier=model_tier,
        backend=active_prop_backend,
    )

    # 步骤 7-8：全视角终检隔离、安全导出成品与生成中文质检总报告（红线-11 至 红线-15）。
    report = verify_and_export_batch(
        merged_manifest,
        raw_mask_dir,
        output_dir,
        overwrite=overwrite,
        auto_passed=auto_passed_count,
        human_reviewed=human_reviewed_count,
        thresholds=qa_thresholds,
        work_dir=resolved_work_dir,
    )
    if report.quarantined:
        return ExitCode.COMPLETED_WITH_QUARANTINE
    return ExitCode.OK
