"""命令行入口：解析 run/resume 参数、处理试跑开关并映射退出码。"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from lf_mask_annotator import __version__
from lf_mask_annotator.models import ExitCode, ModelTier, PipelineError
from lf_mask_annotator.pipeline import resume_pipeline, run_pipeline
from lf_mask_annotator.qa_exporter import REPORT_FILENAME, WORK_DIRNAME
from lf_mask_annotator.review_handoff import REVIEW_QUEUE_DIRNAME


def build_parser() -> argparse.ArgumentParser:
    """构建主命令行与 run/resume 子命令解析器。"""
    parser = argparse.ArgumentParser(
        prog="lf-mask-annotator",
        description="光场前景遮挡物批量标注系统命令行工具",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="发起整批或单场景光场标注流程")
    run_parser.add_argument(
        "--input",
        required=True,
        type=Path,
        dest="input_dir",
        help="单场景子孔径图目录或批量场景根目录",
    )
    run_parser.add_argument(
        "--output",
        required=True,
        type=Path,
        dest="output_dir",
        help="成品掩码与质检总报告输出根目录",
    )
    run_parser.add_argument(
        "--work-dir",
        default=None,
        type=Path,
        dest="work_dir",
        help="批次工作目录，默认位于 <output>/_work",
    )
    run_parser.add_argument(
        "--model-tier",
        choices=[tier.value for tier in ModelTier],
        default=ModelTier.LITE.value,
        dest="model_tier",
        help="模型规格档位（默认 lite）",
    )
    run_parser.add_argument(
        "--propagator",
        choices=("sam2", "optical_flow"),
        default="sam2",
        dest="propagator",
        help="全视角扩散后端（默认 sam2，可选 optical_flow 轻量光流）",
    )
    run_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="显式允许覆盖目标目录中已有的旧版成品掩码",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="试跑开关：仅执行只读前置检查，不加载大模型且不写入文件",
    )

    resume_parser = subparsers.add_parser(
        "resume",
        help="在 X-AnyLabeling 完成集中微调后触发续跑",
    )
    resume_parser.add_argument(
        "--work-dir",
        required=True,
        type=Path,
        dest="work_dir",
        help="暂停阶段生成的批次工作目录",
    )
    resume_parser.add_argument(
        "--propagator",
        choices=("sam2", "optical_flow"),
        default=None,
        dest="propagator",
        help="覆盖暂停前保存的扩散后端（不指定则自动沿用暂停前配置）",
    )
    resume_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="显式允许覆盖目标目录中已有的旧版成品掩码",
    )
    resume_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="试跑开关：仅执行只读前置检查，不触发扩散与文件写入",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主函数，返回规范整数退出码。"""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "run":
            exit_code = run_pipeline(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                work_dir=args.work_dir,
                model_tier=ModelTier(args.model_tier),
                overwrite=args.overwrite,
                dry_run=args.dry_run,
                propagation_backend=args.propagator,
            )
            effective_work = args.work_dir or (args.output_dir / WORK_DIRNAME)
            if args.dry_run and exit_code is ExitCode.OK:
                print(
                    f"[DRY-RUN] run 检查通过 | input={args.input_dir} | "
                    f"output={args.output_dir} | work={effective_work} | "
                    f"model_tier={args.model_tier} | propagator={args.propagator}"
                )
            elif exit_code is ExitCode.AWAITING_REVIEW:
                resolved_work = effective_work.resolve()
                print(
                    f"[PAUSE] 存在低置信度中心视角，请在 X-AnyLabeling 打开 "
                    f'"{resolved_work / REVIEW_QUEUE_DIRNAME}" 集中微调后执行续跑：'
                    f"uv run --extra models lf-mask-annotator resume "
                    f'--work-dir "{resolved_work}"'
                )
            elif exit_code is ExitCode.COMPLETED_WITH_QUARANTINE:
                print(
                    f"[WARN] 批处理完成，但存在场景被终检隔离，请查看质检总报告："
                    f"{args.output_dir / REPORT_FILENAME}"
                )
            return int(exit_code)

        if args.command == "resume":
            exit_code = resume_pipeline(
                work_dir=args.work_dir,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
                propagation_backend=args.propagator,
            )
            if args.dry_run and exit_code is ExitCode.OK:
                print(f"[DRY-RUN] resume 检查通过 | work={args.work_dir}")
            elif exit_code is ExitCode.COMPLETED_WITH_QUARANTINE:
                print(
                    "[WARN] 续跑完成，但存在场景被终检隔离，请查看目标目录的质检总报告"
                )
            return int(exit_code)

    except PipelineError as exc:
        msg = str(exc)
        print(f"[ERROR] {msg}", file=sys.stderr)
        for detail in exc.details:
            if detail and detail not in msg:
                print(f"- {detail}", file=sys.stderr)
        return int(ExitCode.BLOCKED_ERROR)

    return int(ExitCode.BLOCKED_ERROR)
