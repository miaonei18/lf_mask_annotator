"""命令行入口参数解析、退出码映射、扩散后端开关与 --dry-run 试跑测试。"""

from pathlib import Path

import pytest

from lf_mask_annotator.cli import build_parser, main
from lf_mask_annotator.models import ExitCode, PipelineError

pytestmark = pytest.mark.smoke


def test_run_dry_run_succeeds_without_writing_output(
    dummy_scene_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run --dry-run 应返回退出码 0 且不创建输出目录或写入任何文件。"""
    output_dir = tmp_path / "out_masks"

    exit_code = main(
        [
            "run",
            "--input",
            str(dummy_scene_dir),
            "--output",
            str(output_dir),
            "--model-tier",
            "standard",
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == int(ExitCode.OK)
    assert not output_dir.exists()
    assert "[DRY-RUN]" in captured.out
    assert "model_tier=standard" in captured.out


def test_run_dry_run_missing_input_returns_blocked(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run --dry-run 传入不存在的输入目录时应返回红线拦停退出码 1。"""
    missing_dir = tmp_path / "does_not_exist"
    output_dir = tmp_path / "out_masks"

    exit_code = main(
        [
            "run",
            "--input",
            str(missing_dir),
            "--output",
            str(output_dir),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == int(ExitCode.BLOCKED_ERROR)
    assert "[ERROR]" in captured.err


def test_cli_maps_pipeline_exit_codes_and_errors_without_downloading_models(
    dummy_scene_dir: Path,
    dummy_work_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """正式命令行入口应准确映射 0/1/2/3 四类退出码，红线异常时打印错误不崩。"""
    out_dir = tmp_path / "out_masks"

    for expected_code in (
        ExitCode.OK,
        ExitCode.AWAITING_REVIEW,
        ExitCode.COMPLETED_WITH_QUARANTINE,
    ):

        def _fake_run(
            _code: ExitCode = expected_code,
            **kwargs: object,
        ) -> ExitCode:
            _ = kwargs
            return _code

        monkeypatch.setattr("lf_mask_annotator.cli.run_pipeline", _fake_run)
        code = main(["run", "--input", str(dummy_scene_dir), "--output", str(out_dir)])
        assert code == int(expected_code)

    def _failing_run(**kwargs: object) -> ExitCode:
        _ = kwargs
        raise PipelineError("模拟输入红线拦停")

    monkeypatch.setattr("lf_mask_annotator.cli.run_pipeline", _failing_run)
    err_code = main(["run", "--input", str(dummy_scene_dir), "--output", str(out_dir)])
    err_out = capsys.readouterr()
    assert err_code == int(ExitCode.BLOCKED_ERROR)
    assert "[ERROR]" in err_out.err
    assert "模拟输入红线拦停" in err_out.err

    def _ok_resume(**kwargs: object) -> ExitCode:
        _ = kwargs
        return ExitCode.OK

    monkeypatch.setattr("lf_mask_annotator.cli.resume_pipeline", _ok_resume)
    assert main(["resume", "--work-dir", str(dummy_work_dir)]) == int(ExitCode.OK)


def test_cli_propagator_switch_defaults_passthrough_and_rejects_invalid(
    dummy_scene_dir: Path,
    dummy_work_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """扩散后端切换开关应默认 sam2、支持显式透传 optical_flow 并拒收非法值。"""
    parser = build_parser()

    default_run_args = parser.parse_args(["run", "--input", "in", "--output", "out"])
    assert default_run_args.propagator == "sam2"

    default_resume_args = parser.parse_args(["resume", "--work-dir", "work"])
    assert default_resume_args.propagator is None

    captured_run: dict[str, object] = {}

    def _capture_run(**kwargs: object) -> ExitCode:
        captured_run.update(kwargs)
        return ExitCode.OK

    monkeypatch.setattr("lf_mask_annotator.cli.run_pipeline", _capture_run)
    code_run = main(
        [
            "run",
            "--input",
            str(dummy_scene_dir),
            "--output",
            str(tmp_path / "out_opt"),
            "--propagator",
            "optical_flow",
        ]
    )
    assert code_run == int(ExitCode.OK)
    assert captured_run["propagation_backend"] == "optical_flow"

    captured_resume: dict[str, object] = {}

    def _capture_resume(**kwargs: object) -> ExitCode:
        captured_resume.update(kwargs)
        return ExitCode.OK

    monkeypatch.setattr("lf_mask_annotator.cli.resume_pipeline", _capture_resume)
    code_resume = main(
        [
            "resume",
            "--work-dir",
            str(dummy_work_dir),
            "--propagator",
            "optical_flow",
        ]
    )
    assert code_resume == int(ExitCode.OK)
    assert captured_resume["propagation_backend"] == "optical_flow"

    with pytest.raises(SystemExit) as bad_run:
        parser.parse_args(
            ["run", "--input", "in", "--output", "out", "--propagator", "unknown"]
        )
    assert bad_run.value.code != 0

    with pytest.raises(SystemExit) as bad_resume:
        parser.parse_args(["resume", "--work-dir", "work", "--propagator", "unknown"])
    assert bad_resume.value.code != 0


def test_resume_dry_run_valid_and_missing_work_dir(
    dummy_work_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """resume --dry-run 对存在的工作目录返回 0，不存在时返回 1。"""
    ok_code = main(["resume", "--work-dir", str(dummy_work_dir), "--dry-run"])
    ok_out = capsys.readouterr()
    assert ok_code == int(ExitCode.OK)
    assert "[DRY-RUN]" in ok_out.out

    err_code = main(
        ["resume", "--work-dir", str(tmp_path / "missing_work"), "--dry-run"]
    )
    err_out = capsys.readouterr()
    assert err_code == int(ExitCode.BLOCKED_ERROR)
    assert "[ERROR]" in err_out.err


def test_cli_rejects_missing_required_args_and_invalid_tier() -> None:
    """缺少必填参数或传入非法模型档位时解析器应非零退出。"""
    parser = build_parser()

    with pytest.raises(SystemExit) as missing_exc:
        parser.parse_args(["run", "--output", "out"])
    assert missing_exc.value.code != 0

    with pytest.raises(SystemExit) as tier_exc:
        parser.parse_args(
            [
                "run",
                "--input",
                "in_dir",
                "--output",
                "out_dir",
                "--model-tier",
                "ultra",
            ]
        )
    assert tier_exc.value.code != 0


def test_regression_cli_quotes_spaced_work_dir_and_prints_error_details(
    dummy_scene_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """中-2/低-4 回归：含空格工作目录暂停提示须加引号，报错须完整输出异常明细。"""
    spaced_work = tmp_path / "work dir with spaces"
    out_dir = tmp_path / "out dir"

    monkeypatch.setattr(
        "lf_mask_annotator.cli.run_pipeline",
        lambda **kwargs: ExitCode.AWAITING_REVIEW,
    )
    pause_code = main(
        [
            "run",
            "--input",
            str(dummy_scene_dir),
            "--output",
            str(out_dir),
            "--work-dir",
            str(spaced_work),
        ]
    )
    pause_out = capsys.readouterr()
    assert pause_code == int(ExitCode.AWAITING_REVIEW)
    assert f'--work-dir "{spaced_work.resolve()}"' in pause_out.out

    def _raise_with_details(**kwargs: object) -> ExitCode:
        _ = kwargs
        raise PipelineError(
            "汇总拦截提示",
            code="DETAIL_CHECK",
            details=("明细一：scene_alpha 缺失", "明细二：scene_beta 损坏"),
        )

    monkeypatch.setattr("lf_mask_annotator.cli.run_pipeline", _raise_with_details)
    err_code = main(["run", "--input", str(dummy_scene_dir), "--output", str(out_dir)])
    err_out = capsys.readouterr()
    assert err_code == int(ExitCode.BLOCKED_ERROR)
    assert "汇总拦截提示" in err_out.err
    assert "明细一：scene_alpha 缺失" in err_out.err
    assert "明细二：scene_beta 损坏" in err_out.err
