"""定义批次、场景、初审、终检与退出码等核心数据契约。"""

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path


class ExitCode(IntEnum):
    """命令行进程退出码约定。"""

    OK = 0
    BLOCKED_ERROR = 1
    AWAITING_REVIEW = 2
    COMPLETED_WITH_QUARANTINE = 3


class ModelTier(StrEnum):
    """可切换的模型规格档位。"""

    LITE = "lite"
    STANDARD = "standard"
    LARGE = "large"


class PipelineError(Exception):
    """触发业务红线拦截时抛出的统一异常。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "BLOCKED",
        details: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


@dataclass(frozen=True, slots=True)
class ViewCoord:
    """子孔径视角在矩形阵列中的行列坐标。"""

    row: int
    col: int


@dataclass(frozen=True, slots=True)
class SceneSpec:
    """单个光场场景的标准化结构描述。"""

    scene_id: str
    source_dir: Path
    rows: int
    cols: int
    center: ViewCoord
    width: int
    height: int
    color_mode: str
    views: dict[ViewCoord, Path]


@dataclass(frozen=True, slots=True)
class BatchManifest:
    """通过整批输入校验后的批次场景清单。"""

    input_dir: Path
    scenes: tuple[SceneSpec, ...]


@dataclass(frozen=True, slots=True)
class CenterReviewItem:
    """单个场景正中心视角的预标注与初审记录。"""

    scene_id: str
    center: ViewCoord
    image_path: Path
    mask_path: Path | None
    low_confidence: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class SceneQAResult:
    """单个场景终检结论与异常视角定位。"""

    scene_id: str
    passed: bool
    reasons: tuple[str, ...] = ()
    flagged_views: tuple[ViewCoord, ...] = ()


@dataclass(frozen=True, slots=True)
class BatchReport:
    """整批质检总报告统计结构。"""

    total_scenes: int
    auto_passed: int
    human_reviewed: int
    exported_scenes: int
    quarantined: tuple[SceneQAResult, ...] = ()
