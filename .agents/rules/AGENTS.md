# lf_mask_annotator 项目代理指南

## 运行与检查命令

- 同步显卡模型环境：`uv sync --extra models`（纯基础测试环境：`uv sync`）
- 试跑校验：`uv run --extra models lf-mask-annotator run --input <输入目录> --output <输出目录> --dry-run`
- 正式批处理：`uv run --extra models lf-mask-annotator run --input <输入目录> --output <输出目录> [--model-tier lite|standard|large]`
- 人工微调后续跑：`uv run --extra models lf-mask-annotator resume --work-dir <工作目录>`
- 独立质检门禁：`uv run --extra models ruff check . && uv run --extra models ruff format --check . && uv run --extra models pytest`

## 退出码与业务口径

- 退出码：`0` 正常或试跑通过；`1` 红线拦停；`2` 低置信度唯一暂停；`3` 完成但有场景隔离。
- 业务步骤 1：支持单场景或批量任意 `R×C` 矩形子孔径图目录，不写死阵列尺寸，不做原始解码，扫完全批一次性报全错。
- 业务步骤 2-3：大模型规格可切换；低置信度或初审异常一律保守转人工，全批通过则直通步骤 6。
- 业务步骤 4-5：整批最多暂停一次，X-AnyLabeling 仅修低置信度正中心视角，严禁混入非中心视角。
- 业务步骤 6-8：掩码严格为单通道 `{0, 255}`（黑背景、白前景），终检异常物理隔离，旧成品默认防覆盖。
- 设计依据为 `宏观设计.md`，验收契约为 `acceptance.json`（18 项红线与端到端标准）。

## 沟通表达约定

- 面向用户的考题清单、方案与汇报一律用纯中文大白话，禁止堆砌英文类名、函数名或代码片段。
- 汇报里提到具体文件时，明确标注【业务代码】或【考题文件】，避免看混；贴原始终端日志前先用一句大白话写明“共几项全通过、零报错”。
