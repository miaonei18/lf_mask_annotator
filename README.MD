# 光场前景遮挡物批量标注系统使用手册

## 日常使用速查卡

1. 只读试跑：`uv run --extra models lf-mask-annotator run --input <输入目录> --output <输出目录> --dry-run`
2. 正式批处理：`uv run --extra models lf-mask-annotator run --input <输入目录> --output <输出目录>`
3. 切档位运行：`uv run --extra models lf-mask-annotator run --input <输入目录> --output <输出目录> --model-tier standard`
4. 暂停后续跑：`uv run --extra models lf-mask-annotator resume --work-dir "<工作目录>"`
5. 跑质检门禁：`uv run --extra models ruff check . && uv run --extra models ruff format --check . && uv run --extra models pytest`

## 零基础用户使用指南

1. 准备照片：每个光场场景单独放一个文件夹，里面放解包好的全部视角照片，文件名带行列编号且同场景宽高一致。
2. 首次装环境：在本项目文件夹打开终端，输入 `uv sync --extra models` 回车等待完成，只需执行一次。
3. 先试跑查错：复制上方第 1 条“只读试跑”命令，把 `<输入目录>` 换成照片目录、`<输出目录>` 换成新文件夹路径后回车，确认无报错。
4. 正式跑批：复制上方第 2 条“正式批处理”命令并回车；默认轻巧省显存，需要更高精度可改用第 3 条并把档位换为 `standard` 或 `large`。
5. 全自动取结果：若命令直接正常结束，打开 `<输出目录>` 即可拿到全部视角黑白掩码（纯白为遮挡物、纯黑为背景）及中文质检总报告。
6. 遇到暂停处理：当部分场景把握不足时，程序整批最多暂停一次，并在终端打印待修文件夹路径及专属续跑命令。
7. 软件微调中心图：打开免费软件 X-AnyLabeling 并加载上述待修文件夹，只需修正里面每张正中心图的遮挡物轮廓（标签固定写 `occluder`）后保存。
8. 续跑完成导出：复制终端给出的续跑命令回车，程序会自动校验修改并扩散生成全部视角成品；若输出目录已有旧成品默认拦停，确需覆盖时在命令末尾加 `--overwrite`。
