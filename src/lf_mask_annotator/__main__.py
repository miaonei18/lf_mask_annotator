"""支持通过 `python -m lf_mask_annotator` 直接启动命令行入口。"""

from lf_mask_annotator.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
