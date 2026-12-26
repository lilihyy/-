"""烟头检测项目统一入口。

用法：
    python main.py prepare
    python main.py train
    python main.py val
    python main.py predict
    python main.py export --format onnx
    python main.py doctor
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cigarette_butt import doctor, export, predict, prepare_dataset, train, validate  # noqa: E402

COMMANDS = {
    "prepare": (prepare_dataset.main, "把原始 COCO zip 转换为 YOLO 数据集并生成 data.yaml"),
    "train": (train.main, "使用本地 YOLO26s 权重训练烟头检测模型"),
    "val": (validate.main, "在 val 集上评估 mAP、Precision、Recall"),
    "predict": (predict.main, "默认打开摄像头 0 实时检测并按 q 退出；也可指定图片/目录/视频"),
    "export": (export.main, "导出 ONNX / TorchScript / OpenVINO / TensorRT 模型"),
    "doctor": (doctor.main, "检查本地源码、GPU、权重与数据是否就绪"),
}


def build_parser() -> argparse.ArgumentParser:
    lines = [f"  {name:<8} {description}" for name, (_, description) in COMMANDS.items()]
    parser = argparse.ArgumentParser(
        description="烟头检测 · Ultralytics YOLO26s 目标检测项目",
        epilog="子命令参数示例：python main.py train --help\n\n" + "\n".join(lines),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        build_parser().print_help()
        return 0
    command = args[0]
    if command not in COMMANDS:
        build_parser().error(f"未知子命令 {command!r}；可选：{', '.join(COMMANDS)}")
    function, _ = COMMANDS[command]
    return function(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
