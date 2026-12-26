"""检查烟头检测项目的源码、权重、GPU 与数据是否就绪。"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path
from typing import Any

import yaml

from .config import (
    DEFAULT_DATA_YAML,
    DEFAULT_ULTRALYTICS_SOURCE,
    DEFAULT_WEIGHTS,
    PROJECT_ROOT,
)
from .runtime import find_latest_best_weights, load_yolo, run_cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="检查烟头检测项目运行环境")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="预训练权重路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def _run() -> int:
        print(f"[项目] {PROJECT_ROOT}")
        print(f"[Python] {sys.version.split()[0]} | {platform.platform()}")
        YOLO, ultralytics = load_yolo()
        loaded_source = Path(ultralytics.__file__).resolve().parent.parent
        print(f"[Ultralytics] {ultralytics.__version__} | {loaded_source}")
        if DEFAULT_ULTRALYTICS_SOURCE.is_dir() and loaded_source != DEFAULT_ULTRALYTICS_SOURCE.resolve():
            print(f"[警告] 未从指定本地源码加载，期望：{DEFAULT_ULTRALYTICS_SOURCE.resolve()}")
        else:
            print("[OK] 已加载用户提供的本地 ultralytics-main 源码")

        try:
            import torch

            print(f"[PyTorch] {torch.__version__} | CUDA {torch.version.cuda or '不可用'}")
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"[OK] GPU: {name} | 总显存约 {total:.1f} GB")
            else:
                print("[警告] CUDA 不可用；可以改用 --device cpu，但训练会很慢")
        except Exception as exc:
            print(f"[错误] PyTorch 不可用：{exc!r}")
            return 1

        weights = args.weights.expanduser().resolve()
        if not weights.is_file():
            print(f"[错误] 预训练权重不存在：{weights}")
            return 1
        try:
            model = YOLO(str(weights))
            parameters = sum(parameter.numel() for parameter in model.model.parameters())
            yaml_name = model.model.yaml.get("yaml_file", "unknown") if isinstance(model.model.yaml, dict) else "unknown"
            print(
                f"[OK] 预训练权重: {weights} | task={model.task} | 参数量={parameters:,} "
                f"| 类别数={len(model.names)} | 结构={yaml_name}"
            )
            print("     这是 COCO 80 类预训练模型；训练脚本会自动改为 1 类 cig_butt。")
        except Exception as exc:
            print(f"[错误] 权重无法加载（是否与本地源码匹配？）：{exc!r}")
            return 1

        data_yaml = args.data.expanduser().resolve()
        if not data_yaml.is_file():
            print(f"[提示] 尚未生成数据配置：{data_yaml}\n       下一步：python main.py prepare")
            return 0
        try:
            config: dict[str, Any] = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
            root = Path(str(config["path"]))
            if not root.is_absolute():
                root = (data_yaml.parent / root).resolve()
            if not root.is_dir():
                print(f"[错误] data.yaml 的 path 不存在：{root}\n       请运行 python main.py prepare --overwrite 重建。")
                return 1
            train_images = list((root / str(config.get("train", "images/train"))).glob("*"))
            val_images = list((root / str(config.get("val", "images/val"))).glob("*"))
            names = config.get("names")
            print(f"[OK] 数据: {root}")
            print(f"     train 图片 {len(train_images)} 张 | val 图片 {len(val_images)} 张 | names={names}")
        except Exception as exc:
            print(f"[错误] data.yaml 无法读取：{exc!r}")
            return 1

        latest_weights = find_latest_best_weights()
        if latest_weights is not None:
            print(f"[OK] 已发现最新训练权重：{latest_weights}")
        else:
            print("[提示] runs/train 下尚无训练后的 best.pt；下一步：python main.py train")
        return 0

    return run_cli(_run)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
