"""把训练好的 YOLO26 烟头模型导出为部署格式（默认 ONNX）。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .runtime import load_yolo, resolve_trained_weights, run_cli, runtime_banner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="导出烟头检测模型用于部署")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="训练得到的 best.pt；不填则自动取 runs/train/*/weights/best.pt 中最新修改的一个",
    )
    parser.add_argument(
        "--format",
        default="onnx",
        choices=["onnx", "torchscript", "openvino", "engine"],
        help="导出格式：onnx（默认）、torchscript、openvino、engine(TensorRT)",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default=None, help="如 0、cpu；默认自动选择")
    parser.add_argument("--dynamic", action="store_true", help="动态输入尺寸/批量（视格式支持）")
    parser.add_argument("--simplify", action="store_true", help="ONNX 图简化（需要 onnxslim）")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--half", action="store_true", help="FP16（通常需要 CUDA GPU）")
    precision.add_argument("--int8", action="store_true", help="INT8 量化（需要校准数据和相应后端）")
    parser.add_argument(
        "--nms-free", action="store_true", help="导出 YOLO26 无 NMS 端到端头（nms=False）"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def _run() -> int:
        weights = resolve_trained_weights(args.weights)
        YOLO, ultralytics = load_yolo()
        runtime_banner(ultralytics)
        print(f"[导出] {weights} -> {args.format}")
        model = YOLO(str(weights))
        export_kwargs: dict[str, Any] = {
            "format": args.format,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "dynamic": args.dynamic,
            "simplify": args.simplify,
            "half": args.half,
            "int8": args.int8,
        }
        if args.device is not None:
            export_kwargs["device"] = args.device
        if args.nms_free:
            export_kwargs["nms"] = False
        exported = model.export(**export_kwargs)
        paths = exported if isinstance(exported, (list, tuple)) else [exported]
        print("\n[完成] 导出文件：")
        for item in paths:
            print(f"  {Path(str(item)).resolve()}")
        if args.format == "onnx" and not args.nms_free:
            print("提示：ONNX 默认仍需要 NMS 后处理；如要端到端输出可加 --nms-free。")
        return 0

    return run_cli(_run)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
