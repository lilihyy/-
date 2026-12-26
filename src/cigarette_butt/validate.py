"""在带标注的 val 集上评估烟头检测模型。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import DEFAULT_DATA_YAML, DEFAULT_RUNS_DIR
from .runtime import existing_file, load_yolo, resolve_trained_weights, run_cli, runtime_banner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="验证烟头检测模型并输出 mAP、Precision、Recall")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="训练得到的 best.pt；不填则自动取 runs/train/*/weights/best.pt 中最新修改的一个",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="YOLO data.yaml")
    parser.add_argument("--split", default="val", help="评估划分，默认 val（real_test 无标注，不能评估）")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="如 0、cpu；默认自动选择")
    parser.add_argument("--conf", type=float, default=0.001, help="验证时保留框的最低置信度")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS 的 IoU 阈值")
    parser.add_argument("--project", type=Path, default=DEFAULT_RUNS_DIR / "val")
    parser.add_argument("--name", default="cigarette_butt_val")
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--nms-free", action="store_true", help="使用 YOLO26 的端到端无 NMS 分支（nms=False）"
    )
    return parser


def _floats(values: Any) -> list[float]:
    if values is None:
        return []
    try:
        return [float(item) for item in values]
    except TypeError:
        return []


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def _run() -> int:
        weights = resolve_trained_weights(args.weights)
        data = existing_file(
            args.data,
            "数据配置",
            "请先运行 `python main.py prepare`。",
        )
        if args.split == "real_test":
            raise ValueError("real_test 没有真值标注，不能用于 mAP 验证；请仅用 predict 做定性演示。")

        YOLO, ultralytics = load_yolo()
        runtime_banner(ultralytics)
        print(f"[验证] weights={weights}\n[数据] {data} | split={args.split}")
        model = YOLO(str(weights))
        val_kwargs: dict[str, Any] = {
            "data": str(data),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "conf": args.conf,
            "iou": args.iou,
            "project": str(args.project.expanduser().resolve()),
            "name": args.name,
            "exist_ok": True,
            "plots": args.plots,
            "verbose": True,
        }
        if args.device is not None:
            val_kwargs["device"] = args.device
        if args.nms_free:
            val_kwargs["nms"] = False
        metrics = model.val(**val_kwargs)

        box = metrics.box
        names_obj = getattr(metrics, "names", None) or model.names
        names = [names_obj[i] for i in range(len(names_obj))] if isinstance(names_obj, dict) else list(names_obj)
        maps = _floats(getattr(box, "maps", None))
        per_class: dict[str, dict[str, float | None]] = {}
        for index, name in enumerate(names):
            per_class[str(name)] = {
                "map50_95": maps[index] if index < len(maps) else None,
            }
        payload = {
            "weights": str(weights),
            "data": str(data),
            "split": args.split,
            "imgsz": args.imgsz,
            "nms_free": bool(args.nms_free),
            "metrics": {
                "map50": float(box.map50),
                "map50_95": float(box.map),
                "precision": float(box.mp),
                "recall": float(box.mr),
            },
            "per_class_map50_95": per_class,
            "speed_ms_per_image": {
                str(key): float(value) for key, value in dict(getattr(metrics, "speed", {}) or {}).items()
            },
        }
        save_dir = Path(metrics.save_dir).resolve()
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("\n========== 验证结果 ==========")
        print(f"mAP@0.5      : {payload['metrics']['map50']:.4f}")
        print(f"mAP@0.5:0.95 : {payload['metrics']['map50_95']:.4f}")
        print(f"Precision    : {payload['metrics']['precision']:.4f}")
        print(f"Recall       : {payload['metrics']['recall']:.4f}")
        print(f"类别数       : {len(names)}")
        print(f"结果目录     : {save_dir}")
        print(f"指标文件     : {save_dir / 'metrics.json'}")
        return 0

    return run_cli(_run)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
