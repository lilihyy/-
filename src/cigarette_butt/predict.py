"""烟头摄像头实时检测（默认摄像头 0），也支持图片、目录和视频。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .config import DEFAULT_PREDICT_SOURCE, DEFAULT_RUNS_DIR
from .runtime import load_yolo, resolve_trained_weights, run_cli, runtime_banner

REMOTE_PREFIXES = ("http://", "https://", "rtsp://", "rtmp://")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "烟头摄像头实时检测：直接运行默认打开摄像头 0 并显示检测窗口，按 q 退出。"
            "也可用 --source 预测图片、目录或视频；权重默认自动选最新训练的 best.pt。"
        )
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_PREDICT_SOURCE),
        help="图片/目录/视频路径，或摄像头编号；不填默认 0（第一个摄像头）",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="训练权重 best.pt；不填则自动查找 runs\\train\\*\\weights\\best.pt 中最新修改的一个",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值，默认 0.25")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值")
    parser.add_argument("--max-det", type=int, default=100, help="单张最多保留的检测框数量")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="只保留指定类别索引，如 --classes 0")
    parser.add_argument("--device", default=None, help="如 0、cpu；默认自动选择")
    parser.add_argument("--project", type=Path, default=DEFAULT_RUNS_DIR / "predict")
    parser.add_argument("--name", default="camera", help="输出子目录名")
    parser.add_argument("--line-width", type=int, default=None, help="检测框线宽（像素）")
    parser.add_argument("--save-txt", action="store_true", help="同时保存 YOLO 格式的 txt 结果")
    parser.add_argument("--save-conf", action="store_true", help="与 --save-txt 一起保存置信度")
    parser.add_argument("--save-crop", action="store_true", help="额外裁剪并保存检测目标")
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="保存带框图/视频；默认摄像头不保存，图片、目录、视频保存；--save 强制开启，--no-save 强制关闭",
    )
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="弹出显示窗口；默认摄像头开启，其他输入关闭；--show 强制开启，--no-show 强制关闭",
    )
    parser.add_argument(
        "--nms-free", action="store_true", help="使用 YOLO26 无 NMS 端到端分支（可能改变精度/速度）"
    )
    return parser


def _resolve_source(source: str | Path) -> str | int:
    text = str(source).strip()
    if text.isdigit():
        return int(text)
    if text.startswith(REMOTE_PREFIXES):
        return text
    path = Path(text).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"推理输入不存在：{path.resolve()}\n请检查 --source，或先运行 prepare。")
    return str(path.resolve())


def _detection_record(result: Any, index: int, names: Any) -> tuple[dict[str, Any], Counter]:
    class_counter: Counter = Counter()
    boxes = getattr(result, "boxes", None)
    detections: list[dict[str, Any]] = []
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()
        classes = boxes.cls.detach().cpu().tolist()
        for box, confidence, class_id_float in zip(xyxy, confidences, classes):
            class_id = int(class_id_float)
            if isinstance(names, dict):
                class_name = str(names.get(class_id, class_id))
            elif 0 <= class_id < len(names):
                class_name = str(names[class_id])
            else:
                class_name = str(class_id)
            class_counter[class_name] += 1
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(float(confidence), 6),
                    "bbox_xyxy": [round(float(value), 3) for value in box],
                }
            )
    shape = getattr(result, "orig_shape", None)
    height_width = [int(shape[0]), int(shape[1])] if shape is not None and len(shape) >= 2 else None
    record = {
        "index": index,
        "source": str(getattr(result, "path", "")),
        "orig_shape_hw": height_width,
        "detection_count": len(detections),
        "detections": detections,
    }
    return record, class_counter


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def _run() -> int:
        weights = resolve_trained_weights(args.weights)
        source = _resolve_source(args.source)
        camera_mode = isinstance(source, int)
        show_window = camera_mode if args.show is None else args.show
        save_output = (not camera_mode) if args.save is None else args.save
        YOLO, ultralytics = load_yolo()
        runtime_banner(ultralytics)
        print(f"[权重] {weights}\n[输入] {source}")
        if camera_mode:
            print(
                f"[实时检测] 摄像头 {source} | 实时窗口: {'开启' if show_window else '关闭'} | "
                f"录制保存: {'开启' if save_output else '关闭'} | 按 q 退出（也可 Ctrl+C）"
            )
        model = YOLO(str(weights))
        predict_kwargs: dict[str, Any] = {
            "source": source,
            "stream": True,
            "save": save_output,
            "show": show_window,
            "save_txt": args.save_txt,
            "save_conf": args.save_conf,
            "save_crop": args.save_crop,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "project": str(args.project.expanduser().resolve()),
            "name": args.name,
            "exist_ok": True,
            "verbose": False,
        }
        if args.classes is not None:
            predict_kwargs["classes"] = args.classes
        if args.device is not None:
            predict_kwargs["device"] = args.device
        if args.line_width is not None:
            predict_kwargs["line_width"] = args.line_width
        if args.nms_free:
            predict_kwargs["nms"] = False

        records: list[dict[str, Any]] = []
        class_counts: Counter = Counter()
        frame_count = 0
        total_detections = 0
        jsonl_handle: Any = None
        jsonl_path: Path | None = None
        try:
            for index, result in enumerate(model.predict(**predict_kwargs)):
                record, counts = _detection_record(result, index, result.names)
                frame_count = index + 1
                total_detections += record["detection_count"]
                class_counts.update(counts)
                if camera_mode:
                    if jsonl_handle is None:
                        save_dir_raw = getattr(getattr(model, "predictor", None), "save_dir", None)
                        if save_dir_raw is None:
                            raise RuntimeError("摄像头推理已开始，但未获取到保存目录")
                        jsonl_path = Path(save_dir_raw).resolve() / "detections.jsonl"
                        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                        jsonl_handle = jsonl_path.open("w", encoding="utf-8", newline="\n")
                    jsonl_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    jsonl_handle.flush()
                    if frame_count == 1 or frame_count % 30 == 0:
                        print(
                            f"  [实时] 第 {frame_count} 帧：当前 {record['detection_count']} 个目标，"
                            f"累计 {total_detections}"
                        )
                else:
                    records.append(record)
                    print(
                        f"  [{index + 1}] {Path(record['source']).name or record['source']}: "
                        f"{record['detection_count']} 个目标"
                    )
        except Exception as exc:
            if camera_mode:
                raise RuntimeError(
                    f"无法打开或读取摄像头 {source}：{exc}\n"
                    "请检查摄像头连接、Windows 相机权限，或尝试 --source 1；也可用 --source 指定图片目录。"
                ) from exc
            raise
        finally:
            if jsonl_handle is not None:
                jsonl_handle.close()

        predictor = getattr(model, "predictor", None)
        save_dir_raw = getattr(predictor, "save_dir", None)
        if save_dir_raw is None:
            raise RuntimeError("推理完成但未获取到保存目录")
        save_dir = Path(save_dir_raw).resolve()
        save_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": str(weights),
            "source": str(source),
            "thresholds": {
                "conf": args.conf,
                "iou": args.iou,
                "imgsz": args.imgsz,
                "max_det": args.max_det,
                "nms_free": bool(args.nms_free),
            },
            "items_processed": frame_count,
            "total_detections": total_detections,
            "detections_by_class": dict(class_counts),
        }
        if camera_mode:
            payload["results_file"] = "detections.jsonl"
            payload["note"] = "摄像头逐帧检测明细保存在 detections.jsonl；本文件是汇总，不含每帧全部明细。"
        else:
            payload["results"] = records
        json_path = save_dir / "detections.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n[完成] 处理 {payload['items_processed']} 项，共检测到 {payload['total_detections']} 个目标")
        print(f"  输出目录: {save_dir}")
        print(f"  检测明细: {json_path}")
        if camera_mode and jsonl_path is not None:
            print(f"  逐帧明细: {jsonl_path}")
        return 0

    return run_cli(_run)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
