"""Flask 后端的 YOLO26 推理封装：模型只加载一次、推理串行执行。"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import numpy as np
import torch

from cigarette_butt.runtime import find_latest_best_weights, load_yolo


class SmokeDetector:
    """封装模型加载、单图检测和摄像头帧检测。"""

    def __init__(self) -> None:
        self.YOLO, self.ultralytics = load_yolo()
        configured = os.environ.get("CIGBUTT_API_WEIGHTS", "").strip()
        if configured:
            self.weights_path = Path(configured).expanduser().resolve()
            if not self.weights_path.is_file():
                raise FileNotFoundError(f"环境变量 CIGBUTT_API_WEIGHTS 指向的权重不存在：{self.weights_path}")
        else:
            latest = find_latest_best_weights()
            if latest is None:
                raise FileNotFoundError(
                    "没有找到训练后的 best.pt（runs/train/*/weights/best.pt），请先完成训练。"
                )
            self.weights_path = latest

        device_env = os.environ.get("CIGBUTT_API_DEVICE", "").strip()
        if device_env:
            self.device = int(device_env) if device_env.isdigit() else device_env
        else:
            self.device = 0 if torch.cuda.is_available() else "cpu"

        self.lock = threading.Lock()
        self.model = self.YOLO(str(self.weights_path))
        gpu_requested = (
            isinstance(self.device, int)
            or (isinstance(self.device, str) and self.device.lower() in {"cuda", "gpu"})
        )
        if (gpu_requested or (isinstance(self.device, str) and self.device.isdigit())) and torch.cuda.is_available():
            index = self.device if isinstance(self.device, int) else (int(self.device) if self.device.isdigit() else 0)
            self._devices = f"GPU · {torch.cuda.get_device_name(index)}"
        else:
            self._devices = "CPU"

    def info(self) -> dict:
        gpu_name = None
        gpu_memory_mb = None
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024))
        names = self.model.names
        class_names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
        try:
            mtime = self.weights_path.stat().st_mtime
            updated_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))
        except OSError:
            updated_at = None
        return {
            "weights_path": str(self.weights_path),
            "weights_name": self.weights_path.name,
            "weights_updated_at": updated_at,
            "device": self._devices,
            "gpu": {"available": torch.cuda.is_available(), "name": gpu_name, "memory_mb": gpu_memory_mb},
            "class_names": class_names,
            "ultralytics_version": getattr(self.ultralytics, "__version__", "unknown"),
            "torch_version": torch.__version__,
        }

    def _predict(self, source, conf: float, iou: float, imgsz: int):
        start = time.perf_counter()
        with self.lock:
            results = self.model.predict(
                source=source,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=self.device,
                verbose=False,
                save=False,
            )
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        if not results:
            raise RuntimeError("YOLO 没有返回预测结果")
        result = results[0]
        detections = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confidences = boxes.conf.detach().cpu().tolist()
            class_ids = boxes.cls.detach().cpu().tolist()
            for box, score, class_id in zip(xyxy, confidences, class_ids):
                cid = int(class_id)
                name = result.names.get(cid, str(cid)) if isinstance(result.names, dict) else str(cid)
                detections.append(
                    {
                        "class_id": cid,
                        "class_name": str(name),
                        "confidence": round(float(score), 4),
                        "bbox": [round(float(value), 2) for value in box],
                    }
                )
        return result, elapsed_ms, detections

    def predict_file(self, image_path: Path, output_path: Path, conf: float, iou: float, imgsz: int) -> dict:
        result, elapsed_ms, detections = self._predict(str(image_path), conf, iou, imgsz)
        plotted = result.plot(line_width=2)
        ok, encoded = cv2.imencode(".jpg", plotted, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise RuntimeError("预测结果图片编码失败")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(str(output_path))
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("预测结果图片保存失败")
        return {"detections": detections, "inference_ms": elapsed_ms, "device": self._devices}

    def predict_frame(self, frame: np.ndarray, conf: float, iou: float, imgsz: int) -> dict:
        result, elapsed_ms, detections = self._predict(frame, conf, iou, imgsz)
        height, width = result.orig_shape
        return {
            "detections": detections,
            "inference_ms": elapsed_ms,
            "device": self._devices,
            "frame_size": {"width": int(width), "height": int(height)},
        }
