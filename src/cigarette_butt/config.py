"""项目默认路径。可用 CIGBUTT_* 环境变量覆盖，不影响原始数据集和模型目录。"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: str | Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default).expanduser()


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASET_ZIP = _env_path(
    "CIGBUTT_DATASET_ZIP",
    r"D:\同步资料8\05-拓展\项目实战\参考数据集\烟头检测数据集.zip",
)
DEFAULT_DATA_ROOT = _env_path(
    "CIGBUTT_DATA_ROOT",
    PROJECT_ROOT / "datasets" / "cigarette_butt",
)
DEFAULT_DATA_YAML = _env_path("CIGBUTT_DATA_YAML", PROJECT_ROOT / "configs" / "data.yaml")
# predict.py 不传 --source 时的默认输入。0 表示本机第一个摄像头。
DEFAULT_PREDICT_SOURCE = os.environ.get("CIGBUTT_PREDICT_SOURCE", "0")

# 用户提供的本地 YOLO26 源码与 YOLO26s 预训练权重（只读引用，不复制、不修改）
DEFAULT_ULTRALYTICS_SOURCE = _env_path(
    "CIGBUTT_ULTRALYTICS_SOURCE",
    r"D:\PCB-Vision\ultralytics-main",
)
DEFAULT_WEIGHTS = _env_path(
    "CIGBUTT_PRETRAINED_WEIGHTS",
    r"D:\PCB-Vision\weights\yolo26s.pt",
)

DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs"
DEFAULT_TRAIN_CONFIG = _env_path("CIGBUTT_TRAIN_CONFIG", PROJECT_ROOT / "configs" / "train.yaml")
DEFAULT_TRAIN_PROJECT = DEFAULT_RUNS_DIR / "train"
DEFAULT_TRAIN_NAME = "cigarette_butt_yolo26s"
DEFAULT_BEST_WEIGHTS = DEFAULT_TRAIN_PROJECT / DEFAULT_TRAIN_NAME / "weights" / "best.pt"
