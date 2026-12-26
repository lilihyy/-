"""运行环境、Ultralytics 本地源码加载与统一错误处理。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from .config import DEFAULT_TRAIN_PROJECT, DEFAULT_ULTRALYTICS_SOURCE


def setup_console() -> None:
    """尽量让 Windows 终端正确显示中文日志。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def load_yolo() -> tuple[Any, Any]:
    """优先从用户提供的本地 ultralytics-main 导入 YOLO。"""
    source = DEFAULT_ULTRALYTICS_SOURCE.expanduser()
    if source.is_dir():
        source_text = str(source.resolve())
        if source_text in sys.path:
            sys.path.remove(source_text)
        sys.path.insert(0, source_text)
    try:
        import ultralytics
        from ultralytics import YOLO
    except Exception as exc:  # 缺少 torch 等依赖时给出可操作提示
        raise RuntimeError(
            "无法导入 Ultralytics/YOLO26。请确认已激活 dl_320 环境，"
            f"且本地源码存在：{source}。原始错误：{exc!r}"
        ) from exc
    return YOLO, ultralytics


def runtime_banner(ultralytics: Any) -> None:
    """打印简短的运行环境信息。"""
    try:
        import torch
    except Exception:
        print(f"[环境] Python {sys.version.split()[0]} | Ultralytics {ultralytics.__version__}")
        return
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        print(
            f"[环境] Python {sys.version.split()[0]} | Ultralytics {ultralytics.__version__} "
            f"| PyTorch {torch.__version__} | GPU: {gpu}"
        )
    else:
        print(
            f"[环境] Python {sys.version.split()[0]} | Ultralytics {ultralytics.__version__} "
            f"| PyTorch {torch.__version__} | GPU: 不可用，将使用 CPU"
        )
    print(f"[源码] {Path(ultralytics.__file__).resolve().parent.parent}")


def existing_file(path: str | Path, label: str, hint: str = "") -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        message = f"{label}不存在：{resolved}"
        if hint:
            message += f"\n提示：{hint}"
        raise FileNotFoundError(message)
    return resolved


def find_latest_best_weights(train_project: str | Path = DEFAULT_TRAIN_PROJECT) -> Path | None:
    """在 runs/train/*/weights/best.pt 中查找修改时间最新的训练权重。"""
    root = Path(train_project).expanduser()
    candidates: list[Path] = []
    if root.is_dir():
        for path in root.glob("*/weights/best.pt"):
            try:
                if path.is_file():
                    candidates.append(path)
            except OSError:
                continue
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item.stat().st_mtime_ns, item.as_posix())).resolve()


def resolve_trained_weights(preferred: str | Path | None = None, label: str = "模型权重") -> Path:
    """显式传入 --weights 时原样使用；否则自动取最近一次训练的 best.pt。"""
    if preferred is not None:
        return existing_file(preferred, label, "请通过 --weights 指定 best.pt。")
    latest = find_latest_best_weights()
    if latest is not None:
        return latest
    raise FileNotFoundError(
        f"未找到训练后的 best.pt（已搜索 {DEFAULT_TRAIN_PROJECT}\\*\\weights\\best.pt）。\n"
        "提示：请先运行 `python main.py train`，或用 --weights 指定权重文件。"
    )


def run_cli(function: Callable[[], int | None]) -> int:
    """统一处理用户输入/文件错误和 Ctrl+C，不隐藏未知异常的堆栈。"""
    setup_console()
    try:
        return int(function() or 0)
    except KeyboardInterrupt:
        print("\n已取消。")
        return 130
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"\n[错误] {exc}", file=sys.stderr)
        return 1
