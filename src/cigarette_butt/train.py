"""使用本地 YOLO26s 预训练权重训练烟头检测模型。

训练参数集中在 configs/train.yaml；每次运行 train 时自动读取。
命令行参数只临时覆盖本次运行，不会改写 YAML 文件。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_DATA_YAML,
    DEFAULT_TRAIN_CONFIG,
    DEFAULT_TRAIN_NAME,
    DEFAULT_TRAIN_PROJECT,
    DEFAULT_WEIGHTS,
    PROJECT_ROOT,
)
from .runtime import existing_file, load_yolo, run_cli, runtime_banner

TRAIN_CONFIG_DEFAULTS: dict[str, Any] = {
    # 数据与模型
    "data": DEFAULT_DATA_YAML,
    "model": str(DEFAULT_WEIGHTS),
    # 训练核心
    "epochs": 100,
    "imgsz": 640,
    "batch": 4,
    "workers": 4,
    "device": None,
    "optimizer": "auto",
    "lr0": None,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "cos_lr": False,
    "patience": 30,
    "seed": 42,
    "deterministic": True,
    "amp": True,
    "cache": False,
    "plots": True,
    "pretrained": True,
    "close_mosaic": 10,
    "fraction": 1.0,
    # 数据增强
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    # 续训
    "resume": None,
}
_INT_KEYS = ("epochs", "imgsz", "batch", "workers", "patience", "seed", "close_mosaic")
_FLOAT_KEYS = (
    "lrf",
    "momentum",
    "weight_decay",
    "warmup_epochs",
    "fraction",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "mosaic",
    "mixup",
    "copy_paste",
)
_BOOL_KEYS = ("deterministic", "amp", "cache", "plots", "pretrained", "cos_lr")


def _as_project_path(value: Any, key: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"训练配置项 {key} 必须是非空路径字符串")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_train_settings(path: str | Path = DEFAULT_TRAIN_CONFIG) -> dict[str, Any]:
    """读取并校验 train.yaml；未写的键使用内置默认值。"""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("缺少 PyYAML，请先执行 pip install -r requirements.txt") from exc
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"训练配置文件不存在：{config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"训练配置文件不是有效的 YAML：{config_path}\n{exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"训练配置文件顶层必须是键值对：{config_path}")
    unknown = sorted(set(raw) - set(TRAIN_CONFIG_DEFAULTS))
    if unknown:
        raise ValueError(
            f"训练配置中有不支持的参数：{', '.join(map(str, unknown))}。"
            f"可用参数：{', '.join(TRAIN_CONFIG_DEFAULTS)}"
        )
    settings = {**TRAIN_CONFIG_DEFAULTS, **raw}

    for key in _INT_KEYS:
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"训练配置 {key} 必须是整数，当前为 {value!r}（来自 {config_path}）")
    for key in _FLOAT_KEYS:
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"训练配置 {key} 必须是数字，当前为 {value!r}（来自 {config_path}）")
        settings[key] = float(value)
    lr0 = settings["lr0"]
    if lr0 is not None:
        if isinstance(lr0, bool) or not isinstance(lr0, (int, float)) or not math.isfinite(float(lr0)):
            raise ValueError(f"训练配置 lr0 必须是数字或 null，当前为 {lr0!r}（来自 {config_path}）")
        settings["lr0"] = float(lr0)
    for key in _BOOL_KEYS:
        if not isinstance(settings[key], bool):
            raise ValueError(f"训练配置 {key} 必须是 true 或 false，当前为 {settings[key]!r}（来自 {config_path}）")

    device = settings["device"]
    if device is not None and (isinstance(device, bool) or not isinstance(device, (int, str))):
        raise ValueError(f"训练配置 device 必须是 GPU 编号、字符串（如 cpu）或 null，当前为 {device!r}")
    if not isinstance(settings["optimizer"], str) or not settings["optimizer"].strip():
        raise ValueError("训练配置 optimizer 必须是非空字符串，例如 auto、SGD、AdamW")

    settings["data"] = _as_project_path(settings["data"], "data")
    model_value = settings["model"]
    if not isinstance(model_value, (str, Path)) or not str(model_value).strip():
        raise ValueError("训练配置 model 必须是非空字符串")
    model_text = str(model_value).strip()
    model_path = Path(model_text).expanduser()
    if model_path.is_absolute() or "/" in model_text or "\\" in model_text:
        settings["model"] = str(model_path if model_path.is_absolute() else (PROJECT_ROOT / model_path).resolve())
    else:
        settings["model"] = model_text
    if settings["resume"] is not None:
        settings["resume"] = _as_project_path(settings["resume"], "resume")
    return settings


def build_parser(settings: dict[str, Any], config_path: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="训练烟头检测模型（YOLO26s，单类别 cig_butt）。参数来自 configs/train.yaml，命令行可临时覆盖。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    model_group = parser.add_argument_group("模型与数据")
    model_group.add_argument("--config", type=Path, default=config_path, help="训练参数 YAML 文件")
    model_group.add_argument("--data", type=Path, default=settings["data"], help="YOLO data.yaml")
    model_group.add_argument("--model", default=str(settings["model"]), help="预训练权重或模型 yaml")

    train_group = parser.add_argument_group("训练核心")
    train_group.add_argument("--epochs", type=int, default=settings["epochs"], help="训练轮数")
    train_group.add_argument("--imgsz", type=int, default=settings["imgsz"], help="输入尺寸，需为 32 的倍数")
    train_group.add_argument("--batch", type=int, default=settings["batch"], help="批大小；4GB 显存不足时改小")
    train_group.add_argument("--workers", type=int, default=settings["workers"], help="DataLoader 进程数")
    train_group.add_argument("--device", default=settings["device"], help="GPU 编号、cpu，或 null 自动选择")
    train_group.add_argument("--optimizer", default=settings["optimizer"], help="优化器，如 auto、SGD、AdamW")
    train_group.add_argument("--lr0", type=float, default=settings["lr0"], help="初始学习率；null 为自动")
    train_group.add_argument("--lrf", type=float, default=settings["lrf"], help="末端学习率比例")
    train_group.add_argument("--momentum", type=float, default=settings["momentum"])
    train_group.add_argument("--weight-decay", type=float, default=settings["weight_decay"])
    train_group.add_argument("--warmup-epochs", type=float, default=settings["warmup_epochs"])
    train_group.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=settings["cos_lr"], help="余弦学习率")
    train_group.add_argument("--patience", type=int, default=settings["patience"], help="早停耐心轮数")
    train_group.add_argument("--seed", type=int, default=settings["seed"], help="随机种子")
    train_group.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=settings["deterministic"]
    )
    train_group.add_argument("--amp", action=argparse.BooleanOptionalAction, default=settings["amp"], help="混合精度")
    train_group.add_argument("--cache", action=argparse.BooleanOptionalAction, default=settings["cache"], help="缓存图像")
    train_group.add_argument("--plots", action=argparse.BooleanOptionalAction, default=settings["plots"], help="保存图表")
    train_group.add_argument(
        "--pretrained", action=argparse.BooleanOptionalAction, default=settings["pretrained"], help="使用预训练权重"
    )
    train_group.add_argument("--close-mosaic", type=int, default=settings["close_mosaic"], help="最后 N 轮关闭 Mosaic")
    train_group.add_argument("--fraction", type=float, default=settings["fraction"], help="训练数据比例，正式训练为 1.0")

    aug_group = parser.add_argument_group("数据增强")
    aug_group.add_argument("--hsv-h", type=float, default=settings["hsv_h"])
    aug_group.add_argument("--hsv-s", type=float, default=settings["hsv_s"])
    aug_group.add_argument("--hsv-v", type=float, default=settings["hsv_v"])
    aug_group.add_argument("--degrees", type=float, default=settings["degrees"])
    aug_group.add_argument("--translate", type=float, default=settings["translate"])
    aug_group.add_argument("--scale", type=float, default=settings["scale"])
    aug_group.add_argument("--shear", type=float, default=settings["shear"])
    aug_group.add_argument("--perspective", type=float, default=settings["perspective"])
    aug_group.add_argument("--flipud", type=float, default=settings["flipud"])
    aug_group.add_argument("--fliplr", type=float, default=settings["fliplr"])
    aug_group.add_argument("--mosaic", type=float, default=settings["mosaic"])
    aug_group.add_argument("--mixup", type=float, default=settings["mixup"])
    aug_group.add_argument("--copy-paste", type=float, default=settings["copy_paste"])

    output_group = parser.add_argument_group("输出与续训")
    output_group.add_argument("--project", type=Path, default=DEFAULT_TRAIN_PROJECT, help="训练输出父目录")
    output_group.add_argument("--name", default=DEFAULT_TRAIN_NAME, help="本次实验名称")
    output_group.add_argument(
        "--exist-ok", action=argparse.BooleanOptionalAction, default=False, help="允许复用同名输出目录（会覆盖旧文件）"
    )
    output_group.add_argument("--resume", type=Path, default=settings["resume"], help="从某次训练的 last.pt 续训")
    return parser


def _config_path_from_argv(argv: list[str]) -> Path:
    """先单独解析 --config，再用它提供的值构造完整参数解析器。"""
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    known, _ = preliminary.parse_known_args(argv)
    return Path(known.config).expanduser().resolve()


def _float_metrics(metrics: Any) -> dict[str, float]:
    result: dict[str, float] = {}
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            try:
                result[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
    return result


def main(argv: list[str] | None = None) -> int:
    def _run() -> int:
        argv_list = list(sys.argv[1:] if argv is None else argv)
        config_path = _config_path_from_argv(argv_list)
        settings = load_train_settings(config_path)
        args = build_parser(settings, config_path).parse_args(argv_list)

        YOLO, ultralytics = load_yolo()
        runtime_banner(ultralytics)
        print(f"[配置] {config_path}（修改 YAML 后重新运行即可生效）")
        requested: dict[str, Any] = {
            "config": str(config_path),
            **{
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in vars(args).items()
                if key != "config"
            },
        }

        if args.resume is not None:
            resume_path = existing_file(args.resume, "续训检查点", "请传入某次训练的 weights/last.pt。")
            print(f"[续训] 加载 {resume_path}")
            model = YOLO(str(resume_path))
            model.train(resume=True)
        else:
            data_path = existing_file(
                args.data,
                "数据配置",
                "请先运行 `python main.py prepare` 生成数据集与 configs/data.yaml。",
            )
            model_source = args.model
            candidate = Path(model_source).expanduser()
            if candidate.is_absolute() or "/" in model_source or "\\" in model_source:
                model_source = str(
                    existing_file(
                        candidate,
                        "预训练权重/模型配置",
                        "检查训练配置里的 model 或命令行 --model；默认权重为 D:\\PCB-Vision\\weights\\yolo26s.pt。",
                    )
                )
            if not (1 <= args.epochs <= 10000):
                raise ValueError("epochs 必须在 1~10000 之间")
            if args.imgsz < 160 or args.imgsz % 32 != 0:
                raise ValueError("imgsz 必须是不小于 160 且能被 32 整除的整数")
            if not (0 < args.fraction <= 1.0):
                raise ValueError("fraction 必须在 (0, 1] 之间")
            if args.batch == 0 or args.batch < -1:
                raise ValueError("batch 必须是正整数，或 -1 表示自动批大小")
            if args.workers < 0 or args.patience < 0 or args.close_mosaic < 0:
                raise ValueError("workers、patience、close_mosaic 不能为负数")
            if args.lr0 is not None and args.lr0 <= 0:
                raise ValueError("lr0 必须大于 0，或设为 null 使用自动学习率")

            requested["data"] = str(data_path)
            requested["model"] = model_source
            print(f"[数据] {data_path}")
            print(f"[权重] {model_source}")
            model = YOLO(model_source)
            train_kwargs: dict[str, Any] = {
                "data": str(data_path),
                "epochs": args.epochs,
                "imgsz": args.imgsz,
                "batch": args.batch,
                "workers": args.workers,
                "project": str(args.project.expanduser().resolve()),
                "name": args.name,
                "exist_ok": args.exist_ok,
                "pretrained": args.pretrained,
                "optimizer": args.optimizer,
                "patience": args.patience,
                "seed": args.seed,
                "fraction": args.fraction,
                "close_mosaic": args.close_mosaic,
                "cache": args.cache,
                "amp": args.amp,
                "plots": args.plots,
                "lrf": args.lrf,
                "momentum": args.momentum,
                "weight_decay": args.weight_decay,
                "warmup_epochs": args.warmup_epochs,
                "cos_lr": args.cos_lr,
                "deterministic": args.deterministic,
                "hsv_h": args.hsv_h,
                "hsv_s": args.hsv_s,
                "hsv_v": args.hsv_v,
                "degrees": args.degrees,
                "translate": args.translate,
                "scale": args.scale,
                "shear": args.shear,
                "perspective": args.perspective,
                "flipud": args.flipud,
                "fliplr": args.fliplr,
                "mosaic": args.mosaic,
                "mixup": args.mixup,
                "copy_paste": args.copy_paste,
            }
            if args.device is not None:
                train_kwargs["device"] = args.device
            if args.lr0 is not None:
                train_kwargs["lr0"] = args.lr0
            requested["cache"] = args.cache
            requested["plots"] = args.plots
            requested["pretrained"] = args.pretrained
            print(
                f"[训练] epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, "
                f"workers={args.workers}, optimizer={args.optimizer}, lr0={args.lr0}, "
                f"device={args.device}, fraction={args.fraction}"
            )
            model.train(**train_kwargs)

        trainer = getattr(model, "trainer", None)
        if trainer is None or getattr(trainer, "save_dir", None) is None:
            raise RuntimeError("训练未返回有效的 trainer.save_dir，无法定位输出权重")
        save_dir = Path(trainer.save_dir).resolve()
        best = save_dir / "weights" / "best.pt"
        last = save_dir / "weights" / "last.pt"
        summary = {
            "status": "finished",
            "ultralytics_version": getattr(ultralytics, "__version__", "unknown"),
            "save_dir": str(save_dir),
            "best_weights": str(best) if best.is_file() else None,
            "last_weights": str(last) if last.is_file() else None,
            "requested": requested,
            "final_metrics": _float_metrics(getattr(trainer, "metrics", None)),
        }
        (save_dir / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n[完成] 训练输出目录：{save_dir}")
        print(f"  best.pt: {best if best.is_file() else '未生成（请检查验证指标）'}")
        print(f"  last.pt: {last if last.is_file() else '未生成'}")
        print("  下一步可运行：python main.py val")
        return 0

    return run_cli(_run)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
