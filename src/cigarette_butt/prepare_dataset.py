"""把原始 COCO 烟头检测数据集转换为 Ultralytics YOLO 检测格式。

只读取压缩包，不修改原始 zip：
  train / val: COCO JSON -> images/{split} + labels/{split}
  real_test:   仅复制图片（原始数据没有标注，不写入 data.yaml 的 val/test）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from .config import DEFAULT_DATA_ROOT, DEFAULT_DATA_YAML, DEFAULT_DATASET_ZIP
from .runtime import run_cli

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DatasetFormatError(ValueError):
    """原始数据集结构与预期不符。"""


def decode_member_name(info: zipfile.ZipInfo) -> str:
    """兼容没有 UTF-8 标记、以 GBK 保存中文文件名的 zip。"""
    name = info.filename
    if info.flag_bits & 0x800:
        return name.replace("\\", "/")
    try:
        return name.encode("cp437").decode("gbk").replace("\\", "/")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name.replace("\\", "/")


def _member_index(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = decode_member_name(info)
        if name in members:
            raise DatasetFormatError(f"压缩包中存在重名文件：{name}")
        members[name] = info
    return members


def _safe_parts(name: str, label: str) -> tuple[str, ...]:
    raw = str(name).replace("\\", "/")
    text = raw.strip("/")
    parts = tuple(part for part in text.split("/") if part not in ("", "."))
    if (
        not parts
        or raw.startswith("/")
        or (len(raw) > 1 and raw[1] == ":")
        or any(part == ".." or ":" in part or "\x00" in part for part in parts)
    ):
        raise DatasetFormatError(f"{label}包含不安全的相对路径：{name!r}")
    return parts


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DatasetFormatError(f"{label}必须是数字，实际为 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise DatasetFormatError(f"{label}不是有限数字：{value!r}")
    return number


def _positive_int(value: Any, label: str) -> int:
    number = _finite_number(value, label)
    if number <= 0 or not number.is_integer():
        raise DatasetFormatError(f"{label}必须是正整数，实际为 {value!r}")
    return int(number)


def _class_mapping(data: dict[str, Any], split: str) -> tuple[list[str], dict[Any, int]]:
    categories = data.get("categories")
    if not isinstance(categories, list) or not categories:
        raise DatasetFormatError(f"{split} 的 categories 为空或格式不正确")
    names: list[str] = []
    class_by_id: dict[Any, int] = {}
    for category in categories:
        if not isinstance(category, dict) or "id" not in category or "name" not in category:
            raise DatasetFormatError(f"{split} 的 category 缺少 id/name：{category!r}")
        category_id = category["id"]
        name = str(category["name"]).strip()
        if not name:
            raise DatasetFormatError(f"{split} 中存在空类别名")
        if category_id in class_by_id:
            raise DatasetFormatError(f"{split} 中存在重复 category id：{category_id!r}")
        if name in names:
            raise DatasetFormatError(f"{split} 中存在重复类别名：{name}")
        class_by_id[category_id] = len(names)
        names.append(name)
    return names, class_by_id


def _build_split_plan(
    zf: zipfile.ZipFile,
    members: dict[str, zipfile.ZipInfo],
    split: str,
) -> dict[str, Any]:
    """校验一个带标注的 split，并生成 YOLO 标签内容（不写文件）。"""
    marker = f"{split}/coco_annotations.json"
    matches = [name for name in members if name == marker or name.endswith("/" + marker)]
    if len(matches) != 1:
        raise DatasetFormatError(f"压缩包中应恰好有一个 {marker}，实际找到 {len(matches)} 个")
    json_member = matches[0]
    root_prefix = json_member[: -len(marker)]
    prefix = f"{root_prefix}{split}/images/"

    try:
        data = json.loads(zf.read(members[json_member]).decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetFormatError(f"{json_member} 不是有效的 UTF-8 JSON：{exc}") from exc
    if not isinstance(data, dict):
        raise DatasetFormatError(f"{json_member} 的顶层必须是 JSON 对象")

    names, class_by_id = _class_mapping(data, split)
    images = data.get("images")
    annotations = data.get("annotations")
    if not isinstance(images, list) or not images:
        raise DatasetFormatError(f"{split} 的 images 为空或格式不正确")
    if not isinstance(annotations, list):
        raise DatasetFormatError(f"{split} 的 annotations 不是列表")

    image_by_id: dict[Any, dict[str, Any]] = {}
    label_keys: set[str] = set()
    items: list[dict[str, Any]] = []

    for index, image in enumerate(images):
        if not isinstance(image, dict):
            raise DatasetFormatError(f"{split} 的 images[{index}] 不是对象")
        if "id" not in image or "file_name" not in image:
            raise DatasetFormatError(f"{split} 的 images[{index}] 缺少 id/file_name")
        image_id = image["id"]
        if image_id in image_by_id:
            raise DatasetFormatError(f"{split} 中存在重复 image id：{image_id!r}")
        width = _positive_int(image.get("width"), f"{split} 图片 {image.get('file_name')} 的 width")
        height = _positive_int(image.get("height"), f"{split} 图片 {image.get('file_name')} 的 height")
        rel_parts = _safe_parts(str(image["file_name"]), f"{split} 图片名")
        member = prefix + "/".join(rel_parts)
        if member not in members:
            raise DatasetFormatError(f"标注引用的图片不在压缩包中：{member}")

        label_rel = Path(*rel_parts[:-1]) / (PurePosixPath(rel_parts[-1]).stem + ".txt")
        label_key = label_rel.as_posix().casefold()
        if label_key in label_keys:
            raise DatasetFormatError(f"{split} 中多个图片对应同一个标签文件：{label_rel.as_posix()}")
        label_keys.add(label_key)

        image_rel = Path(*rel_parts)
        record = {
            "image_rel": image_rel,
            "label_rel": label_rel,
            "member": member,
            "width": width,
            "height": height,
            "lines": [],
        }
        image_by_id[image_id] = record
        items.append(record)

    # 核对图片可解码且真实尺寸与 COCO 声明一致，避免归一化坐标错位。
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("缺少 Pillow，请先执行 pip install -r requirements.txt") from exc
    for record in items:
        try:
            with zf.open(members[record["member"]]) as stream, Image.open(stream) as image:
                actual_size = image.size
        except Exception as exc:
            raise DatasetFormatError(f"图片无法读取：{record['member']}（{exc}）") from exc
        expected_size = (record["width"], record["height"])
        if actual_size != expected_size:
            raise DatasetFormatError(
                f"{record['member']} 实际尺寸 {actual_size} 与 COCO 声明 {expected_size} 不一致"
            )

    class_counts = [0] * len(names)
    clipped_boxes = 0
    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, dict):
            raise DatasetFormatError(f"{split} 的 annotations[{index}] 不是对象")
        image_id = annotation.get("image_id")
        record = image_by_id.get(image_id)
        if record is None:
            raise DatasetFormatError(f"{split} 的 annotations[{index}] 指向不存在的 image_id {image_id!r}")
        category_id = annotation.get("category_id")
        if category_id not in class_by_id:
            raise DatasetFormatError(
                f"{split} 的 annotations[{index}] 使用未知 category_id {category_id!r}"
            )
        bbox = annotation.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise DatasetFormatError(f"{split} 的 annotations[{index}].bbox 必须是 [x,y,w,h]")
        x, y = _finite_number(bbox[0], f"{split} bbox.x"), _finite_number(bbox[1], f"{split} bbox.y")
        w, h = _finite_number(bbox[2], f"{split} bbox.w"), _finite_number(bbox[3], f"{split} bbox.h")
        if w <= 0 or h <= 0:
            raise DatasetFormatError(f"{split} 的 annotations[{index}] 宽高必须大于 0：{bbox!r}")

        width, height = record["width"], record["height"]
        raw = (x, y, x + w, y + h)
        x1 = max(0.0, min(x, width))
        y1 = max(0.0, min(y, height))
        x2 = max(0.0, min(x + w, width))
        y2 = max(0.0, min(y + h, height))
        if any(abs(a - min(max(a, 0.0), size)) > 1e-9 for a, size in zip(raw, (width, height, width, height))):
            clipped_boxes += 1
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            raise DatasetFormatError(
                f"{split} 的 annotations[{index}] 裁剪后无效：bbox={bbox!r}, 图片={record['member']}"
            )

        class_index = class_by_id[category_id]
        center_x = (x1 + x2) / 2.0 / width
        center_y = (y1 + y2) / 2.0 / height
        box_w = (x2 - x1) / width
        box_h = (y2 - y1) / height
        record["lines"].append(
            f"{class_index} {center_x:.6f} {center_y:.6f} {box_w:.6f} {box_h:.6f}"
        )
        class_counts[class_index] += 1

    for record in items:
        record.pop("width", None)
        record.pop("height", None)

    empty_labels = sum(1 for record in items if not record["lines"])
    stats = {
        "images": len(items),
        "annotations": len(annotations),
        "boxes": sum(class_counts),
        "empty_labels": empty_labels,
        "clipped_boxes": clipped_boxes,
        "class_counts": {name: class_counts[i] for i, name in enumerate(names)},
    }
    return {"class_names": names, "items": items, "stats": stats, "root_prefix": root_prefix}


def _real_test_plan(members: dict[str, zipfile.ZipInfo], root_prefix: str) -> dict[str, Any] | None:
    prefix = f"{root_prefix}real_test/"
    if not any(name.startswith(prefix) for name in members):
        return None
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for member in sorted(members):
        if not member.startswith(prefix):
            continue
        rel = member[len(prefix) :]
        if not rel:
            continue
        parts = _safe_parts(rel, "real_test 图片名")
        if PurePosixPath(parts[-1]).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image_rel = Path(*parts)
        key = image_rel.as_posix().casefold()
        if key in seen:
            raise DatasetFormatError(f"real_test 中存在大小写冲突的文件：{image_rel.as_posix()}")
        seen.add(key)
        items.append({"member": member, "image_rel": image_rel})
    return {"items": items, "stats": {"images": len(items), "labels": 0}}


def _copy_member(zf: zipfile.ZipFile, member: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)


def _write_split(zf: zipfile.ZipFile, staging: Path, split: str, plan: dict[str, Any]) -> None:
    for item in plan["items"]:
        _copy_member(zf, item["member"], staging / "images" / split / item["image_rel"])
        label_path = staging / "labels" / split / item["label_rel"]
        label_path.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(item["lines"])
        label_path.write_text(text + ("\n" if text else ""), encoding="ascii", newline="\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _render_data_yaml(root: Path, names: list[str]) -> str:
    lines = [
        "# 由 prepare_dataset.py 自动生成；移动数据后请重新运行 prepare。",
        f"path: {json.dumps(root.as_posix(), ensure_ascii=False)}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names)}",
        "names:",
    ]
    lines.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}" for index, name in enumerate(names))
    return "\n".join(lines) + "\n"


def prepare_dataset(
    zip_path: str | Path,
    output_root: str | Path = DEFAULT_DATA_ROOT,
    data_yaml: str | Path = DEFAULT_DATA_YAML,
    *,
    overwrite: bool = False,
    include_real_test: bool = True,
) -> dict[str, Any]:
    """转换数据集并返回 dataset_info.json 的内容。"""
    archive = Path(zip_path).expanduser().resolve()
    root = Path(output_root).expanduser().resolve()
    yaml_path = Path(data_yaml).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"数据集压缩包不存在：{archive}")
    if root.exists() and not root.is_dir():
        raise FileExistsError(f"输出路径已存在且不是文件夹：{root}")

    existing_nonempty = root.is_dir() and any(root.iterdir())
    if existing_nonempty:
        if not overwrite:
            raise FileExistsError(f"输出目录非空：{root}\n确认重建请加 --overwrite。")
        if not (root / "dataset_info.json").is_file():
            raise RuntimeError(
                f"输出目录不是本脚本生成的数据集，拒绝删除：{root}\n请换一个 --output 或手动处理该目录。"
            )

    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".cigbutt_prepare_", dir=root.parent))
    try:
        try:
            zf = zipfile.ZipFile(archive)
        except zipfile.BadZipFile as exc:
            raise DatasetFormatError(f"不是有效的 zip 文件：{archive}") from exc
        with zf:
            members = _member_index(zf)
            train_plan = _build_split_plan(zf, members, "train")
            val_plan = _build_split_plan(zf, members, "val")
            if train_plan["root_prefix"] != val_plan["root_prefix"]:
                raise DatasetFormatError("train 与 val 不在压缩包的同一数据集目录下")
            if train_plan["class_names"] != val_plan["class_names"]:
                raise DatasetFormatError(
                    f"train/val 的类别不一致：{train_plan['class_names']} != {val_plan['class_names']}"
                )

            names = train_plan["class_names"]
            _write_split(zf, staging, "train", train_plan)
            _write_split(zf, staging, "val", val_plan)

            real_plan = (
                _real_test_plan(members, train_plan["root_prefix"]) if include_real_test else None
            )
            if real_plan is not None:
                for item in real_plan["items"]:
                    _copy_member(zf, item["member"], staging / "images" / "real_test" / item["image_rel"])

            license_member = f"{train_plan['root_prefix']}license_agreement.txt"
            license_copied = False
            if license_member in members:
                _copy_member(zf, license_member, staging / "license_agreement.txt")
                license_copied = True

        info: dict[str, Any] = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "archive": {
                "path": str(archive),
                "size_bytes": archive.stat().st_size,
                "sha256": _sha256(archive),
            },
            "root": str(root),
            "classes": names,
            "splits": {"train": train_plan["stats"], "val": val_plan["stats"]},
            "unlabeled": (
                {
                    "real_test": {
                        **real_plan["stats"],
                        "note": "原始数据未提供标注，仅用于定性演示；不参与训练或 mAP 评估。",
                    }
                }
                if real_plan is not None
                else {}
            ),
            "license_file_copied": license_copied,
        }
        (staging / "dataset_info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        if root.exists():
            if any(root.iterdir()):
                shutil.rmtree(root)
            else:
                root.rmdir()
        os.replace(staging, root)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(_render_data_yaml(root, names), encoding="utf-8")
    return info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把烟头检测 COCO 数据集转换为 YOLO 格式（生成 images/labels 与 data.yaml）"
    )
    parser.add_argument("--zip", dest="zip_path", type=Path, default=DEFAULT_DATASET_ZIP, help="原始数据集 zip")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT, help="转换后的数据集根目录")
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_YAML, help="输出 YOLO data.yaml")
    parser.add_argument("--overwrite", action="store_true", help="覆盖本脚本之前生成的数据集")
    parser.add_argument(
        "--no-real-test", dest="include_real_test", action="store_false", help="不复制无标注 real_test 图片"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def _run() -> int:
        print(f"[1/2] 读取并校验压缩包：{args.zip_path}")
        info = prepare_dataset(
            args.zip_path,
            args.output,
            args.data_yaml,
            overwrite=args.overwrite,
            include_real_test=args.include_real_test,
        )
        print("[2/2] 生成 YOLO 数据与配置完成")
        for split in ("train", "val"):
            stats = info["splits"][split]
            print(
                f"  {split:<5}: {stats['images']} 张图片, {stats['boxes']} 个框, "
                f"空标签 {stats['empty_labels']}, 裁剪越界框 {stats['clipped_boxes']}"
            )
        for split, stats in info.get("unlabeled", {}).items():
            print(f"  {split:<9}: {stats['images']} 张图片（无标注，仅演示）")
        print(f"  类别: {info['classes']}")
        print(f"  数据目录: {Path(info['root'])}")
        print(f"  YAML: {Path(args.data_yaml).expanduser().resolve()}")
        return 0

    return run_cli(_run)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
