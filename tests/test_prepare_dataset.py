"""不依赖 GPU/torch 的数据转换单元测试。"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cigarette_butt.prepare_dataset import DatasetFormatError, prepare_dataset  # noqa: E402


def _jpg(width: int = 100, height: int = 80) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (190, 120, 70)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _make_archive(path: Path, *, bad_bbox: bool = False) -> None:
    root = "烟头检测数据集/"
    train = {
        "images": [
            {"id": 10, "file_name": "a.jpg", "width": 100, "height": 80},
            {"id": 20, "file_name": "b.jpg", "width": 100, "height": 80},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 10,
                "category_id": 7,
                "bbox": [0, 0, 0, 0] if bad_bbox else [-10, -5, 50, 40],
            }
        ],
        "categories": [{"id": 7, "name": "cig_butt", "supercategory": "litter"}],
    }
    val = {
        "images": [{"id": 99, "file_name": "c.jpg", "width": 100, "height": 80}],
        "annotations": [{"id": 5, "image_id": 99, "category_id": 5, "bbox": [20, 10, 30, 20]}],
        "categories": [{"id": 5, "name": "cig_butt", "supercategory": "litter"}],
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(root + "license_agreement.txt", "test license")
        archive.writestr(root + "train/coco_annotations.json", json.dumps(train))
        archive.writestr(root + "val/coco_annotations.json", json.dumps(val))
        for split in ("train", "val"):
            for name in ("a", "b", "c"):
                archive.writestr(root + f"{split}/images/{name}.jpg", _jpg())
        archive.writestr(root + "real_test/real_1.jpg", _jpg())


class PrepareDatasetTests(unittest.TestCase):
    def test_converts_coco_to_yolo_and_generates_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            archive = base / "dataset.zip"
            output = base / "prepared"
            data_yaml = base / "configs" / "data.yaml"
            _make_archive(archive)

            info = prepare_dataset(archive, output, data_yaml)

            self.assertEqual(info["classes"], ["cig_butt"])
            self.assertEqual(info["splits"]["train"]["images"], 2)
            self.assertEqual(info["splits"]["train"]["boxes"], 1)
            self.assertEqual(info["splits"]["train"]["empty_labels"], 1)
            self.assertEqual(info["splits"]["train"]["clipped_boxes"], 1)
            self.assertEqual(info["splits"]["val"]["boxes"], 1)
            self.assertEqual(info["unlabeled"]["real_test"]["images"], 1)
            self.assertTrue((output / "images/train/a.jpg").is_file())
            self.assertTrue((output / "images/real_test/real_1.jpg").is_file())
            self.assertTrue((output / "license_agreement.txt").is_file())
            self.assertEqual((output / "labels/train/b.txt").read_text(encoding="ascii"), "")

            # 越界框裁到边界后：cx=20/100, cy=17.5/80, w=40/100, h=35/80
            self.assertEqual(
                (output / "labels/train/a.txt").read_text(encoding="ascii"),
                "0 0.200000 0.218750 0.400000 0.437500\n",
            )
            self.assertEqual(
                (output / "labels/val/c.txt").read_text(encoding="ascii"),
                "0 0.350000 0.250000 0.300000 0.250000\n",
            )
            config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
            self.assertEqual(config["path"], output.resolve().as_posix())
            self.assertEqual(config["train"], "images/train")
            self.assertEqual(config["val"], "images/val")
            # YAML 中映射 {0: "cig_butt"} 与列表 ["cig_butt"] 对 Ultralytics 等价
            self.assertEqual(config["names"], {0: "cig_butt"})
            self.assertEqual(config["nc"], 1)
            self.assertNotIn("test", config)

    def test_overwrite_requires_flag_and_owned_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            archive = base / "dataset.zip"
            output = base / "prepared"
            data_yaml = base / "data.yaml"
            _make_archive(archive)
            prepare_dataset(archive, output, data_yaml)

            with self.assertRaises(FileExistsError):
                prepare_dataset(archive, output, data_yaml)
            # 确认带 --overwrite 语义的调用可以重建脚本自己生成的数据集
            info = prepare_dataset(archive, output, data_yaml, overwrite=True)
            self.assertEqual(info["splits"]["train"]["boxes"], 1)

            foreign = base / "foreign"
            foreign.mkdir()
            (foreign / "keep.txt").write_text("do not delete", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                prepare_dataset(archive, foreign, data_yaml, overwrite=True)
            self.assertEqual((foreign / "keep.txt").read_text(encoding="utf-8"), "do not delete")

    def test_invalid_bbox_fails_without_leaving_partial_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            archive = base / "dataset.zip"
            output = base / "prepared"
            _make_archive(archive, bad_bbox=True)
            with self.assertRaises(DatasetFormatError):
                prepare_dataset(archive, output, base / "data.yaml")
            self.assertFalse(output.exists())
            self.assertEqual(list(base.glob(".cigbutt_prepare_*")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
