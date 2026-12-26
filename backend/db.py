"""烟头检测历史记录的 SQLite 存储。"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date, timedelta
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CIGBUTT_DATA_DIR", BACKEND_DIR / "data"))
DB_PATH = Path(os.environ.get("CIGBUTT_DB_PATH", DATA_DIR / "records.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    image_url TEXT NOT NULL,
    result_image_url TEXT NOT NULL,
    total_detections INTEGER NOT NULL DEFAULT 0,
    detections_json TEXT NOT NULL DEFAULT '[]',
    inference_ms REAL NOT NULL DEFAULT 0,
    device TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    conf REAL NOT NULL,
    iou REAL NOT NULL,
    imgsz INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_records_created_at ON records(created_at DESC);
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with _connect() as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript(SCHEMA)


def _row_to_record(row: sqlite3.Row) -> dict:
    record = dict(row)
    try:
        record["detections"] = json.loads(record.pop("detections_json", "[]") or "[]")
    except json.JSONDecodeError:
        record["detections"] = []
    return record


def insert_record(data: dict) -> None:
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO records (
                id, filename, image_url, result_image_url, total_detections,
                detections_json, inference_ms, device, created_at, conf, iou, imgsz
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["id"],
                data["filename"],
                data["image_url"],
                data["result_image_url"],
                int(data["total_detections"]),
                json.dumps(data.get("detections", []), ensure_ascii=False),
                float(data["inference_ms"]),
                data.get("device", ""),
                data["created_at"],
                float(data.get("conf", 0.25)),
                float(data.get("iou", 0.45)),
                int(data.get("imgsz", 640)),
            ),
        )


def get_record(record_id: str) -> dict | None:
    with _connect() as connection:
        row = connection.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    return _row_to_record(row) if row is not None else None


def list_records(limit: int = 60) -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM records ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [_row_to_record(row) for row in rows]


def clear_records() -> int:
    with _connect() as connection:
        cursor = connection.execute("DELETE FROM records")
        return int(cursor.rowcount)


def get_stats() -> dict:
    today = date.today()
    start = today - timedelta(days=6)
    with _connect() as connection:
        totals = connection.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(total_detections), 0) AS boxes, "
            "COALESCE(AVG(inference_ms), 0) AS avg_ms FROM records"
        ).fetchone()
        today_count = connection.execute(
            "SELECT COUNT(*) FROM records WHERE substr(created_at, 1, 10) = ?",
            (today.isoformat(),),
        ).fetchone()[0]
        rows = connection.execute(
            "SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n, "
            "COALESCE(SUM(total_detections), 0) AS boxes FROM records "
            "WHERE substr(created_at, 1, 10) >= ? GROUP BY day",
            (start.isoformat(),),
        ).fetchall()

    buckets = {str(row["day"]): (int(row["n"]), int(row["boxes"])) for row in rows}
    daily = []
    for offset in range(7):
        day = (start + timedelta(days=offset)).isoformat()
        records_count, boxes_count = buckets.get(day, (0, 0))
        daily.append({"date": day, "records": records_count, "detections": boxes_count})
    return {
        "total_records": int(totals["n"]),
        "total_detections": int(totals["boxes"]),
        "avg_inference_ms": round(float(totals["avg_ms"]), 2),
        "today_records": int(today_count),
        "daily": daily,
    }

