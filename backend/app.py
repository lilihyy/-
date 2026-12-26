"""烟头检测 Web 后端（Flask）。

运行：
    C:\\Users\\imlgq\\.conda\\envs\\dl_320\\python.exe D:\\Deepseek_PCB\\backend\\app.py

接口：
    GET  /api/health
    GET  /api/stats
    POST /api/detection/predict       multipart: image, conf, iou, imgsz
    POST /api/detection/frame         multipart: image, conf, iou, imgsz（不写历史）
    GET  /api/records?limit=60
    GET  /api/detection/result/<id>
    DELETE /api/records
    GET  /uploads/<filename>
    GET  /results/<filename>
"""

from __future__ import annotations

import os
import ssl
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPSHandler, ProxyHandler, build_opener

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.serving import make_server

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
UPLOAD_DIR = Path(os.environ.get("CIGBUTT_UPLOAD_DIR", BACKEND_DIR / "uploads"))
RESULT_DIR = Path(os.environ.get("CIGBUTT_RESULT_DIR", BACKEND_DIR / "results"))
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_FRAME_BYTES = 8 * 1024 * 1024
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMGSZ = 640
SERVICE_NAME = "烟头检测 Flask API"
API_VERSION = "1.0.0"

from db import clear_records, get_record, get_stats, init_db, insert_record, list_records  # noqa: E402
from detector import SmokeDetector  # noqa: E402
from certs import ensure_certificate, get_lan_ipv4_addresses  # noqa: E402

HOST = os.environ.get("CIGBUTT_API_HOST", "0.0.0.0")
HTTPS_PORT = int(os.environ.get("CIGBUTT_HTTPS_PORT", "5443"))
HTTP_PORT = int(os.environ.get("CIGBUTT_HTTP_PORT", os.environ.get("CIGBUTT_API_PORT", "5000")))

STARTED_AT = time.time()
init_db()
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["JSON_AS_ASCII"] = False
app.json.ensure_ascii = False
CORS(app)

detector: SmokeDetector | None = None
startup_error: str | None = None
try:
    print(f"[{SERVICE_NAME}] 正在加载最新 YOLO26 烟头模型...", flush=True)
    detector = SmokeDetector()
    print(f"[{SERVICE_NAME}] 模型加载成功：{detector.weights_path}", flush=True)
except Exception as exc:  # 让服务仍可启动并在界面/健康接口中显示原因
    startup_error = str(exc)
    print(f"[{SERVICE_NAME}] 模型加载失败：{exc}", flush=True)


def _ok(data=None, message: str = "success"):
    return jsonify({"code": 200, "message": message, "data": data})


def _error(message: str, status: int = 400, data=None):
    return jsonify({"code": status, "message": message, "data": data}), status


def _model_or_error():
    if detector is None:
        return _error(f"模型未加载：{startup_error or '未知原因'}", 503)
    return None


def _inference_params():
    form = request.form
    try:
        conf = float(form.get("conf", DEFAULT_CONF))
        iou = float(form.get("iou", DEFAULT_IOU))
        imgsz = int(form.get("imgsz", DEFAULT_IMGSZ))
    except (TypeError, ValueError) as exc:
        raise ValueError("conf、iou、imgsz 必须是数字") from exc
    if not 0.0 <= conf <= 1.0:
        raise ValueError("conf 必须在 0~1 之间")
    if not 0.0 <= iou <= 1.0:
        raise ValueError("iou 必须在 0~1 之间")
    if not (160 <= imgsz <= 1280) or imgsz % 32 != 0:
        raise ValueError("imgsz 必须在 160~1280 之间，且能被 32 整除")
    return conf, iou, imgsz


def _health_payload() -> dict:
    uptime = round(time.time() - STARTED_AT, 1)
    info = detector.info() if detector is not None else None
    return {
        "service": SERVICE_NAME,
        "version": API_VERSION,
        "status": "online" if detector is not None else "degraded",
        "model_loaded": detector is not None,
        "model_error": startup_error,
        "model": info,
        "device": info["device"] if info else None,
        "classes": info["class_names"] if info else [],
        "uptime_seconds": uptime,
        "server_time": datetime.now().isoformat(timespec="seconds"),
        "access": _access_info(),
        "limits": {
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "default_conf": DEFAULT_CONF,
            "default_iou": DEFAULT_IOU,
            "default_imgsz": DEFAULT_IMGSZ,
        },
    }


def _access_info() -> dict:
    lan_urls = [f"https://{address}:{HTTPS_PORT}" for address in get_lan_ipv4_addresses()]
    return {
        "host": HOST,
        "https_port": HTTPS_PORT,
        "http_port": HTTP_PORT,
        "local_url": f"https://127.0.0.1:{HTTPS_PORT}",
        "http_redirect_url": f"http://127.0.0.1:{HTTP_PORT}",
        "lan_urls": lan_urls,
    }


@app.get("/api/health")
def health():
    payload = _health_payload()
    return _ok(payload, "ok" if payload["model_loaded"] else "model unavailable")


@app.get("/api/stats")
def stats():
    return _ok(get_stats())


@app.get("/api/routes")
def routes():
    return _ok(sorted({str(rule) for rule in app.url_map.iter_rules() if str(rule).startswith("/api/")}))


@app.post("/api/detection/predict")
def predict_image():
    unavailable = _model_or_error()
    if unavailable is not None:
        return unavailable
    if "image" not in request.files:
        return _error("缺少 image 文件字段")
    file = request.files["image"]
    if not file or not file.filename:
        return _error("请选择图片文件")
    original_name = Path(file.filename).name.strip()[:160]
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return _error("不支持的图片格式，仅支持 JPG、JPEG、PNG、BMP、WEBP")
    try:
        conf, iou, imgsz = _inference_params()
    except ValueError as exc:
        return _error(str(exc))

    record_id = uuid.uuid4().hex
    stored_name = f"{record_id}{suffix}"
    result_name = f"{record_id}_pred.jpg"
    upload_path = UPLOAD_DIR / stored_name
    result_path = RESULT_DIR / result_name
    try:
        file.save(upload_path)
        if not upload_path.is_file() or upload_path.stat().st_size == 0:
            raise ValueError("上传文件为空")
        if upload_path.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError("图片文件不能超过 16 MB")
        detection = detector.predict_file(upload_path, result_path, conf, iou, imgsz)
        data = {
            "id": record_id,
            "filename": original_name or stored_name,
            "image_url": f"/uploads/{stored_name}",
            "result_image_url": f"/results/{result_name}",
            "total_detections": len(detection["detections"]),
            "detections": detection["detections"],
            "inference_ms": detection["inference_ms"],
            "device": detection["device"],
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
        }
        insert_record(data)
        return _ok(data, "检测成功")
    except ValueError as exc:
        upload_path.unlink(missing_ok=True)
        result_path.unlink(missing_ok=True)
        return _error(str(exc))
    except Exception as exc:
        upload_path.unlink(missing_ok=True)
        result_path.unlink(missing_ok=True)
        app.logger.exception("image prediction failed")
        return _error(f"检测失败：{exc}", 500)


@app.post("/api/detection/frame")
def predict_frame():
    """浏览器摄像头实时检测：只返回检测结果，不保存上传帧、结果图或历史记录。"""
    unavailable = _model_or_error()
    if unavailable is not None:
        return unavailable
    if "image" not in request.files:
        return _error("缺少 image 文件字段")
    file = request.files["image"]
    if not file:
        return _error("缺少摄像头帧")
    raw = file.read(MAX_FRAME_BYTES + 1)
    if not raw:
        return _error("摄像头帧为空")
    if len(raw) > MAX_FRAME_BYTES:
        return _error("摄像头帧过大", 413)
    try:
        conf, iou, imgsz = _inference_params()
    except ValueError as exc:
        return _error(str(exc))
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return _error("摄像头帧无法解码")
    try:
        payload = detector.predict_frame(frame, conf, iou, imgsz)
        return _ok(payload, "ok")
    except Exception as exc:
        app.logger.exception("frame prediction failed")
        return _error(f"实时检测失败：{exc}", 500)


@app.get("/api/records")
def records():
    try:
        limit = min(max(int(request.args.get("limit", 60)), 1), 200)
    except (TypeError, ValueError):
        limit = 60
    return _ok(list_records(limit))


@app.delete("/api/records")
def remove_records():
    deleted = clear_records()
    return _ok({"deleted": deleted}, "历史记录已清空")


@app.get("/api/detection/result/<record_id>")
def detection_result(record_id: str):
    record = get_record(record_id)
    if record is None:
        return _error("检测记录不存在", 404)
    return _ok(record)


@app.get("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return send_from_directory(UPLOAD_DIR, filename)


@app.get("/results/<path:filename>")
def result_file(filename: str):
    return send_from_directory(RESULT_DIR, filename)


def _serve_frontend(path: str = ""):
    if path.startswith(("api/", "uploads/", "results/")):
        return _error("接口或资源不存在", 404)
    index = FRONTEND_DIST / "index.html"
    if index.is_file():
        if path and (FRONTEND_DIST / path).is_file():
            return send_from_directory(FRONTEND_DIST, path)
        return send_file(index)
    return _ok(
        {
            "service": SERVICE_NAME,
            "routes": ["/api/health", "/api/detection/predict", "/api/detection/frame", "/api/records"],
            "hint": "前端尚未构建。请运行 cd frontend && npm run build，或 npm run dev 使用 5173 端口。",
        },
        "烟头检测 Flask API 正常运行",
    )


def _http_redirect_app(environ, start_response):
    """旧 HTTP 地址自动跳转到 HTTPS，摄像头在 HTTPS 页面中才可用。"""
    host_header = environ.get("HTTP_HOST", "")
    try:
        hostname = urlsplit("//" + host_header).hostname or "127.0.0.1"
    except ValueError:
        hostname = "127.0.0.1"
    if ":" in hostname:
        hostname = f"[{hostname}]"
    location = f"https://{hostname}:{HTTPS_PORT}{environ.get('PATH_INFO', '/') or '/'}"
    query = environ.get("QUERY_STRING", "")
    if query:
        location += "?" + query
    body = f"Redirecting to {location}\n".encode("utf-8")
    start_response(
        "302 Found",
        [
            ("Location", location),
            ("Content-Type", "text/plain; charset=utf-8"),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
        ],
    )
    return [body]


def _open_browser_when_ready(
    host: str,
    port: int,
    browser_open=webbrowser.open,
    scheme: str = "https",
) -> None:
    """轮询健康接口，只有 Flask 已真正开始监听后才打开浏览器。"""
    browser_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    base_url = f"{scheme}://{browser_host}:{port}"
    probe = build_opener(ProxyHandler({}), HTTPSHandler(context=ssl._create_unverified_context()))
    for _ in range(240):
        try:
            with probe.open(f"{base_url}/api/health", timeout=1) as response:
                if response.status == 200:
                    browser_open(base_url)
                    return
        except Exception:
            time.sleep(0.25)


@app.get("/")
def index():
    return _serve_frontend()


@app.get("/<path:path>")
def frontend_route(path: str):
    return _serve_frontend(path)


@app.errorhandler(404)
def not_found(_error_obj):
    return _error("接口或资源不存在", 404)


@app.errorhandler(RequestEntityTooLarge)
def too_large(_error_obj):
    return _error("上传内容过大，图片文件不能超过 16 MB", 413)


if __name__ == "__main__":
    host = HOST
    try:
        cert_file, key_file = ensure_certificate()
    except Exception as exc:
        print("=" * 72)
        print(f"  [错误] HTTPS 证书准备失败：{exc}")
        print("  其他电脑要在浏览器中调用本机摄像头，Web 服务必须使用 HTTPS。")
        print("=" * 72)
        raise SystemExit(1)
    access = _access_info()
    print("=" * 72)
    print(f"  {SERVICE_NAME}")
    print(f"  本机访问（HTTPS）：{access['local_url']}")
    print(f"  旧 HTTP 地址：{access['http_redirect_url']}（自动跳转到 HTTPS）")
    if access["lan_urls"]:
        print("  同一 Wi-Fi/局域网的其他电脑访问：")
        for url in access["lan_urls"]:
            print(f"    {url}")
    else:
        print("  未检测到局域网 IPv4 地址，请确认电脑已连接 Wi-Fi 或有线网络。")
    if FRONTEND_DIST.joinpath("index.html").is_file():
        print("  前端页面：已就绪（由 Flask 托管）")
    else:
        print("  前端尚未构建：cd frontend && npm run dev  # http://127.0.0.1:5173")
    print("  首次打开自签名 HTTPS 会显示证书提示：点击“高级” -> “继续前往”。")
    print("  其他电脑首次使用摄像头时：在浏览器弹窗点击“允许”。")
    print("  Windows 防火墙弹窗请勾选“专用网络”并点击“允许访问”。")
    print(f"  HTTPS 端口 {HTTPS_PORT}；HTTP 端口 {HTTP_PORT} 仅用于跳转。")
    print("  按 Ctrl+C 停止服务")
    print("=" * 72)
    try:
        http_server = make_server(host, HTTP_PORT, _http_redirect_app, threaded=True)
    except OSError as exc:
        print(f"  [错误] HTTP 跳转端口 {HTTP_PORT} 启动失败：{exc}")
        raise SystemExit(1)
    threading.Thread(target=http_server.serve_forever, daemon=True, name="http-redirect").start()
    try:
        https_server = make_server(
            host,
            HTTPS_PORT,
            app,
            threaded=True,
            ssl_context=(str(cert_file), str(key_file)),
        )
    except OSError as exc:
        http_server.shutdown()
        http_server.server_close()
        print(f"  [错误] HTTPS 端口 {HTTPS_PORT} 启动失败：{exc}")
        raise SystemExit(1)
    if os.environ.get("CIGBUTT_OPEN_BROWSER", "").strip().lower() in {"1", "true", "yes"}:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(host, HTTPS_PORT),
            kwargs={"scheme": "https"},
            daemon=True,
        ).start()
    try:
        https_server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止服务...")
    finally:
        https_server.server_close()
        http_server.shutdown()
        http_server.server_close()
