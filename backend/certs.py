"""为局域网 HTTPS 自动生成本机自签名证书。

其他电脑的浏览器只有在 HTTPS 页面中才允许调用摄像头；证书包含 localhost、
127.0.0.1 和本机当前局域网 IP，网络变化时会自动重新生成。
"""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import socket
import subprocess
from datetime import datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent


def get_lan_ipv4_addresses() -> list[str]:
    """获取本机非回环 IPv4 地址，优先返回默认路由使用的地址。"""
    addresses: list[str] = []

    def add(value: str) -> None:
        try:
            address = ipaddress.ip_address(value)
        except ValueError:
            return
        if address.version != 4 or address.is_loopback or address.is_link_local or address.is_unspecified:
            return
        if value not in addresses:
            addresses.append(value)

    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("8.8.8.8", 80))
            add(probe.getsockname()[0])
        finally:
            probe.close()
    except OSError:
        pass

    try:
        for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            add(item[4][0])
    except OSError:
        pass
    return addresses


def _find_openssl() -> Path | None:
    configured = os.environ.get("CIGBUTT_OPENSSL", "").strip()
    candidates: list[str | Path] = []
    if configured:
        candidates.append(configured)
    on_path = shutil.which("openssl")
    if on_path:
        candidates.append(on_path)
    git = shutil.which("git")
    if git:
        git_root = Path(git).resolve().parent.parent
        for rel in ("usr/bin/openssl.exe", "mingw64/bin/openssl.exe", "ucrt64/bin/openssl.exe", "bin/openssl.exe"):
            candidates.append(git_root / rel)
    candidates.extend(
        [
            r"D:\APP\git\Git\usr\bin\openssl.exe",
            r"C:\Program Files\Git\usr\bin\openssl.exe",
            r"C:\Program Files\Git\mingw64\bin\openssl.exe",
        ]
    )
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file():
            return path
    return None


def _desired_names() -> list[str]:
    names = ["localhost", "127.0.0.1"]
    for address in get_lan_ipv4_addresses():
        if address not in names:
            names.append(address)
    for extra in os.environ.get("CIGBUTT_LAN_HOSTS", "").split(","):
        extra = extra.strip()
        if extra and extra not in names:
            names.append(extra)
    return names


def ensure_certificate(cert_dir: str | Path | None = None) -> tuple[Path, Path]:
    """返回 (cert_file, key_file)；缺少证书或局域网地址变化时自动重建。"""
    if cert_dir is None:
        cert_dir = os.environ.get("CIGBUTT_CERT_DIR", BACKEND_DIR / "certs")
    directory = Path(cert_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cert_file = directory / "server.crt"
    key_file = directory / "server.key"
    meta_file = directory / "cert_meta.json"
    names = _desired_names()
    if cert_file.is_file() and key_file.is_file() and meta_file.is_file():
        try:
            previous = json.loads(meta_file.read_text(encoding="utf-8"))
            if set(previous.get("names", [])) == set(names) and cert_file.stat().st_size > 0 and key_file.stat().st_size > 0:
                return cert_file, key_file
        except (OSError, json.JSONDecodeError):
            pass

    openssl = _find_openssl()
    if openssl is None:
        raise RuntimeError(
            "生成 HTTPS 证书需要 OpenSSL，但没有找到。请安装 Git for Windows（自带 OpenSSL），"
            "或安装 OpenSSL 并加入 PATH；也可设置环境变量 CIGBUTT_OPENSSL 指向 openssl.exe。"
        )

    dns_names: list[str] = []
    ip_names: list[str] = []
    for name in names:
        try:
            ipaddress.ip_address(name)
        except ValueError:
            dns_names.append(name)
        else:
            ip_names.append(name)

    alt_lines = [f"DNS.{i + 1} = {name}" for i, name in enumerate(dns_names)]
    alt_lines += [f"IP.{i + 1} = {name}" for i, name in enumerate(ip_names)]
    config_file = directory / "openssl.cnf"
    config_file.write_text(
        "\n".join(
            [
                "[req]",
                "default_bits = 2048",
                "prompt = no",
                "default_md = sha256",
                "distinguished_name = dn",
                "x509_extensions = v3_req",
                "[dn]",
                "CN = Cigbutt Vision Local Server",
                "O = Cigbutt Vision",
                "[v3_req]",
                "basicConstraints = CA:FALSE",
                "keyUsage = digitalSignature, keyEncipherment",
                "extendedKeyUsage = serverAuth",
                "subjectAltName = @alt_names",
                "[alt_names]",
                *alt_lines,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    new_cert = directory / "server.new.crt"
    new_key = directory / "server.new.key"
    command = [
        str(openssl),
        "req",
        "-x509",
        "-nodes",
        "-newkey",
        "rsa:2048",
        "-sha256",
        "-days",
        "825",
        "-keyout",
        str(new_key),
        "-out",
        str(new_cert),
        "-config",
        str(config_file),
        "-extensions",
        "v3_req",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        if completed.returncode != 0 or not new_cert.is_file() or not new_key.is_file():
            detail = (completed.stderr or completed.stdout or "").strip()[-500:]
            raise RuntimeError(f"OpenSSL 生成自签名证书失败：{detail or '未知错误'}")
        os.replace(new_key, key_file)
        os.replace(new_cert, cert_file)
        meta_file.write_text(
            json.dumps(
                {"names": names, "generated_at": datetime.now().isoformat(timespec="seconds")},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    finally:
        new_cert.unlink(missing_ok=True)
        new_key.unlink(missing_ok=True)
    return cert_file, key_file

