#!/usr/bin/env python3
"""
在训练服务器上测试出网 / 代理是否可用。

用法:
  # 1) 看当前环境变量里的代理，并测直连 + 走代理
  python test.py

  # 2) 指定要测的代理（例如你自己的 Clash / SSH 隧道）
  python test.py --proxy http://127.0.0.1:1080
  python test.py --proxy http://192.168.1.88:7890

  # 3) 只测直连（临时清掉代理环境变量）
  python test.py --no-proxy

  # 4) 额外测一个 URL
  python test.py --proxy http://127.0.0.1:1080 --url https://www.google.com
"""

from __future__ import annotations

import argparse
import os
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Optional, Tuple

# 与训练相关的常见外网地址
DEFAULT_URLS = [
    "https://api.wandb.ai",
    "https://pypi.org",
]


def _proxy_from_env() -> Optional[str]:
    return (
        os.environ.get("https_proxy")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("http_proxy")
        or os.environ.get("HTTP_PROXY")
    )


def _print_env_proxies() -> None:
    keys = (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "no_proxy",
        "NO_PROXY",
    )
    print("=== 当前进程代理环境变量 ===")
    for k in keys:
        print(f"  {k}={os.environ.get(k)!r}")
    print()


def _dns_resolve(host: str, timeout: float = 5.0) -> Tuple[bool, str]:
    try:
        socket.setdefaulttimeout(timeout)
        addrs = socket.getaddrinfo(host, None)
        ips = sorted({a[4][0] for a in addrs})
        return True, ", ".join(ips[:5]) + (" ..." if len(ips) > 5 else "")
    except OSError as e:
        return False, str(e)


def _tcp_connect(host: str, port: int, timeout: float = 5.0) -> Tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, "ok"
    except OSError as e:
        return False, str(e)


def _https_get(url: str, proxy: Optional[str], timeout: float = 15.0) -> Tuple[bool, str]:
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "cell-insight-network-test/1.0"},
        method="GET",
    )
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout) as resp:
            elapsed = (time.perf_counter() - t0) * 1000
            return True, f"HTTP {resp.status} ({elapsed:.0f} ms)"
    except urllib.error.HTTPError as e:
        elapsed = (time.perf_counter() - t0) * 1000
        # 4xx/5xx 也说明 TLS 和代理链路基本通了
        return True, f"HTTP {e.code} ({elapsed:.0f} ms, 已建立连接)"
    except ssl.SSLError as e:
        return False, f"SSLError: {e}"
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", e)
        return False, f"URLError: {reason}"
    except OSError as e:
        return False, str(e)


def _parse_host_port(url: str) -> Tuple[str, int]:
    from urllib.parse import urlparse

    p = urlparse(url)
    host = p.hostname or ""
    port = p.port or (443 if p.scheme == "https" else 80)
    return host, port


def run_suite(label: str, proxy: Optional[str], urls: list[str], timeout: float) -> int:
    print(f"=== {label} ===")
    print(f"  使用代理: {proxy or '(无，直连)'}\n")

    failures = 0
    for url in urls:
        host, port = _parse_host_port(url)
        print(f"--- {url} ---")

        ok, msg = _dns_resolve(host, timeout=timeout)
        print(f"  DNS:  {'OK' if ok else 'FAIL'}  {msg}")
        if not ok:
            failures += 1
            print()
            continue

        ok, msg = _tcp_connect(host, port, timeout=timeout)
        print(f"  TCP {port}: {'OK' if ok else 'FAIL'}  {msg}")

        ok, msg = _https_get(url, proxy=proxy, timeout=timeout)
        print(f"  HTTPS: {'OK' if ok else 'FAIL'}  {msg}")
        if not ok:
            failures += 1
        print()

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="测试服务器出网 / 代理")
    parser.add_argument(
        "--proxy",
        default=None,
        help="要测试的代理，例如 http://127.0.0.1:1080；不传则用环境变量",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="忽略环境变量，只测直连",
    )
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        help="额外要测的 HTTPS URL，可重复",
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="超时秒数")
    args = parser.parse_args()

    urls = list(DEFAULT_URLS) + args.url

    _print_env_proxies()

    total_fail = 0

    # 直连
    if args.no_proxy or args.proxy is not None:
        saved = {k: os.environ.pop(k, None) for k in (
            "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"
        )}
        try:
            total_fail += run_suite("直连（无代理）", None, urls, args.timeout)
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v
    else:
        total_fail += run_suite("直连（无代理）", None, urls, args.timeout)

    # 指定代理或环境变量代理
    proxy = None if args.no_proxy else (args.proxy or _proxy_from_env())
    if proxy and not args.no_proxy:
        total_fail += run_suite(f"经代理 {proxy}", proxy, urls, args.timeout)
    elif not args.no_proxy and not args.proxy:
        print("提示: 未设置 --proxy 且环境变量中无代理，仅完成直连测试。")
        print("      例: python test.py --proxy http://127.0.0.1:1080\n")

    print("=== 结果 ===")
    if total_fail == 0:
        print("全部通过（或 HTTPS 返回了可接受的 HTTP 状态码）。")
        return 0
    print(f"有 {total_fail} 项失败，请检查代理地址、端口、防火墙或 SSL。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
