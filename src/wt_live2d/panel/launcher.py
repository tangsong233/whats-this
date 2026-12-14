"""Windowless Studio startup and reuse of an existing local panel."""
import ctypes
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
import json
from pathlib import Path
import sys
import urllib.request
import webbrowser

from .server import create_panel_server


def panel_healthy(host="127.0.0.1", port=8780, timeout=0.5) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://{host}:{port}/api/health"
        with opener.open(url, timeout=timeout) as response:
            if response.status != 200 or response.geturl() != url:
                return False
            data = json.load(response)
            return isinstance(data, dict) and "projects_root" in data
    except (OSError, HTTPException, ValueError, RecursionError, OverflowError):
        return False


def _notify_error(message):
    if sys.platform == "win32":
        ctypes.windll.user32.MessageBoxW(None, message, "wt-live2d Studio", 0x10)
    else:
        print(message, file=sys.stderr)


def launch_studio(*, host="127.0.0.1", port=8780, projects_root=None,
                  open_browser=None, server_factory=None, notify_error=None) -> int:
    open_browser = open_browser or webbrowser.open
    server_factory = server_factory or create_panel_server
    notify_error = notify_error or _notify_error
    if panel_healthy(host, port):
        open_browser(f"http://{host}:{port}/")
        return 0

    if projects_root is None:
        projects_root = Path("work/panel_projects")
    try:
        server = server_factory(host, port, projects_root=projects_root)
    except OSError as exc:
        if panel_healthy(host, port):
            open_browser(f"http://{host}:{port}/")
            return 0
        message = f"无法启动本地控制面板（{host}:{port}）：{exc}"
        try:
            log_path = Path(projects_root).resolve().parent / "panel_launcher.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            now = datetime.now(timezone(timedelta(hours=8)))
            with log_path.open("a", encoding="utf-8", newline="\n") as log:
                log.write(f"[{now.isoformat(timespec='seconds')}] {message}\n")
        except OSError as log_error:
            message += f"\n无法写入启动日志：{log_error}"
        notify_error(message)
        return 1

    with server:
        open_browser(f"http://{host}:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
