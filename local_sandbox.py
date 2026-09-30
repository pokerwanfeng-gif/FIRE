# -*- coding: utf-8 -*-
"""
本地 sandbox 实现。

提供推理代码所需的函数签名与返回格式：
  - create_sandbox() -> session 对象
  - destroy_sandbox(session_id=...)
  - sandbox_write_file(session_id, filename, content, binary=False)
  - run_code(code, language="python", session_id="")
  - sandbox_execute_command(session_id=..., command=...)
  - read_link(url)  # 本地环境下默认禁用

隔离机制：每个 session_id 对应本地磁盘上的一个临时目录，code/shell
全部在该目录内执行（cwd=该目录）。不提供容器级隔离，请勿在不可信
模型输出上使用；如需要真正隔离请包一层 docker/firejail/nsjail。

可选环境变量：
  FIRE_SANDBOX_ROOT  沙盒根目录（默认 $TMPDIR/fire_sandboxes）
  FIRE_SANDBOX_CODE_TIMEOUT   Python 代码超时（秒，默认 180）
  FIRE_SANDBOX_SHELL_TIMEOUT  Shell 命令超时（秒，默认 180）
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional


_SANDBOX_ROOT = Path(
    os.getenv("FIRE_SANDBOX_ROOT") or (Path(tempfile.gettempdir()) / "fire_sandboxes")
)
_SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)

_CODE_TIMEOUT = int(os.getenv("FIRE_SANDBOX_CODE_TIMEOUT", "180"))
_SHELL_TIMEOUT = int(os.getenv("FIRE_SANDBOX_SHELL_TIMEOUT", "180"))

_SESSIONS: Dict[str, Path] = {}
_LOCK = threading.Lock()


class _Response:
    """Compatibility response object supporting both .as_dict() and .result."""

    def __init__(self, payload: Dict[str, Any]):
        self._payload = payload

    def as_dict(self) -> Dict[str, Any]:
        return {"return": json.dumps(self._payload, ensure_ascii=False)}

    @property
    def result(self) -> str:
        return json.dumps(self._payload, ensure_ascii=False)

    def __repr__(self) -> str:  # pragma: no cover
        return f"_Response({self._payload})"


def _session_dir(session_id: str) -> Path:
    with _LOCK:
        d = _SESSIONS.get(session_id)
    if d is not None:
        return d
    # 兼容：若外部直接用 session_id 调用（未走 create_sandbox），按目录名创建
    d = _SANDBOX_ROOT / session_id
    d.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        _SESSIONS[session_id] = d
    return d


def create_sandbox(*_args, **_kwargs) -> _Response:
    sid = uuid.uuid4().hex
    d = _SANDBOX_ROOT / sid
    d.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        _SESSIONS[sid] = d
    return _Response({"session_id": sid})


def destroy_sandbox(session_id: Optional[str] = None, **_kwargs) -> _Response:
    if not session_id:
        return _Response({"ok": True})
    with _LOCK:
        d = _SESSIONS.pop(session_id, None)
    if d is None:
        d = _SANDBOX_ROOT / session_id
    try:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    except Exception as e:
        return _Response({"ok": False, "error": str(e)})
    return _Response({"ok": True})


def sandbox_write_file(
    session_id: str,
    filename: str,
    content: str,
    binary: bool = False,
    **_kwargs,
) -> _Response:
    d = _session_dir(session_id)
    fp = d / filename
    fp.parent.mkdir(parents=True, exist_ok=True)
    try:
        if binary:
            data = base64.b64decode(content)
            fp.write_bytes(data)
        else:
            # Text content is written directly; this local implementation does
            # not automatically download URL-valued content.
            if isinstance(content, bytes):
                fp.write_bytes(content)
            else:
                fp.write_text(content, encoding="utf-8")
    except Exception as e:
        return _Response({"ok": False, "error": str(e)})
    return _Response({"ok": True, "path": str(fp)})


def run_code(
    code: str,
    language: str = "python",
    session_id: str = "",
    timeout: Optional[int] = None,
    **_kwargs,
) -> _Response:
    """在 session 对应的工作目录下执行代码，捕获 stdout/stderr/returncode。"""
    if not session_id:
        # 没传 session 时起一个临时目录，执行完即清理
        tmp = _SANDBOX_ROOT / f"_adhoc_{uuid.uuid4().hex}"
        tmp.mkdir(parents=True, exist_ok=True)
        workdir = tmp
        cleanup = True
    else:
        workdir = _session_dir(session_id)
        cleanup = False

    to = timeout if timeout is not None else _CODE_TIMEOUT

    try:
        if language in (None, "", "python", "py"):
            script = workdir / f".__run_{uuid.uuid4().hex}.py"
            script.write_text(code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    cwd=str(workdir),
                    capture_output=True,
                    text=True,
                    timeout=to,
                )
                payload = {
                    "code": int(proc.returncode),
                    "stdout": proc.stdout or "",
                    "stderr": proc.stderr or "",
                }
            except subprocess.TimeoutExpired as e:
                payload = {
                    "code": 124,
                    "stdout": (e.stdout or "") if isinstance(e.stdout, str) else "",
                    "stderr": f"[local_sandbox] python timeout > {to}s",
                }
            finally:
                try:
                    script.unlink()
                except Exception:
                    pass
        else:
            payload = {
                "code": 1,
                "stdout": "",
                "stderr": f"[local_sandbox] unsupported language: {language}",
            }
    finally:
        if cleanup:
            shutil.rmtree(workdir, ignore_errors=True)

    return _Response(payload)


def sandbox_execute_command(
    session_id: str = "",
    command: str = "",
    timeout: Optional[int] = None,
    **_kwargs,
) -> _Response:
    workdir = _session_dir(session_id) if session_id else _SANDBOX_ROOT / "_default"
    workdir.mkdir(parents=True, exist_ok=True)
    to = timeout if timeout is not None else _SHELL_TIMEOUT
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=to,
            executable="/bin/bash" if os.path.exists("/bin/bash") else None,
        )
        payload = {
            "code": int(proc.returncode),
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
        }
    except subprocess.TimeoutExpired:
        payload = {
            "code": 124,
            "stdout": "",
            "stderr": f"[local_sandbox] shell timeout > {to}s",
        }
    except Exception as e:
        payload = {
            "code": 1,
            "stdout": "",
            "stderr": f"[local_sandbox] shell error: {e}",
        }
    return _Response(payload)


def read_link(url: str, **_kwargs):
    """Disabled web-reader placeholder for the local sandbox."""

    class _Status:
        def is_succeeded(self):
            return False

        def __str__(self):
            return "read_link disabled in local sandbox"

    class _Fake:
        status = _Status()
        result = None

    return _Fake()
