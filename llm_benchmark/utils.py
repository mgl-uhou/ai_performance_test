"""Utilitários gerais (log, subprocess, formatação, HTTP JSON e hash)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(
    args: Sequence[str],
    timeout: int | None = 60,
    check: bool = False,
    capture: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    kwargs: dict[str, Any] = {
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
    }
    if env is not None:
        kwargs["env"] = env
    if capture:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    return subprocess.run(list(args), check=check, **kwargs)


def find_executable(name: str, extra_paths: Sequence[Path] = ()) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for p in extra_paths:
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
    return None


def find_lms_bin() -> str | None:
    home = Path.home()
    candidates = [
        home / ".lmstudio" / "bin" / ("lms.exe" if sys.platform == "win32" else "lms"),
        home
        / ".cache"
        / "lm-studio"
        / "bin"
        / ("lms.exe" if sys.platform == "win32" else "lms"),
    ]
    return find_executable("lms", candidates)


def find_ollama_bin() -> str | None:
    home = Path.home()
    candidates: list[Path] = [
        Path("/usr/local/bin/ollama"),
        Path("/opt/homebrew/bin/ollama"),
        home / ".local" / "bin" / "ollama",
    ]
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            candidates.append(Path(local_app) / "Programs" / "Ollama" / "ollama.exe")
    return find_executable("ollama", candidates)


def format_bytes_gib(num_bytes: int | None, decimal_comma: bool = False) -> str:
    if num_bytes is None:
        return "N/D"
    gib = num_bytes / (1024**3)
    if gib >= 1.0 or num_bytes == 0:
        s = f"{gib:.2f} GiB"
    else:
        mib = num_bytes / (1024**2)
        s = f"{mib:.1f} MiB"
    return s.replace(".", ",") if decimal_comma else s


def fmt_num(
    value: float | None, decimals: int = 2, decimal_comma: bool = False
) -> str:
    if value is None or (
        isinstance(value, float) and (math.isnan(value) or math.isinf(value))
    ):
        return "N/D"
    s = f"{value:.{decimals}f}"
    return s.replace(".", ",") if decimal_comma else s


def fmt_int(value: int | None) -> str:
    if value is None:
        return "N/D"
    return str(int(value))


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 600,
) -> tuple[int, dict[str, Any], float]:
    """Executa GET (payload=None) ou POST JSON e retorna (status, json_dict, elapsed_s)."""
    headers = {"Accept": "application/json"}
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            elapsed = time.perf_counter() - t0
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return resp.status, parsed, elapsed
    except urllib.error.HTTPError as e:
        elapsed = time.perf_counter() - t0
        raw = ""
        try:
            raw = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        try:
            parsed = json.loads(raw) if raw.strip() else {"error": raw or str(e)}
        except Exception:
            parsed = {"error": raw or str(e)}
        return e.code, parsed, elapsed


def sha256_file(path: Path) -> str:
    """Calcula SHA-256 usando cache sidecar baseado em tamanho + mtime para evitar re-hash lento."""
    stat = path.stat()
    cache_path = path.with_suffix(path.suffix + ".sha256.json")
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("size") == stat.st_size
                and cached.get("mtime_ns") == stat.st_mtime_ns
                and isinstance(cached.get("sha256"), str)
                and len(cached["sha256"]) == 64
            ):
                return cached["sha256"]
        except Exception:
            pass

    log(f"Calculando SHA-256 de {path.name}...")
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    try:
        cache_path.write_text(
            json.dumps(
                {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest},
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass
    return digest
