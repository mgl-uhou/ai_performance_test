#!/usr/bin/env python3
"""
Local LLM Benchmark Runner — Arquitetura de Computadores (IFAL)
===============================================================
Automatiza o protocolo oficial de benchmark comparando LM Studio (headless via
llmster + lms CLI) e Ollama sobre os mesmos arquivos GGUF (Qwen3.5 0.8B, 4B e 9B
na quantização Q4_K_M), com coleta de telemetria de hardware em background e
exportação para Markdown (.md) e planilha (.tsv).

Compatível com:
- Linux (Arch / CachyOS, Fedora / Bazzite e demais distros)
- macOS (Apple Silicon e Intel)
- Windows 11 (PowerShell / Python 3)

Sem dependências externas de pip (100% biblioteca padrão do Python 3.9+).
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import datetime as dt
import getpass
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================
# Constantes do Protocolo Oficial
# =============================================================================

PROTOCOL_PARAMS = {
    "quantization": "Q4_K_M",
    "num_ctx": 4096,
    "temperature": 0,
    "top_p": 1,
    "max_output_tokens": 256,
    "concurrent_requests": 1,
    "gpu": "Automática",
    "reasoning": "OFF",
}

OFFICIAL_PROMPT = (
    "Você é um assistente de análise técnica.\n\n"
    "Analise a seguinte situação:\n\n"
    "Um computador possui 8 GB de RAM, um processador de 4 núcleos e armazenamento SSD. "
    "Durante a execução de um modelo de linguagem local, a memória RAM chega a 95% e o "
    "sistema começa a utilizar swap.\n\n"
    "Responda:\n\n"
    "1. Qual recurso está sob pressão?\n"
    "2. O que é swap e por que ele foi utilizado?\n"
    "3. Qual impacto isso pode causar no desempenho?\n"
    "4. Cite duas medidas para reduzir o problema.\n\n"
    "Use linguagem objetiva, sem introdução ou conclusão. Responda em português, "
    "numerando os quatro itens."
)


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    key: str            # "0.8B", "4B", "9B"
    display_name: str   # "Qwen3.5 0.8B"
    hf_repo: str        # "lmstudio-community/Qwen3.5-0.8B-GGUF"
    gguf_filename: str  # "Qwen3.5-0.8B-Q4_K_M.gguf"
    lms_identifier: str # "qwen35-08b-experiment"
    ollama_tag: str     # "qwen35-08b-experiment"

    @property
    def hf_url(self) -> str:
        return f"https://huggingface.co/{self.hf_repo}/resolve/main/{self.gguf_filename}"


MODEL_CATALOG: Dict[str, ModelSpec] = {
    "0.8B": ModelSpec(
        key="0.8B",
        display_name="Qwen3.5 0.8B",
        hf_repo="lmstudio-community/Qwen3.5-0.8B-GGUF",
        gguf_filename="Qwen3.5-0.8B-Q4_K_M.gguf",
        lms_identifier="qwen35-08b-experiment",
        ollama_tag="qwen35-08b-experiment",
    ),
    "4B": ModelSpec(
        key="4B",
        display_name="Qwen3.5 4B",
        hf_repo="lmstudio-community/Qwen3.5-4B-GGUF",
        gguf_filename="Qwen3.5-4B-Q4_K_M.gguf",
        lms_identifier="qwen35-4b-experiment",
        ollama_tag="qwen35-4b-experiment",
    ),
    "9B": ModelSpec(
        key="9B",
        display_name="Qwen3.5 9B",
        hf_repo="lmstudio-community/Qwen3.5-9B-GGUF",
        gguf_filename="Qwen3.5-9B-Q4_K_M.gguf",
        lms_identifier="qwen35-9b-experiment",
        ollama_tag="qwen35-9b-experiment",
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "0.8b": "0.8B",
    "08b": "0.8B",
    "0.8": "0.8B",
    "4b": "4B",
    "4": "4B",
    "9b": "9B",
    "9": "9B",
}

ENGINE_DISPLAY = {
    "lmstudio": "LM Studio",
    "ollama": "Ollama",
}

SHEET_COLUMNS = [
    "Combinação",
    "Fase",
    "Status",
    "Tokens de entrada",
    "Tokens de saída",
    "Tokens/s",
    "TTFT (s)",
    "Tempo de processamento do prompt (s)",
    "Tempo de carregamento (s)",
    "Tempo total (s)",
    "RAM em repouso",
    "RAM máxima",
    "RAM após execução",
    "Swap inicial",
    "Swap máximo observado",
    "Swap final",
    "CPU média (%)",
    "CPU máxima (%)",
    "GPU média (%)",
    "GPU máxima (%)",
    "Temperatura inicial (°C)",
    "Temperatura máxima (°C)",
    "Observações",
]


# =============================================================================
# Utilitários Gerais
# =============================================================================

def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(
    args: Sequence[str],
    timeout: Optional[int] = 60,
    check: bool = False,
    capture: bool = True,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    kwargs: Dict[str, Any] = {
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


def find_executable(name: str, extra_paths: Sequence[Path] = ()) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for p in extra_paths:
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
    return None


def find_lms_bin() -> Optional[str]:
    home = Path.home()
    candidates = [
        home / ".lmstudio" / "bin" / ("lms.exe" if sys.platform == "win32" else "lms"),
        home / ".cache" / "lm-studio" / "bin" / ("lms.exe" if sys.platform == "win32" else "lms"),
    ]
    return find_executable("lms", candidates)


def find_ollama_bin() -> Optional[str]:
    home = Path.home()
    candidates: List[Path] = [
        Path("/usr/local/bin/ollama"),
        Path("/opt/homebrew/bin/ollama"),
        home / ".local" / "bin" / "ollama",
    ]
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            candidates.append(Path(local_app) / "Programs" / "Ollama" / "ollama.exe")
    return find_executable("ollama", candidates)


def format_bytes_gib(num_bytes: Optional[int], decimal_comma: bool = False) -> str:
    if num_bytes is None:
        return "N/D"
    gib = num_bytes / (1024 ** 3)
    if gib >= 1.0 or num_bytes == 0:
        s = f"{gib:.2f} GiB"
    else:
        mib = num_bytes / (1024 ** 2)
        s = f"{mib:.1f} MiB"
    return s.replace(".", ",") if decimal_comma else s


def fmt_num(value: Optional[float], decimals: int = 2, decimal_comma: bool = False) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/D"
    s = f"{value:.{decimals}f}"
    return s.replace(".", ",") if decimal_comma else s


def fmt_int(value: Optional[int]) -> str:
    if value is None:
        return "N/D"
    return str(int(value))


def http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 600,
) -> Tuple[int, Dict[str, Any], float]:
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


# =============================================================================
# Detecção de Sistema Operacional e Hardware
# =============================================================================

@dataclasses.dataclass
class SystemInfo:
    os_family: str          # "linux", "macos", "windows"
    os_pretty: str
    distro_id: str          # "cachyos", "arch", "bazzite", "fedora", "macos", "windows"
    is_immutable: bool
    arch: str
    hostname: str
    cpu_model: str
    cpu_physical: Optional[int]
    cpu_logical: Optional[int]
    ram_total_bytes: Optional[int]
    gpu_info: str
    lms_version: str
    ollama_version: str


def detect_linux_os() -> Tuple[str, str, bool]:
    os_release: Dict[str, str] = {}
    p = Path("/etc/os-release")
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os_release[k.strip()] = v.strip().strip('"')
    pretty = os_release.get("PRETTY_NAME") or platform.platform()
    distro_id = os_release.get("ID", "linux").lower()
    is_immutable = Path("/run/ostree-booted").exists() or distro_id in {"bazzite", "silverblue", "kinoite"}
    return pretty, distro_id, is_immutable


def detect_cpu_info(os_family: str) -> Tuple[str, Optional[int], Optional[int]]:
    logical = os.cpu_count()
    physical: Optional[int] = None
    model = platform.processor() or "Desconhecido"

    if os_family == "linux":
        try:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            m = re.search(r"model name\s*:\s*(.+)", text)
            if m:
                model = m.group(1).strip()
            # Contar pares (physical id, core id)
            pairs = set()
            phys_id = None
            for line in text.splitlines():
                if line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id") and phys_id is not None:
                    pairs.add((phys_id, line.split(":", 1)[1].strip()))
            if pairs:
                physical = len(pairs)
        except Exception:
            pass
    elif os_family == "macos":
        try:
            r = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                model = r.stdout.strip()
        except Exception:
            pass
        try:
            r = run_cmd(["sysctl", "-n", "hw.physicalcpu"], timeout=5)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                physical = int(r.stdout.strip())
        except Exception:
            pass
    elif os_family == "windows":
        try:
            ps = (
                "Get-CimInstance Win32_Processor | "
                "Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json"
            )
            r = run_cmd(["powershell", "-NoProfile", "-Command", ps], timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                data = json.loads(r.stdout)
                if isinstance(data, dict):
                    model = str(data.get("Name") or model).strip()
                    if data.get("NumberOfCores"):
                        physical = int(data["NumberOfCores"])
                    if data.get("NumberOfLogicalProcessors"):
                        logical = int(data["NumberOfLogicalProcessors"])
        except Exception:
            pass

    return model, physical, logical


def detect_gpu_info(os_family: str) -> str:
    gpus: List[str] = []
    if shutil.which("nvidia-smi"):
        try:
            r = run_cmd(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                timeout=5,
            )
            if r.returncode == 0 and r.stdout.strip():
                for line in r.stdout.strip().splitlines():
                    gpus.append(f"NVIDIA {line.strip()}")
        except Exception:
            pass

    if os_family == "linux" and shutil.which("lspci"):
        try:
            r = run_cmd(["lspci"], timeout=5)
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    if any(k in line for k in ("VGA compatible controller", "3D controller", "Display controller")):
                        desc = line.split(":", 2)[-1].strip()
                        if not any(desc.lower() in g.lower() for g in gpus):
                            gpus.append(desc)
        except Exception:
            pass
    elif os_family == "macos":
        try:
            r = run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                data = json.loads(r.stdout)
                for item in data.get("SPDisplaysDataType", []):
                    name = item.get("sppci_model") or item.get("_name")
                    cores = item.get("sppci_cores")
                    if name:
                        entry = f"{name} ({cores} núcleos, memória unificada)" if cores else str(name)
                        gpus.append(entry)
        except Exception:
            pass
    elif os_family == "windows":
        try:
            ps = "Get-CimInstance Win32_VideoController | Select-Object Name | ConvertTo-Json"
            r = run_cmd(["powershell", "-NoProfile", "-Command", ps], timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                data = json.loads(r.stdout)
                items = data if isinstance(data, list) else [data]
                for item in items:
                    name = str(item.get("Name", "")).strip()
                    if name and not any(name.lower() in g.lower() for g in gpus):
                        gpus.append(name)
        except Exception:
            pass

    return "; ".join(gpus) if gpus else "Não detectada"


def detect_tool_version(binary: Optional[str], args: Sequence[str]) -> str:
    if not binary:
        return "Não instalado"
    try:
        r = run_cmd([binary, *args], timeout=10)
        combined = "\n".join(x for x in (r.stdout, r.stderr) if x).strip()
        if combined:
            lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
            # Preferir linha contendo número de versão (ex.: "client version is 0.40.19" ou "v0.4.0")
            for ln in lines:
                m = re.search(r"(?:version\s+is\s+|v?)(\d+\.\d+(?:\.\d+)?(?:-[\w.]+)?)", ln, re.IGNORECASE)
                if m and "could not connect" not in ln.lower():
                    return m.group(1)
            for ln in lines:
                if "could not connect" not in ln.lower():
                    return ln
            return lines[0]
    except Exception:
        pass
    return "Instalado (versão não reportada)"


def detect_system_info(lms_bin: Optional[str], ollama_bin: Optional[str]) -> SystemInfo:
    sys_name = platform.system().lower()
    if sys_name == "linux":
        os_family = "linux"
        os_pretty, distro_id, is_immutable = detect_linux_os()
    elif sys_name == "darwin":
        os_family = "macos"
        mac_ver = platform.mac_ver()[0]
        os_pretty = f"macOS {mac_ver}".strip()
        distro_id = "macos"
        is_immutable = False
    elif sys_name == "windows":
        os_family = "windows"
        os_pretty = f"Windows {platform.release()} ({platform.version()})"
        distro_id = "windows"
        is_immutable = False
    else:
        os_family = sys_name
        os_pretty = platform.platform()
        distro_id = sys_name
        is_immutable = False

    cpu_model, cpu_phys, cpu_log = detect_cpu_info(os_family)
    mem_sample = read_memory_snapshot(os_family)
    gpu_info = detect_gpu_info(os_family)
    lms_ver = detect_tool_version(lms_bin, ["version"]) if lms_bin else "Não instalado"
    if lms_bin and ("unknown" in lms_ver.lower() or "error" in lms_ver.lower()):
        lms_ver = detect_tool_version(lms_bin, ["--version"])
    ollama_ver = detect_tool_version(ollama_bin, ["--version"]) if ollama_bin else "Não instalado"

    return SystemInfo(
        os_family=os_family,
        os_pretty=os_pretty,
        distro_id=distro_id,
        is_immutable=is_immutable,
        arch=platform.machine(),
        hostname=socket.gethostname(),
        cpu_model=cpu_model,
        cpu_physical=cpu_phys,
        cpu_logical=cpu_log,
        ram_total_bytes=mem_sample.ram_total_bytes,
        gpu_info=gpu_info,
        lms_version=lms_ver,
        ollama_version=ollama_ver,
    )


# =============================================================================
# Telemetria de Hardware Multiplataforma (sem pip)
# =============================================================================

@dataclasses.dataclass
class MemorySnapshot:
    ram_total_bytes: Optional[int] = None
    ram_used_bytes: Optional[int] = None
    swap_total_bytes: Optional[int] = None
    swap_used_bytes: Optional[int] = None
    compressed_bytes: Optional[int] = None  # macOS


@dataclasses.dataclass
class TelemetrySummary:
    ram_max_bytes: Optional[int] = None
    swap_max_bytes: Optional[int] = None
    cpu_avg_pct: Optional[float] = None
    cpu_max_pct: Optional[float] = None
    gpu_avg_pct: Optional[float] = None
    gpu_max_pct: Optional[float] = None
    temp_init_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    compressed_max_bytes: Optional[int] = None
    sensor_notes: List[str] = dataclasses.field(default_factory=list)


# --- Win32 ctypes structs (usados apenas no Windows) ---
if sys.platform == "win32":
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class FILETIME(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", ctypes.c_ulong),
            ("dwHighDateTime", ctypes.c_ulong),
        ]


def read_memory_snapshot(os_family: str) -> MemorySnapshot:
    snap = MemorySnapshot()
    if os_family == "linux":
        try:
            info: Dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    info[parts[0].rstrip(":")] = int(parts[1]) * 1024
            total = info.get("MemTotal")
            avail = info.get("MemAvailable")
            if total is not None:
                snap.ram_total_bytes = total
                if avail is not None:
                    snap.ram_used_bytes = max(0, total - avail)
            stotal = info.get("SwapTotal")
            sfree = info.get("SwapFree")
            if stotal is not None:
                snap.swap_total_bytes = stotal
                if sfree is not None:
                    snap.swap_used_bytes = max(0, stotal - sfree)
        except Exception:
            pass
    elif os_family == "macos":
        try:
            r_tot = run_cmd(["sysctl", "-n", "hw.memsize"], timeout=5)
            if r_tot.returncode == 0 and r_tot.stdout.strip().isdigit():
                snap.ram_total_bytes = int(r_tot.stdout.strip())
            r_vm = run_cmd(["vm_stat"], timeout=5)
            if r_vm.returncode == 0:
                page_size = 16384
                m_ps = re.search(r"page size of (\d+) bytes", r_vm.stdout)
                if m_ps:
                    page_size = int(m_ps.group(1))
                pages: Dict[str, int] = {}
                for line in r_vm.stdout.splitlines():
                    m = re.match(r"(.+?):\s+(\d+)\.", line)
                    if m:
                        pages[m.group(1).strip()] = int(m.group(2))
                active = pages.get("Pages active", 0)
                wired = pages.get("Pages wired down", 0)
                compressed = pages.get("Pages occupied by compressor", 0)
                snap.compressed_bytes = compressed * page_size
                snap.ram_used_bytes = (active + wired + compressed) * page_size
            r_sw = run_cmd(["sysctl", "-n", "vm.swapusage"], timeout=5)
            if r_sw.returncode == 0:
                m_tot = re.search(r"total\s*=\s*([0-9.]+)([KMG])", r_sw.stdout)
                m_used = re.search(r"used\s*=\s*([0-9.]+)([KMG])", r_sw.stdout)
                mult = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}
                if m_tot:
                    snap.swap_total_bytes = int(float(m_tot.group(1)) * mult[m_tot.group(2)])
                if m_used:
                    snap.swap_used_bytes = int(float(m_used.group(1)) * mult[m_used.group(2)])
        except Exception:
            pass
    elif os_family == "windows" and sys.platform == "win32":
        try:
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                snap.ram_total_bytes = int(ms.ullTotalPhys)
                snap.ram_used_bytes = int(ms.ullTotalPhys - ms.ullAvailPhys)
                # Commit charge acima da RAM física como aproximação rápida; refinado via PageFile quando disponível
                total_pf = max(0, int(ms.ullTotalPageFile) - int(ms.ullTotalPhys))
                used_commit = int(ms.ullTotalPageFile - ms.ullAvailPageFile)
                snap.swap_total_bytes = total_pf
                snap.swap_used_bytes = max(0, used_commit - snap.ram_used_bytes)
        except Exception:
            pass
    return snap


def read_windows_pagefile_exact() -> Optional[int]:
    """Lê uso real do arquivo de paginação (swap) no Windows via CIM (mais lento, usar em snapshots)."""
    if sys.platform != "win32":
        return None
    try:
        ps = "(Get-CimInstance Win32_PageFileUsage | Measure-Object -Property CurrentUsage -Sum).Sum"
        r = run_cmd(["powershell", "-NoProfile", "-Command", ps], timeout=8)
        if r.returncode == 0 and r.stdout.strip():
            mb = float(r.stdout.strip().replace(",", "."))
            return int(mb * 1024 * 1024)
    except Exception:
        pass
    return None


def _read_linux_cpu_times() -> Optional[Tuple[int, int]]:
    try:
        first = Path("/proc/stat").read_text(encoding="utf-8", errors="replace").splitlines()[0]
        parts = [int(x) for x in first.split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts)
        return idle, total
    except Exception:
        return None


def _read_win_cpu_times() -> Optional[Tuple[int, int]]:
    if sys.platform != "win32":
        return None
    try:
        idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
        if ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            def to_int(ft: FILETIME) -> int:
                return (ft.dwHighDateTime << 32) | ft.dwLowDateTime
            idle_i = to_int(idle)
            total_i = to_int(kernel) + to_int(user)
            return idle_i, total_i
    except Exception:
        return None
    return None


def read_linux_temp_c() -> Tuple[Optional[float], Optional[str]]:
    # 1. Tenta lm-sensors JSON se disponível
    if shutil.which("sensors"):
        try:
            r = run_cmd(["sensors", "-j"], timeout=3)
            if r.returncode == 0 and r.stdout.strip():
                data = json.loads(r.stdout)
                preferred_chips = ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz")
                best_preferred: Optional[float] = None
                best_any: Optional[float] = None
                for chip_name, chip_val in data.items():
                    if not isinstance(chip_val, dict):
                        continue
                    is_pref = any(p in chip_name.lower() for p in preferred_chips)
                    for feat_name, feat_val in chip_val.items():
                        if not isinstance(feat_val, dict):
                            continue
                        for k, v in feat_val.items():
                            if k.endswith("_input") and "temp" in k.lower() and isinstance(v, (int, float)):
                                if 5.0 < float(v) < 125.0:
                                    if is_pref:
                                        best_preferred = max(best_preferred or -999.0, float(v))
                                    best_any = max(best_any or -999.0, float(v))
                if best_preferred is not None:
                    return best_preferred, "sensors (CPU)"
                if best_any is not None:
                    return best_any, "sensors"
        except Exception:
            pass

    # 2. Fallback: /sys/class/hwmon e /sys/class/thermal (sem root)
    preferred_names = ("coretemp", "k10temp", "zenpower", "x86_pkg_temp", "cpu", "tctl")
    pref_temps: List[float] = []
    any_temps: List[float] = []
    try:
        for hw in Path("/sys/class/hwmon").glob("hwmon*"):
            name_file = hw / "name"
            hw_name = name_file.read_text(encoding="utf-8", errors="replace").strip().lower() if name_file.is_file() else ""
            is_pref = any(p in hw_name for p in preferred_names)
            for tf in hw.glob("temp*_input"):
                try:
                    val = int(tf.read_text().strip()) / 1000.0
                    if 5.0 < val < 125.0:
                        if is_pref:
                            pref_temps.append(val)
                        any_temps.append(val)
                except Exception:
                    continue
        if pref_temps:
            return max(pref_temps), "sysfs/hwmon (CPU)"
        for tz in Path("/sys/class/thermal").glob("thermal_zone*"):
            try:
                t_type = (tz / "type").read_text(encoding="utf-8", errors="replace").strip().lower()
                val = int((tz / "temp").read_text().strip()) / 1000.0
                if 5.0 < val < 125.0:
                    if any(p in t_type for p in preferred_names):
                        pref_temps.append(val)
                    any_temps.append(val)
            except Exception:
                continue
        if pref_temps:
            return max(pref_temps), "sysfs/thermal (CPU)"
        if any_temps:
            return max(any_temps), "sysfs/thermal"
    except Exception:
        pass
    return None, None


def read_nvidia_gpu() -> Tuple[Optional[float], Optional[float]]:
    """Retorna (gpu_util_pct, gpu_temp_c) via nvidia-smi (sem precisar de root/Admin)."""
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        r = run_cmd(
            ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=3,
        )
        if r.returncode == 0 and r.stdout.strip():
            line = r.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            util = float(parts[0]) if len(parts) > 0 and parts[0].replace(".", "", 1).isdigit() else None
            temp = float(parts[1]) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else None
            return util, temp
    except Exception:
        pass
    return None, None


def read_linux_amd_gpu() -> Optional[float]:
    try:
        for p in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
            val = p.read_text(encoding="utf-8", errors="replace").strip()
            if val.isdigit():
                return float(val)
    except Exception:
        pass
    return None


def read_macos_macmon_sample() -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Retorna (cpu_pct, gpu_pct, temp_c) via macmon (sem sudo) se instalado."""
    if not shutil.which("macmon"):
        return None, None, None
    try:
        r = run_cmd(["macmon", "pipe", "-s", "1", "-i", "300"], timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            data = json.loads(r.stdout.strip().splitlines()[-1])
            gpu_usage = data.get("gpu_usage")
            gpu_pct = float(gpu_usage[1]) * 100.0 if isinstance(gpu_usage, list) and len(gpu_usage) >= 2 else None
            temp_obj = data.get("temp") or {}
            cpu_t = temp_obj.get("cpu_temp_avg")
            gpu_t = temp_obj.get("gpu_temp_avg")
            temp_c = max([float(x) for x in (cpu_t, gpu_t) if isinstance(x, (int, float))], default=None)
            ecpu = data.get("ecpu_usage")
            pcpu = data.get("pcpu_usage")
            cpu_vals = [float(x[1]) * 100.0 for x in (ecpu, pcpu) if isinstance(x, list) and len(x) >= 2]
            cpu_pct = sum(cpu_vals) / len(cpu_vals) if cpu_vals else None
            return cpu_pct, gpu_pct, temp_c
    except Exception:
        pass
    return None, None, None


def read_macos_powermetrics_sudo() -> Tuple[Optional[float], Optional[str]]:
    """Usa `sudo -n powermetrics` (somente quando --elevated-sensors está ativo)."""
    try:
        r = run_cmd(
            ["sudo", "-n", "powermetrics", "--samplers", "gpu_power,thermal", "-i", "300", "-n", "1"],
            timeout=6,
        )
        if r.returncode == 0:
            out = r.stdout
            gpu_pct: Optional[float] = None
            m_gpu = re.search(r"GPU\s+HW\s+active\s+residency:\s*([0-9.]+)%", out)
            if not m_gpu:
                m_gpu = re.search(r"GPU\s+active\s+residency:\s*([0-9.]+)%", out)
            if m_gpu:
                gpu_pct = float(m_gpu.group(1))
            m_therm = re.search(r"Current\s+pressure\s+level:\s*(\w+)", out)
            pressure = m_therm.group(1) if m_therm else None
            return gpu_pct, pressure
    except Exception:
        pass
    return None, None


def read_linux_intel_gpu_sudo() -> Optional[float]:
    """Usa `sudo -n intel_gpu_top` (somente quando --elevated-sensors está ativo)."""
    if not shutil.which("intel_gpu_top"):
        return None
    try:
        # Executa por ~0.6s e lê a última amostra
        r = run_cmd(["sudo", "-n", "timeout", "0.8s", "intel_gpu_top", "-l", "-s", "300"], timeout=3)
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        # Linhas de dados começam com número (frequência/power/busy)
        for ln in reversed(lines):
            cols = ln.split()
            # No formato tabular do intel_gpu_top, há colunas RCS% / BCS% / VCS% / VECS%
            nums = []
            for c in cols:
                try:
                    nums.append(float(c))
                except ValueError:
                    pass
            if len(nums) >= 6:
                # Render/3D busy costuma ficar após freq/irq/rc6/pwr (heurística conservadora)
                # Preferir modo JSON se suportado
                break
        # Tenta modo JSON (-J) que é mais confiável
        rj = run_cmd(["sudo", "-n", "timeout", "0.8s", "intel_gpu_top", "-J", "-s", "300"], timeout=3)
        if rj.stdout:
            matches = re.findall(r'"Render/3D[^"]*"\s*:\s*\{\s*"busy"\s*:\s*([0-9.]+)', rj.stdout)
            if matches:
                return float(matches[-1])
    except Exception:
        pass
    return None


def read_macos_cpu_pct() -> Optional[float]:
    try:
        r = run_cmd(["iostat", "-c", "2", "-w", "1"], timeout=5)
        if r.returncode == 0:
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if lines:
                cols = lines[-1].split()
                # Em macOS iostat: últimas 6 colunas costumam ser us sy id 1m 5m 15m
                if len(cols) >= 6:
                    us = float(cols[-6])
                    sy = float(cols[-5])
                    return max(0.0, min(100.0, us + sy))
    except Exception:
        pass
    return None


def read_initial_temp_c(os_family: str, elevated_sensors: bool) -> Tuple[Optional[float], Optional[str]]:
    if os_family == "linux":
        t, src = read_linux_temp_c()
        if t is not None:
            return t, src
        _, nv_t = read_nvidia_gpu()
        if nv_t is not None:
            return nv_t, "nvidia-smi (GPU)"
    elif os_family == "windows":
        _, nv_t = read_nvidia_gpu()
        if nv_t is not None:
            return nv_t, "nvidia-smi (GPU RTX; temp. CPU não exposta nativamente)"
    elif os_family == "macos":
        _, _, mm_t = read_macos_macmon_sample()
        if mm_t is not None:
            return mm_t, "macmon"
    return None, None


class TelemetryMonitor:
    """Thread de coleta concorrente de RAM, Swap, CPU%, GPU% e Temperatura durante a inferência."""

    def __init__(self, os_family: str, elevated_sensors: bool = False, interval_s: float = 0.5):
        self.os_family = os_family
        self.elevated_sensors = elevated_sensors
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.ram_samples: List[int] = []
        self.swap_samples: List[int] = []
        self.compressed_samples: List[int] = []
        self.cpu_samples: List[float] = []
        self.gpu_samples: List[float] = []
        self.temp_samples: List[float] = []
        self.notes: List[str] = []
        self._note_set: set[str] = set()

        self._has_nvidia = shutil.which("nvidia-smi") is not None
        self._has_amd_sysfs = os_family == "linux" and bool(
            list(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
        )
        self._has_macmon = os_family == "macos" and shutil.which("macmon") is not None
        self._has_intel_gpu_top = (
            os_family == "linux" and elevated_sensors and shutil.which("intel_gpu_top") is not None
        )
        self._prev_cpu: Optional[Tuple[int, int]] = None

    def _add_note(self, text: str) -> None:
        if text and text not in self._note_set:
            self._note_set.add(text)
            self.notes.append(text)

    def _sample_once(self) -> None:
        # 1. RAM e Swap
        mem = read_memory_snapshot(self.os_family)
        if mem.ram_used_bytes is not None:
            self.ram_samples.append(mem.ram_used_bytes)
        if mem.swap_used_bytes is not None:
            self.swap_samples.append(mem.swap_used_bytes)
        if mem.compressed_bytes is not None:
            self.compressed_samples.append(mem.compressed_bytes)

        # 2. CPU%
        if self.os_family == "linux":
            cur = _read_linux_cpu_times()
            if cur is not None and self._prev_cpu is not None:
                d_idle = cur[0] - self._prev_cpu[0]
                d_tot = cur[1] - self._prev_cpu[1]
                if d_tot > 0:
                    self.cpu_samples.append(max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_tot))))
            self._prev_cpu = cur
        elif self.os_family == "windows":
            cur = _read_win_cpu_times()
            if cur is not None and self._prev_cpu is not None:
                d_idle = cur[0] - self._prev_cpu[0]
                d_tot = cur[1] - self._prev_cpu[1]
                if d_tot > 0:
                    self.cpu_samples.append(max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_tot))))
            self._prev_cpu = cur
        elif self.os_family == "macos":
            if self._has_macmon:
                c_pct, g_pct, t_c = read_macos_macmon_sample()
                if c_pct is not None:
                    self.cpu_samples.append(c_pct)
                if g_pct is not None:
                    self.gpu_samples.append(g_pct)
                    self._add_note("GPU/Temp via macmon")
                if t_c is not None:
                    self.temp_samples.append(t_c)
            else:
                c_pct = read_macos_cpu_pct()
                if c_pct is not None:
                    self.cpu_samples.append(c_pct)
                if self.elevated_sensors:
                    g_pct, pressure = read_macos_powermetrics_sudo()
                    if g_pct is not None:
                        self.gpu_samples.append(g_pct)
                        self._add_note("GPU via sudo powermetrics")
                    if pressure:
                        self._add_note(f"Pressão térmica macOS: {pressure}")

        # 3. GPU% e Temperatura (Linux / Windows)
        if self.os_family in ("linux", "windows"):
            if self._has_nvidia:
                g_util, g_temp = read_nvidia_gpu()
                if g_util is not None:
                    self.gpu_samples.append(g_util)
                    self._add_note("GPU via nvidia-smi")
                if g_temp is not None and self.os_family == "windows":
                    self.temp_samples.append(g_temp)
                    self._add_note("Temp. medida na GPU NVIDIA (CPU via HWiNFO64 opcional)")
            elif self._has_amd_sysfs:
                g_util = read_linux_amd_gpu()
                if g_util is not None:
                    self.gpu_samples.append(g_util)
                    self._add_note("GPU AMD via sysfs")
            elif self._has_intel_gpu_top:
                g_util = read_linux_intel_gpu_sudo()
                if g_util is not None:
                    self.gpu_samples.append(g_util)
                    self._add_note("GPU Intel via sudo intel_gpu_top")

            if self.os_family == "linux":
                t_c, t_src = read_linux_temp_c()
                if t_c is not None:
                    self.temp_samples.append(t_c)
                    if t_src:
                        self._add_note(f"Temp. via {t_src}")

    def start(self) -> None:
        # Inicializa leitura prévia de CPU e temperatura inicial
        if self.os_family == "linux":
            self._prev_cpu = _read_linux_cpu_times()
        elif self.os_family == "windows":
            self._prev_cpu = _read_win_cpu_times()

        t_init, t_src = read_initial_temp_c(self.os_family, self.elevated_sensors)
        if t_init is not None:
            self.temp_samples.append(t_init)
            if t_src:
                self._add_note(f"Temp. via {t_src}")

        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self._sample_once()
            except Exception:
                pass
            dt_s = time.perf_counter() - t0
            wait = max(0.05, self.interval_s - dt_s)
            self._stop.wait(wait)

    def stop(self) -> TelemetrySummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        # Faz uma amostra final se ainda não houve tempo suficiente
        if not self.ram_samples:
            try:
                self._sample_once()
            except Exception:
                pass

        return TelemetrySummary(
            ram_max_bytes=max(self.ram_samples) if self.ram_samples else None,
            swap_max_bytes=max(self.swap_samples) if self.swap_samples else None,
            cpu_avg_pct=statistics.fmean(self.cpu_samples) if self.cpu_samples else None,
            cpu_max_pct=max(self.cpu_samples) if self.cpu_samples else None,
            gpu_avg_pct=statistics.fmean(self.gpu_samples) if self.gpu_samples else None,
            gpu_max_pct=max(self.gpu_samples) if self.gpu_samples else None,
            temp_init_c=self.temp_samples[0] if self.temp_samples else None,
            temp_max_c=max(self.temp_samples) if self.temp_samples else None,
            compressed_max_bytes=max(self.compressed_samples) if self.compressed_samples else None,
            sensor_notes=list(self.notes),
        )


def detect_available_sensors(os_family: str, elevated_sensors: bool) -> Dict[str, str]:
    status = {
        "RAM & Swap": "OK (nativo)",
        "CPU (%)": "OK (nativo)",
        "GPU (%)": "N/D",
        "Temperatura (°C)": "N/D",
    }
    if shutil.which("nvidia-smi"):
        status["GPU (%)"] = "OK (nvidia-smi)"
        if os_family == "windows":
            status["Temperatura (°C)"] = "OK (GPU via nvidia-smi; CPU requer HWiNFO64)"
    if os_family == "linux":
        if list(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
            status["GPU (%)"] = "OK (AMD sysfs, sem sudo)"
        elif elevated_sensors and shutil.which("intel_gpu_top"):
            status["GPU (%)"] = "OK (Intel via sudo intel_gpu_top)"
        elif status["GPU (%)"] == "N/D":
            status["GPU (%)"] = "N/D (Intel iGPU exige --elevated-sensors + intel_gpu_top)"
        t, src = read_linux_temp_c()
        if t is not None:
            status["Temperatura (°C)"] = f"OK ({src}, atual: {t:.1f} °C)"
    elif os_family == "macos":
        if shutil.which("macmon"):
            status["GPU (%)"] = "OK (macmon, sem sudo)"
            status["Temperatura (°C)"] = "OK (macmon, sem sudo)"
        elif elevated_sensors:
            status["GPU (%)"] = "OK (sudo powermetrics)"
            status["Temperatura (°C)"] = "Pressão térmica (sudo powermetrics)"
        else:
            status["GPU (%)"] = "N/D (use --elevated-sensors ou instale macmon)"
            status["Temperatura (°C)"] = "N/D (instale macmon ou use --elevated-sensors)"
    return status


# =============================================================================
# Gerenciamento de Arquivos GGUF
# =============================================================================

@dataclasses.dataclass
class ModelArtifact:
    spec: ModelSpec
    path: Path
    size_bytes: int
    sha256: str


def ensure_gguf_downloaded(spec: ModelSpec, models_dir: Path) -> ModelArtifact:
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / spec.gguf_filename
    part = models_dir / (spec.gguf_filename + ".part")

    if target.is_file() and target.stat().st_size > 10 * 1024 * 1024:
        log(f"Modelo GGUF já presente em disco: {target.name} ({format_bytes_gib(target.stat().st_size)})")
    else:
        log(f"Baixando {spec.display_name} ({spec.gguf_filename}) de {spec.hf_repo}...")
        curl = shutil.which("curl")
        if curl:
            # Download resumível com progresso
            cmd = [curl, "-L", "-C", "-", "--fail", "--retry", "3", "--progress-bar", "-o", str(part), spec.hf_url]
            res = subprocess.run(cmd)
            if res.returncode != 0:
                raise RuntimeError(f"Falha no download via curl (exit {res.returncode}) de {spec.hf_url}")
        else:
            log("curl não encontrado; usando urllib (sem barra de progresso)...")
            with urllib.request.urlopen(spec.hf_url, timeout=1800) as resp, part.open("wb") as out:
                shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
        part.replace(target)
        log(f"Download concluído: {target.name} ({format_bytes_gib(target.stat().st_size)})")

    size_bytes = target.stat().st_size
    digest = sha256_file(target)
    return ModelArtifact(spec=spec, path=target.resolve(), size_bytes=size_bytes, sha256=digest)


# =============================================================================
# Estrutura de Resultados
# =============================================================================

@dataclasses.dataclass
class RunRecord:
    engine: str             # "lmstudio" | "ollama"
    model_key: str          # "0.8B" | "4B" | "9B"
    combination: str        # "LM Studio · Qwen3.5 0.8B"
    phase: str              # "Aquecimento" | "Repetição 1" ...
    is_warmup: bool
    status: str             # "OK" | "Falha" | "Não executado"
    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None
    ttft_s: Optional[float] = None
    prompt_eval_s: Optional[float] = None
    load_time_s: Optional[float] = None
    total_time_s: Optional[float] = None
    ram_idle_bytes: Optional[int] = None
    ram_max_bytes: Optional[int] = None
    ram_after_bytes: Optional[int] = None
    swap_init_bytes: Optional[int] = None
    swap_max_bytes: Optional[int] = None
    swap_final_bytes: Optional[int] = None
    cpu_avg_pct: Optional[float] = None
    cpu_max_pct: Optional[float] = None
    gpu_avg_pct: Optional[float] = None
    gpu_max_pct: Optional[float] = None
    temp_init_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    observations: str = ""
    response_text: str = ""

    def to_sheet_row(self, decimal_comma: bool = False) -> List[str]:
        return [
            self.combination,
            self.phase,
            self.status,
            fmt_int(self.prompt_tokens),
            fmt_int(self.output_tokens),
            fmt_num(self.tokens_per_second, 2, decimal_comma),
            fmt_num(self.ttft_s, 3, decimal_comma),
            fmt_num(self.prompt_eval_s, 3, decimal_comma),
            fmt_num(self.load_time_s, 3, decimal_comma),
            fmt_num(self.total_time_s, 3, decimal_comma),
            format_bytes_gib(self.ram_idle_bytes, decimal_comma),
            format_bytes_gib(self.ram_max_bytes, decimal_comma),
            format_bytes_gib(self.ram_after_bytes, decimal_comma),
            format_bytes_gib(self.swap_init_bytes, decimal_comma),
            format_bytes_gib(self.swap_max_bytes, decimal_comma),
            format_bytes_gib(self.swap_final_bytes, decimal_comma),
            fmt_num(self.cpu_avg_pct, 1, decimal_comma),
            fmt_num(self.cpu_max_pct, 1, decimal_comma),
            fmt_num(self.gpu_avg_pct, 1, decimal_comma),
            fmt_num(self.gpu_max_pct, 1, decimal_comma),
            fmt_num(self.temp_init_c, 1, decimal_comma),
            fmt_num(self.temp_max_c, 1, decimal_comma),
            self.observations.replace("\t", " ").replace("\n", " ").strip(),
        ]


# =============================================================================
# Controlador LM Studio (llmster + lms CLI + REST API)
# =============================================================================

class LMStudioRunner:
    def __init__(self, lms_bin: str, port: int, timeout: int):
        self.lms_bin = lms_bin
        self.port = port
        self.timeout = timeout
        self.base_url = f"http://127.0.0.1:{port}"
        self._started_daemon = False

    def start_server(self) -> None:
        log("Iniciando daemon headless da LM Studio (llmster) e servidor local...")
        r_up = run_cmd([self.lms_bin, "daemon", "up"], timeout=60)
        if r_up.returncode == 0:
            self._started_daemon = True
        # Tenta iniciar o servidor na porta configurada
        r_srv = run_cmd([self.lms_bin, "server", "start", "--port", str(self.port)], timeout=30)
        if r_srv.returncode != 0:
            # Pode já estar rodando ou não aceitar --port em versões antigas
            run_cmd([self.lms_bin, "server", "start"], timeout=30)

        # Aguarda API responder
        for _ in range(30):
            for ep in ("/api/v1/models", "/api/v0/models", "/v1/models"):
                try:
                    code, _, _ = http_json(f"{self.base_url}{ep}", timeout=3)
                    if 200 <= code < 300:
                        log(f"Servidor LM Studio pronto em {self.base_url} (endpoint {ep}).")
                        return
                except Exception:
                    pass
            time.sleep(1.0)
        raise RuntimeError(f"Servidor LM Studio não respondeu em {self.base_url} após 30s.")

    def stop_server(self) -> None:
        log("Descarregando modelos e encerrando servidor/daemon da LM Studio...")
        try:
            run_cmd([self.lms_bin, "unload", "--all"], timeout=30)
        except Exception:
            pass
        try:
            run_cmd([self.lms_bin, "server", "stop"], timeout=20)
        except Exception:
            pass
        if self._started_daemon:
            try:
                run_cmd([self.lms_bin, "daemon", "down"], timeout=20)
            except Exception:
                pass

    def find_imported_model_key(self, artifact: ModelArtifact) -> Optional[str]:
        """Verifica em `lms ls` se o GGUF já está importado e retorna sua modelKey."""
        target_stem = artifact.spec.gguf_filename.lower()
        target_short = f"qwen3.5-{artifact.spec.key.lower()}"
        try:
            r = run_cmd([self.lms_bin, "ls", "--json"], timeout=20)
            if r.returncode == 0 and r.stdout.strip():
                items = json.loads(r.stdout)
                if isinstance(items, list):
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        mkey = str(item.get("modelKey") or item.get("id") or "")
                        path_str = str(item.get("path") or "").lower()
                        if target_stem in path_str or (
                            target_short in mkey.lower() and "q4_k_m" in (path_str + " " + mkey.lower())
                        ):
                            return mkey
        except Exception:
            pass

        # Fallback texto simples
        try:
            r = run_cmd([self.lms_bin, "ls"], timeout=20)
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    low = line.lower()
                    if target_short in low and ("q4_k_m" in low or "gguf" in low):
                        token = line.strip().split()[0]
                        if token:
                            return token
        except Exception:
            pass
        return None

    def ensure_model_imported(self, artifact: ModelArtifact) -> str:
        existing = self.find_imported_model_key(artifact)
        if existing:
            log(f"[LM Studio] Modelo já disponível: {existing}")
            return existing

        log(f"[LM Studio] Importando GGUF ({artifact.path.name}) para o repositório local...")
        # Tenta hard-link (não duplica espaço em disco), depois symbolic-link, depois copy
        for link_flag in ("--hard-link", "--symbolic-link", "--copy"):
            r = run_cmd(
                [
                    self.lms_bin,
                    "import",
                    str(artifact.path),
                    link_flag,
                    "--user-repo",
                    artifact.spec.hf_repo,
                    "--yes",
                ],
                timeout=300,
            )
            if r.returncode == 0:
                log(f"[LM Studio] Importado com sucesso ({link_flag}).")
                break
        else:
            raise RuntimeError(f"Falha ao importar {artifact.path.name} via lms import.")

        key = self.find_imported_model_key(artifact)
        if not key:
            # Fallback para o nome do arquivo / repo
            key = f"{artifact.spec.hf_repo.lower()}/{artifact.spec.gguf_filename}"
        return key

    def unload_all(self) -> None:
        run_cmd([self.lms_bin, "unload", "--all"], timeout=45)

    def load_model(self, model_key: str, identifier: str) -> float:
        """Carrega modelo com num_ctx=4096 e GPU automática (sem --gpu explícito) e retorna tempo em s."""
        self.unload_all()
        log(f"[LM Studio] Carregando {model_key} (context={PROTOCOL_PARAMS['num_ctx']}, GPU=auto)...")
        t0 = time.perf_counter()
        cmd = [
            self.lms_bin,
            "load",
            model_key,
            "--identifier",
            identifier,
            "--context-length",
            str(PROTOCOL_PARAMS["num_ctx"]),
            "--yes",
        ]
        r = run_cmd(cmd, timeout=self.timeout)
        elapsed = time.perf_counter() - t0
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "Erro desconhecido").strip()
            raise RuntimeError(f"lms load falhou (exit {r.returncode}): {err[:240]}")
        return elapsed

    def run_inference(self, identifier: str, prompt: str) -> Dict[str, Any]:
        """
        Usa preferencialmente a API nativa /api/v1/chat (com reasoning='off' e stats completos).
        Se retornar 404/405 (LM Studio < 0.4.0), cai automaticamente para /api/v0/chat/completions.
        """
        v1_payload = {
            "model": identifier,
            "input": prompt,
            "temperature": PROTOCOL_PARAMS["temperature"],
            "top_p": PROTOCOL_PARAMS["top_p"],
            "max_output_tokens": PROTOCOL_PARAMS["max_output_tokens"],
            "reasoning": "off",
            "store": False,
            "stream": False,
        }
        code, data, wall_s = http_json(f"{self.base_url}/api/v1/chat", v1_payload, timeout=self.timeout)
        if 200 <= code < 300:
            stats = data.get("stats") or {}
            prompt_tokens = stats.get("input_tokens")
            output_tokens = stats.get("total_output_tokens")
            reasoning_tokens = stats.get("reasoning_output_tokens") or 0
            tps = stats.get("tokens_per_second")
            ttft = stats.get("time_to_first_token_seconds")
            if ttft is None:
                ttft = stats.get("time_to_first_token")
            gen_time = stats.get("generation_time")
            if gen_time is None and tps and output_tokens:
                gen_time = float(output_tokens) / float(tps)
            total_s = (float(ttft) + float(gen_time)) if (ttft is not None and gen_time is not None) else wall_s

            # Extrai texto do array output
            text_parts: List[str] = []
            for item in data.get("output") or []:
                if isinstance(item, dict) and item.get("type") == "message" and item.get("content"):
                    text_parts.append(str(item["content"]))
                elif isinstance(item, dict) and item.get("content") and item.get("type") != "reasoning":
                    text_parts.append(str(item["content"]))
            content = "\n".join(text_parts).strip()

            notes: List[str] = ["API /api/v1/chat"]
            if reasoning_tokens and int(reasoning_tokens) > 0:
                notes.append(f"AVISO: {reasoning_tokens} reasoning tokens detectados")

            return {
                "prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
                "output_tokens": int(output_tokens) if output_tokens is not None else None,
                "tokens_per_second": float(tps) if tps is not None else None,
                "ttft_s": float(ttft) if ttft is not None else None,
                "prompt_eval_s": float(ttft) if ttft is not None else None,  # modelo já carregado em RAM
                "total_time_s": float(total_s),
                "response_text": content,
                "notes": notes,
            }

        if code not in (404, 405):
            raise RuntimeError(f"LM Studio /api/v1/chat HTTP {code}: {str(data)[:240]}")

        # Fallback: /api/v0/chat/completions (LM Studio 0.3.6+)
        v0_payload = {
            "model": identifier,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": PROTOCOL_PARAMS["temperature"],
            "top_p": PROTOCOL_PARAMS["top_p"],
            "max_tokens": PROTOCOL_PARAMS["max_output_tokens"],
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        code, data, wall_s = http_json(f"{self.base_url}/api/v0/chat/completions", v0_payload, timeout=self.timeout)
        if not (200 <= code < 300):
            raise RuntimeError(f"LM Studio /api/v0/chat/completions HTTP {code}: {str(data)[:240]}")

        usage = data.get("usage") or {}
        stats = data.get("stats") or {}
        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "").strip()

        ttft = stats.get("time_to_first_token")
        gen_time = stats.get("generation_time")
        total_s = (float(ttft) + float(gen_time)) if (ttft is not None and gen_time is not None) else wall_s
        notes = ["API /api/v0/chat/completions"]
        if "<think>" in content:
            notes.append("AVISO: tag <think> detectada na resposta")

        return {
            "prompt_tokens": int(usage["prompt_tokens"]) if "prompt_tokens" in usage else None,
            "output_tokens": int(usage["completion_tokens"]) if "completion_tokens" in usage else None,
            "tokens_per_second": float(stats["tokens_per_second"]) if "tokens_per_second" in stats else None,
            "ttft_s": float(ttft) if ttft is not None else None,
            "prompt_eval_s": float(ttft) if ttft is not None else None,
            "total_time_s": float(total_s),
            "response_text": content,
            "notes": notes,
        }


# =============================================================================
# Controlador Ollama (CLI + REST API)
# =============================================================================

class OllamaRunner:
    def __init__(self, ollama_bin: str, port: int, timeout: int):
        self.ollama_bin = ollama_bin
        self.port = port
        self.timeout = timeout
        self.base_url = f"http://127.0.0.1:{port}"
        self._serve_proc: Optional[subprocess.Popen[str]] = None

    def is_running(self) -> bool:
        try:
            code, _, _ = http_json(f"{self.base_url}/api/tags", timeout=2)
            return 200 <= code < 300
        except Exception:
            return False

    def ensure_stopped_models(self) -> None:
        """Descarrega quaisquer modelos carregados no Ollama para garantir isolamento de RAM."""
        if not self.is_running():
            return
        try:
            code, data, _ = http_json(f"{self.base_url}/api/ps", timeout=5)
            if 200 <= code < 300:
                for m in data.get("models") or []:
                    name = m.get("name") or m.get("model")
                    if name:
                        log(f"[Ollama] Descarregando modelo em memória: {name}")
                        http_json(
                            f"{self.base_url}/api/generate",
                            {"model": name, "keep_alive": 0},
                            timeout=30,
                        )
        except Exception:
            pass

    def start_server(self) -> None:
        if self.is_running():
            log(f"Serviço Ollama já está ativo em {self.base_url}.")
            return
        log("Iniciando serviço local do Ollama (`ollama serve`)...")
        env = os.environ.copy()
        env["OLLAMA_HOST"] = f"127.0.0.1:{self.port}"
        self._serve_proc = subprocess.Popen(
            [self.ollama_bin, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
        )
        for _ in range(30):
            if self.is_running():
                log(f"Ollama pronto em {self.base_url}.")
                return
            time.sleep(1.0)
        raise RuntimeError(f"Ollama não respondeu em {self.base_url} após 30s.")

    def stop_server(self) -> None:
        self.ensure_stopped_models()
        if self._serve_proc is not None:
            log("Encerrando processo `ollama serve` iniciado pelo script...")
            self._serve_proc.terminate()
            try:
                self._serve_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._serve_proc.kill()
            self._serve_proc = None

    def model_exists(self, tag: str) -> bool:
        try:
            code, data, _ = http_json(f"{self.base_url}/api/tags", timeout=10)
            if 200 <= code < 300:
                for m in data.get("models") or []:
                    name = str(m.get("name") or "")
                    if name == tag or name == f"{tag}:latest":
                        return True
        except Exception:
            pass
        return False

    def ensure_model_imported(self, artifact: ModelArtifact, models_dir: Path) -> str:
        tag = artifact.spec.ollama_tag
        if self.model_exists(tag):
            log(f"[Ollama] Modelo já importado: {tag}")
            return tag

        modelfile_path = models_dir / f"Modelfile-{artifact.spec.key}"
        modelfile_content = (
            f"FROM {artifact.path}\n"
            f"PARAMETER num_ctx {PROTOCOL_PARAMS['num_ctx']}\n"
            f"PARAMETER temperature {PROTOCOL_PARAMS['temperature']}\n"
            f"PARAMETER top_p {PROTOCOL_PARAMS['top_p']}\n"
        )
        modelfile_path.write_text(modelfile_content, encoding="utf-8")
        log(f"[Ollama] Criando modelo {tag} a partir do mesmo GGUF ({artifact.path.name})...")
        r = run_cmd([self.ollama_bin, "create", tag, "-f", str(modelfile_path)], timeout=300)
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "Erro desconhecido").strip()
            raise RuntimeError(f"ollama create falhou (exit {r.returncode}): {err[:240]}")
        log(f"[Ollama] Modelo {tag} criado com sucesso.")
        return tag

    def unload_model(self, tag: str) -> None:
        try:
            http_json(
                f"{self.base_url}/api/chat",
                {"model": tag, "messages": [], "keep_alive": 0},
                timeout=30,
            )
        except Exception:
            try:
                run_cmd([self.ollama_bin, "stop", tag], timeout=20)
            except Exception:
                pass

    def run_inference(self, tag: str, prompt: str) -> Dict[str, Any]:
        """
        Usa /api/chat com think=false (suportado nativamente para Qwen3.5) e retorna
        as métricas exatas do Apêndice C (durações em nanossegundos ÷ 10^9).
        """
        payload = {
            "model": tag,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "num_ctx": PROTOCOL_PARAMS["num_ctx"],
                "temperature": PROTOCOL_PARAMS["temperature"],
                "top_p": PROTOCOL_PARAMS["top_p"],
                "num_predict": PROTOCOL_PARAMS["max_output_tokens"],
            },
        }
        code, data, wall_s = http_json(f"{self.base_url}/api/chat", payload, timeout=self.timeout)
        if not (200 <= code < 300):
            raise RuntimeError(f"Ollama /api/chat HTTP {code}: {str(data)[:240]}")

        prompt_eval_count = data.get("prompt_eval_count")
        eval_count = data.get("eval_count")
        load_ns = data.get("load_duration") or 0
        prompt_eval_ns = data.get("prompt_eval_duration") or 0
        eval_ns = data.get("eval_duration") or 0
        total_ns = data.get("total_duration")

        load_s = load_ns / 1e9
        prompt_eval_s = prompt_eval_ns / 1e9
        eval_s = eval_ns / 1e9
        ttft_s = (load_ns + prompt_eval_ns) / 1e9  # Fórmula oficial do Apêndice C
        tps = (float(eval_count) / eval_s) if (eval_count and eval_s > 0) else None
        total_s = (total_ns / 1e9) if total_ns is not None else wall_s

        msg = data.get("message") or {}
        content = str(msg.get("content") or "").strip()
        thinking = str(msg.get("thinking") or "").strip()

        notes: List[str] = ["API /api/chat (think=false)"]
        if thinking or "<think>" in content:
            notes.append("AVISO: tokens de raciocínio detectados")

        return {
            "prompt_tokens": int(prompt_eval_count) if prompt_eval_count is not None else None,
            "output_tokens": int(eval_count) if eval_count is not None else None,
            "tokens_per_second": tps,
            "ttft_s": ttft_s,
            "prompt_eval_s": prompt_eval_s,
            "load_time_s": load_s,
            "total_time_s": total_s,
            "response_text": content,
            "notes": notes,
        }


# =============================================================================
# Orquestração das Combinações
# =============================================================================

def snapshot_idle_or_after(os_family: str, stabilize_s: int, label: str) -> MemorySnapshot:
    if stabilize_s > 0:
        log(f"Aguardando {stabilize_s}s para estabilização ({label})...")
        time.sleep(stabilize_s)
    snap = read_memory_snapshot(os_family)
    if os_family == "windows":
        pf = read_windows_pagefile_exact()
        if pf is not None:
            snap.swap_used_bytes = pf
    return snap


def execute_lmstudio_model(
    runner: LMStudioRunner,
    artifact: ModelArtifact,
    sys_info: SystemInfo,
    reps: int,
    do_warmup: bool,
    stabilize_s: int,
    elevated_sensors: bool,
) -> List[RunRecord]:
    combo = f"{ENGINE_DISPLAY['lmstudio']} · {artifact.spec.display_name}"
    phases: List[Tuple[str, bool]] = []
    if do_warmup:
        phases.append(("Aquecimento", True))
    for i in range(1, reps + 1):
        phases.append((f"Repetição {i}", False))

    records: List[RunRecord] = []
    model_key = runner.ensure_model_imported(artifact)

    # 1. Estado em repouso antes de carregar
    runner.unload_all()
    idle = snapshot_idle_or_after(sys_info.os_family, stabilize_s, f"repouso {combo}")
    t_init_global, _ = read_initial_temp_c(sys_info.os_family, elevated_sensors)

    # 2. Carregar modelo e medir tempo de carregamento + telemetria durante carga
    load_mon = TelemetryMonitor(sys_info.os_family, elevated_sensors=elevated_sensors)
    load_mon.start()
    try:
        load_time_s = runner.load_model(model_key, artifact.spec.lms_identifier)
        load_tel = load_mon.stop()
        log(f"[{combo}] Modelo carregado em {load_time_s:.2f}s.")
    except Exception as exc:
        load_tel = load_mon.stop()
        err_msg = f"Falha ao carregar modelo: {exc}"
        log(f"[{combo}] ERRO: {err_msg}")
        after = snapshot_idle_or_after(sys_info.os_family, stabilize_s, f"pós-falha {combo}")
        for idx, (phase_name, is_wu) in enumerate(phases):
            records.append(
                RunRecord(
                    engine="lmstudio",
                    model_key=artifact.spec.key,
                    combination=combo,
                    phase=phase_name,
                    is_warmup=is_wu,
                    status="Falha" if idx == 0 else "Não executado",
                    ram_idle_bytes=idle.ram_used_bytes,
                    ram_max_bytes=load_tel.ram_max_bytes,
                    ram_after_bytes=after.ram_used_bytes,
                    swap_init_bytes=idle.swap_used_bytes,
                    swap_max_bytes=load_tel.swap_max_bytes,
                    swap_final_bytes=after.swap_used_bytes,
                    temp_init_c=t_init_global,
                    temp_max_c=load_tel.temp_max_c,
                    observations=err_msg if idx == 0 else "Não executado devido à falha no carregamento.",
                )
            )
        return records

    # 3. Executar aquecimento + repetições oficiais
    for phase_name, is_wu in phases:
        log(f"[{combo}] Executando {phase_name}...")
        mon = TelemetryMonitor(sys_info.os_family, elevated_sensors=elevated_sensors)
        mon.start()
        try:
            res = runner.run_inference(artifact.spec.lms_identifier, OFFICIAL_PROMPT)
            tel = mon.stop()
            notes = list(res.get("notes") or []) + list(tel.sensor_notes)
            if tel.compressed_max_bytes is not None:
                notes.append(f"Mem. comprimida máx: {format_bytes_gib(tel.compressed_max_bytes)}")

            rec = RunRecord(
                engine="lmstudio",
                model_key=artifact.spec.key,
                combination=combo,
                phase=phase_name,
                is_warmup=is_wu,
                status="OK",
                prompt_tokens=res["prompt_tokens"],
                output_tokens=res["output_tokens"],
                tokens_per_second=res["tokens_per_second"],
                ttft_s=res["ttft_s"],
                prompt_eval_s=res["prompt_eval_s"],
                load_time_s=load_time_s if is_wu else 0.0,
                total_time_s=res["total_time_s"],
                ram_idle_bytes=idle.ram_used_bytes,
                ram_max_bytes=max(
                    [x for x in (tel.ram_max_bytes, load_tel.ram_max_bytes if is_wu else None) if x is not None],
                    default=None,
                ),
                swap_init_bytes=idle.swap_used_bytes,
                swap_max_bytes=max(
                    [x for x in (tel.swap_max_bytes, load_tel.swap_max_bytes if is_wu else None) if x is not None],
                    default=None,
                ),
                cpu_avg_pct=tel.cpu_avg_pct,
                cpu_max_pct=tel.cpu_max_pct,
                gpu_avg_pct=tel.gpu_avg_pct,
                gpu_max_pct=tel.gpu_max_pct,
                temp_init_c=tel.temp_init_c if tel.temp_init_c is not None else t_init_global,
                temp_max_c=tel.temp_max_c,
                observations="; ".join(notes),
                response_text=res["response_text"],
            )
            log(
                f"[{combo}] {phase_name} OK — "
                f"{fmt_num(rec.tokens_per_second)} tok/s | TTFT {fmt_num(rec.ttft_s, 3)}s | "
                f"Total {fmt_num(rec.total_time_s, 3)}s | Saída {fmt_int(rec.output_tokens)} tok"
            )
            records.append(rec)
        except Exception as exc:
            tel = mon.stop()
            err_msg = f"Erro na inferência: {exc}"
            log(f"[{combo}] {phase_name} FALHA — {err_msg}")
            records.append(
                RunRecord(
                    engine="lmstudio",
                    model_key=artifact.spec.key,
                    combination=combo,
                    phase=phase_name,
                    is_warmup=is_wu,
                    status="Falha",
                    load_time_s=load_time_s if is_wu else 0.0,
                    ram_idle_bytes=idle.ram_used_bytes,
                    ram_max_bytes=tel.ram_max_bytes,
                    swap_init_bytes=idle.swap_used_bytes,
                    swap_max_bytes=tel.swap_max_bytes,
                    cpu_avg_pct=tel.cpu_avg_pct,
                    cpu_max_pct=tel.cpu_max_pct,
                    gpu_avg_pct=tel.gpu_avg_pct,
                    gpu_max_pct=tel.gpu_max_pct,
                    temp_init_c=tel.temp_init_c,
                    temp_max_c=tel.temp_max_c,
                    observations=err_msg,
                )
            )

    # 4. Descarregar modelo e medir RAM/Swap após execução
    runner.unload_all()
    after = snapshot_idle_or_after(sys_info.os_family, stabilize_s, f"pós-execução {combo}")
    for rec in records:
        rec.ram_after_bytes = after.ram_used_bytes
        rec.swap_final_bytes = after.swap_used_bytes

    return records


def execute_ollama_model(
    runner: OllamaRunner,
    artifact: ModelArtifact,
    models_dir: Path,
    sys_info: SystemInfo,
    reps: int,
    do_warmup: bool,
    stabilize_s: int,
    elevated_sensors: bool,
) -> List[RunRecord]:
    combo = f"{ENGINE_DISPLAY['ollama']} · {artifact.spec.display_name}"
    phases: List[Tuple[str, bool]] = []
    if do_warmup:
        phases.append(("Aquecimento", True))
    for i in range(1, reps + 1):
        phases.append((f"Repetição {i}", False))

    records: List[RunRecord] = []
    tag = runner.ensure_model_imported(artifact, models_dir)

    # 1. Descarregar qualquer modelo anterior e medir repouso
    runner.ensure_stopped_models()
    idle = snapshot_idle_or_after(sys_info.os_family, stabilize_s, f"repouso {combo}")
    t_init_global, _ = read_initial_temp_c(sys_info.os_family, elevated_sensors)

    # 2. Executar aquecimento (que carrega o modelo na RAM) + repetições oficiais
    abort_rest = False
    for phase_name, is_wu in phases:
        if abort_rest:
            records.append(
                RunRecord(
                    engine="ollama",
                    model_key=artifact.spec.key,
                    combination=combo,
                    phase=phase_name,
                    is_warmup=is_wu,
                    status="Não executado",
                    ram_idle_bytes=idle.ram_used_bytes,
                    swap_init_bytes=idle.swap_used_bytes,
                    observations="Não executado após falha crítica no aquecimento/carregamento.",
                )
            )
            continue

        log(f"[{combo}] Executando {phase_name}...")
        mon = TelemetryMonitor(sys_info.os_family, elevated_sensors=elevated_sensors)
        mon.start()
        try:
            res = runner.run_inference(tag, OFFICIAL_PROMPT)
            tel = mon.stop()
            notes = list(res.get("notes") or []) + list(tel.sensor_notes)
            if tel.compressed_max_bytes is not None:
                notes.append(f"Mem. comprimida máx: {format_bytes_gib(tel.compressed_max_bytes)}")

            rec = RunRecord(
                engine="ollama",
                model_key=artifact.spec.key,
                combination=combo,
                phase=phase_name,
                is_warmup=is_wu,
                status="OK",
                prompt_tokens=res["prompt_tokens"],
                output_tokens=res["output_tokens"],
                tokens_per_second=res["tokens_per_second"],
                ttft_s=res["ttft_s"],
                prompt_eval_s=res["prompt_eval_s"],
                load_time_s=res["load_time_s"],
                total_time_s=res["total_time_s"],
                ram_idle_bytes=idle.ram_used_bytes,
                ram_max_bytes=tel.ram_max_bytes,
                swap_init_bytes=idle.swap_used_bytes,
                swap_max_bytes=tel.swap_max_bytes,
                cpu_avg_pct=tel.cpu_avg_pct,
                cpu_max_pct=tel.cpu_max_pct,
                gpu_avg_pct=tel.gpu_avg_pct,
                gpu_max_pct=tel.gpu_max_pct,
                temp_init_c=tel.temp_init_c if tel.temp_init_c is not None else t_init_global,
                temp_max_c=tel.temp_max_c,
                observations="; ".join(notes),
                response_text=res["response_text"],
            )
            log(
                f"[{combo}] {phase_name} OK — "
                f"{fmt_num(rec.tokens_per_second)} tok/s | TTFT {fmt_num(rec.ttft_s, 3)}s | "
                f"Load {fmt_num(rec.load_time_s, 3)}s | Total {fmt_num(rec.total_time_s, 3)}s | "
                f"Saída {fmt_int(rec.output_tokens)} tok"
            )
            records.append(rec)
        except Exception as exc:
            tel = mon.stop()
            err_msg = f"Erro na inferência/carregamento: {exc}"
            log(f"[{combo}] {phase_name} FALHA — {err_msg}")
            records.append(
                RunRecord(
                    engine="ollama",
                    model_key=artifact.spec.key,
                    combination=combo,
                    phase=phase_name,
                    is_warmup=is_wu,
                    status="Falha",
                    ram_idle_bytes=idle.ram_used_bytes,
                    ram_max_bytes=tel.ram_max_bytes,
                    swap_init_bytes=idle.swap_used_bytes,
                    swap_max_bytes=tel.swap_max_bytes,
                    cpu_avg_pct=tel.cpu_avg_pct,
                    cpu_max_pct=tel.cpu_max_pct,
                    gpu_avg_pct=tel.gpu_avg_pct,
                    gpu_max_pct=tel.gpu_max_pct,
                    temp_init_c=tel.temp_init_c,
                    temp_max_c=tel.temp_max_c,
                    observations=err_msg,
                )
            )
            if is_wu and ("memory" in err_msg.lower() or "oom" in err_msg.lower() or "timed out" in err_msg.lower()):
                abort_rest = True

    # 3. Descarregar modelo e medir RAM/Swap após execução
    runner.unload_model(tag)
    after = snapshot_idle_or_after(sys_info.os_family, stabilize_s, f"pós-execução {combo}")
    for rec in records:
        rec.ram_after_bytes = after.ram_used_bytes
        rec.swap_final_bytes = after.swap_used_bytes

    return records


# =============================================================================
# Geração de Relatórios (.md, .tsv e respostas para avaliação cega)
# =============================================================================

def md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def write_outputs(
    out_dir: Path,
    participant: str,
    sys_info: SystemInfo,
    artifacts: Dict[str, ModelArtifact],
    records: List[RunRecord],
    selected_engines: List[str],
    selected_models: List[str],
    decimal_comma_tsv: bool,
) -> Tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "relatorio_benchmark.md"
    tsv_path = out_dir / "resultados_planilha.tsv"
    resp_path = out_dir / "respostas_avaliacao.md"

    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cores_str = (
        f"{sys_info.cpu_physical} núcleos físicos / {sys_info.cpu_logical} threads"
        if sys_info.cpu_physical
        else f"{sys_info.cpu_logical or 'N/D'} threads"
    )

    lines: List[str] = [
        f"# Relatório de Benchmark de LLMs Locais — {participant}",
        "",
        f"- **Data/Hora:** {now_str}",
        f"- **Engines testadas:** {', '.join(ENGINE_DISPLAY[e] for e in selected_engines)}",
        f"- **Modelos testados:** {', '.join(selected_models)}",
        "",
        "## 1. Configuração da Máquina (Aba `Configuração Geral`)",
        "",
        "| Campo | Valor |",
        "| --- | --- |",
        f"| Integrante | {md_escape(participant)} |",
        f"| Hostname | `{md_escape(sys_info.hostname)}` |",
        f"| Sistema operacional | {md_escape(sys_info.os_pretty)} (`{sys_info.arch}`) |",
        f"| Processador | {md_escape(sys_info.cpu_model)} |",
        f"| Núcleos físicos / threads | {cores_str} |",
        f"| Memória RAM total | {format_bytes_gib(sys_info.ram_total_bytes)} |",
        f"| GPU | {md_escape(sys_info.gpu_info)} |",
        f"| Versão do LM Studio (`lms`) | `{md_escape(sys_info.lms_version)}` |",
        f"| Versão do Ollama | `{md_escape(sys_info.ollama_version)}` |",
        "",
        "## 2. Parâmetros do Protocolo e Artefatos GGUF",
        "",
        "| Parâmetro | Valor |",
        "| --- | --- |",
        f"| Quantização | `{PROTOCOL_PARAMS['quantization']}` |",
        f"| Contexto (`num_ctx`) | `{PROTOCOL_PARAMS['num_ctx']}` tokens |",
        f"| Temperatura | `{PROTOCOL_PARAMS['temperature']}` |",
        f"| Top-p | `{PROTOCOL_PARAMS['top_p']}` |",
        f"| Máximo de saída | `{PROTOCOL_PARAMS['max_output_tokens']}` tokens |",
        f"| Requisições simultâneas | `{PROTOCOL_PARAMS['concurrent_requests']}` |",
        f"| GPU | {PROTOCOL_PARAMS['gpu']} |",
        f"| Reasoning | `{PROTOCOL_PARAMS['reasoning']}` |",
        "",
        "| Modelo | Arquivo GGUF | Tamanho | SHA-256 |",
        "| --- | --- | --- | --- |",
    ]

    for mkey in selected_models:
        art = artifacts.get(mkey)
        if art:
            lines.append(
                f"| {art.spec.display_name} | `{art.spec.gguf_filename}` | "
                f"{format_bytes_gib(art.size_bytes)} ({art.size_bytes:,} bytes) | `{art.sha256}` |"
            )

    lines += [
        "",
        "## 3. Resultados Completos (Compatível com a Planilha)",
        "",
        "| " + " | ".join(SHEET_COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(SHEET_COLUMNS)) + " |",
    ]

    for rec in records:
        row = [md_escape(c) for c in rec.to_sheet_row(decimal_comma=False)]
        lines.append("| " + " | ".join(row) + " |")

    # Resumo (médias excluindo Aquecimento, igual à aba Resumo da planilha)
    lines += [
        "",
        "## 4. Resumo por Combinação (Excluindo Aquecimento — Aba `Resumo`)",
        "",
        "| Programa | Modelo | Tokens/s média | Tokens/s desvio | TTFT médio (s) | Tempo total médio (s) | "
        "RAM máx média | Swap máx média | CPU máx média (%) | GPU máx média (%) | Temp. máx média (°C) | Reps válidas |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for eng in selected_engines:
        for mkey in selected_models:
            reps_ok = [
                r for r in records
                if r.engine == eng and r.model_key == mkey and (not r.is_warmup) and r.status == "OK"
            ]
            tps_vals = [r.tokens_per_second for r in reps_ok if r.tokens_per_second is not None]
            ttft_vals = [r.ttft_s for r in reps_ok if r.ttft_s is not None]
            tot_vals = [r.total_time_s for r in reps_ok if r.total_time_s is not None]
            ram_vals = [r.ram_max_bytes for r in reps_ok if r.ram_max_bytes is not None]
            swp_vals = [r.swap_max_bytes for r in reps_ok if r.swap_max_bytes is not None]
            cpu_vals = [r.cpu_max_pct for r in reps_ok if r.cpu_max_pct is not None]
            gpu_vals = [r.gpu_max_pct for r in reps_ok if r.gpu_max_pct is not None]
            tmp_vals = [r.temp_max_c for r in reps_ok if r.temp_max_c is not None]

            tps_mean = statistics.fmean(tps_vals) if tps_vals else None
            tps_std = statistics.stdev(tps_vals) if len(tps_vals) >= 2 else (0.0 if len(tps_vals) == 1 else None)
            ttft_mean = statistics.fmean(ttft_vals) if ttft_vals else None
            tot_mean = statistics.fmean(tot_vals) if tot_vals else None
            ram_mean = int(statistics.fmean(ram_vals)) if ram_vals else None
            swp_mean = int(statistics.fmean(swp_vals)) if swp_vals else None
            cpu_mean = statistics.fmean(cpu_vals) if cpu_vals else None
            gpu_mean = statistics.fmean(gpu_vals) if gpu_vals else None
            tmp_mean = statistics.fmean(tmp_vals) if tmp_vals else None

            lines.append(
                f"| {ENGINE_DISPLAY[eng]} | {mkey} | {fmt_num(tps_mean)} | {fmt_num(tps_std)} | "
                f"{fmt_num(ttft_mean, 3)} | {fmt_num(tot_mean, 3)} | {format_bytes_gib(ram_mean)} | "
                f"{format_bytes_gib(swp_mean)} | {fmt_num(cpu_mean, 1)} | {fmt_num(gpu_mean, 1)} | "
                f"{fmt_num(tmp_mean, 1)} | {len(reps_ok)} |"
            )

    # Prompt oficial + Respostas geradas
    lines += [
        "",
        "## 5. Prompt Experimental Utilizado",
        "",
        "```text",
        OFFICIAL_PROMPT,
        "```",
        "",
        "## 6. Respostas Geradas (Para Avaliação Qualitativa — Aba `Avaliação`)",
        "",
    ]

    resp_lines: List[str] = [
        f"# Respostas para Avaliação Cega — {participant}",
        "",
        f"Gerado em: {now_str}",
        "",
    ]

    for rec in records:
        section_header = f"### {rec.combination} — {rec.phase} (`{rec.status}`)"
        body = rec.response_text if rec.response_text else "_(Sem resposta / falha na execução)_"
        lines += [section_header, "", "```text", body, "```", ""]
        if not rec.is_warmup:
            resp_lines += [section_header, "", "```text", body, "```", ""]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    resp_path.write_text("\n".join(resp_lines), encoding="utf-8")

    # TSV pronto para colar no Google Sheets
    tsv_lines = ["\t".join(SHEET_COLUMNS)]
    for rec in records:
        tsv_lines.append("\t".join(rec.to_sheet_row(decimal_comma=decimal_comma_tsv)))
    tsv_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    return md_path, tsv_path, resp_path


# =============================================================================
# Parsing de Argumentos e Ponto de Entrada
# =============================================================================

def parse_models(raw_models: Optional[List[str]]) -> List[str]:
    if not raw_models:
        return ["0.8B", "4B", "9B"]
    selected: List[str] = []
    for item in raw_models:
        for token in item.split(","):
            norm = token.strip().lower()
            if not norm:
                continue
            if norm not in MODEL_ALIASES:
                valid = ", ".join(MODEL_CATALOG.keys())
                raise argparse.ArgumentTypeError(
                    f"Modelo inválido '{token}'. Valores aceitos: {valid} (ex.: --model 0.8b --model 4b)"
                )
            canonical = MODEL_ALIASES[norm]
            if canonical not in selected:
                selected.append(canonical)
    # Preserva a ordem oficial do protocolo (0.8B -> 4B -> 9B)
    order = ["0.8B", "4B", "9B"]
    return [m for m in order if m in selected]


def parse_engines(args: argparse.Namespace) -> List[str]:
    if args.lmstudio or args.ollama:
        if args.engine != "all":
            raise SystemExit("Erro: não combine --engine com --lmstudio/--ollama ao mesmo tempo.")
        engines: List[str] = []
        if args.lmstudio:
            engines.append("lmstudio")
        if args.ollama:
            engines.append("ollama")
        return engines
    if args.engine == "all":
        return ["lmstudio", "ollama"]
    return [args.engine]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="benchmark.py",
        description=(
            "Benchmark automatizado de LLMs locais (LM Studio headless / llmster + Ollama) "
            "seguindo o protocolo oficial de Arquitetura de Computadores (IFAL)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemplos:\n"
            "  python3 benchmark.py                             # Roda LM Studio + Ollama com 0.8B, 4B e 9B\n"
            "  python3 benchmark.py --lmstudio --model 0.8b     # Apenas LM Studio com Qwen3.5 0.8B\n"
            "  python3 benchmark.py --ollama -m 0.8b -m 4b      # Apenas Ollama com 0.8B e 4B\n"
            "  python3 benchmark.py --engine lmstudio -m 4b,9b  # Apenas LM Studio com 4B e 9B\n"
            "  python3 benchmark.py --dry-run                   # Checa SO, ferramentas, modelos e sensores\n"
        ),
    )

    eng_group = p.add_argument_group("Seleção de Engine")
    eng_group.add_argument(
        "--engine",
        choices=["all", "lmstudio", "ollama"],
        default="all",
        help="Qual engine executar (padrão: all -> lmstudio seguido de ollama).",
    )
    eng_group.add_argument(
        "--lmstudio",
        action="store_true",
        help="Atalho para executar no LM Studio (headless llmster + lms). Pode combinar com --ollama.",
    )
    eng_group.add_argument(
        "--ollama",
        action="store_true",
        help="Atalho para executar no Ollama. Pode combinar com --lmstudio.",
    )

    mod_group = p.add_argument_group("Seleção de Modelos")
    mod_group.add_argument(
        "-m",
        "--model",
        "--models",
        dest="models",
        action="append",
        metavar="MODELO",
        help=(
            "Modelo(s) a testar: 0.8b, 4b, 9b. Pode ser repetido (-m 0.8b -m 4b) "
            "ou separado por vírgula (-m 0.8b,4b). Sem a flag, testa os 3."
        ),
    )

    proto_group = p.add_argument_group("Protocolo e Coleta")
    proto_group.add_argument(
        "--participant",
        default=getpass.getuser(),
        help="Nome do integrante para constar no relatório (ex.: Miguel, Talys, Raul, Givanildo).",
    )
    proto_group.add_argument(
        "--reps",
        type=int,
        default=3,
        help="Número de repetições oficiais após o aquecimento (padrão oficial: 3).",
    )
    proto_group.add_argument(
        "--no-warmup",
        action="store_true",
        help="Pula a execução de aquecimento (não recomendado para a coleta oficial).",
    )
    proto_group.add_argument(
        "--elevated-sensors",
        action="store_true",
        help=(
            "Habilita leitura opcional de sensores com sudo não-interativo "
            "(powermetrics no macOS / intel_gpu_top no Linux). Nunca eleva lms ou ollama."
        ),
    )
    proto_group.add_argument(
        "--stabilize",
        type=int,
        default=5,
        help="Segundos de pausa para estabilização de RAM/swap antes e depois de cada modelo (padrão: 5).",
    )
    proto_group.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout em segundos por carregamento/inferência (padrão: 600).",
    )

    io_group = p.add_argument_group("Caminhos, Portas e Saída")
    io_group.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models",
        help="Pasta de cache dos arquivos GGUF (padrão: ./models).",
    )
    io_group.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Pasta onde os relatórios Markdown/TSV serão salvos (padrão: ./results).",
    )
    io_group.add_argument(
        "--lms-port",
        type=int,
        default=1234,
        help="Porta do servidor local da LM Studio (padrão: 1234).",
    )
    io_group.add_argument(
        "--ollama-port",
        type=int,
        default=11434,
        help="Porta do servidor local do Ollama (padrão: 11434).",
    )
    io_group.add_argument(
        "--decimal-dot",
        action="store_true",
        help="Usa ponto decimal (.) em vez de vírgula (,) no arquivo .tsv para a planilha.",
    )
    io_group.add_argument(
        "--skip-install",
        action="store_true",
        help="Flag usada pelos launchers (run.sh / run.ps1) para pular instalação automática.",
    )
    io_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas detecta SO, hardware, ferramentas, modelos em cache e sensores sem rodar inferência.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        selected_models = parse_models(args.models)
    except argparse.ArgumentTypeError as e:
        parser.error(str(e))

    selected_engines = parse_engines(args)

    lms_bin = find_lms_bin()
    ollama_bin = find_ollama_bin()
    sys_info = detect_system_info(lms_bin, ollama_bin)
    sensors = detect_available_sensors(sys_info.os_family, args.elevated_sensors)

    print("=" * 72)
    print("  BENCHMARK DE LLMs LOCAIS — ARQUITETURA DE COMPUTADORES (IFAL)")
    print("=" * 72)
    print(f"  Integrante       : {args.participant}")
    print(f"  SO / Arquitetura : {sys_info.os_pretty} ({sys_info.arch})")
    if sys_info.is_immutable:
        print("  Nota Linux       : Sistema imutável detectado (ostree/Bazzite) — modo user-space")
    print(f"  CPU              : {sys_info.cpu_model} ({sys_info.cpu_physical or '?'}C / {sys_info.cpu_logical or '?'}T)")
    print(f"  RAM Total        : {format_bytes_gib(sys_info.ram_total_bytes)}")
    print(f"  GPU              : {sys_info.gpu_info}")
    print(f"  LM Studio (`lms`): {lms_bin or 'NÃO ENCONTRADO'} ({sys_info.lms_version})")
    print(f"  Ollama           : {ollama_bin or 'NÃO ENCONTRADO'} ({sys_info.ollama_version})")
    print(f"  Engines          : {', '.join(ENGINE_DISPLAY[e] for e in selected_engines)}")
    print(f"  Modelos          : {', '.join(selected_models)}")
    print(f"  Aquecimento+Reps : {'1 aquecimento + ' if not args.no_warmup else 'sem aquecimento + '}{args.reps} repetições")
    print(f"  Sensores         : RAM={sensors['RAM & Swap']} | CPU={sensors['CPU (%)']} | "
          f"GPU={sensors['GPU (%)']} | Temp={sensors['Temperatura (°C)']}")
    print("=" * 72)

    if args.dry_run:
        print("\n[DRY-RUN] Verificando cache de modelos GGUF em:", args.models_dir)
        for mkey in selected_models:
            spec = MODEL_CATALOG[mkey]
            p = args.models_dir / spec.gguf_filename
            if p.is_file():
                print(f"  - {spec.display_name}: PRESENTE ({format_bytes_gib(p.stat().st_size)})")
            else:
                print(f"  - {spec.display_name}: ausente (será baixado de {spec.hf_url})")
        print("\n[DRY-RUN] Concluído com sucesso. Nenhuma inferência foi executada.")
        return 0

    # Valida ferramentas necessárias para as engines selecionadas
    if "lmstudio" in selected_engines and not lms_bin:
        log("ERRO: CLI `lms` (llmster) não encontrada. Execute via run.sh / run.ps1 ou instale manualmente.")
        return 2
    if "ollama" in selected_engines and not ollama_bin:
        log("ERRO: `ollama` não encontrado. Execute via run.sh / run.ps1 ou instale manualmente.")
        return 2

    # 1. Garante download e SHA-256 dos modelos GGUF selecionados (uma única vez)
    artifacts: Dict[str, ModelArtifact] = {}
    for mkey in selected_models:
        spec = MODEL_CATALOG[mkey]
        artifacts[mkey] = ensure_gguf_downloaded(spec, args.models_dir)

    all_records: List[RunRecord] = []

    # 2. Fase LM Studio (sempre isolada do Ollama)
    if "lmstudio" in selected_engines:
        assert lms_bin is not None
        if ollama_bin:
            # Garante que nenhum modelo do Ollama ocupe RAM durante a bateria do LM Studio
            OllamaRunner(ollama_bin, args.ollama_port, args.timeout).ensure_stopped_models()

        lms_runner = LMStudioRunner(lms_bin, args.lms_port, args.timeout)
        try:
            lms_runner.start_server()
            for mkey in selected_models:
                recs = execute_lmstudio_model(
                    runner=lms_runner,
                    artifact=artifacts[mkey],
                    sys_info=sys_info,
                    reps=args.reps,
                    do_warmup=not args.no_warmup,
                    stabilize_s=args.stabilize,
                    elevated_sensors=args.elevated_sensors,
                )
                all_records.extend(recs)
        finally:
            lms_runner.stop_server()

    # 3. Fase Ollama (sempre isolada do LM Studio)
    if "ollama" in selected_engines:
        assert ollama_bin is not None
        if lms_bin:
            # Garante que LM Studio esteja descarregado e parado
            try:
                run_cmd([lms_bin, "unload", "--all"], timeout=20)
                run_cmd([lms_bin, "server", "stop"], timeout=20)
                run_cmd([lms_bin, "daemon", "down"], timeout=20)
            except Exception:
                pass

        ollama_runner = OllamaRunner(ollama_bin, args.ollama_port, args.timeout)
        try:
            ollama_runner.start_server()
            for mkey in selected_models:
                recs = execute_ollama_model(
                    runner=ollama_runner,
                    artifact=artifacts[mkey],
                    models_dir=args.models_dir,
                    sys_info=sys_info,
                    reps=args.reps,
                    do_warmup=not args.no_warmup,
                    stabilize_s=args.stabilize,
                    elevated_sensors=args.elevated_sensors,
                )
                all_records.extend(recs)
        finally:
            ollama_runner.stop_server()

    # 4. Escreve relatórios (.md, .tsv e respostas)
    ts_tag = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_part = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.participant).strip("_") or "participante"
    run_out_dir = args.output_dir / f"{ts_tag}_{safe_part}"
    md_path, tsv_path, resp_path = write_outputs(
        out_dir=run_out_dir,
        participant=args.participant,
        sys_info=sys_info,
        artifacts=artifacts,
        records=all_records,
        selected_engines=selected_engines,
        selected_models=selected_models,
        decimal_comma_tsv=not args.decimal_dot,
    )

    print("\n" + "=" * 72)
    print("  BENCHMARK CONCLUÍDO!")
    print("=" * 72)
    print(f"  Relatório Markdown : {md_path}")
    print(f"  Planilha (TSV)     : {tsv_path}")
    print(f"  Respostas (Cega)   : {resp_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nExecução interrompida pelo usuário (Ctrl+C).", file=sys.stderr)
        sys.exit(130)
