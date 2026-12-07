"""Detecção de sistema operacional, CPU, GPU, memória e versões de ferramentas."""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import re
import shutil
import socket
from collections.abc import Sequence
from pathlib import Path

from llm_benchmark.telemetry import read_memory_snapshot
from llm_benchmark.utils import run_cmd


@dataclasses.dataclass
class SystemInfo:
    os_family: str  # "linux", "macos", "windows"
    os_pretty: str
    distro_id: str  # "cachyos", "arch", "bazzite", "fedora", "macos", "windows"
    is_immutable: bool
    arch: str
    hostname: str
    cpu_model: str
    cpu_physical: int | None
    cpu_logical: int | None
    ram_total_bytes: int | None
    gpu_info: str
    lms_version: str
    ollama_version: str


def detect_linux_os() -> tuple[str, str, bool]:
    os_release: dict[str, str] = {}
    p = Path("/etc/os-release")
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os_release[k.strip()] = v.strip().strip('"')
    pretty = os_release.get("PRETTY_NAME") or platform.platform()
    distro_id = os_release.get("ID", "linux").lower()
    is_immutable = Path("/run/ostree-booted").exists() or distro_id in {
        "bazzite",
        "silverblue",
        "kinoite",
    }
    return pretty, distro_id, is_immutable


def detect_cpu_info(os_family: str) -> tuple[str, int | None, int | None]:
    logical = os.cpu_count()
    physical: int | None = None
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
    gpus: list[str] = []
    if shutil.which("nvidia-smi"):
        try:
            r = run_cmd(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader",
                ],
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
                    if any(
                        k in line
                        for k in (
                            "VGA compatible controller",
                            "3D controller",
                            "Display controller",
                        )
                    ):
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
                        entry = (
                            f"{name} ({cores} núcleos, memória unificada)"
                            if cores
                            else str(name)
                        )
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


def detect_tool_version(binary: str | None, args: Sequence[str]) -> str:
    if not binary:
        return "Não instalado"
    try:
        r = run_cmd([binary, *args], timeout=10)
        combined = "\n".join(x for x in (r.stdout, r.stderr) if x).strip()
        combined = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", combined)
        if combined:
            lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
            # Preferir linha contendo número de versão (ex.: "client version is 0.40.19" ou "v0.4.0")
            for ln in lines:
                m = re.search(
                    r"(?:version\s+is\s+|v?)(\d+\.\d+(?:\.\d+)?(?:-[\w.]+)?)",
                    ln,
                    re.IGNORECASE,
                )
                if m and "could not connect" not in ln.lower():
                    return m.group(1)
            # Suporte à saída do `lms version` ("CLI commit: f2451dc")
            for ln in lines:
                m = re.search(r"CLI\s+commit\s*:\s*([0-9a-fA-F]+)", ln, re.IGNORECASE)
                if m:
                    return f"commit {m.group(1)}"
            for ln in lines:
                if "could not connect" not in ln.lower() and re.search(r"[A-Za-z0-9]", ln):
                    return ln
            return lines[0]
    except Exception:
        pass
    return "Instalado (versão não reportada)"


def detect_system_info(lms_bin: str | None, ollama_bin: str | None) -> SystemInfo:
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
    ollama_ver = (
        detect_tool_version(ollama_bin, ["--version"])
        if ollama_bin
        else "Não instalado"
    )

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
