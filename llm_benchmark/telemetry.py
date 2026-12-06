"""Telemetria de hardware multiplataforma (sem dependências externas)."""

from __future__ import annotations

import ctypes
import dataclasses
import json
import re
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path

from llm_benchmark.utils import run_cmd


@dataclasses.dataclass
class MemorySnapshot:
    ram_total_bytes: int | None = None
    ram_used_bytes: int | None = None
    swap_total_bytes: int | None = None
    swap_used_bytes: int | None = None
    compressed_bytes: int | None = None  # macOS


@dataclasses.dataclass
class TelemetrySummary:
    ram_max_bytes: int | None = None
    swap_max_bytes: int | None = None
    cpu_avg_pct: float | None = None
    cpu_max_pct: float | None = None
    gpu_avg_pct: float | None = None
    gpu_max_pct: float | None = None
    temp_init_c: float | None = None
    temp_max_c: float | None = None
    compressed_max_bytes: int | None = None
    sensor_notes: list[str] = dataclasses.field(default_factory=list)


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
            info: dict[str, int] = {}
            for line in (
                Path("/proc/meminfo")
                .read_text(encoding="utf-8", errors="replace")
                .splitlines()
            ):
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
                pages: dict[str, int] = {}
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
                mult = {"K": 1024, "M": 1024**2, "G": 1024**3}
                if m_tot:
                    snap.swap_total_bytes = int(
                        float(m_tot.group(1)) * mult[m_tot.group(2)]
                    )
                if m_used:
                    snap.swap_used_bytes = int(
                        float(m_used.group(1)) * mult[m_used.group(2)]
                    )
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


def read_windows_pagefile_exact() -> int | None:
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


def _read_linux_cpu_times() -> tuple[int, int] | None:
    try:
        first = (
            Path("/proc/stat")
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()[0]
        )
        parts = [int(x) for x in first.split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts)
        return idle, total
    except Exception:
        return None


def _read_win_cpu_times() -> tuple[int, int] | None:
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


def read_linux_temp_c() -> tuple[float | None, str | None]:
    # 1. Tenta lm-sensors JSON se disponível
    if shutil.which("sensors"):
        try:
            r = run_cmd(["sensors", "-j"], timeout=3)
            if r.returncode == 0 and r.stdout.strip():
                data = json.loads(r.stdout)
                preferred_chips = (
                    "coretemp",
                    "k10temp",
                    "zenpower",
                    "cpu_thermal",
                    "acpitz",
                )
                best_preferred: float | None = None
                best_any: float | None = None
                for chip_name, chip_val in data.items():
                    if not isinstance(chip_val, dict):
                        continue
                    is_pref = any(p in chip_name.lower() for p in preferred_chips)
                    for _feat_name, feat_val in chip_val.items():
                        if not isinstance(feat_val, dict):
                            continue
                        for k, v in feat_val.items():
                            if (
                                k.endswith("_input")
                                and "temp" in k.lower()
                                and isinstance(v, (int, float))
                            ):
                                if 5.0 < float(v) < 125.0:
                                    if is_pref:
                                        best_preferred = max(
                                            best_preferred or -999.0, float(v)
                                        )
                                    best_any = max(best_any or -999.0, float(v))
                if best_preferred is not None:
                    return best_preferred, "sensors (CPU)"
                if best_any is not None:
                    return best_any, "sensors"
        except Exception:
            pass

    # 2. Fallback: /sys/class/hwmon e /sys/class/thermal (sem root)
    preferred_names = ("coretemp", "k10temp", "zenpower", "x86_pkg_temp", "cpu", "tctl")
    pref_temps: list[float] = []
    any_temps: list[float] = []
    try:
        for hw in Path("/sys/class/hwmon").glob("hwmon*"):
            name_file = hw / "name"
            hw_name = (
                name_file.read_text(encoding="utf-8", errors="replace").strip().lower()
                if name_file.is_file()
                else ""
            )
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
                t_type = (
                    (tz / "type")
                    .read_text(encoding="utf-8", errors="replace")
                    .strip()
                    .lower()
                )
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


def read_nvidia_gpu() -> tuple[float | None, float | None]:
    """Retorna (gpu_util_pct, gpu_temp_c) via nvidia-smi (sem precisar de root/Admin)."""
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        r = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
        )
        if r.returncode == 0 and r.stdout.strip():
            line = r.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            util = (
                float(parts[0])
                if len(parts) > 0 and parts[0].replace(".", "", 1).isdigit()
                else None
            )
            temp = (
                float(parts[1])
                if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit()
                else None
            )
            return util, temp
    except Exception:
        pass
    return None, None


def read_linux_amd_gpu() -> float | None:
    try:
        for p in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
            val = p.read_text(encoding="utf-8", errors="replace").strip()
            if val.isdigit():
                return float(val)
    except Exception:
        pass
    return None


def read_macos_macmon_sample() -> (
    tuple[float | None, float | None, float | None]
):
    """Retorna (cpu_pct, gpu_pct, temp_c) via macmon (sem sudo) se instalado."""
    if not shutil.which("macmon"):
        return None, None, None
    try:
        r = run_cmd(["macmon", "pipe", "-s", "1", "-i", "300"], timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            data = json.loads(r.stdout.strip().splitlines()[-1])
            gpu_usage = data.get("gpu_usage")
            gpu_pct = (
                float(gpu_usage[1]) * 100.0
                if isinstance(gpu_usage, list) and len(gpu_usage) >= 2
                else None
            )
            temp_obj = data.get("temp") or {}
            cpu_t = temp_obj.get("cpu_temp_avg")
            gpu_t = temp_obj.get("gpu_temp_avg")
            temp_c = max(
                [float(x) for x in (cpu_t, gpu_t) if isinstance(x, (int, float))],
                default=None,
            )
            ecpu = data.get("ecpu_usage")
            pcpu = data.get("pcpu_usage")
            cpu_vals = [
                float(x[1]) * 100.0
                for x in (ecpu, pcpu)
                if isinstance(x, list) and len(x) >= 2
            ]
            cpu_pct = sum(cpu_vals) / len(cpu_vals) if cpu_vals else None
            return cpu_pct, gpu_pct, temp_c
    except Exception:
        pass
    return None, None, None


def read_macos_powermetrics_sudo() -> tuple[float | None, str | None]:
    """Usa `sudo -n powermetrics` (somente quando --elevated-sensors está ativo)."""
    try:
        r = run_cmd(
            [
                "sudo",
                "-n",
                "powermetrics",
                "--samplers",
                "gpu_power,thermal",
                "-i",
                "300",
                "-n",
                "1",
            ],
            timeout=6,
        )
        if r.returncode == 0:
            out = r.stdout
            gpu_pct: float | None = None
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


def read_linux_intel_gpu_sudo() -> float | None:
    """Usa `sudo -n intel_gpu_top` (somente quando --elevated-sensors está ativo)."""
    if not shutil.which("intel_gpu_top"):
        return None
    try:
        # Executa por ~0.6s e lê a última amostra
        r = run_cmd(
            ["sudo", "-n", "timeout", "0.8s", "intel_gpu_top", "-l", "-s", "300"],
            timeout=3,
        )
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
        rj = run_cmd(
            ["sudo", "-n", "timeout", "0.8s", "intel_gpu_top", "-J", "-s", "300"],
            timeout=3,
        )
        if rj.stdout:
            matches = re.findall(
                r'"Render/3D[^"]*"\s*:\s*\{\s*"busy"\s*:\s*([0-9.]+)', rj.stdout
            )
            if matches:
                return float(matches[-1])
    except Exception:
        pass
    return None


def read_macos_cpu_pct() -> float | None:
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


def read_initial_temp_c(
    os_family: str, elevated_sensors: bool
) -> tuple[float | None, str | None]:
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

    def __init__(
        self, os_family: str, elevated_sensors: bool = False, interval_s: float = 0.5
    ):
        self.os_family = os_family
        self.elevated_sensors = elevated_sensors
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.ram_samples: list[int] = []
        self.swap_samples: list[int] = []
        self.compressed_samples: list[int] = []
        self.cpu_samples: list[float] = []
        self.gpu_samples: list[float] = []
        self.temp_samples: list[float] = []
        self.notes: list[str] = []
        self._note_set: set[str] = set()

        self._has_nvidia = shutil.which("nvidia-smi") is not None
        self._has_amd_sysfs = os_family == "linux" and bool(
            list(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
        )
        self._has_macmon = os_family == "macos" and shutil.which("macmon") is not None
        self._has_intel_gpu_top = (
            os_family == "linux"
            and elevated_sensors
            and shutil.which("intel_gpu_top") is not None
        )
        self._prev_cpu: tuple[int, int] | None = None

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
                    self.cpu_samples.append(
                        max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_tot)))
                    )
            self._prev_cpu = cur
        elif self.os_family == "windows":
            cur = _read_win_cpu_times()
            if cur is not None and self._prev_cpu is not None:
                d_idle = cur[0] - self._prev_cpu[0]
                d_tot = cur[1] - self._prev_cpu[1]
                if d_tot > 0:
                    self.cpu_samples.append(
                        max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_tot)))
                    )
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
                    self._add_note(
                        "Temp. medida na GPU NVIDIA (CPU via HWiNFO64 opcional)"
                    )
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
            cpu_avg_pct=(
                statistics.fmean(self.cpu_samples) if self.cpu_samples else None
            ),
            cpu_max_pct=max(self.cpu_samples) if self.cpu_samples else None,
            gpu_avg_pct=(
                statistics.fmean(self.gpu_samples) if self.gpu_samples else None
            ),
            gpu_max_pct=max(self.gpu_samples) if self.gpu_samples else None,
            temp_init_c=self.temp_samples[0] if self.temp_samples else None,
            temp_max_c=max(self.temp_samples) if self.temp_samples else None,
            compressed_max_bytes=(
                max(self.compressed_samples) if self.compressed_samples else None
            ),
            sensor_notes=list(self.notes),
        )


def detect_available_sensors(os_family: str, elevated_sensors: bool) -> dict[str, str]:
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
            status["GPU (%)"] = (
                "N/D (Intel iGPU exige --elevated-sensors + intel_gpu_top)"
            )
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
            status["Temperatura (°C)"] = (
                "N/D (instale macmon ou use --elevated-sensors)"
            )
    return status
