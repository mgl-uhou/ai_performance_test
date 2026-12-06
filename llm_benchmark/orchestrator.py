"""Orquestração das combinações engine × modelo."""

from __future__ import annotations

import time
from pathlib import Path

from llm_benchmark.config import ENGINE_DISPLAY, OFFICIAL_PROMPT
from llm_benchmark.models import ModelArtifact, RunRecord
from llm_benchmark.runners.lmstudio import LMStudioRunner
from llm_benchmark.runners.ollama import OllamaRunner
from llm_benchmark.system_info import SystemInfo
from llm_benchmark.telemetry import (
    MemorySnapshot,
    TelemetryMonitor,
    read_initial_temp_c,
    read_memory_snapshot,
    read_windows_pagefile_exact,
)
from llm_benchmark.utils import fmt_int, fmt_num, format_bytes_gib, log


def snapshot_idle_or_after(
    os_family: str, stabilize_s: int, label: str
) -> MemorySnapshot:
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
) -> list[RunRecord]:
    combo = f"{ENGINE_DISPLAY['lmstudio']} · {artifact.spec.display_name}"
    phases: list[tuple[str, bool]] = []
    if do_warmup:
        phases.append(("Aquecimento", True))
    for i in range(1, reps + 1):
        phases.append((f"Repetição {i}", False))

    records: list[RunRecord] = []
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
        after = snapshot_idle_or_after(
            sys_info.os_family, stabilize_s, f"pós-falha {combo}"
        )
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
                    observations=(
                        err_msg
                        if idx == 0
                        else "Não executado devido à falha no carregamento."
                    ),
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
                notes.append(
                    f"Mem. comprimida máx: {format_bytes_gib(tel.compressed_max_bytes)}"
                )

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
                    [
                        x
                        for x in (
                            tel.ram_max_bytes,
                            load_tel.ram_max_bytes if is_wu else None,
                        )
                        if x is not None
                    ],
                    default=None,
                ),
                swap_init_bytes=idle.swap_used_bytes,
                swap_max_bytes=max(
                    [
                        x
                        for x in (
                            tel.swap_max_bytes,
                            load_tel.swap_max_bytes if is_wu else None,
                        )
                        if x is not None
                    ],
                    default=None,
                ),
                cpu_avg_pct=tel.cpu_avg_pct,
                cpu_max_pct=tel.cpu_max_pct,
                gpu_avg_pct=tel.gpu_avg_pct,
                gpu_max_pct=tel.gpu_max_pct,
                temp_init_c=(
                    tel.temp_init_c if tel.temp_init_c is not None else t_init_global
                ),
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
    after = snapshot_idle_or_after(
        sys_info.os_family, stabilize_s, f"pós-execução {combo}"
    )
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
) -> list[RunRecord]:
    combo = f"{ENGINE_DISPLAY['ollama']} · {artifact.spec.display_name}"
    phases: list[tuple[str, bool]] = []
    if do_warmup:
        phases.append(("Aquecimento", True))
    for i in range(1, reps + 1):
        phases.append((f"Repetição {i}", False))

    records: list[RunRecord] = []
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
                notes.append(
                    f"Mem. comprimida máx: {format_bytes_gib(tel.compressed_max_bytes)}"
                )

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
                temp_init_c=(
                    tel.temp_init_c if tel.temp_init_c is not None else t_init_global
                ),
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
            if is_wu and (
                "memory" in err_msg.lower()
                or "oom" in err_msg.lower()
                or "timed out" in err_msg.lower()
            ):
                abort_rest = True

    # 3. Descarregar modelo e medir RAM/Swap após execução
    runner.unload_model(tag)
    after = snapshot_idle_or_after(
        sys_info.os_family, stabilize_s, f"pós-execução {combo}"
    )
    for rec in records:
        rec.ram_after_bytes = after.ram_used_bytes
        rec.swap_final_bytes = after.swap_used_bytes

    return records
