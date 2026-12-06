"""Geração de relatórios (.md, .tsv e respostas para avaliação cega)."""

from __future__ import annotations

import datetime as dt
import statistics
from pathlib import Path

from llm_benchmark.config import (
    ENGINE_DISPLAY,
    OFFICIAL_PROMPT,
    PROTOCOL_PARAMS,
    SHEET_COLUMNS,
)
from llm_benchmark.models import ModelArtifact, RunRecord
from llm_benchmark.system_info import SystemInfo
from llm_benchmark.utils import fmt_num, format_bytes_gib


def md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def write_outputs(
    out_dir: Path,
    participant: str,
    sys_info: SystemInfo,
    artifacts: dict[str, ModelArtifact],
    records: list[RunRecord],
    selected_engines: list[str],
    selected_models: list[str],
    decimal_comma_tsv: bool,
) -> tuple[Path, Path, Path]:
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

    lines: list[str] = [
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
                r
                for r in records
                if r.engine == eng
                and r.model_key == mkey
                and (not r.is_warmup)
                and r.status == "OK"
            ]
            tps_vals = [
                r.tokens_per_second for r in reps_ok if r.tokens_per_second is not None
            ]
            ttft_vals = [r.ttft_s for r in reps_ok if r.ttft_s is not None]
            tot_vals = [r.total_time_s for r in reps_ok if r.total_time_s is not None]
            ram_vals = [r.ram_max_bytes for r in reps_ok if r.ram_max_bytes is not None]
            swp_vals = [
                r.swap_max_bytes for r in reps_ok if r.swap_max_bytes is not None
            ]
            cpu_vals = [r.cpu_max_pct for r in reps_ok if r.cpu_max_pct is not None]
            gpu_vals = [r.gpu_max_pct for r in reps_ok if r.gpu_max_pct is not None]
            tmp_vals = [r.temp_max_c for r in reps_ok if r.temp_max_c is not None]

            tps_mean = statistics.fmean(tps_vals) if tps_vals else None
            tps_std = (
                statistics.stdev(tps_vals)
                if len(tps_vals) >= 2
                else (0.0 if len(tps_vals) == 1 else None)
            )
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

    resp_lines: list[str] = [
        f"# Respostas para Avaliação Cega — {participant}",
        "",
        f"Gerado em: {now_str}",
        "",
    ]

    for rec in records:
        section_header = f"### {rec.combination} — {rec.phase} (`{rec.status}`)"
        body = (
            rec.response_text
            if rec.response_text
            else "_(Sem resposta / falha na execução)_"
        )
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
