"""Gerenciamento de arquivos GGUF e estrutura de resultados de execução."""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
import urllib.request
from pathlib import Path

from llm_benchmark.config import ModelSpec
from llm_benchmark.utils import fmt_int, fmt_num, format_bytes_gib, log, sha256_file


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
        log(
            f"Modelo GGUF já presente em disco: {target.name} ({format_bytes_gib(target.stat().st_size)})"
        )
    else:
        log(f"Baixando {spec.display_name} ({spec.gguf_filename}) de {spec.hf_repo}...")
        curl = shutil.which("curl")
        if curl:
            # Download resumível com progresso
            cmd = [
                curl,
                "-L",
                "-C",
                "-",
                "--fail",
                "--retry",
                "3",
                "--progress-bar",
                "-o",
                str(part),
                spec.hf_url,
            ]
            res = subprocess.run(cmd)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Falha no download via curl (exit {res.returncode}) de {spec.hf_url}"
                )
        else:
            log("curl não encontrado; usando urllib (sem barra de progresso)...")
            with urllib.request.urlopen(spec.hf_url, timeout=1800) as resp, part.open(
                "wb"
            ) as out:
                shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
        part.replace(target)
        log(
            f"Download concluído: {target.name} ({format_bytes_gib(target.stat().st_size)})"
        )

    size_bytes = target.stat().st_size
    digest = sha256_file(target)
    return ModelArtifact(
        spec=spec, path=target.resolve(), size_bytes=size_bytes, sha256=digest
    )


@dataclasses.dataclass
class RunRecord:
    engine: str  # "lmstudio" | "ollama"
    model_key: str  # "0.8B" | "4B" | "9B"
    combination: str  # "LM Studio · Qwen3.5 0.8B"
    phase: str  # "Aquecimento" | "Repetição 1" ...
    is_warmup: bool
    status: str  # "OK" | "Falha" | "Não executado"
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    tokens_per_second: float | None = None
    ttft_s: float | None = None
    prompt_eval_s: float | None = None
    load_time_s: float | None = None
    total_time_s: float | None = None
    ram_idle_bytes: int | None = None
    ram_max_bytes: int | None = None
    ram_after_bytes: int | None = None
    swap_init_bytes: int | None = None
    swap_max_bytes: int | None = None
    swap_final_bytes: int | None = None
    cpu_avg_pct: float | None = None
    cpu_max_pct: float | None = None
    gpu_avg_pct: float | None = None
    gpu_max_pct: float | None = None
    temp_init_c: float | None = None
    temp_max_c: float | None = None
    observations: str = ""
    response_text: str = ""

    def to_sheet_row(self, decimal_comma: bool = False) -> list[str]:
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
