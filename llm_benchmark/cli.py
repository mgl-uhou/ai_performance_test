"""Parsing de argumentos e ponto de entrada CLI."""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import re
from collections.abc import Sequence
from pathlib import Path

from llm_benchmark.config import (
    ENGINE_DISPLAY,
    MODEL_ALIASES,
    MODEL_CATALOG,
    PROJECT_ROOT,
)
from llm_benchmark.models import ModelArtifact, RunRecord, ensure_gguf_downloaded
from llm_benchmark.orchestrator import execute_lmstudio_model, execute_ollama_model
from llm_benchmark.reporting import write_outputs
from llm_benchmark.runners import LMStudioRunner, OllamaRunner
from llm_benchmark.system_info import detect_system_info
from llm_benchmark.telemetry import detect_available_sensors
from llm_benchmark.utils import (
    find_lms_bin,
    find_ollama_bin,
    format_bytes_gib,
    log,
    run_cmd,
)


def parse_models(raw_models: list[str] | None) -> list[str]:
    if not raw_models:
        return ["0.8B", "4B", "9B"]
    selected: list[str] = []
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


def parse_engines(args: argparse.Namespace) -> list[str]:
    if args.lmstudio or args.ollama:
        if args.engine != "all":
            raise SystemExit(
                "Erro: não combine --engine com --lmstudio/--ollama ao mesmo tempo."
            )
        engines: list[str] = []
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
        default=PROJECT_ROOT / "models",
        help="Pasta de cache dos arquivos GGUF (padrão: ./models).",
    )
    io_group.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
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


def main(argv: Sequence[str] | None = None) -> int:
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
        print(
            "  Nota Linux       : Sistema imutável detectado (ostree/Bazzite) — modo user-space"
        )
    print(
        f"  CPU              : {sys_info.cpu_model} ({sys_info.cpu_physical or '?'}C / {sys_info.cpu_logical or '?'}T)"
    )
    print(f"  RAM Total        : {format_bytes_gib(sys_info.ram_total_bytes)}")
    print(f"  GPU              : {sys_info.gpu_info}")
    print(
        f"  LM Studio (`lms`): {lms_bin or 'NÃO ENCONTRADO'} ({sys_info.lms_version})"
    )
    print(
        f"  Ollama           : {ollama_bin or 'NÃO ENCONTRADO'} ({sys_info.ollama_version})"
    )
    print(
        f"  Engines          : {', '.join(ENGINE_DISPLAY[e] for e in selected_engines)}"
    )
    print(f"  Modelos          : {', '.join(selected_models)}")
    print(
        f"  Aquecimento+Reps : {'1 aquecimento + ' if not args.no_warmup else 'sem aquecimento + '}{args.reps} repetições"
    )
    print(
        f"  Sensores         : RAM={sensors['RAM & Swap']} | CPU={sensors['CPU (%)']} | "
        f"GPU={sensors['GPU (%)']} | Temp={sensors['Temperatura (°C)']}"
    )
    print("=" * 72)

    if args.dry_run:
        print("\n[DRY-RUN] Verificando cache de modelos GGUF em:", args.models_dir)
        for mkey in selected_models:
            spec = MODEL_CATALOG[mkey]
            p = args.models_dir / spec.gguf_filename
            if p.is_file():
                print(
                    f"  - {spec.display_name}: PRESENTE ({format_bytes_gib(p.stat().st_size)})"
                )
            else:
                print(
                    f"  - {spec.display_name}: ausente (será baixado de {spec.hf_url})"
                )
        print("\n[DRY-RUN] Concluído com sucesso. Nenhuma inferência foi executada.")
        return 0

    # Valida ferramentas necessárias para as engines selecionadas
    if "lmstudio" in selected_engines and not lms_bin:
        log(
            "ERRO: CLI `lms` (llmster) não encontrada. Execute via run.sh / run.ps1 ou instale manualmente."
        )
        return 2
    if "ollama" in selected_engines and not ollama_bin:
        log(
            "ERRO: `ollama` não encontrado. Execute via run.sh / run.ps1 ou instale manualmente."
        )
        return 2

    # 1. Garante download e SHA-256 dos modelos GGUF selecionados (uma única vez)
    artifacts: dict[str, ModelArtifact] = {}
    for mkey in selected_models:
        spec = MODEL_CATALOG[mkey]
        artifacts[mkey] = ensure_gguf_downloaded(spec, args.models_dir)

    all_records: list[RunRecord] = []

    # 2. Fase LM Studio (sempre isolada do Ollama)
    if "lmstudio" in selected_engines:
        if lms_bin is None:
            return 2
        if ollama_bin:
            # Garante que nenhum modelo do Ollama ocupe RAM durante a bateria do LM Studio
            OllamaRunner(
                ollama_bin, args.ollama_port, args.timeout
            ).ensure_stopped_models()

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
        if ollama_bin is None:
            return 2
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
    safe_part = (
        re.sub(r"[^a-zA-Z0-9_-]+", "_", args.participant).strip("_") or "participante"
    )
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
