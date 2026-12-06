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

import sys

from llm_benchmark.cli import main

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nExecução interrompida pelo usuário (Ctrl+C).", file=sys.stderr)
        sys.exit(130)
