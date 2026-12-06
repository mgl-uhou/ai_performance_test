"""Controladores das engines de inferência (LM Studio e Ollama)."""

from __future__ import annotations

from llm_benchmark.runners.lmstudio import LMStudioRunner
from llm_benchmark.runners.ollama import OllamaRunner

__all__ = ["LMStudioRunner", "OllamaRunner"]
