"""Constantes da suíte de benchmark e catálogo de modelos."""

from __future__ import annotations

import dataclasses
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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
    key: str  # "0.8B", "4B", "9B"
    display_name: str  # "Qwen3.5 0.8B"
    hf_repo: str  # "lmstudio-community/Qwen3.5-0.8B-GGUF"
    gguf_filename: str  # "Qwen3.5-0.8B-Q4_K_M.gguf"
    lms_identifier: str  # "qwen35-08b-experiment"
    ollama_tag: str  # "qwen35-08b-experiment"

    @property
    def hf_url(self) -> str:
        return (
            f"https://huggingface.co/{self.hf_repo}/resolve/main/{self.gguf_filename}"
        )


MODEL_CATALOG: dict[str, ModelSpec] = {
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

MODEL_ALIASES: dict[str, str] = {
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
