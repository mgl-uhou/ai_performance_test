"""Controlador Ollama (CLI + REST API)."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

from llm_benchmark.config import PROTOCOL_PARAMS
from llm_benchmark.models import ModelArtifact
from llm_benchmark.utils import http_json, log, run_cmd


class OllamaRunner:
    def __init__(self, ollama_bin: str, port: int, timeout: int):
        self.ollama_bin = ollama_bin
        self.port = port
        self.timeout = timeout
        self.base_url = f"http://127.0.0.1:{port}"
        self._serve_proc: subprocess.Popen[str] | None = None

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
        log(
            f"[Ollama] Criando modelo {tag} a partir do mesmo GGUF ({artifact.path.name})..."
        )
        r = run_cmd(
            [self.ollama_bin, "create", tag, "-f", str(modelfile_path)], timeout=300
        )
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "Erro desconhecido").strip()
            raise RuntimeError(
                f"ollama create falhou (exit {r.returncode}): {err[:240]}"
            )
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

    def run_inference(self, tag: str, prompt: str) -> dict[str, Any]:
        """
        Usa /api/chat com think=false (suportado nativamente para Qwen3.5) e retorna
        as métricas convertidas de nanossegundos para segundos (÷ 10^9).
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
        code, data, wall_s = http_json(
            f"{self.base_url}/api/chat", payload, timeout=self.timeout
        )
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
        ttft_s = (load_ns + prompt_eval_ns) / 1e9  # TTFT = carga + processamento do prompt
        tps = (float(eval_count) / eval_s) if (eval_count and eval_s > 0) else None
        total_s = (total_ns / 1e9) if total_ns is not None else wall_s

        msg = data.get("message") or {}
        content = str(msg.get("content") or "").strip()
        thinking = str(msg.get("thinking") or "").strip()

        notes: list[str] = ["API /api/chat (think=false)"]
        if thinking or "<think>" in content:
            notes.append("AVISO: tokens de raciocínio detectados")

        return {
            "prompt_tokens": (
                int(prompt_eval_count) if prompt_eval_count is not None else None
            ),
            "output_tokens": int(eval_count) if eval_count is not None else None,
            "tokens_per_second": tps,
            "ttft_s": ttft_s,
            "prompt_eval_s": prompt_eval_s,
            "load_time_s": load_s,
            "total_time_s": total_s,
            "response_text": content,
            "notes": notes,
        }
