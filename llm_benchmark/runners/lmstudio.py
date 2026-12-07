"""Controlador LM Studio (llmster + lms CLI + REST API)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from llm_benchmark.config import PROTOCOL_PARAMS
from llm_benchmark.models import ModelArtifact
from llm_benchmark.utils import http_json, log, run_cmd

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def _extract_json_array(raw: str) -> list[Any] | None:
    """Extrai o primeiro array JSON válido de uma saída que pode conter logs antes/depois."""
    cleaned = _ANSI_RE.sub("", raw).strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
        return data if isinstance(data, list) else None
    except Exception:
        return None


class LMStudioRunner:
    def __init__(self, lms_bin: str, port: int, timeout: int):
        self.lms_bin = lms_bin
        self.port = port
        self.timeout = timeout
        self.base_url = f"http://127.0.0.1:{port}"
        self._started_daemon = False

    def start_server(self) -> None:
        log("Iniciando daemon headless da LM Studio (llmster) e servidor local...")
        r_up = run_cmd([self.lms_bin, "daemon", "up"], timeout=60)
        if r_up.returncode == 0:
            self._started_daemon = True
        # Tenta iniciar o servidor na porta configurada
        r_srv = run_cmd(
            [self.lms_bin, "server", "start", "--port", str(self.port)], timeout=30
        )
        if r_srv.returncode != 0:
            # Pode já estar rodando ou não aceitar --port em versões antigas
            run_cmd([self.lms_bin, "server", "start"], timeout=30)

        # Aguarda API responder
        for _ in range(30):
            for ep in ("/api/v1/models", "/api/v0/models", "/v1/models"):
                try:
                    code, _, _ = http_json(f"{self.base_url}{ep}", timeout=3)
                    if 200 <= code < 300:
                        log(
                            f"Servidor LM Studio pronto em {self.base_url} (endpoint {ep})."
                        )
                        return
                except Exception:
                    pass
            time.sleep(1.0)
        raise RuntimeError(
            f"Servidor LM Studio não respondeu em {self.base_url} após 30s."
        )

    def stop_server(self) -> None:
        log("Descarregando modelos e encerrando servidor/daemon da LM Studio...")
        try:
            run_cmd([self.lms_bin, "unload", "--all"], timeout=30)
        except Exception:
            pass
        try:
            run_cmd([self.lms_bin, "server", "stop"], timeout=20)
        except Exception:
            pass
        if self._started_daemon:
            try:
                run_cmd([self.lms_bin, "daemon", "down"], timeout=20)
            except Exception:
                pass

    def find_imported_model_key(self, artifact: ModelArtifact) -> str | None:
        """Verifica em `lms ls` se o GGUF já está importado e retorna sua modelKey."""
        target_stem = artifact.spec.gguf_filename.lower()
        target_short = f"qwen3.5-{artifact.spec.key.lower()}"
        try:
            r = run_cmd([self.lms_bin, "ls", "--json"], timeout=20)
            if r.returncode == 0 and r.stdout.strip():
                items = _extract_json_array(r.stdout)
                if items:
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        mkey = str(item.get("modelKey") or item.get("id") or "").strip()
                        path_str = str(
                            item.get("path")
                            or item.get("indexedModelIdentifier")
                            or ""
                        ).lower()
                        if target_stem in path_str or (
                            target_short in mkey.lower()
                            and (
                                "q4_k_m" in (path_str + " " + mkey.lower())
                                or mkey.lower() == target_short
                            )
                        ):
                            return mkey
        except Exception:
            pass

        # Fallback texto simples (a tabela do `lms ls` lista modelKey na 1ª coluna, sem quantização)
        try:
            r = run_cmd([self.lms_bin, "ls"], timeout=20)
            if r.returncode == 0:
                cleaned = _ANSI_RE.sub("", r.stdout)
                for line in cleaned.splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    token = parts[0]
                    tok_low = token.lower()
                    if tok_low == target_short or (
                        target_short in tok_low
                        and ("q4_k_m" in line.lower() or "gguf" in line.lower())
                    ):
                        return token
        except Exception:
            pass
        return None

    def ensure_model_imported(self, artifact: ModelArtifact) -> str:
        existing = self.find_imported_model_key(artifact)
        if existing:
            log(f"[LM Studio] Modelo já disponível: {existing}")
            return existing

        log(
            f"[LM Studio] Importando GGUF ({artifact.path.name}) para o repositório local..."
        )
        # Tenta hard-link (não duplica espaço em disco), depois symbolic-link, depois copy
        for link_flag in ("--hard-link", "--symbolic-link", "--copy"):
            r = run_cmd(
                [
                    self.lms_bin,
                    "import",
                    str(artifact.path),
                    link_flag,
                    "--user-repo",
                    artifact.spec.hf_repo,
                    "--yes",
                ],
                timeout=300,
            )
            if r.returncode == 0:
                log(f"[LM Studio] Importado com sucesso ({link_flag}).")
                break
        else:
            raise RuntimeError(
                f"Falha ao importar {artifact.path.name} via lms import."
            )

        key: str | None = None
        for _ in range(5):
            key = self.find_imported_model_key(artifact)
            if key:
                break
            time.sleep(1.0)
        if not key:
            # Fallback para o modelKey padrão gerado pelo LM Studio
            key = f"qwen3.5-{artifact.spec.key.lower()}"
        return key

    def unload_all(self) -> None:
        run_cmd([self.lms_bin, "unload", "--all"], timeout=45)

    def load_model(self, model_key: str, identifier: str) -> float:
        """Carrega modelo com num_ctx=4096 e GPU automática (sem --gpu explícito) e retorna tempo em s."""
        self.unload_all()
        log(
            f"[LM Studio] Carregando {model_key} (context={PROTOCOL_PARAMS['num_ctx']}, GPU=auto)..."
        )
        t0 = time.perf_counter()
        cmd = [
            self.lms_bin,
            "load",
            model_key,
            "--identifier",
            identifier,
            "--context-length",
            str(PROTOCOL_PARAMS["num_ctx"]),
            "--yes",
        ]
        r = run_cmd(cmd, timeout=self.timeout)
        elapsed = time.perf_counter() - t0
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "Erro desconhecido").strip()
            raise RuntimeError(f"lms load falhou (exit {r.returncode}): {err[:240]}")
        return elapsed

    def run_inference(self, identifier: str, prompt: str) -> dict[str, Any]:
        """
        Usa preferencialmente a API nativa /api/v1/chat (com reasoning='off' e stats completos).
        Se retornar 404/405 (LM Studio < 0.4.0), cai automaticamente para /api/v0/chat/completions.
        """
        v1_payload = {
            "model": identifier,
            "input": prompt,
            "temperature": PROTOCOL_PARAMS["temperature"],
            "top_p": PROTOCOL_PARAMS["top_p"],
            "max_output_tokens": PROTOCOL_PARAMS["max_output_tokens"],
            "reasoning": "off",
            "store": False,
            "stream": False,
        }
        code, data, wall_s = http_json(
            f"{self.base_url}/api/v1/chat", v1_payload, timeout=self.timeout
        )
        if 200 <= code < 300:
            stats = data.get("stats") or {}
            prompt_tokens = stats.get("input_tokens")
            output_tokens = stats.get("total_output_tokens")
            reasoning_tokens = stats.get("reasoning_output_tokens") or 0
            tps = stats.get("tokens_per_second")
            ttft = stats.get("time_to_first_token_seconds")
            if ttft is None:
                ttft = stats.get("time_to_first_token")
            gen_time = stats.get("generation_time")
            if gen_time is None and tps and output_tokens:
                gen_time = float(output_tokens) / float(tps)
            total_s = (
                (float(ttft) + float(gen_time))
                if (ttft is not None and gen_time is not None)
                else wall_s
            )

            # Extrai texto do array output
            text_parts: list[str] = []
            for item in data.get("output") or []:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "message"
                    and item.get("content")
                ):
                    text_parts.append(str(item["content"]))
                elif (
                    isinstance(item, dict)
                    and item.get("content")
                    and item.get("type") != "reasoning"
                ):
                    text_parts.append(str(item["content"]))
            content = "\n".join(text_parts).strip()

            notes: list[str] = ["API /api/v1/chat"]
            if reasoning_tokens and int(reasoning_tokens) > 0:
                notes.append(f"AVISO: {reasoning_tokens} reasoning tokens detectados")

            return {
                "prompt_tokens": (
                    int(prompt_tokens) if prompt_tokens is not None else None
                ),
                "output_tokens": (
                    int(output_tokens) if output_tokens is not None else None
                ),
                "tokens_per_second": float(tps) if tps is not None else None,
                "ttft_s": float(ttft) if ttft is not None else None,
                "prompt_eval_s": (
                    float(ttft) if ttft is not None else None
                ),  # modelo já carregado em RAM
                "total_time_s": float(total_s),
                "response_text": content,
                "notes": notes,
            }

        if code not in (404, 405):
            raise RuntimeError(f"LM Studio /api/v1/chat HTTP {code}: {str(data)[:240]}")

        # Fallback: /api/v0/chat/completions (LM Studio 0.3.6+)
        v0_payload = {
            "model": identifier,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": PROTOCOL_PARAMS["temperature"],
            "top_p": PROTOCOL_PARAMS["top_p"],
            "max_tokens": PROTOCOL_PARAMS["max_output_tokens"],
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        code, data, wall_s = http_json(
            f"{self.base_url}/api/v0/chat/completions", v0_payload, timeout=self.timeout
        )
        if not (200 <= code < 300):
            raise RuntimeError(
                f"LM Studio /api/v0/chat/completions HTTP {code}: {str(data)[:240]}"
            )

        usage = data.get("usage") or {}
        stats = data.get("stats") or {}
        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "").strip()

        ttft = stats.get("time_to_first_token")
        gen_time = stats.get("generation_time")
        total_s = (
            (float(ttft) + float(gen_time))
            if (ttft is not None and gen_time is not None)
            else wall_s
        )
        notes = ["API /api/v0/chat/completions"]
        if "<think>" in content:
            notes.append("AVISO: tag <think> detectada na resposta")

        return {
            "prompt_tokens": (
                int(usage["prompt_tokens"]) if "prompt_tokens" in usage else None
            ),
            "output_tokens": (
                int(usage["completion_tokens"])
                if "completion_tokens" in usage
                else None
            ),
            "tokens_per_second": (
                float(stats["tokens_per_second"])
                if "tokens_per_second" in stats
                else None
            ),
            "ttft_s": float(ttft) if ttft is not None else None,
            "prompt_eval_s": float(ttft) if ttft is not None else None,
            "total_time_s": float(total_s),
            "response_text": content,
            "notes": notes,
        }
