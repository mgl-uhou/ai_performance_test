#!/usr/bin/env bash
# =============================================================================
# Launcher Multiplataforma (Arch/CachyOS, Fedora/Bazzite e macOS)
# Benchmark Local de LLMs — Arquitetura de Computadores (IFAL)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Nunca executar o script inteiro como root (evita permissões quebradas em ~/.lmstudio e ~/.ollama)
if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
  echo "ERRO: Não execute ./run.sh com sudo/root." >&2
  echo "Para coletar sensores extras (GPU Intel no Linux / powermetrics no macOS), use:" >&2
  echo "  ./run.sh --elevated-sensors" >&2
  exit 1
fi

# Garante diretórios comuns no PATH (incluindo llmster/lms e Homebrew)
export PATH="$HOME/.lmstudio/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

# -----------------------------------------------------------------------------
# Parse leve de flags para saber quais engines/recursos preparar antes do Python
# -----------------------------------------------------------------------------
ENGINE_MODE="all"
FLAG_LMSTUDIO=0
FLAG_OLLAMA=0
ELEVATED_SENSORS=0
SKIP_INSTALL=0
DRY_RUN=0
SHOW_HELP=0

args=("$@")
i=0
while [[ $i -lt ${#args[@]} ]]; do
  arg="${args[$i]}"
  case "$arg" in
    -h|--help)
      SHOW_HELP=1
      ;;
    --lmstudio)
      FLAG_LMSTUDIO=1
      ;;
    --ollama)
      FLAG_OLLAMA=1
      ;;
    --engine)
      if [[ $((i + 1)) -lt ${#args[@]} ]]; then
        ENGINE_MODE="${args[$((i + 1))]}"
        i=$((i + 1))
      fi
      ;;
    --engine=*)
      ENGINE_MODE="${arg#*=}"
      ;;
    --elevated-sensors)
      ELEVATED_SENSORS=1
      ;;
    --skip-install)
      SKIP_INSTALL=1
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
  esac
  i=$((i + 1))
done

if [[ $SHOW_HELP -eq 1 ]]; then
  exec python3 "$SCRIPT_DIR/benchmark.py" --help
fi

NEED_LMSTUDIO=0
NEED_OLLAMA=0
if [[ $FLAG_LMSTUDIO -eq 1 || $FLAG_OLLAMA -eq 1 ]]; then
  [[ $FLAG_LMSTUDIO -eq 1 ]] && NEED_LMSTUDIO=1
  [[ $FLAG_OLLAMA -eq 1 ]] && NEED_OLLAMA=1
else
  case "$ENGINE_MODE" in
    all)      NEED_LMSTUDIO=1; NEED_OLLAMA=1 ;;
    lmstudio) NEED_LMSTUDIO=1 ;;
    ollama)   NEED_OLLAMA=1 ;;
    *)        NEED_LMSTUDIO=1; NEED_OLLAMA=1 ;;
  esac
fi

# -----------------------------------------------------------------------------
# Detecção de SO e Distro
# -----------------------------------------------------------------------------
UNAME_S="$(uname -s)"
OS_FAMILY="unknown"
DISTRO_ID="unknown"
DISTRO_LIKE=""
IS_IMMUTABLE=0

if [[ "$UNAME_S" == "Darwin" ]]; then
  OS_FAMILY="macos"
  DISTRO_ID="macos"
elif [[ "$UNAME_S" == "Linux" ]]; then
  OS_FAMILY="linux"
  if [[ -f /etc/os-release ]]; then
    # shellcheck disable=SC1091
    source /etc/os-release
    DISTRO_ID="${ID:-linux}"
    DISTRO_LIKE="${ID_LIKE:-}"
  fi
  if [[ -e /run/ostree-booted || "$DISTRO_ID" == "bazzite" || "$DISTRO_ID" == "silverblue" || "$DISTRO_ID" == "kinoite" ]]; then
    IS_IMMUTABLE=1
  fi
fi

log() {
  printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"
}

log "SO detectado: ${OS_FAMILY} (distro=${DISTRO_ID}, imutavel=${IS_IMMUTABLE})"

# -----------------------------------------------------------------------------
# Verificação / Instalação de Pré-requisitos (apenas se ausentes)
# -----------------------------------------------------------------------------
ensure_python() {
  if command -v python3 >/dev/null 2>&1; then
    return 0
  fi
  if [[ $SKIP_INSTALL -eq 1 || $DRY_RUN -eq 1 ]]; then
    echo "ERRO: python3 não encontrado." >&2
    exit 1
  fi
  log "python3 não encontrado. Tentando instalar..."
  if [[ "$OS_FAMILY" == "macos" ]]; then
    if command -v brew >/dev/null 2>&1; then
      brew install python3
    else
      echo "Instale Python 3 via Homebrew ('brew install python3') ou https://www.python.org/downloads/" >&2
      exit 1
    fi
  elif [[ "$DISTRO_ID" == "arch" || "$DISTRO_ID" == "cachyos" || "$DISTRO_LIKE" == *"arch"* ]]; then
    sudo pacman -S --needed --noconfirm python
  elif [[ "$IS_IMMUTABLE" -eq 1 ]]; then
    if command -v brew >/dev/null 2>&1; then
      brew install python3
    else
      echo "Sistema Fedora/Bazzite imutável detectado sem python3. Instale via Homebrew ('brew install python3')." >&2
      exit 1
    fi
  elif [[ "$DISTRO_ID" == "fedora" || "$DISTRO_LIKE" == *"fedora"* ]]; then
    sudo dnf install -y python3
  else
    echo "Instale python3 manualmente usando o gerenciador de pacotes da sua distro." >&2
    exit 1
  fi
}

ensure_lmstudio() {
  if command -v lms >/dev/null 2>&1; then
    log "LM Studio CLI (lms) já instalada: $(command -v lms)"
    return 0
  fi
  if [[ $SKIP_INSTALL -eq 1 || $DRY_RUN -eq 1 ]]; then
    log "AVISO: CLI 'lms' (llmster) não encontrada (instalação ignorada por flag)."
    return 0
  fi
  log "LM Studio headless (llmster + lms) não encontrado. Instalando via script oficial..."
  curl -fsSL https://lmstudio.ai/install.sh | bash
  export PATH="$HOME/.lmstudio/bin:$PATH"
  if ! command -v lms >/dev/null 2>&1; then
    echo "ERRO: Instalação concluída mas 'lms' não foi encontrado no PATH (~/.lmstudio/bin)." >&2
    exit 1
  fi
  log "LM Studio CLI (lms) instalada com sucesso."
}

ensure_ollama() {
  if command -v ollama >/dev/null 2>&1; then
    log "Ollama já instalado: $(command -v ollama)"
    return 0
  fi
  if [[ $SKIP_INSTALL -eq 1 || $DRY_RUN -eq 1 ]]; then
    log "AVISO: 'ollama' não encontrado (instalação ignorada por flag)."
    return 0
  fi
  log "Ollama não encontrado. Instalando..."
  if [[ "$OS_FAMILY" == "macos" ]]; then
    if command -v brew >/dev/null 2>&1; then
      brew install ollama
    else
      echo "Instale o Ollama no macOS via Homebrew ('brew install ollama') ou em https://ollama.com/download" >&2
      exit 1
    fi
  elif [[ "$OS_FAMILY" == "linux" ]]; then
    if [[ "$IS_IMMUTABLE" -eq 1 ]] && command -v brew >/dev/null 2>&1; then
      log "Sistema imutável (Bazzite/Fedora Atomic): instalando Ollama via Homebrew user-space..."
      brew install ollama
    else
      curl -fsSL https://ollama.com/install.sh | sh
    fi
  fi
  if ! command -v ollama >/dev/null 2>&1; then
    echo "ERRO: 'ollama' não encontrado após tentativa de instalação." >&2
    exit 1
  fi
  log "Ollama instalado com sucesso."
}

ensure_python
[[ $NEED_LMSTUDIO -eq 1 ]] && ensure_lmstudio
[[ $NEED_OLLAMA -eq 1 ]] && ensure_ollama

# -----------------------------------------------------------------------------
# Opção B: Elevação pontual APENAS para sensores (--elevated-sensors)
# -----------------------------------------------------------------------------
SUDO_KEEPALIVE_PID=""
cleanup() {
  if [[ -n "$SUDO_KEEPALIVE_PID" ]]; then
    kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ $ELEVATED_SENSORS -eq 1 && $DRY_RUN -eq 0 ]]; then
  log "Modo --elevated-sensors ativado: autenticando sudo apenas para leitura de sensores..."
  log "(lms, ollama, downloads e relatórios continuarão rodando como usuário normal: $USER)"
  if sudo -v; then
    (
      while true; do
        sleep 50
        sudo -n true 2>/dev/null || exit 0
      done
    ) &
    SUDO_KEEPALIVE_PID=$!
  else
    log "AVISO: Falha ao autenticar sudo. Sensores restritos serão registrados como N/D."
  fi
fi

# -----------------------------------------------------------------------------
# Execução do núcleo Python unificado
# -----------------------------------------------------------------------------
python3 "$SCRIPT_DIR/benchmark.py" "$@"
