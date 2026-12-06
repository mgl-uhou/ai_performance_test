# Benchmark Automatizado de LLMs Locais — Arquitetura de Computadores (IFAL)

Suíte multiplataforma para executar via terminal o protocolo oficial do experimento comparando **LM Studio** (em modo *headless* com `llmster` + CLI `lms`, sem interface gráfica) e **Ollama** sobre **os mesmos arquivos GGUF** (`Qwen3.5` `0.8B`, `4B` e `9B` na quantização `Q4_K_M`).

Compatível com **Arch Linux / CachyOS**, **Fedora / Bazzite (imutável)**, **macOS (Apple Silicon / Intel)** e **Windows 11**, usando apenas Python 3 (biblioteca padrão, sem `pip install`).

---

## O que a suíte faz automaticamente

1. **Identifica o SO e o hardware** (CPU, núcleos/threads, RAM total, GPU e versões de `lms` e `ollama`).
2. **Verifica e instala pré-requisitos ausentes** apenas para a(s) engine(s) selecionada(s):
   - **LM Studio headless (`llmster` + `lms`)**: evita o consumo de RAM/CPU da janela Electron/Bionic, dedicando a máquina à inferência.
   - **Ollama**: instalado automaticamente caso não esteja presente.
3. **Garante o mesmo arquivo GGUF nas duas engines**:
   - Baixa cada modelo `Q4_K_M` uma única vez do `lmstudio-community` (Hugging Face) para `./models/` (com suporte a retomada de download e reutilização em execuções futuras).
   - Calcula e registra tamanho exato e hash **SHA-256** (com cache local para não recalcular à toa).
   - Importa no LM Studio via `lms import --hard-link` (sem duplicar espaço em disco; com fallback para symlink/cópia).
   - Importa no Ollama via `ollama create` com `Modelfile` apontando para o **mesmo `.gguf`** e parâmetros fixos (`num_ctx 4096`, `temperature 0`, `top_p 1`).
4. **Isola LM Studio e Ollama**: garante que nunca rodem ao mesmo tempo, descarregando modelos e encerrando servidores entre as baterias.
5. **Executa o protocolo oficial**:
   - Ordem fixa: `LM Studio (0.8B → 4B → 9B)` seguido de `Ollama (0.8B → 4B → 9B)`.
   - Parâmetros fixos: `context=4096`, `temperature=0`, `top_p=1`, `max_output_tokens=256`, `1` requisição simultânea, `GPU=Automática`, `Reasoning=OFF` (`reasoning: "off"` no LM Studio `/api/v1/chat` e `think: false` no Ollama `/api/chat`).
   - Para cada combinação: mede repouso → carrega modelo → executa **1 Aquecimento** + **3 Repetições oficiais** (em conversas novas, sem histórico) com o prompt oficial do Apêndice B → descarrega modelo e mede RAM/swap pós-execução.
   - Monitora em *background* (a cada 0,5 s): **RAM, Swap, CPU%, GPU% e Temperatura**.
   - Se algum modelo falhar por falta de memória (ex.: `9B` em máquina de 8 GB), registra `Status = Falha` com o motivo em `Observações` e continua o experimento sem travar.
6. **Salva os resultados em `./results/<data_hora>_<integrante>/`**:
   - `relatorio_benchmark.md` — Relatório completo em Markdown (configuração geral, SHA-256, tabela das 24 execuções, resumo com médias/desvios excluindo aquecimento e respostas geradas).
   - `resultados_planilha.tsv` — Arquivo separado por TAB com as **23 colunas na ordem exata da planilha** (com vírgula decimal para colar direto no Google Sheets em pt-BR).
   - `respostas_avaliacao.md` — Apenas as respostas das repetições oficiais, pronto para a etapa de **avaliação cega**.

---

## Estrutura dos Arquivos

| Caminho | Função |
| --- | --- |
| `run.sh` | Launcher para **Arch/CachyOS**, **Fedora/Bazzite** e **macOS** (detecta SO, instala `lms`/`ollama` se faltarem, gerencia `--elevated-sensors` e chama `benchmark.py`). |
| `run.ps1` | Launcher para **Windows 11** via PowerShell (detecta/instala Python 3, `lms` e `ollama` e chama `benchmark.py` em UTF-8). |
| `benchmark.py` | Ponto de entrada CLI que invoca o pacote `llm_benchmark` (também pode ser executado diretamente com `python3 benchmark.py`). |
| `llm_benchmark/` | Pacote modular em Python 3 (sem dependências externas): |
| `├── config.py` | Constantes do protocolo oficial, prompt experimental, catálogo de modelos (`0.8B`, `4B`, `9B`) e colunas da planilha. |
| `├── cli.py` | Parsing de argumentos/flags e fluxo principal de execução. |
| `├── models.py` | Download resumível dos arquivos GGUF, cálculo/cache SHA-256 e estrutura `RunRecord`. |
| `├── runners/` | Controladores das engines (`lmstudio.py` via `llmster`/`lms` + REST API e `ollama.py` via CLI + `/api/chat`). |
| `├── orchestrator.py` | Orquestração do ciclo de cada combinação (repouso, carga, aquecimento, 3 repetições, descarga e falhas). |
| `├── system_info.py` | Detecção multiplataforma de SO, distro/imutabilidade, CPU, RAM, GPU e versões instaladas. |
| `├── telemetry.py` | Monitoramento concorrente em *background* (RAM, Swap, CPU%, GPU% e Temperatura por SO). |
| `├── reporting.py` | Geração de `relatorio_benchmark.md`, `resultados_planilha.tsv` e `respostas_avaliacao.md`. |
| `└── utils.py` | Utilitários de log, subprocessos, HTTP JSON, formatação e hash SHA-256. |
| `models/` | Criada automaticamente. Guarda os `.gguf`, caches `.sha256.json` e `Modelfile-*` reutilizados entre execuções. |
| `results/` | Criada automaticamente. Guarda uma subpasta com timestamp para cada execução. |

---

## Checklist Pré-Teste (Protocolo Oficial — Seção 3.2)

Antes de rodar a coleta oficial:
- Conecte o notebook na **tomada** e mantenha o mesmo modo de energia durante todo o teste.
- Feche navegadores, IDEs, players de vídeo e aplicativos pesados em segundo plano.
- Feche a interface gráfica do LM Studio (se estiver aberta) — o script iniciará o daemon headless (`llmster`) pelo terminal.
- Garanta espaço livre em disco para os 3 modelos GGUF (~9–10 GB no total, considerando o cache do Ollama).

---

## Como Executar

### Linux (Arch / CachyOS, Fedora / Bazzite) e macOS

Primeiro, garanta permissão de execução (só precisa fazer uma vez):

```bash
chmod +x run.sh benchmark.py
```

#### 1. Checagem rápida sem rodar testes (`--dry-run`)
Verifica SO, CPU, RAM, GPU, sensores disponíveis e se `lms`, `ollama` e os `.gguf` já existem:

```bash
./run.sh --dry-run
```

#### 2. Execução completa do protocolo oficial (LM Studio + Ollama, 3 modelos)

```bash
./run.sh --participant Miguel
```

*(Troque `Miguel` por `Talys` ou `Givanildo` conforme a máquina.)*

---

### Windows 11 (PowerShell)

Abra o **PowerShell** na pasta do projeto. Se o Windows bloquear a execução de scripts locais, use `-ExecutionPolicy Bypass`:

#### 1. Checagem rápida (`--dry-run`)

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 --dry-run
```

#### 2. Execução completa do protocolo oficial

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 --participant Raul
```

---

## Flags Disponíveis e Combinações

Todas as flags funcionam igualmente em `./run.sh`, `.\run.ps1` e `python3 benchmark.py`.

### Seleção de Engine (`LM Studio` / `Ollama`)

| Flag | Comportamento |
| --- | --- |
| *(nenhuma)* ou `--engine all` | Executa **LM Studio** e depois **Ollama** (ordem oficial). |
| `--lmstudio` ou `--engine lmstudio` | Executa **apenas** no LM Studio (`llmster` + `lms`). |
| `--ollama` ou `--engine ollama` | Executa **apenas** no Ollama. |

### Seleção de Modelos (`0.8B`, `4B`, `9B`)

| Flag | Comportamento |
| --- | --- |
| *(nenhuma)* | Testa **os três modelos** na ordem oficial: `0.8B → 4B → 9B`. |
| `-m 0.8b` ou `--model 0.8b` | Testa apenas o `Qwen3.5 0.8B`. |
| `-m 0.8b -m 4b` ou `-m 0.8b,4b` | Testa dois modelos selecionados (sempre respeitando a ordem oficial). |

> Aceita variações maiúsculas/minúsculas: `0.8b`, `0.8B`, `08b`, `4b`, `4B`, `9b`, `9B`.

### Exemplos de Combinações

```bash
# Apenas LM Studio com 1 modelo (0.8B)
./run.sh --lmstudio --model 0.8b --participant Miguel

# Apenas Ollama com 2 modelos (0.8B e 4B)
./run.sh --ollama -m 0.8b -m 4b --participant Talys

# Apenas LM Studio com 4B e 9B (formato separado por vírgula)
./run.sh --engine lmstudio --model 4b,9b --participant Givanildo

# Apenas Ollama com todos os 3 modelos (sem passar --model)
./run.sh --ollama --participant Miguel

# Ambas as engines, mas apenas 0.8B e 4B
./run.sh -m 0.8b,4b --participant Givanildo

# Windows PowerShell: apenas LM Studio com 0.8B e 4B
powershell -ExecutionPolicy Bypass -File .\run.ps1 --lmstudio -m 0.8b,4b --participant Raul
```

### Outras Flags Úteis

| Flag | Padrão | Descrição |
| --- | --- | --- |
| `--participant NOME` | usuário do SO | Nome do integrante impresso no relatório e na pasta de saída. |
| `--elevated-sensors` | desativado | **(Opção B)** Ativa leitura opcional com `sudo` **apenas** para sensores restritos (`powermetrics` no macOS e `intel_gpu_top` no Linux Intel). Nunca executa `lms`, `ollama` ou `benchmark.py` como root. |
| `--reps N` | `3` | Quantidade de repetições oficiais após o aquecimento. |
| `--no-warmup` | desativado | Pula o aquecimento (use apenas para testes rápidos; **não usar na coleta oficial**). |
| `--stabilize SEG` | `5` | Pausa em segundos antes/depois de cada modelo para estabilizar RAM e swap. |
| `--timeout SEG` | `600` | Tempo máximo por carga ou inferência antes de registrar `Falha`. |
| `--models-dir PASTA` | `./models` | Pasta onde os `.gguf` ficam salvos/reutilizados. |
| `--output-dir PASTA` | `./results` | Pasta raiz dos relatórios gerados. |
| `--decimal-dot` | desativado | Usa ponto (`.`) em vez de vírgula (`,`) no arquivo `.tsv`. |
| `--skip-install` | desativado | Pula tentativa automática de instalar `lms`/`ollama`/Python. |
| `--dry-run` | desativado | Apenas detecta hardware, ferramentas, sensores e cache de modelos. |
| `--help` / `-h` | — | Mostra ajuda completa das flags. |

---

## Notas Específicas por Sistema Operacional / Integrante

### 1. Miguel — CachyOS (Arch Linux, Intel UHD integrada)
- **RAM, Swap, CPU e Temperatura da CPU** são coletados nativamente sem `sudo` (via `/proc` e `sensors`/`sysfs`).
- **GPU Intel (%):** sem `--elevated-sensors`, será registrada como `N/D` (mesmo comportamento do pré-teste). Se quiser tentar medir uso da GPU Intel, instale `intel-gpu-tools` (`sudo pacman -S intel-gpu-tools`) e rode com `./run.sh --elevated-sensors`.

### 2. Talys — Bazzite (Fedora Atomic imutável, AMD Ryzen com GPU integrada)
- O `llmster`/`lms` instala em `~/.lmstudio/bin` (*user-space*) e o `ollama` usa Homebrew user-space quando disponível — **sem precisar de `rpm-ostree` nem reiniciar**.
- **RAM, Swap, CPU, GPU AMD (`sysfs`) e Temperatura da CPU** funcionam **100% sem `sudo`**.

### 3. Raul — Windows 11 (Intel i7-11800H + NVIDIA RTX 3050)
- Não precisa rodar o PowerShell como Administrador.
- **RAM, Swap (PageFile), CPU, GPU RTX 3050 (%) e Temperatura da RTX 3050 (°C)** são coletados automaticamente via Win32 API e `nvidia-smi`.
- **Temperatura da CPU:** o Windows não expõe nativamente sem driver de kernel; se quiser registrar a temperatura da CPU em vez da GPU RTX, deixe o HWiNFO64 aberto durante a execução ou mantenha o registro automático da GPU (já anotado em `Observações`).

### 4. Givanildo — macOS (Apple M1, 8 GB de memória unificada)
- **RAM, Swap, Memória Comprimida e CPU** são coletados sem `sudo`.
- **GPU (%) e Temperatura:**
  - **Mais fácil (sem `sudo`):** instale o `macmon` com `brew install macmon`; o script detecta e usa automaticamente!
  - **Sem instalar nada extra:** rode `./run.sh --elevated-sensors` para usar `sudo powermetrics` (captura GPU% e pressão térmica), ou rode sem a flag para registrar `N/D`.
- **Modelo 9B nos 8 GB:** conforme previsto na Seção 3.2 do protocolo, é esperado que o `9B` pressione fortemente o swap ou falhe ao carregar — o script captura a falha, registra `Status = Falha` e segue normalmente para o restante dos testes.

---

## Como Levar os Dados para a Planilha Google Sheets

1. Abra `./results/<data_hora>_<integrante>/relatorio_benchmark.md` para conferir:
   - Seção **1** → atualizar versões do LM Studio e Ollama na aba **`Configuração Geral`**.
   - Seção **2** → copiar **Tamanho** e **SHA-256** dos 3 GGUFs para **`Configuração Geral`**.
2. Abra `./results/<data_hora>_<integrante>/resultados_planilha.tsv` (ou copie as 24 linhas sem o cabeçalho) e cole diretamente a partir da célula `A3` na sua aba **`<Integrante> (Resultados)`** — as 23 colunas estão na ordem exata e os números usam vírgula decimal (padrão pt-BR).
3. Use `respostas_avaliacao.md` para preencher e pontuar a aba **`Avaliação`** (lembrando de ocultar as colunas `B–E` para manter o cegamento).

---

## Troubleshooting Rápido

- **"`lms` não encontrado após instalação"**: feche e reabra o terminal (ou execute `export PATH="$HOME/.lmstudio/bin:$PATH"` no Linux/macOS).
- **"Ollama já está rodando em background"**: não há problema — durante a bateria do LM Studio o script descarrega qualquer modelo ativo do Ollama via API (`keep_alive: 0`) para liberar a RAM.
- **"Reasoning tokens detectados" em `Observações`**: certifique-se de que o `llmster`/`lms` e o `ollama` estão atualizados para a versão mais recente com suporte a `reasoning: "off"` (`/api/v1/chat`) e `think: false` (`/api/chat`).
- **Download do Hugging Face interrompido**: basta rodar o mesmo comando novamente; o `curl -C -` retoma o arquivo `.part` de onde parou.
