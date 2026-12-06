# =============================================================================
# Launcher Windows 11 (PowerShell)
# Benchmark Local de LLMs — Arquitetura de Computadores (IFAL)
# =============================================================================
$ErrorActionPreference = "Stop"

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Garante caminhos padrão do LM Studio (llmster/lms) e Ollama no PATH da sessão
$ExtraPaths = @(
    (Join-Path $env:USERPROFILE ".lmstudio\bin"),
    (Join-Path $env:LOCALAPPDATA "Programs\Ollama")
)
foreach ($p in $ExtraPaths) {
    if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) {
        $env:PATH = "$p;$env:PATH"
    }
}

# Normaliza argumentos (PowerShell converte valores com vírgula como 0.8b,4b em array)
$ForwardArgs = New-Object System.Collections.Generic.List[string]
foreach ($a in $args) {
    if ($a -is [System.Array]) {
        $ForwardArgs.Add(($a -join ","))
    } else {
        $ForwardArgs.Add([string]$a)
    }
}

function Write-Log([string]$Message) {
    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "[$ts] $Message"
}

# Parse leve das flags para saber quais engines instalar se estiverem ausentes
$EngineMode = "all"
$FlagLmStudio = $false
$FlagOllama = $false
$SkipInstall = $false
$DryRun = $false
$ShowHelp = $false

for ($i = 0; $i -lt $ForwardArgs.Count; $i++) {
    $arg = $ForwardArgs[$i]
    switch -Wildcard ($arg) {
        "-h"            { $ShowHelp = $true }
        "--help"        { $ShowHelp = $true }
        "--lmstudio"    { $FlagLmStudio = $true }
        "--ollama"      { $FlagOllama = $true }
        "--skip-install"{ $SkipInstall = $true }
        "--dry-run"     { $DryRun = $true }
        "--engine" {
            if (($i + 1) -lt $ForwardArgs.Count) {
                $EngineMode = $ForwardArgs[$i + 1]
                $i++
            }
        }
        "--engine=*" {
            $EngineMode = $arg.Substring("--engine=".Length)
        }
    }
}

$NeedLmStudio = $false
$NeedOllama = $false
if ($FlagLmStudio -or $FlagOllama) {
    $NeedLmStudio = $FlagLmStudio
    $NeedOllama = $FlagOllama
} else {
    switch ($EngineMode.ToLower()) {
        "lmstudio" { $NeedLmStudio = $true }
        "ollama"   { $NeedOllama = $true }
        default    { $NeedLmStudio = $true; $NeedOllama = $true }
    }
}

function Find-Python {
    foreach ($candidate in @("python", "python3", "py")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) {
            try {
                if ($candidate -eq "py") {
                    & py -3 --version *> $null
                    if ($LASTEXITCODE -eq 0) { return @("py", "-3") }
                } else {
                    $ver = & $candidate --version 2>&1
                    if ($LASTEXITCODE -eq 0 -and $ver -match "Python 3\.") {
                        return @($candidate)
                    }
                }
            } catch {}
        }
    }
    return $null
}

$PythonCmd = Find-Python
if (-not $PythonCmd) {
    if ($SkipInstall -or $DryRun) {
        Write-Error "Python 3 não encontrado. Instale via 'winget install Python.Python.3.12' ou https://www.python.org/downloads/"
        exit 1
    }
    Write-Log "Python 3 não encontrado. Tentando instalar via winget..."
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
        # Atualiza PATH do usuário/sistema na sessão atual
        $env:PATH = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
        $PythonCmd = Find-Python
    }
    if (-not $PythonCmd) {
        Write-Error "Não foi possível localizar Python 3 após instalação. Feche e reabra o PowerShell e tente novamente."
        exit 1
    }
}

if ($ShowHelp) {
    if ($PythonCmd.Count -eq 2) {
        & $PythonCmd[0] $PythonCmd[1] (Join-Path $ScriptDir "benchmark.py") --help
    } else {
        & $PythonCmd[0] (Join-Path $ScriptDir "benchmark.py") --help
    }
    exit $LASTEXITCODE
}

Write-Log "SO detectado: Windows ($([System.Environment]::OSVersion.VersionString))"

# Verifica / instala LM Studio headless (llmster + lms)
if ($NeedLmStudio) {
    $lms = Get-Command lms -ErrorAction SilentlyContinue
    if ($lms) {
        Write-Log "LM Studio CLI (lms) já instalada: $($lms.Source)"
    } elseif ($SkipInstall -or $DryRun) {
        Write-Log "AVISO: CLI 'lms' (llmster) não encontrada (instalação ignorada por flag)."
    } else {
        Write-Log "LM Studio headless (llmster + lms) não encontrado. Instalando via script oficial..."
        Invoke-RestMethod https://lmstudio.ai/install.ps1 | Invoke-Expression
        $LmsBinDir = Join-Path $env:USERPROFILE ".lmstudio\bin"
        if (Test-Path $LmsBinDir) {
            $env:PATH = "$LmsBinDir;$env:PATH"
        }
        if (-not (Get-Command lms -ErrorAction SilentlyContinue)) {
            Write-Error "Instalação concluída, mas 'lms' não foi encontrado no PATH. Reabra o PowerShell e execute novamente."
            exit 1
        }
        Write-Log "LM Studio CLI (lms) instalada com sucesso."
    }
}

# Verifica / instala Ollama
if ($NeedOllama) {
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollama) {
        Write-Log "Ollama já instalado: $($ollama.Source)"
    } elseif ($SkipInstall -or $DryRun) {
        Write-Log "AVISO: 'ollama' não encontrado (instalação ignorada por flag)."
    } else {
        Write-Log "Ollama não encontrado. Tentando instalar via winget..."
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
            $OllamaBinDir = Join-Path $env:LOCALAPPDATA "Programs\Ollama"
            if (Test-Path $OllamaBinDir) {
                $env:PATH = "$OllamaBinDir;$env:PATH"
            }
        }
        if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
            Write-Error "Ollama não encontrado. Instale em https://ollama.com/download e execute novamente."
            exit 1
        }
        Write-Log "Ollama instalado com sucesso."
    }
}

# Executa núcleo unificado em Python 3
$BenchScript = Join-Path $ScriptDir "benchmark.py"
if ($PythonCmd.Count -eq 2) {
    & $PythonCmd[0] $PythonCmd[1] $BenchScript @ForwardArgs
} else {
    & $PythonCmd[0] $BenchScript @ForwardArgs
}
exit $LASTEXITCODE
