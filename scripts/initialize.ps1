param(
    [string]$CachedInputs
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

function Invoke-Checked([string]$Command, [string[]]$Arguments) {
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Command failed with exit code $LASTEXITCODE. Resolve the error and rerun initialization."
    }
}

Push-Location $root
try {
    if (-not (Test-Path -LiteralPath '.env')) {
        Copy-Item -LiteralPath '.env.example' -Destination '.env'
    }
    Invoke-Checked 'docker' @('info', '--format', '{{.ServerVersion}}')
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        Invoke-Checked 'py' @('-3.12', '-m', 'venv', '.venv')
    }
    $python = (Resolve-Path '.venv/Scripts/python.exe').Path
    Invoke-Checked $python @('-m', 'pip', 'install', '-r', 'requirements-dev.lock')
    Invoke-Checked $python @('-m', 'pip', 'install', '--no-deps', '-e', '.')
    Invoke-Checked $python @('-m', 'pip', 'check')
    Invoke-Checked 'docker' @('compose', 'up', '-d', '--wait', '--wait-timeout', '120')

    if ($CachedInputs) {
        # Copy only the original PDF and pinned encoder caches into an empty destination.
        # Ingestion checks manifest hashes and the index rebuilds all derived data.
        $source = (Resolve-Path -LiteralPath $CachedInputs).Path
        foreach ($name in @('raw', 'models')) {
            $inputPath = Join-Path $source $name
            $destination = Join-Path 'data' $name
            if (-not (Test-Path -LiteralPath $inputPath -PathType Container)) {
                throw "Cached input directory missing: $inputPath"
            }
            if (-not (Test-Path -LiteralPath $destination)) {
                New-Item -ItemType Directory -Path 'data' -Force | Out-Null
                Copy-Item -LiteralPath $inputPath -Destination $destination -Recurse
            }
        }
        Invoke-Checked $python @('-m', 'backend.ingestion')
        $previousOffline = $env:HF_HUB_OFFLINE
        try {
            $env:HF_HUB_OFFLINE = '1'
            Invoke-Checked $python @('-m', 'backend.retrieval', 'index')
        } finally {
            $env:HF_HUB_OFFLINE = $previousOffline
        }
    } else {
        Invoke-Checked $python @('-m', 'backend.ingestion', '--download')
        Invoke-Checked $python @('-m', 'backend.retrieval', 'index')
    }

    Push-Location frontend
    try {
        Invoke-Checked 'npm' @('ci')
        Invoke-Checked 'npm' @('run', 'build')
    } finally { Pop-Location }
    Write-Output 'Initialization complete. Start the API and frontend as described in README.md.'
} finally { Pop-Location }
