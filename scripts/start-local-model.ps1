param([switch]$WarmModel, [string]$Model)

$ErrorActionPreference = 'Stop'
if (-not $Model) {
    $Model = $env:EG_OLLAMA_MODEL
    $localEnvPath = Join-Path (Split-Path $PSScriptRoot -Parent) '.env'
    if (-not $Model -and (Test-Path -LiteralPath $localEnvPath)) {
        foreach ($line in Get-Content -LiteralPath $localEnvPath) {
            if ($line -match '^EG_OLLAMA_MODEL=(.+)$') { $Model = $Matches[1].Trim() }
        }
    }
    if (-not $Model) { $Model = 'qwen3.5:9b-q4_K_M' }
}
$ollamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
$ollamaExecutable = if ($ollamaCommand) { $ollamaCommand.Source } else {
    Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
}
if (-not (Test-Path -LiteralPath $ollamaExecutable)) {
    throw 'Install Ollama for Windows first: https://ollama.com/download/windows'
}
try {
    $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 3
    Write-Output 'Ollama is already running locally.'
} catch {
    $env:OLLAMA_HOST = '127.0.0.1:11434'
    $env:OLLAMA_NUM_PARALLEL = '1'
    $env:OLLAMA_MAX_LOADED_MODELS = '1'
    $env:OLLAMA_NO_CLOUD = '1'
    Start-Process -FilePath $ollamaExecutable -ArgumentList 'serve' -WindowStyle Hidden
    Write-Output "Started Ollama locally. First setup: ollama pull $Model"
    $ready = $false
    for ($attempt = 0; $attempt -lt 15; $attempt++) {
        Start-Sleep -Seconds 1
        try {
            $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2
            $ready = $true
            break
        } catch {}
    }
    if (-not $ready) { throw 'Ollama did not become ready; check its local server log.' }
}
if ($WarmModel) {
    $payload = @{
        model = $Model
        stream = $false
        keep_alive = '5m'
        options = @{ num_ctx = 16384 }
    } | ConvertTo-Json -Depth 3
    $null = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:11434/api/generate' `
        -ContentType 'application/json' -Body $payload -TimeoutSec 180
    Write-Output "$Model is preloaded. Run ollama ps to verify GPU placement."
}
