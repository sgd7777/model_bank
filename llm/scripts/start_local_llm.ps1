param([int]$Port = 8080, [int]$Context = 8192, [int]$GpuLayers = 32)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runtime = Join-Path $projectRoot 'llm\tools\llama.cpp\b11804\llama-server.exe'
$model = Join-Path $projectRoot 'llm\models\pretrained\Qwen3-8B-GGUF\Qwen3-8B-Q4_K_M.gguf'
$logs = Join-Path $projectRoot 'llm\outputs\local_server'
if (-not (Test-Path -LiteralPath $runtime) -or -not (Test-Path -LiteralPath $model)) {
    throw 'Runtime/model missing. Run python -X utf8 llm/scripts/download_local_assets.py first.'
}
$existing = $null
try { $existing = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 2 } catch { }
if ($existing) {
    if (@($existing.data.id) -contains 'qwen3-8b-local') {
        Write-Output "Matching local model already running on port $Port."
        exit 0
    }
    throw "Port $Port is occupied by a different model service."
}
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$argsList = @('-m', ('"' + $model + '"'), '--host', '127.0.0.1', '--port', $Port,
    '--alias', 'qwen3-8b-local', '--device', 'Vulkan0', '--ctx-size', $Context,
    '--n-gpu-layers', $GpuLayers, '--parallel', '1', '--batch-size', '256', '--ubatch-size', '64',
    '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0', '--flash-attn', 'auto', '--jinja')
$process = Start-Process -FilePath $runtime -ArgumentList $argsList -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logs 'stdout.log') -RedirectStandardError (Join-Path $logs 'stderr.log')
@{pid=$process.Id; port=$Port; model=$model; context=$Context; gpu_layers=$GpuLayers; started_at=(Get-Date).ToString('o')} |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logs 'process.json') -Encoding UTF8
Write-Output "Started local server PID $($process.Id); logs: $logs"
Write-Output 'Check: .\.venv\Scripts\python.exe -X utf8 run.py llm-smoke'
