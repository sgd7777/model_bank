$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$recordPath = Join-Path $projectRoot 'llm\outputs\local_server\process.json'
if (-not (Test-Path -LiteralPath $recordPath)) { Write-Output 'No managed server record.'; exit 0 }
$record = Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json
$server = Get-Process -Id $record.pid -ErrorAction SilentlyContinue
if ($server) {
    $expected = [IO.Path]::GetFullPath((Join-Path $projectRoot 'llm\tools\llama.cpp\b11804\llama-server.exe'))
    if ($server.Path -ne $expected) { throw 'PID no longer belongs to this project server; left unchanged.' }
    Stop-Process -Id $server.Id
    Write-Output 'Stopped the managed local model server.'
} else { Write-Output 'Managed server already stopped.' }
