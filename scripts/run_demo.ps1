$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
& (Join-Path $projectRoot '.venv\Scripts\python.exe') -X utf8 (Join-Path $projectRoot 'run.py') demo
exit $LASTEXITCODE
