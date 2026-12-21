param([switch]$Offline)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & python -X utf8 -m venv (Join-Path $projectRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create project venv.' }
}
Push-Location $projectRoot
try {
    $installOptions = @('--prefer-binary')
    if ($Offline) {
        $wheelhouse = Join-Path $projectRoot 'deploy\outputs\wheelhouse'
        if (-not (Test-Path -LiteralPath $wheelhouse)) { throw 'Offline wheelhouse is missing.' }
        $installOptions += @('--no-index', '--find-links', $wheelhouse)
    }
    & $python -X utf8 -m pip install @installOptions 'setuptools>=68' wheel -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & $python -X utf8 -m pip install --no-deps --no-build-isolation -e .
    if ($LASTEXITCODE -ne 0) { throw 'Editable project installation failed; ensure setuptools>=68 and wheel are installed.' }
    & $python -X utf8 -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
    & $python -X utf8 -c 'import effort_predictor.common, effort_predictor.parsing, effort_predictor.rag_corpus, joblib, pypdf, sklearn'
    exit $LASTEXITCODE
} finally { Pop-Location }
