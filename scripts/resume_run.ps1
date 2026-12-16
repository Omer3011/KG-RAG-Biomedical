# Resume the free-tier benchmark run from the response cache.
# Registered as a daily Windows scheduled task ("KG-RAG resume") that fires after
# the Gemini quota resets (midnight Pacific). It does nothing once every mode's CSV exists.
$ErrorActionPreference = "Continue"
$PSDefaultParameterValues["Out-File:Encoding"] = "utf8"  # keep the log readable on Windows PowerShell 5.1
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$out = Join-Path $root "data\assignment_results"
$log = Join-Path $root "cache\resume_run.log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null

$done = @(0..4 | Where-Object { Test-Path (Join-Path $out "gemini_3.5_flash_lite_kg_rag_based_mcq_$_.csv") })
if ($done.Count -eq 5) {
    Add-Content $log "$(Get-Date -Format s) all five modes already done, nothing to run"
    exit 0
}

$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
Add-Content $log "$(Get-Date -Format s) resuming run"
& "$root\.venv\Scripts\python.exe" -m kg_rag.pipeline.run_mcq --modes 0 1 2 3 4 --free-tier *>> $log
Add-Content $log "$(Get-Date -Format s) exit code $LASTEXITCODE"
