# Compatibility wrapper: build the editable PowerPoint from the HTML slide source.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = (Get-Command python -ErrorAction Stop).Source
& $python (Join-Path $PSScriptRoot 'build_presentation.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
