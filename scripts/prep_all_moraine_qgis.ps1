<#
.SYNOPSIS
    Prepare QGIS moraine-dam annotation workspaces for all lakes in configs/lakes.yaml.

.EXAMPLE
    .\scripts\prep_all_moraine_qgis.ps1
    .\scripts\prep_all_moraine_qgis.ps1 -ForceRecreate
#>

[CmdletBinding()]
param(
    [switch]$ForceRecreate
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot

try {
    $VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (Test-Path $VenvPython) {
        $PythonExe = $VenvPython
    } else {
        $PythonExe = "python"
    }

    $Lakes = @(
        "south_lhonak",
        "gongbatongsha_co",
        "thame_lower_ngole",
        "jinwuco",
        "chamai",
        "imja_tsho",
        "tsho_rolpa",
        "lower_barun",
        "thulagi",
        "lumding_tsho",
        "hongu2",
        "control_ngozumpa",
        "control_dig_tsho"
    )

    Write-Host "Using Python: $PythonExe" -ForegroundColor Cyan
    Write-Host "Preparing QGIS moraine workspaces for $($Lakes.Count) lakes..." -ForegroundColor Cyan

    $Failed = @()

    foreach ($Lake in $Lakes) {
        Write-Host ""
        Write-Host "=== $Lake ===" -ForegroundColor Yellow

        $ArgsList = @("src/labeling/qgis_moraine_prep.py", "--lake", $Lake)
        if ($ForceRecreate) {
            $ArgsList += "--force-recreate"
        }

        & $PythonExe @ArgsList
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Failed to prepare workspace for $Lake (exit code $LASTEXITCODE)"
            $Failed += $Lake
        }
    }

    Write-Host ""
    if ($Failed.Count -eq 0) {
        Write-Host "Done: all $($Lakes.Count) lakes prepared successfully." -ForegroundColor Green
    } else {
        Write-Warning "Completed with failures for: $($Failed -join ', ')"
        exit 1
    }
}
finally {
    Pop-Location
}
