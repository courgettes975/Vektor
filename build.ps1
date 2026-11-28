# Construit la version portable : dist\Vektor\Vektor.exe
# Prerequis : Python 3.11+ x64 sur le PATH (le script cree .venv et installe les dependances).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts\build.py --zip @args
