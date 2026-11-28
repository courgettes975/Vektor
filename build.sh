#!/usr/bin/env bash
# Construit la version portable Linux / macOS : dist/Vektor/Vektor + dist/Vektor-<plateforme>-<version>.tar.gz
# Prerequis : Python 3.11+ ; sous Linux, bibliotheques XCB (libxcb-cursor0, libegl1, libxkbcommon-x11-0).
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python scripts/build.py --zip "$@"
