"""Construit dist/Vektor-Setup-<version>.exe (installeur Windows autonome, sans outil externe).

Prerequis : dist/Vektor/ deja construit (scripts/build.py). Utilise PyInstaller (deja dans le venv).
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "installer"
APPDIR = ROOT / "dist" / "Vektor"
WORK = ROOT / "build" / "installer"
VERSION = "1.0.0"


def pyi(*args):
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level=WARN", *args],
                   check=True, cwd=HERE)


def main():
    if not (APPDIR / "Vektor.exe").exists():
        sys.exit("dist/Vektor/Vektor.exe introuvable : lancez d'abord scripts/build.py")
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    ico = str(ROOT / "assets" / "vektor.ico")
    # 1) desinstalleur
    pyi("--onefile", "--windowed", "--name", "uninstall", "--icon", ico,
        "--distpath", str(WORK / "un"), "--workpath", str(WORK / "w1"), "--specpath", str(WORK), "uninstall.py")
    # 2) charge utile : l'application sans traces de test (logs, config)
    payload = WORK / "payload.zip"
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(APPDIR.rglob("*")):
            rel = p.relative_to(APPDIR)
            if p.is_dir():
                continue
            parts = rel.parts
            if len(parts) >= 3 and parts[0] == "Vektor_Data" and parts[1] in ("logs", "config") \
                    and p.name != ".gitkeep":
                continue
            z.write(p, rel.as_posix())
        for d in ("config", "logs"):
            z.writestr(f"Vektor_Data/{d}/", "")
    print("charge utile :", round(payload.stat().st_size / 1e6, 1), "Mo")
    # 3) installeur
    pyi("--onefile", "--windowed", "--name", f"Vektor-Setup-{VERSION}", "--icon", ico,
        "--add-data", f"{payload};.", "--add-data", f"{WORK / 'un' / 'uninstall.exe'};.",
        "--distpath", str(ROOT / "dist"), "--workpath", str(WORK / "w2"), "--specpath", str(WORK), "setup.py")
    out = ROOT / "dist" / f"Vektor-Setup-{VERSION}.exe"
    print("OK :", out, round(out.stat().st_size / 1e6, 1), "Mo")


if __name__ == "__main__":
    main()
