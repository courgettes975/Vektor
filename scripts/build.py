"""Construit la version Windows portable : dist/Vektor/Vektor.exe + dossiers de donnees.

Usage (depuis la racine du depot, venv active) :
    python scripts/build.py            # tests rapides + build + verification de l'EXE
    python scripts/build.py --no-tests
    python scripts/build.py --zip      # cree aussi dist/Vektor-portable-<version>.zip
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vektor import __version__  # noqa: E402

IS_WIN = sys.platform == "win32"
DIST = ROOT / "dist" / "Vektor"
EXE_NAME = "Vektor.exe" if IS_WIN else "Vektor"
DATA = DIST / "Vektor_Data"   # unique dossier a cote de l'exe


def run(cmd: list[str], **kw) -> None:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT, **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--zip", action="store_true")
    args = ap.parse_args()

    if not args.no_tests:
        run([sys.executable, "-m", "pytest", "-q", "-x"])
    run([sys.executable, "scripts/make_icon.py"])
    shutil.rmtree(ROOT / "build", ignore_errors=True)
    shutil.rmtree(DIST, ignore_errors=True)
    run([sys.executable, "-m", "PyInstaller", "vektor.spec", "--noconfirm", "--clean"])

    # structure portable : tout est relatif au dossier de l'exe
    for d in ("config", "presets", "plugins", "logs", "docs"):
        (DATA / d).mkdir(exist_ok=True)
    (DATA / "portable.flag").write_text("Presence de ce fichier = mode portable (donnees a cote de l'EXE).\n", encoding="utf-8")
    for f in ("README.md", "THIRD_PARTY_LICENSES.md"):
        shutil.copy2(ROOT / f, DATA / "docs" / f)
    (DATA / "plugins" / "LISEZMOI.txt").write_text(
        "Deposez ici des plugins Python (*.py exposant register(api)). Voir docs/README.md, section Plugins.\n"
        "Un plugin est du code execute avec vos droits : n'installez que des plugins de confiance.\n", encoding="utf-8")

    exe = DIST / EXE_NAME
    assert exe.exists(), f"{EXE_NAME} introuvable"
    # verification de l'EXE gele : auto-test complet
    run([str(exe), "--selftest"])
    result = (DATA / "logs" / "selftest_result.txt").read_text(encoding="utf-8")
    print(result.splitlines()[-1])
    if "FAIL" in result:
        print(result)
        return 1
    shutil.rmtree(DATA / "logs", ignore_errors=True)
    (DATA / "logs").mkdir()
    size = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file()) / 1e6
    print(f"OK : {exe}  ({size:.0f} Mo au total)")
    if args.zip:
        if IS_WIN:
            zp = ROOT / "dist" / f"Vektor-portable-{__version__}.zip"
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
                for f in DIST.rglob("*"):
                    if f.is_file():
                        z.write(f, Path("Vektor") / f.relative_to(DIST))
        else:  # Linux / macOS : tar.gz (conserve les droits d'execution)
            import tarfile
            zp = ROOT / "dist" / f"Vektor-{sys.platform}-{__version__}.tar.gz"
            with tarfile.open(zp, "w:gz") as t:
                t.add(DIST, arcname="Vektor")
        print("Archive :", zp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
