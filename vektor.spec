# -*- mode: python ; coding: utf-8 -*-
# Build : python scripts/build.py   (ou : pyinstaller vektor.spec --noconfirm)
#
# Resultat : dist/Vektor/Vektor.exe + dist/Vektor/Vektor_Data/ (bibliotheques + donnees).
from PyInstaller.utils.hooks import collect_submodules

import sys

block_cipher = None
IS_WIN = sys.platform == 'win32'

hidden = (
    collect_submodules("vektor")
    + collect_submodules("ezdxf.entities")
    + ["reportlab.pdfbase._fontdata", "reportlab.pdfbase._fontdata_enc_winansi", "reportlab.pdfbase._fontdata_enc_macroman",
       "reportlab.pdfbase._fontdata_enc_standard", "reportlab.pdfbase._fontdata_enc_symbol",
       "reportlab.pdfbase._fontdata_enc_zapfdingbats", "reportlab.pdfbase._fontdata_widths_courier",
       "reportlab.pdfbase._fontdata_widths_helvetica", "reportlab.pdfbase._fontdata_widths_helveticabold",
       "reportlab.pdfbase._fontdata_widths_helveticaboldoblique", "reportlab.pdfbase._fontdata_widths_helveticaoblique",
       "reportlab.pdfbase._fontdata_widths_symbol", "reportlab.pdfbase._fontdata_widths_timesbold",
       "reportlab.pdfbase._fontdata_widths_timesbolditalic", "reportlab.pdfbase._fontdata_widths_timesitalic",
       "reportlab.pdfbase._fontdata_widths_timesroman", "reportlab.pdfbase._fontdata_widths_zapfdingbats",
       "shapely.geometry", "shapely.ops", "pypdf"]
)

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=[],
    datas=[("assets/vektor.ico", "assets"), ("assets/vektor.png", "assets"),
           ("THIRD_PARTY_LICENSES.md", "."), ("README.md", ".")],
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest", "PySide6.QtWebEngineCore",
              "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore", "PySide6.QtPdf", "PySide6.QtSql", "PySide6.QtTest"],
    noarchive=False,
)
# --- allegement : fichiers inutiles a Vektor (OpenGL logiciel, FFmpeg d'OpenCV, reseau Qt, traductions Qt) ---
_DROP_BIN = ("opengl32sw", "opencv_videoio_ffmpeg", "qt6network", "qt6pdf", "qt6virtualkeyboard", "qt6quick", "qt6qml",
             "qt6opengl", "d3dcompiler")
_DROP_DATA = ("pyside6/translations", "pyside6\\translations", "qtwebengine")
a.binaries = [b for b in a.binaries if not any(k in b[0].lower().replace("\\", "/") for k in _DROP_BIN)]
a.datas = [d for d in a.datas if not any(k in d[0].lower() for k in _DROP_DATA)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Vektor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,           # application fenetree (les commandes --convert/--batch ecrivent aussi dans logs/)
    icon="assets/vektor.ico" if IS_WIN else None,
    contents_directory="Vektor_Data",   # Vektor.exe + UN dossier « Vektor_Data » (bibliotheques + donnees)
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Vektor")
