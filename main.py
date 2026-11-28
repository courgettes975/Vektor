"""Lanceur : `python main.py [image]`  (utilise aussi par PyInstaller)."""
import multiprocessing
import sys

from vektor.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()   # indispensable pour le lot parallele dans l'EXE gele
    sys.exit(main())
