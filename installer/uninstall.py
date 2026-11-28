"""Desinstalleur de Vektor : supprime les fichiers, raccourcis et l'entree 'Applications installees'."""
import os
import shutil
import subprocess
import sys
import tempfile
import winreg

import tkinter as tk
from tkinter import messagebox

from common import APP, NOWIN, UNINST_KEY, desktop_link, start_menu_dir


def _kill_app(install_dir):
    exe = os.path.join(install_dir, "Vektor.exe")
    subprocess.run(["taskkill", "/F", "/IM", "Vektor.exe"], creationflags=NOWIN,
                   capture_output=True)


def uninstall(install_dir, silent):
    _kill_app(install_dir)
    shutil.rmtree(start_menu_dir(), ignore_errors=True)
    try:
        os.remove(desktop_link())
    except OSError:
        pass
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINST_KEY)
    except OSError:
        pass
    shutil.rmtree(install_dir, ignore_errors=True)
    if not silent:
        messagebox.showinfo(APP, "Vektor a ete desinstalle.")


def main():
    args = sys.argv[1:]
    silent = "/S" in args
    me = os.path.abspath(sys.executable)
    here = os.path.dirname(me)
    if "--from-temp" not in args:
        # Un executable ne peut pas se supprimer lui-meme : on se relance depuis %TEMP%.
        tmp = os.path.join(tempfile.mkdtemp(prefix="vektor_un_"), "uninstall.exe")
        shutil.copy2(me, tmp)
        subprocess.Popen([tmp, "--from-temp", f"--dir={here}"] + (["/S"] if silent else []),
                         creationflags=NOWIN | 0x00000008)
        return
    install_dir = next(a[6:] for a in args if a.startswith("--dir="))
    root = tk.Tk()
    root.withdraw()
    if not silent and not messagebox.askyesno(
            APP, f"Desinstaller Vektor et supprimer le dossier :\n{install_dir}\n\n"
                 "Les profils et reglages stockes dans ce dossier seront supprimes."):
        return
    uninstall(install_dir, silent)
    # Nettoyage differe du dossier temporaire contenant ce programme.
    subprocess.Popen(f'cmd /c ping 127.0.0.1 -n 3 >nul & rmdir /s /q "{os.path.dirname(sys.executable)}"',
                     shell=True, creationflags=NOWIN)


if __name__ == "__main__":
    main()
