"""Installeur de Vektor (Windows x64, sans droits administrateur).

Options : /S = installation silencieuse ; /D=C:\\chemin = dossier cible.
Dossier par defaut : %LOCALAPPDATA%\\Programs\\Vektor.
"""
import os
import shutil
import subprocess
import sys
import threading
import winreg
import zipfile

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from common import (APP, NOWIN, PUBLISHER, UNINST_KEY, VERSION, desktop_link, make_shortcut,
                    resource, start_menu_dir)

DEFAULT_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "Programs", APP)


def install(target, desktop, progress=lambda done, total: None):
    """Extrait la charge utile, cree les raccourcis et l'entree de desinstallation."""
    subprocess.run(["taskkill", "/F", "/IM", "Vektor.exe"], creationflags=NOWIN, capture_output=True)
    os.makedirs(target, exist_ok=True)
    with zipfile.ZipFile(resource("payload.zip")) as z:
        infos = z.infolist()
        total = sum(i.file_size for i in infos) or 1
        done = 0
        for info in infos:
            z.extract(info, target)
            done += info.file_size
            progress(done, total)
    shutil.copy2(resource("uninstall.exe"), os.path.join(target, "Uninstall.exe"))
    exe = os.path.join(target, "Vektor.exe")
    make_shortcut(os.path.join(start_menu_dir(), "Vektor.lnk"), exe, target, exe)
    make_shortcut(os.path.join(start_menu_dir(), "Desinstaller Vektor.lnk"),
                  os.path.join(target, "Uninstall.exe"), target, os.path.join(target, "Uninstall.exe"))
    if desktop:
        make_shortcut(desktop_link(), exe, target, exe)
    size_kb = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(target) for f in fs) // 1024
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINST_KEY) as k:
        for name, val in (("DisplayName", f"{APP} {VERSION}"), ("DisplayVersion", VERSION),
                          ("Publisher", PUBLISHER), ("InstallLocation", target),
                          ("DisplayIcon", exe),
                          ("UninstallString", f'"{os.path.join(target, "Uninstall.exe")}"'),
                          ("QuietUninstallString", f'"{os.path.join(target, "Uninstall.exe")}" /S')):
            winreg.SetValueEx(k, name, 0, winreg.REG_SZ, val)
        winreg.SetValueEx(k, "EstimatedSize", 0, winreg.REG_DWORD, size_kb)
        winreg.SetValueEx(k, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(k, "NoRepair", 0, winreg.REG_DWORD, 1)
    return exe


def _arg(prefix):
    return next((a[len(prefix):] for a in sys.argv[1:] if a.upper().startswith(prefix)), None)


def gui():
    root = tk.Tk()
    root.title(f"Installation de {APP} {VERSION}")
    root.resizable(False, False)
    root.geometry("520x300")
    frm = ttk.Frame(root, padding=16)
    frm.pack(fill="both", expand=True)
    ttk.Label(frm, text=f"Bienvenue dans l'installation de {APP} {VERSION}",
              font=("Segoe UI", 12, "bold")).pack(anchor="w")
    ttk.Label(frm, text="Vectorisation d'images (SVG, PDF, DXF), 100 % hors ligne.\n"
                        "Aucune image n'est jamais envoyee sur Internet.",
              justify="left").pack(anchor="w", pady=(4, 12))
    ttk.Label(frm, text="Dossier d'installation :").pack(anchor="w")
    row = ttk.Frame(frm)
    row.pack(fill="x", pady=4)
    var_dir = tk.StringVar(value=_arg("/D=") or DEFAULT_DIR)
    ttk.Entry(row, textvariable=var_dir).pack(side="left", fill="x", expand=True)
    ttk.Button(row, text="Parcourir...",
               command=lambda: var_dir.set(os.path.normpath(filedialog.askdirectory(
                   initialdir=var_dir.get()) or var_dir.get()))).pack(side="left", padx=(6, 0))
    var_desk = tk.BooleanVar(value=True)
    var_run = tk.BooleanVar(value=True)
    ttk.Checkbutton(frm, text="Creer un raccourci sur le Bureau", variable=var_desk).pack(anchor="w", pady=(8, 0))
    ttk.Checkbutton(frm, text="Lancer Vektor a la fin de l'installation", variable=var_run).pack(anchor="w")
    bar = ttk.Progressbar(frm, maximum=100)
    bar.pack(fill="x", pady=(12, 4))
    status = ttk.Label(frm, text="")
    status.pack(anchor="w")
    btn = ttk.Button(frm, text="Installer")
    btn.pack(side="right", pady=8)
    state = {}

    def work(target, desk):
        try:
            state["exe"] = install(target, desk, lambda d, t: root.after(0, bar.configure, {"value": 100 * d / t}))
            root.after(0, finished)
        except Exception as exc:  # noqa: BLE001
            root.after(0, lambda: (messagebox.showerror(APP, f"Echec de l'installation :\n{exc}"),
                                   btn.configure(state="normal")))

    def finished():
        status.configure(text="Installation terminee.")
        if var_run.get():
            subprocess.Popen([state["exe"]], cwd=os.path.dirname(state["exe"]))
        messagebox.showinfo(APP, "Vektor est installe.")
        root.destroy()

    def start():
        target = os.path.normpath(var_dir.get())
        if os.path.exists(target) and os.listdir(target) and not os.path.exists(os.path.join(target, "Vektor.exe")):
            if not messagebox.askyesno(APP, "Ce dossier n'est pas vide et ne contient pas Vektor.\nInstaller quand meme ?"):
                return
        btn.configure(state="disabled")
        status.configure(text="Copie des fichiers...")
        threading.Thread(target=work, args=(target, var_desk.get()), daemon=True).start()

    btn.configure(command=start)
    root.mainloop()


if __name__ == "__main__":
    if any(a.upper() == "/S" for a in sys.argv[1:]):
        install(os.path.normpath(_arg("/D=") or DEFAULT_DIR), "/NODESKTOP" not in [a.upper() for a in sys.argv])
    else:
        gui()
