"""Utilitaires partages par l'installeur et le desinstalleur (Windows, sans droits administrateur)."""
import os
import subprocess
import sys
import winreg

APP = "Vektor"
VERSION = "1.0.0"
PUBLISHER = "Vektor"
UNINST_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Vektor"
NOWIN = 0x08000000  # CREATE_NO_WINDOW


def start_menu_dir():
    return os.path.join(os.environ["APPDATA"], r"Microsoft\Windows\Start Menu\Programs", APP)


def desktop_link():
    return os.path.join(os.path.join(os.environ["USERPROFILE"], "Desktop"), APP + ".lnk")


def make_shortcut(link, target, workdir, icon):
    """Cree un raccourci .lnk via WScript.Shell (PowerShell)."""
    os.makedirs(os.path.dirname(link), exist_ok=True)
    esc = lambda s: s.replace("'", "''")
    ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{esc(link)}');"
          f"$s.TargetPath='{esc(target)}';$s.WorkingDirectory='{esc(workdir)}';"
          f"$s.IconLocation='{esc(icon)},0';$s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                   creationflags=NOWIN, check=False)


def resource(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)
