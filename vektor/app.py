"""Point d'entree : interface graphique ou commandes sans interface."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional


def _fix_streams() -> None:
    # executable « fenetre » (PyInstaller --noconsole) : stdout/stderr valent None
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _smoke_ui(png: str, image: Optional[str]) -> int:
    """Demarre la fenetre hors ecran, traite une image, capture la fenetre : verifie l'UI de bout en bout."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from .log import get_logger, setup_logging
    from .paths import resolve_paths
    from .presets import PresetStore
    from .settings import Settings
    from .ui.main_window import MainWindow

    paths = resolve_paths()
    setup_logging(paths.logs)
    from .plugins import load_builtin_plugins
    load_builtin_plugins()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow(paths, Settings(paths.config / "settings.json"), PresetStore(paths.presets))
    win.resize(1500, 900)
    win.show()
    if image is None:
        import tempfile

        from PIL import Image

        from .testing.refimages import logo_color
        image = str(Path(tempfile.mkdtemp(prefix="vektor_smoke_")) / "logo.png")
        Image.fromarray(logo_color().rgba).save(image)
    win.open_path(Path(image))
    win.params.mode_combo.setCurrentIndex(win.params.mode_combo.findData("logo"))
    win.run_vectorization()
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(100)

    def poll() -> None:
        if win._vec_thread is None:
            loop.quit()

    timer.timeout.connect(poll)
    timer.start()
    QTimer.singleShot(60000, loop.quit)
    loop.exec()
    win.canvas.fit()
    win.canvas.set_show_nodes(True)
    win.tabs.setCurrentIndex(4)
    app.processEvents()
    ok = win.session.document is not None and win.session.document.shape_count() > 0
    win.grab().save(png)
    get_logger().info("Smoke UI : %s", "OK" if ok else "ECHEC")
    win.session.dirty = False
    win.close()
    return 0 if ok else 1


def main(argv: Optional[list[str]] = None) -> int:
    _fix_streams()
    argv = list(sys.argv[1:] if argv is None else argv)
    from .cli import build_parser, run_cli

    args, _ = build_parser().parse_known_args(argv)
    if args.smoke_ui:
        return _smoke_ui(args.smoke_ui, args.files[0] if args.files else None)
    code = run_cli(argv)
    if code is not None:
        return code

    from PySide6.QtCore import QCoreApplication, Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from . import APP_NAME, __version__
    from .log import get_logger, setup_logging
    from .paths import bundle_dir, resolve_paths
    from .plugins import load_builtin_plugins, load_plugins
    from .presets import PresetStore
    from .settings import Settings
    from .ui.main_window import MainWindow

    paths = resolve_paths()
    setup_logging(paths.logs)
    log = get_logger()
    log.info("Demarrage de %s %s (%s)", APP_NAME, __version__, "portable" if paths.portable else "installe")
    load_builtin_plugins()
    load_plugins(paths.plugins)
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    icon = bundle_dir() / "assets" / "vektor.ico"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    win = MainWindow(paths, Settings(paths.config / "settings.json"), PresetStore(paths.presets))
    win.show()
    if args.files:
        win.open_path(Path(args.files[0]))
    rc = app.exec()
    log.info("Fermeture de l'application")
    return rc


if __name__ == "__main__":
    sys.exit(main())
