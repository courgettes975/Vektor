"""Plugins : moteurs de vectorisation et outils (menu « Plugins »).

Un plugin est un fichier ``plugins/*.py`` exposant ``register(api)`` :

    from vektor.plugins import Tool
    def run(session, ctx):                      # session : vektor.session.Session ; ctx : ToolContext
        text = ctx.ask_text("Titre", "Texte :")
        ...                                     # session.edit("Mon outil", lambda doc: ...)
        return "message affiche a l'utilisateur"
    def register(api):
        api.register_tool(Tool("mon_outil", "Mon outil...", "Description", run))
        # api.register_engine(MonMoteur())      # moteur de vectorisation (voir vektor.vectorize.VectorizerEngine)

Plugins integres (vektor/plugins_builtin) : texte -> vecteur, OCR, reconnaissance de symboles, masque IA (ONNX).

SECURITE : un plugin est du code Python execute avec les droits de l'utilisateur. N'installez que des plugins de
confiance (Vektor n'en telecharge jamais).
"""
from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .log import get_logger
from .vectorize import VectorizerEngine, register_engine

LOG = get_logger()
BUILTIN_PLUGINS = ("text_vector", "ocr", "symbols", "ai_mask")


class ToolCancelled(Exception):
    """L'utilisateur a annule une boite de dialogue demandee par un outil."""


@dataclass
class ToolContext:
    """Interactions autorisees pour un outil ; l'interface graphique fournit de vraies boites de dialogue."""
    ask_text: Callable[..., Optional[str]] = field(default=lambda title, label, default="": default)
    ask_file: Callable[..., Optional[str]] = field(default=lambda title, flt="": None)
    ask_dir: Callable[..., Optional[str]] = field(default=lambda title: None)
    info: Callable[[str], None] = field(default=lambda msg: None)


@dataclass
class Tool:
    name: str
    label: str
    description: str
    run: Callable[..., str]


_TOOLS: dict[str, Tool] = {}


def list_tools() -> list[Tool]:
    return list(_TOOLS.values())


class PluginApi:
    api_version = 2

    def register_engine(self, engine: VectorizerEngine) -> None:
        register_engine(engine)

    def register_tool(self, tool: Tool) -> None:
        _TOOLS[tool.name] = tool


def load_builtin_plugins() -> list[str]:
    loaded = []
    for name in BUILTIN_PLUGINS:
        try:
            mod = importlib.import_module(f"vektor.plugins_builtin.{name}")
            mod.register(PluginApi())
            loaded.append(name)
        except Exception as exc:  # un plugin integre defectueux ne doit pas empecher le demarrage
            LOG.error("Plugin integre %s indisponible : %s", name, exc)
    return loaded


def load_plugins(directory: Path) -> list[str]:
    loaded: list[str] = []
    if not directory.is_dir():
        return loaded
    for f in sorted(directory.glob("*.py")):
        if f.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"vektor_plugin_{f.stem}", f)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            reg = getattr(mod, "register", None)
            if callable(reg):
                reg(PluginApi())
                loaded.append(f.stem)
                LOG.info("Plugin charge : %s", f.stem)
        except Exception as exc:
            LOG.error("Plugin %s ignore (erreur : %s)", f.name, exc)
    return loaded
