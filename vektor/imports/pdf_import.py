"""Import PDF (premiere page) -> Document : lit les operateurs de trace vectoriels (m l c v y h re, f/S/B..., cm, q/Q, rg/g/k).

Non pris en charge (signale dans ``meta['import_warnings']``) : images, texte, ombrages (degrades), masques de
decoupe, XObjects de formulaire. Unite du document : point PDF converti en mm (1 pt = 0.3528 mm).
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Union

from pypdf import PdfReader
from pypdf.generic import ContentStream

from ..model.document import Document, Layer, PathShape, Style, SubPath
from .svg_import import IDENT, Affine, apply, mul

PT_MM = 25.4 / 72.0


def _hex(r: float, g: float, b: float) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(v * 255))) for v in (r, g, b))


def _cmyk(c: float, m: float, y: float, k: float) -> str:
    return _hex((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))


def import_pdf(src: Union[str, Path, bytes], page_index: int = 0) -> Document:
    reader = PdfReader(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src))
    if page_index >= len(reader.pages):
        raise ValueError("Page inexistante.")
    page = reader.pages[page_index]
    box = page.mediabox
    W, H = float(box.width), float(box.height)
    x0, y0 = float(box.left), float(box.bottom)
    warnings: set[str] = set()
    contents = page.get_contents()
    shapes: list[PathShape] = []
    if contents is None:
        return Document(W, H, [], "mm", PT_MM, True)
    ops = ContentStream(contents, reader).operations
    base: Affine = (1, 0, 0, -1, -x0, H + y0)          # PDF (Y vers le haut) -> document (Y vers le bas)
    ctm = base
    stack: list[tuple] = []
    fill, stroke, lw = "#000000", "#000000", 1.0
    cur: list[list[tuple]] = []
    pos = (0.0, 0.0)
    start = (0.0, 0.0)

    def paint(do_fill: bool, do_stroke: bool, evenodd: bool, close: bool = False) -> None:
        nonlocal cur
        if close and cur and cur[-1] and cur[-1][-1][0] != "Z":
            cur[-1].append(("Z",))
        sps = [SubPath.from_commands(c) for c in cur if len(c) >= 2]
        sps = [s for s in sps if len(s.nodes) >= 2]
        if sps and (do_fill or do_stroke):
            scale = (abs(ctm[0] * ctm[3] - ctm[1] * ctm[2])) ** 0.5
            shapes.append(PathShape(subpaths=tuple(sps), style=Style(fill if do_fill else None, stroke if do_stroke else None,
                                                                    max(lw * scale, 0.05), "evenodd" if evenodd else "nonzero")))
        cur = []

    def P(x, y):
        return apply(ctm, float(x), float(y))

    for operands, op in ops:
        o = op.decode() if isinstance(op, bytes) else str(op)
        # Operateurs de contenu marque (MP, DP, BMC, BDC, EMC : ex. /TouchUp_TextEdit) et
        # autres operateurs a operandes non numeriques : ignores, sans conversion.
        if o in ("MP", "DP", "BMC", "BDC", "EMC", "ri", "d", "gs", "Do", "sh", "BI", "ID", "EI", "Tf", "Tj", "TJ",
                 "cs", "CS", "scn", "SCN", "sc", "SC"):
            a = operands
        else:
            try:
                a = [float(v) for v in operands]
            except (TypeError, ValueError):
                continue   # operande inattendu : on saute l'operateur plutot que d'echouer
        if o == "q":
            stack.append((ctm, fill, stroke, lw))
        elif o == "Q":
            if stack:
                ctm, fill, stroke, lw = stack.pop()
        elif o == "cm":
            ctm = mul(ctm, (a[0], a[1], a[2], a[3], a[4], a[5]))
        elif o == "m":
            cur.append([("M", P(a[0], a[1]))])
            pos = start = (a[0], a[1])
        elif o == "l":
            if cur:
                cur[-1].append(("L", P(a[0], a[1])))
            pos = (a[0], a[1])
        elif o == "c":
            if cur:
                cur[-1].append(("C", P(a[0], a[1]), P(a[2], a[3]), P(a[4], a[5])))
            pos = (a[4], a[5])
        elif o == "v":
            if cur:
                cur[-1].append(("C", P(*pos), P(a[0], a[1]), P(a[2], a[3])))
            pos = (a[2], a[3])
        elif o == "y":
            if cur:
                cur[-1].append(("C", P(a[0], a[1]), P(a[2], a[3]), P(a[2], a[3])))
            pos = (a[2], a[3])
        elif o == "h":
            if cur and cur[-1] and cur[-1][-1][0] != "Z":
                cur[-1].append(("Z",))
            pos = start
        elif o == "re":
            x, y, w, h = a[:4]
            cur.append([("M", P(x, y)), ("L", P(x + w, y)), ("L", P(x + w, y + h)), ("L", P(x, y + h)), ("Z",)])
            pos = start = (x, y)
        elif o in ("f", "F"):
            paint(True, False, False)
        elif o == "f*":
            paint(True, False, True)
        elif o == "S":
            paint(False, True, False)
        elif o == "s":
            paint(False, True, False, close=True)
        elif o == "B":
            paint(True, True, False)
        elif o == "B*":
            paint(True, True, True)
        elif o == "b":
            paint(True, True, False, close=True)
        elif o == "b*":
            paint(True, True, True, close=True)
        elif o == "n":
            cur = []
        elif o == "w":
            lw = a[0]
        elif o == "rg":
            fill = _hex(*a[:3])
        elif o == "RG":
            stroke = _hex(*a[:3])
        elif o == "g":
            fill = _hex(a[0], a[0], a[0])
        elif o == "G":
            stroke = _hex(a[0], a[0], a[0])
        elif o == "k":
            fill = _cmyk(*a[:4])
        elif o == "K":
            stroke = _cmyk(*a[:4])
        elif o in ("sh",):
            warnings.add("degrade (sh) ignore")
        elif o == "Do":
            warnings.add("XObject (image/formulaire) ignore")
        elif o in ("BT", "Tj", "TJ"):
            warnings.add("texte ignore")
        elif o == "BI":
            warnings.add("image en ligne ignoree")
    doc = Document(W, H, [Layer("PDF", list(shapes))] if shapes else [], "mm", PT_MM, True)
    doc.meta.update({"mode": "import", "engine": "pdf", "import_warnings": sorted(warnings), "points_before": doc.stats().nodes})
    return doc
