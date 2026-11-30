"""Un PDF contenant du contenu marque (ex. /TouchUp_TextEdit MP) doit s'ouvrir."""
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject

from vektor.imports.pdf_import import import_pdf


def _pdf(content: bytes) -> bytes:
    import io
    w = PdfWriter()
    page = w.add_blank_page(200, 200)
    s = DecodedStreamObject()
    s.set_data(content)
    page[NameObject("/Contents")] = w._add_object(s)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def test_marked_content_operators_are_ignored():
    data = _pdf(b"/TouchUp_TextEdit MP\n/Span BMC\n10 10 100 100 re f\nEMC\n[3 2] 0 d\n/Perceptual ri\n")
    doc = import_pdf(data)
    assert doc.stats().paths >= 1
