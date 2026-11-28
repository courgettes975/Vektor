"""Genere assets/vektor.ico : un « V » vectoriel avec ses noeuds de Bezier."""
from pathlib import Path

from PIL import Image, ImageDraw

SS = 4
SIZE = 256
img = Image.new("RGBA", (SIZE * SS, SIZE * SS), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
S = SS
d.rounded_rectangle([8 * S, 8 * S, 248 * S, 248 * S], radius=48 * S, fill=(30, 60, 114, 255))
# V epais
poly = [(58, 62), (100, 62), (128, 150), (156, 62), (198, 62), (146, 196), (110, 196)]
d.polygon([(x * S, y * S) for x, y in poly], fill=(255, 255, 255, 255))
# noeuds
for x, y in [(58, 62), (198, 62), (128, 196)]:
    d.rectangle([(x - 9) * S, (y - 9) * S, (x + 9) * S, (y + 9) * S], fill=(255, 140, 0, 255), outline=(30, 60, 114, 255), width=3 * S)
small = img.resize((SIZE, SIZE), Image.LANCZOS)
out = Path(__file__).resolve().parent.parent / "assets"
out.mkdir(exist_ok=True)
small.save(out / "vektor.ico", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
small.save(out / "vektor.png")
print("ok")
