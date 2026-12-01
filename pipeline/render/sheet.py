"""Contact sheet of heading previews: uv run --with pillow python -m pipeline.render.sheet <dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

d = Path(sys.argv[1])
ids = [s["id"] for m in json.loads((d / "manifest.json").read_text())["manifests"] for s in m["shots"]]
cols = 2
sheet = Image.new("RGB", (900 * cols, 900 * ((len(ids) + 1) // cols)))
for k, i in enumerate(ids):
    a = np.array(Image.open(d / "color" / f"{i}.png").convert("RGB"))
    blank = ((a[..., 0] == 255) & (a[..., 1] == 0) & (a[..., 2] == 255)).sum()
    print(f"{i}: blank px {blank}")
    im = Image.fromarray(a).resize((900, 900), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    dr.rectangle((6, 6, 120, 26), fill=(0, 0, 0))
    dr.text((12, 10), f"heading {int(i.split('_')[1])}°", fill=(255, 255, 0))
    sheet.paste(im, ((k % cols) * 900, (k // cols) * 900))
sheet.save(d / "sheet.jpg", quality=88)
print(d / "sheet.jpg")
