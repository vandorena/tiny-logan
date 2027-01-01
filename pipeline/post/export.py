"""Export a bare map page (e.g. dev/brown-border) as a standalone folder + zip: index.html and the tile pyramid.

    python -m pipeline.post.export dev/brown-border [--title Brown] [--icon path/to/icon.png] [--gtag G-XXXXXXXXXX]
                                                           # -> data/export/brown-border/ and brown-border.zip

No server needed: the tile source is written into the page (no request for the .dzi), so it opens straight from
disk (file://) as well as from any static host. The only outside dependency is OpenSeadragon from jsDelivr.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

PREVIEW = Path("data/preview")
EXPORT = Path("data/export")
GTAG = """<script async src="https://www.googletagmanager.com/gtag/js?id={id}"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){{dataLayer.push(arguments);}}
  gtag('js', new Date());
  gtag('config', '{id}');
</script>
"""


def main(page, title=None, icon=None, gtag=None):
    src = PREVIEW / page
    name = Path(page).name
    out = EXPORT / name
    dzi = (src / "sample.dzi").read_text()
    fmt = re.search(r'Format="(\w+)"', dzi)[1]
    overlap = int(re.search(r'Overlap="(\d+)"', dzi)[1])
    tile = int(re.search(r'TileSize="(\d+)"', dzi)[1])
    w, h = (int(v) for v in re.search(r'Width="(\d+)" Height="(\d+)"', dzi).groups())
    html = (src / "index.html").read_text()
    bg = re.search(r"background:(#[0-9a-fA-F]{6})", html)[1]
    title = title or re.search(r"<title>(.*?)</title>", html)[1]

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(src / "sample_files", out / "sample_files")
    link = ""
    if icon:
        icon = Path(icon)
        shutil.copy(icon, out / f"favicon{icon.suffix}")
        link = f'<link rel="icon" href="favicon{icon.suffix}">\n'
    if gtag:   # Google tag (gtag.js)
        link = GTAG.format(id=gtag) + link
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
{link}<style>
  html,body {{ margin:0; height:100%; background:{bg}; overflow:hidden; }}
  #v {{ position:absolute; inset:0; }}
</style></head><body>
<div id="v"></div>
<script src="https://cdn.jsdelivr.net/npm/openseadragon@5.0.1/build/openseadragon/openseadragon.min.js"></script>
<script>
  // the deep zoom description inline, so nothing is fetched but the tiles (works from file:// too)
  OpenSeadragon({{ id: 'v',
    tileSources: {{ Image: {{ xmlns: 'http://schemas.microsoft.com/deepzoom/2008', Url: 'sample_files/',
      Format: '{fmt}', Overlap: '{overlap}', TileSize: '{tile}', Size: {{ Width: '{w}', Height: '{h}' }} }} }},
    showNavigationControl: false, showNavigator: false, maxZoomPixelRatio: 4, visibilityRatio: 0.5, animationTime: 0.6,
    drawer: 'canvas', maxTilesPerFrame: 12, maxImageCacheCount: 1000 }});
</script></body></html>
""")
    z = shutil.make_archive(str(EXPORT / name), "zip", EXPORT, name)
    n = sum(1 for _ in (out / "sample_files").rglob(f"*.{fmt}"))
    print(f"-> {out}/index.html ({n} tiles, {w} x {h}); {z} ({Path(z).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("page", nargs="?", default="dev/brown-border")
    ap.add_argument("--title")
    ap.add_argument("--icon", help="favicon image (png, ico or svg), copied next to index.html")
    ap.add_argument("--gtag", help="Google tag measurement id (G-...)")
    a = ap.parse_args()
    main(a.page, a.title, a.icon, a.gtag)
