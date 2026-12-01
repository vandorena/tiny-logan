"""Fetch the OSM layers the pipeline needs, once, from the public Overpass API (free).

    uv run python -m pipeline.osm            -> data/osm/{aeroway,buildings_logan,water}.json

Only the canvas bounding box is sent. Raw Overpass JSON is cached; delete a file to refetch it.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

BBOX = (42.312, -71.105, 42.415, -70.904)  # S, W, N, E: canvas bounds plus a small margin
LOGAN = (42.352, -71.040, 42.382, -70.985)  # airport only (full-canvas buildings is too big for Overpass)
OUT = Path("data/osm")
URLS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]

QUERIES = {
    "aeroway": 'nwr["aeroway"~"^(apron|taxiway|taxilane|runway|jet_bridge|holding_position|stopway|aerodrome)$"]',
    "buildings_logan": ('nwr["building"]', LOGAN),
    "highways_logan": ('way["highway"]', LOGAN),
    "water": 'nwr["natural"~"^(water|coastline|bay|wetland)$"]; nwr["waterway"~"^(riverbank|river|canal|dock)$"]',
}


def fetch(name, body, bbox=BBOX):
    path = OUT / f"{name}.json"
    if path.exists():
        print(f"{name}: cached")
        return
    s, w, n, e = bbox
    parts = "".join(f"{q}({s},{w},{n},{e});" for q in body.split("; "))
    q = f"[out:json][timeout:180];({parts});out geom;"
    data = None
    for attempt in range(6):
        url = URLS[attempt % len(URLS)]
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                     headers={"User-Agent": "tiny-logan-map/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                data = r.read()
            break
        except Exception as e:  # 429/502/504 from busy public servers
            print(f"{name}: {url.split('/')[2]} failed ({e}); retrying")
            time.sleep(10 * (attempt + 1))
    if data is None:
        raise RuntimeError(f"{name}: all Overpass attempts failed")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    print(f"{name}: {len(json.loads(data)['elements'])} elements, {len(data) / 1e6:.1f} MB")
    time.sleep(5)  # be polite to the public server


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in QUERIES.items():
        fetch(name, *body) if isinstance(body, tuple) else fetch(name, body)


if __name__ == "__main__":
    main()
