"""Build the render manifest: camera basis + whole-pixel shot rectangles.

    uv run python -m pipeline.render.shots                 # full map grid
    uv run python -m pipeline.render.shots --headings 180,200,215,235 --m-per-px 2.0
        # one coarse preview shot per heading (cheap heading test)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.geo import AOI, Camera, canvas_bounds, lla_to_ecef

SHOT = 2048


def camera_spec(cam: Camera) -> dict:
    R = cam._R  # rows E, N, U in ECEF
    t = -R @ cam._o
    ecef_to_enu = np.eye(4)
    ecef_to_enu[:3, :3] = R
    ecef_to_enu[:3, 3] = t
    return dict(
        origin=list(cam.origin),
        heading_deg=cam.heading_deg,
        tilt_deg=cam.tilt_deg,
        m_per_px=cam.m_per_px,
        right=cam.right.tolist(),
        screen_up=cam.screen_up.tolist(),
        view_dir=cam.view_dir.tolist(),
        ecef_to_enu_rowmajor=ecef_to_enu.flatten().tolist(),
    )


def probes(cam: Camera) -> list[dict]:
    """Known lat/lon/h points with Python-predicted pixels; the page re-projects them to check registration."""
    pts = [(42.3656, -71.0096, 0.0), (42.3555, -71.0565, 50.0), (42.3800, -70.9900, -20.0), (42.3400, -71.0300, 200.0)]
    out = []
    for lat, lon, h in pts:
        x, y, _ = cam.lla_to_px(lat, lon, h)
        enu = cam.ecef_to_enu(lla_to_ecef(lat, lon, h))
        out.append(dict(enu=enu.tolist(), px=[float(x), float(y)]))
    return out


def grid_shots(cam: Camera) -> list[dict]:
    x0, y0, x1, y1 = canvas_bounds(cam, AOI)
    gx0, gy0 = (x0 // SHOT) * SHOT, (y0 // SHOT) * SHOT
    shots = []
    for py in range(gy0, y1, SHOT):
        for px in range(gx0, x1, SHOT):
            shots.append(dict(id=f"{px // SHOT:+04d}_{py // SHOT:+04d}", x=px, y=py, w=SHOT, h=SHOT))
    return shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headings", default=None, help="comma list -> one centred preview per heading")
    ap.add_argument("--m-per-px", type=float, default=0.23)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="only first N grid shots (smoke test)")
    ap.add_argument("--extend-rows", type=int, default=0,
                    help="append N rows below an EXISTING manifest (same columns, same camera); never rewrites existing shots")
    a = ap.parse_args()

    if a.headings:
        manifests = []
        for hd in [float(h) for h in a.headings.split(",")]:
            cam = Camera(heading_deg=hd, m_per_px=a.m_per_px)
            # centre the preview on the AOI centre at ground level
            cx, cy, _ = cam.lla_to_px((AOI["lat_min"] + AOI["lat_max"]) / 2, (AOI["lon_min"] + AOI["lon_max"]) / 2, -28.0)
            shot = dict(id=f"heading_{int(hd):03d}", x=int(cx) - SHOT // 2, y=int(cy) - SHOT // 2, w=SHOT, h=SHOT)
            manifests.append(dict(camera=camera_spec(cam), probes=probes(cam), shots=[shot]))
        out = Path(a.out or "data/render/headings/manifest.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(kind="multi", manifests=manifests), indent=1))
        print(f"wrote {out} ({len(manifests)} heading previews)")
        return

    cam = Camera(m_per_px=a.m_per_px)
    if a.extend_rows:
        out = Path(a.out or "data/render/main/manifest.json")
        doc = json.loads(out.read_text())
        m = doc["manifests"][0]
        if m["camera"] != camera_spec(cam):
            raise SystemExit("camera in existing manifest differs from geo.Camera(); refusing to extend")
        shots = m["shots"]
        ids = {s["id"] for s in shots}
        xs = sorted({s["x"] for s in shots})
        ybot = max(s["y"] for s in shots) + SHOT
        added = 0
        for r in range(a.extend_rows):
            py = ybot + r * SHOT
            for px in xs:
                sid = f"{px // SHOT:+04d}_{py // SHOT:+04d}"
                assert sid not in ids
                shots.append(dict(id=sid, x=px, y=py, w=SHOT, h=SHOT))
                added += 1
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(out)
        print(f"extended {out}: +{added} shots -> {len(shots)} total")
        return
    shots = grid_shots(cam)
    if a.limit:
        # take shots from the middle of the map, where Logan is
        mid = len(shots) // 2
        shots = shots[mid : mid + a.limit]
    out = Path(a.out or "data/render/main/manifest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(kind="single", manifests=[dict(camera=camera_spec(cam), probes=probes(cam), shots=shots)]), indent=1))
    print(f"wrote {out} ({len(shots)} shots of {SHOT}px)")


if __name__ == "__main__":
    main()
