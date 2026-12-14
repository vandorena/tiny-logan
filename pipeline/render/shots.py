"""Build the render manifest: camera basis + whole-pixel shot rectangles.

    uv run python -m pipeline.render.shots                 # full map grid
    uv run python -m pipeline.render.shots --headings 180,200,215,235 --m-per-px 2.0
        # one coarse preview shot per heading (cheap heading test)
    uv run python -m pipeline.render.shots --origin 41.8262,-71.4030,20 --cols 4 --rows 4 \
        --out data/render/providence/manifest.json
        # another place (add --heading 0 to look north): same angle and scale, a cols x rows grid centred on the origin (Brown's Main Green)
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
    la, lo, h = cam.origin
    pts = [(la, lo, h), (la - 0.0101, lo - 0.0469, h + 50), (la + 0.0144, lo + 0.0196, h - 20), (la - 0.0256, lo - 0.0204, h + 200)]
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
    ap.add_argument("--extend-rows", type=int, default=0, help="shorthand for --grow 0,0,0,N")
    ap.add_argument("--grow", default=None,
                    help="LEFT,RIGHT,TOP,BOTTOM shots to add around an EXISTING manifest (same camera, same grid); "
                         "never rewrites or moves existing shots")
    ap.add_argument("--origin", default=None, help="LAT,LON,H: camera origin for another place (needs --out)")
    ap.add_argument("--heading", type=float, default=270.0, help="with --origin: compass direction the camera looks")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4)
    a = ap.parse_args()

    if a.origin:
        cam = Camera(origin=tuple(float(v) for v in a.origin.split(",")), heading_deg=a.heading, m_per_px=a.m_per_px)
        shots = [dict(id=f"{c:+04d}_{r:+04d}", x=c * SHOT, y=r * SHOT, w=SHOT, h=SHOT)
                 for r in range(-a.rows // 2, a.rows - a.rows // 2) for c in range(-a.cols // 2, a.cols - a.cols // 2)]
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(kind="single", manifests=[dict(camera=camera_spec(cam), probes=probes(cam), shots=shots)]), indent=1))
        print(f"wrote {out} ({len(shots)} shots, {a.cols} x {a.rows}, centred on {cam.origin})")
        return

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
    if a.extend_rows and not a.grow:
        a.grow = f"0,0,0,{a.extend_rows}"
    if a.grow:
        gl, gr, gt, gb = (int(v) for v in a.grow.split(","))
        out = Path(a.out or "data/render/main/manifest.json")
        doc = json.loads(out.read_text())
        m = doc["manifests"][0]
        if m["camera"] != camera_spec(cam):
            raise SystemExit("camera in existing manifest differs from geo.Camera(); refusing to extend")
        shots = m["shots"]
        ids = {s["id"] for s in shots}
        xs = sorted({s["x"] for s in shots}); ys = sorted({s["y"] for s in shots})
        new_xs = range(xs[0] - gl * SHOT, xs[-1] + SHOT + gr * SHOT, SHOT)
        new_ys = range(ys[0] - gt * SHOT, ys[-1] + SHOT + gb * SHOT, SHOT)
        added = 0
        for py in new_ys:
            for px in new_xs:
                sid = f"{px // SHOT:+04d}_{py // SHOT:+04d}"
                if sid in ids:
                    continue
                shots.append(dict(id=sid, x=px, y=py, w=SHOT, h=SHOT))
                ids.add(sid); added += 1
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(out)
        print(f"extended {out}: +{added} shots -> {len(shots)} total ({len(new_xs)} cols x {len(new_ys)} rows)")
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
