"""Geometry check of LoRA samples against the render: global shift, per-tile shift, structural edge keep.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
      python -m pipeline.train.align_check [samples_dir]

Same measures as the teacher check (pipeline/teacher/fullset.py): phase correlation on Sobel images, and
the share of the render's long edges found within 3 px in the output. Per-tile shifts (4x4 tiles of
256 px) catch local warps that a global shift would average away. The teacher row is the reference.
"""

import glob
import sys

import cv2
import numpy as np

from pipeline.teacher import bakeoff as B
from pipeline.teacher.fullset import struct_edges
from pipeline.train.lora_viewer import NAME
from pipeline.train.prep_lora import SAMPLES

T = 256


def gray(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)


def shift(a, b):
    (dx, dy), r = cv2.phaseCorrelate(np.float32(cv2.Sobel(a, cv2.CV_32F, 1, 1)), np.float32(cv2.Sobel(b, cv2.CV_32F, 1, 1)))
    return dx, dy, r


def measure(a, b):
    dx, dy, _ = shift(a, b)
    sa, sb = struct_edges(a), struct_edges(b)
    keep = float((sa & (cv2.dilate(sb.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)).sum() / max(sa.sum(), 1))
    tiles = []
    for y in range(0, a.shape[0], T):
        for x in range(0, a.shape[1], T):
            ta, tb = a[y:y + T, x:x + T], b[y:y + T, x:x + T]
            if B.edges(ta).sum() < 300:  # flat tile (water): no shift signal
                continue
            tx, ty, r = shift(ta, tb)
            if r > 0.05:
                tiles.append(np.hypot(tx, ty))
    t = np.array(tiles) if tiles else np.array([np.nan])
    return dict(dx=dx, dy=dy, keep=keep, tmed=np.nanmedian(t), tmax=np.nanmax(t), n=len(tiles), edges=int(sa.sum()))


def main(d):
    print(f"{'frame':28s} {'vs render':10s} {'dx':>6s} {'dy':>6s} {'edge keep':>9s} {'tile med':>8s} {'tile max':>8s} tiles")
    for i, n in enumerate(SAMPLES):
        a = gray(f"data/lora/holdout/control/{n}.png")
        rows = [("teacher", f"data/lora/holdout/target/{n}.png")]
        found = [(int(m.group(1)), p) for p in glob.glob(f"{d}/*__*_{i}.jpg") if (m := NAME.search(p))]
        rows += [(f"step {s}", p) for s, p in sorted(found)]
        for label, p in rows:
            m = measure(a, gray(p))
            print(f"{n:28s} {label:10s} {m['dx']:6.2f} {m['dy']:6.2f} {m['keep']:9.3f} {m['tmed']:8.2f} {m['tmax']:8.2f} {m['n']}"
                  + ("   (flat: few edges)" if m["edges"] < 2000 else ""))
        print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/oscar/v1_samples")
