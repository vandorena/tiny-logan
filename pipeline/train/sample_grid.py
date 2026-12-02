"""Side-by-side rows for ai-toolkit samples: render | teacher | step 0 | step N.

  PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
    python -m pipeline.train.sample_grid <samples_dir> <step>

Sample index i matches SAMPLES in prep_lora.py. Writes <samples_dir>/grid_<step>_<i>.jpg.
"""
import glob
import sys

from PIL import Image

from pipeline.train.prep_lora import SAMPLES

S = 512


def main(d, step):
    for i, n in enumerate(SAMPLES):
        paths = [f"data/lora/holdout/control/{n}.png", f"data/lora/holdout/target/{n}.png",
                 glob.glob(f"{d}/*__000000000_{i}.jpg")[0], glob.glob(f"{d}/*__{step:09d}_{i}.jpg")[0]]
        g = Image.new("RGB", (S * len(paths), S))
        for j, p in enumerate(paths):
            g.paste(Image.open(p).convert("RGB").resize((S, S)), (j * S, 0))
        g.save(f"{d}/grid_{step}_{i}.jpg", quality=90)
        print(f"{d}/grid_{step}_{i}.jpg")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
