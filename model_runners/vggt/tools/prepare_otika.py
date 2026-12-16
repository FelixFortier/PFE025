"""Prepare the Otika photos for VGGT: remove the burned-in timestamp.

Usage:  python tools/prepare_otika.py <folder with your original Otika images>
Writes: data/otika/images/

VGGT has no mask input, and a black box would look like a real dark object to it. So instead we CROP 60 px off the
top AND the bottom (1280x720 -> 1280x600): the timestamp (bottom-left) disappears and the image centre - which VGGT
assumes is where the lens axis hits the image - stays where it was.
"""
import os, sys
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CROP = 60


def main(src):
    out = os.path.join(ROOT, "data", "otika", "images"); os.makedirs(out, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not f.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        im = Image.open(os.path.join(src, f)).convert("RGB")
        W, H = im.size
        im.crop((0, CROP, W, H - CROP)).save(os.path.join(out, os.path.splitext(f)[0] + ".png"))
        print(f"{f}: {W}x{H} -> {W}x{H - 2 * CROP}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
