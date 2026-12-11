"""Download VGGT-1B's weights (model.pt, ~5 GB) once into weights/. Resumes if interrupted, then verifies the file.

Usage:  python tools/download_weights.py
Licence: the VGGT-1B weights are for NON-COMMERCIAL use (see vendor/VGGT_LICENSE.txt). For commercial use Meta
provides facebook/VGGT-1B-Commercial on HuggingFace after an access request.
If this download is blocked on your network, download the file in a browser from URL below and put it at
weights/model.pt - then run check_install.
"""
import hashlib, os, sys, urllib.request

URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "weights", "model.pt")
EXPECTED_SIZE = 5_026_874_952   # bytes, measured on a full download (2026-11-15)
EXPECTED_SHA256 = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    if os.path.isfile(DEST) and (EXPECTED_SIZE is None or os.path.getsize(DEST) == EXPECTED_SIZE):
        print("weights/model.pt already present."); return
    part = DEST + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"} if have else {})
    print(f"downloading {URL}\n -> {DEST}" + (f" (resuming at {have / 1e9:.2f} GB)" if have else ""))
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:
            have = 0                                   # server ignored the resume request: start over
        total = have + int(r.headers.get("Content-Length", 0))
        with open(part, "ab" if have else "wb") as f:
            done = have
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk); done += len(chunk)
                print(f"\r  {done / 1e9:5.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    if EXPECTED_SIZE is not None and os.path.getsize(part) != EXPECTED_SIZE:
        sys.exit(f"size mismatch ({os.path.getsize(part):,} bytes, expected {EXPECTED_SIZE:,}). Run again to resume.")
    if EXPECTED_SHA256 is not None:
        print("verifying checksum ...")
        if sha256(part) != EXPECTED_SHA256:
            os.remove(part); sys.exit("checksum mismatch - the file was corrupted; it was deleted, run again.")
    os.replace(part, DEST)
    print("done:", DEST)


if __name__ == "__main__":
    main()
