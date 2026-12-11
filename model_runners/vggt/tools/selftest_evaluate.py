"""Check evaluate.py WITHOUT the model: build a fake 'VGGT prediction' from the true cameras, in VGGT's style
(first camera = origin, arbitrary scale 0.37), with KNOWN errors added, and check evaluate.py reports those errors.

Usage:  python tools/selftest_evaluate.py data/synthetic/cams5
Known errors injected (cameras 1..N only; camera 0 is the anchor):
    position 3.0 cm, rotation 0.5 deg, focal +2 %
"""
import json, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene, evaluate



def rotvec_to_matrix(v):
    """Rodrigues' formula: rotation of |v| radians about the axis v."""
    a = np.linalg.norm(v); k = v / a
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(gt_dir):
    rng = np.random.default_rng(0)
    gt = json.load(open(os.path.join(gt_dir, "ground_truth.json")))["cameras"]
    names = sorted(gt)
    h, w, s_fake = 294, 518, 0.37                    # what VGGT's preprocessing gives for 1280 x 720 images
    R0, t0 = np.array(gt[names[0]]["R_world_to_cam"]), np.array(gt[names[0]]["t_world_to_cam"])
    ext, intr, depth, imgs = [], [], [], []
    for k, n in enumerate(names):
        R, t, K = np.array(gt[n]["R_world_to_cam"]), np.array(gt[n]["t_world_to_cam"]), np.array(gt[n]["K"])
        c = -R.T @ t
        if k > 0:                                    # inject the known errors
            dirn = rng.normal(size=3); c = c + 0.03 * dirn / np.linalg.norm(dirn)
            ax = rng.normal(size=3); R = rotvec_to_matrix(np.radians(0.5) * ax / np.linalg.norm(ax)) @ R
            t = -R @ c
        # true depth seen by the TRUE camera, at the model's pixel grid
        uu, vv = evaluate.pixel_grid(h, w, gt[n]["width"], gt[n]["height"])
        Rt, tt = np.array(gt[n]["R_world_to_cam"]), np.array(gt[n]["t_world_to_cam"])
        rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1).reshape(-1, 3) @ Rt
        z, col = scene.cast(-Rt.T @ tt, rays)
        # express in VGGT style: world = camera-0 frame, scaled by s_fake
        Rv = R @ R0.T; tv = s_fake * (t - Rv @ t0)
        ext.append(np.c_[Rv, tv]); Kf = K.copy(); Kf[0, 0] *= 1.02 if k else 1; Kf[1, 1] *= 1.02 if k else 1
        intr.append(Kf); depth.append(s_fake * z.reshape(h, w)); imgs.append(col.reshape(h, w, 3))
    out = os.path.join(ROOT, "outputs", "selftest_fake_prediction"); os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "prediction.npz"), names=np.array(names), extrinsic=np.array(ext), intrinsic=np.array(intr),
             depth=np.array(depth, np.float32), depth_conf=np.ones((len(names), h, w), np.float32),
             images=np.array(imgs, np.uint8))
    rep = evaluate.main(out, gt_dir)
    errs = [c["position_error_cm"] for n, c in rep["cameras"].items() if n != names[0]]
    rots = [c["rotation_error_deg"] for n, c in rep["cameras"].items() if n != names[0]]
    ok = all(abs(e - 3.0) < 0.3 for e in errs) and all(abs(r - 0.5) < 0.05 for r in rots) and \
        abs(rep["scale_vggt_units_to_metres"] - 1 / s_fake) < 1e-3
    print("\nSELF-TEST", "PASSED" if ok else "FAILED", f"(expected 3.0 cm / 0.5 deg, scale {1/s_fake:.4f})")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
