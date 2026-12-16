"""Step 2 - grade a VGGT result (outputs/<run>/prediction.npz) against the synthetic scene's ground truth.

Usage:  python tools/evaluate.py outputs/<run>  data/synthetic/<set>

Why an alignment is needed: VGGT answers in ITS OWN frame - the first image's camera is the origin and the scale is
arbitrary. We bring that answer into the true (metric) frame in two moves:
  1. scale  = median( true depth / predicted depth ) over all pixels of all images
  2. pose   = put VGGT's first camera exactly on the true first camera
This works with any number of cameras (a best-fit through camera centres would need >= 3).
Scores that need no alignment at all are reported too: relative rotation and translation direction between each
pair of cameras, and the focal length.

Writes outputs/<run>/evaluation.json and outputs/<run>/aligned_to_truth.ply (open it together with
data/synthetic/ground_truth_scene.ply in CloudCompare: if VGGT is right, the two overlap).
Only needs numpy + Pillow (no torch).
"""
import itertools, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene
from plyio import camera_axes, write_ply


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def angle_between_deg(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def pixel_grid(h, w, orig_w, orig_h):
    """Centres of the model's h x w pixels, expressed in ORIGINAL image pixel coordinates."""
    u = (np.arange(w) + 0.5) * orig_w / w
    v = (np.arange(h) + 0.5) * orig_h / h
    return np.meshgrid(u, v)


def unproject(depth, K, R, t, uu, vv):
    """Pixels with z-depth -> world points.  x_cam = R x_world + t   =>   x_world = R^T (x_cam - t)."""
    x_cam = np.stack([(uu - K[0, 2]) / K[0, 0] * depth, (vv - K[1, 2]) / K[1, 1] * depth, depth], -1).reshape(-1, 3)
    return (x_cam - t) @ R


def main(run_dir, gt_dir):
    p = np.load(os.path.join(run_dir, "prediction.npz"))
    gt = json.load(open(os.path.join(gt_dir, "ground_truth.json")))["cameras"]
    names = [str(n) for n in p["names"]]
    missing = [n for n in names if n not in gt]
    if missing:
        sys.exit(f"these images have no ground truth in {gt_dir}: {missing}")
    S, h, w = p["depth"].shape
    Rp, tp = p["extrinsic"][:, :, :3].astype(float), p["extrinsic"][:, :, 3].astype(float)   # predicted, world->cam
    Kp = p["intrinsic"].astype(float)                                                         # in ORIGINAL pixels
    Rg = np.array([gt[n]["R_world_to_cam"] for n in names]); tg = np.array([gt[n]["t_world_to_cam"] for n in names])
    Kg = np.array([gt[n]["K"] for n in names]); W, H = gt[names[0]]["width"], gt[names[0]]["height"]
    uu, vv = pixel_grid(h, w, W, H)

    # ---- 1. scale from depth (true z-depth rendered at the model's pixel centres with the TRUE camera)
    true_depth = []
    for i in range(S):
        rays_cam = np.stack([(uu - Kg[i, 0, 2]) / Kg[i, 0, 0], (vv - Kg[i, 1, 2]) / Kg[i, 1, 1], np.ones_like(uu)], -1)
        centre = -Rg[i].T @ tg[i]
        z, _ = scene.cast(centre, rays_cam.reshape(-1, 3) @ Rg[i])
        true_depth.append(z.reshape(h, w))
    true_depth = np.array(true_depth)
    pred_depth = p["depth"].astype(float)
    ok = (pred_depth > 0) & np.isfinite(pred_depth)
    scale = float(np.median(true_depth[ok] / pred_depth[ok]))
    depth_rel_err = np.abs(scale * pred_depth[ok] - true_depth[ok]) / true_depth[ok]

    # ---- 2. VGGT frame -> true frame:  X_true = Rg0^T ( scale * (Rp0 X + tp0) - tg0 )
    def to_true(X):
        return ((scale * (X @ Rp[0].T + tp[0])) - tg[0]) @ Rg[0]

    centres_pred = np.array([to_true(-Rp[i].T @ tp[i]) for i in range(S)])
    centres_true = np.array([-Rg[i].T @ tg[i] for i in range(S)])
    R_pred_in_true = [Rp[i] @ Rp[0].T @ Rg[0] for i in range(S)]          # world->cam, expressed in the true world

    report = {"run": os.path.basename(os.path.normpath(run_dir)), "images": names,
              "scale_vggt_units_to_metres": round(scale, 4),
              "depth_error_after_scale_median_pct": round(100 * float(np.median(depth_rel_err)), 2),
              "cameras": {}, "pairs": {}}
    for i, n in enumerate(names):
        report["cameras"][n] = {
            "position_error_cm": round(100 * float(np.linalg.norm(centres_pred[i] - centres_true[i])), 1),
            "rotation_error_deg": round(rot_angle_deg(R_pred_in_true[i] @ Rg[i].T), 2),
            "focal_px_pred_fx_fy": [round(float(Kp[i, 0, 0]), 1), round(float(Kp[i, 1, 1]), 1)],
            "focal_px_true": float(Kg[i, 0, 0]),
        }
    # alignment-free pair scores (standard in the literature: RRA / RTA)
    for i, j in itertools.combinations(range(S), 2):
        Rrel_p, Rrel_g = Rp[j] @ Rp[i].T, Rg[j] @ Rg[i].T
        trel_p, trel_g = tp[j] - Rrel_p @ tp[i], tg[j] - Rrel_g @ tg[i]
        report["pairs"][f"{names[i]}-{names[j]}"] = {
            "relative_rotation_error_deg": round(rot_angle_deg(Rrel_p @ Rrel_g.T), 2),
            "translation_direction_error_deg": round(angle_between_deg(trel_p, trel_g), 2)}

    # ---- 3. 3D points: predicted depth unprojected with predicted cameras (VGGT's recommended way), then aligned
    conf = p["depth_conf"].astype(float)
    pts, cols, cf = [], [], []
    for i in range(S):
        pts.append(to_true(unproject(pred_depth[i], Kp[i], Rp[i], tp[i], uu, vv)))
        cols.append(p["images"][i].reshape(-1, 3)); cf.append(conf[i].ravel())
    pts, cols, cf = np.vstack(pts), np.vstack(cols), np.concatenate(cf)
    d = scene.distance_to_surfaces(pts)
    keep = cf >= np.median(cf)
    report["points_distance_to_true_surfaces_cm"] = {
        "all_points": {"median": round(100 * float(np.median(d)), 1), "p90": round(100 * float(np.percentile(d, 90)), 1)},
        "most_confident_half": {"median": round(100 * float(np.median(d[keep])), 1),
                                "p90": round(100 * float(np.percentile(d[keep], 90)), 1)}}

    # ---- outputs
    with open(os.path.join(run_dir, "evaluation.json"), "w") as f:
        json.dump(report, f, indent=1)
    P, C = [pts[keep]], [cols[keep]]
    for i in range(S):                         # predicted cameras: coloured axes; true cameras: white axes
        a, c = camera_axes(centres_pred[i], R_pred_in_true[i].T, 0.4); P.append(a); C.append(c)
        a, _ = camera_axes(centres_true[i], Rg[i].T, 0.4); P.append(a); C.append(np.full((len(a), 3), 255))
    write_ply(os.path.join(run_dir, "aligned_to_truth.ply"), np.vstack(P), np.vstack(C))

    print(f"\n=== {report['run']}  ({S} images, room 8 x 3 x 6 m) ===")
    print(f"scale: 1 VGGT unit = {scale:.3f} m   | depth error after scaling: median {report['depth_error_after_scale_median_pct']} %")
    print(f"{'camera':10s} {'position err':>13s} {'rotation err':>13s} {'focal fx/fy (true 640)':>24s}")
    for n, c in report["cameras"].items():
        print(f"{n:10s} {c['position_error_cm']:>10.1f} cm {c['rotation_error_deg']:>10.2f} deg "
              f"{c['focal_px_pred_fx_fy'][0]:>12.1f} / {c['focal_px_pred_fx_fy'][1]:.1f}")
    for k, v in report["pairs"].items():
        print(f"pair {k:20s} relative rotation err {v['relative_rotation_error_deg']:6.2f} deg | "
              f"translation direction err {v['translation_direction_error_deg']:6.2f} deg")
    pd = report["points_distance_to_true_surfaces_cm"]
    print(f"3D points -> true surfaces: median {pd['all_points']['median']} cm, 90% within {pd['all_points']['p90']} cm "
          f"(most confident half: {pd['most_confident_half']['median']} / {pd['most_confident_half']['p90']} cm)")
    print(f"(camera 0 is the anchor, so its errors are 0 by construction)\nwrote {run_dir}/evaluation.json, aligned_to_truth.ply")
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
