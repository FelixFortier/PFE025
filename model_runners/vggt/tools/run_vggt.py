"""Step 3 - run VGGT on a folder of images.

Usage:  python tools/run_vggt.py <images_folder> <output_folder> [--device auto|cuda|cpu] [--keep 50]

The images are processed in alphabetical order; the FIRST image's camera becomes the origin of VGGT's world.
Output folder:
    prediction.npz   everything (cameras, depth maps, confidences, VGGT's own point map) - read by evaluate.py
    cameras.json     each camera: centre, rotation, focal length (in YOUR image's pixels), field of view
    pointcloud.ply   3D points (the most confident --keep %) + each camera drawn as axes
                     red = camera right, green = camera up, blue = viewing direction
    run_info.json    device, timings, memory
Units: VGGT units (arbitrary scale - NOT metres).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vggt_loader
from plyio import camera_axes, write_ply

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images"); ap.add_argument("output")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--keep", type=float, default=50, help="percent of points kept in the PLY, by confidence")
    a = ap.parse_args()

    paths = sorted(os.path.join(a.images, f) for f in os.listdir(a.images) if f.lower().endswith(EXTS))
    if not paths:
        sys.exit(f"no images found in {a.images}")
    names = [os.path.basename(p) for p in paths]
    print(f"{len(paths)} images (first = reference camera): {names}")
    os.makedirs(a.output, exist_ok=True)

    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    device = vggt_loader.pick_device(a.device)
    dtype = vggt_loader.autocast_dtype(device)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)}, autocast {dtype})" if device == "cuda"
                                  else "  (no GPU: this works but takes minutes)"))
    t0 = time.time()
    model = vggt_loader.load_model(device)
    t_load = time.time() - t0
    print(f"model loaded in {t_load:.0f} s")

    imgs, sizes = vggt_loader.load_images(paths)
    S, _, h, w = imgs.shape
    x = torch.from_numpy(imgs).to(device)
    t0 = time.time()
    try:
        with torch.no_grad():
            if dtype is not None:
                with torch.autocast("cuda", dtype=dtype):
                    pred = model(x)
            else:
                pred = model(x)
            extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], (h, w))
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"The GPU ran out of memory with {S} images. Close other GPU programs (games, browsers with "
                 "video, other AI tools) or use fewer images; '--device cpu' always works but is slow.")
    t_inf = time.time() - t0
    print(f"inference: {t_inf:.1f} s")

    g = lambda k: pred[k][0].float().cpu().numpy()
    extr, intr_model = extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
    depth, depth_conf = g("depth")[..., 0], g("depth_conf")
    # focal lengths back in YOUR image's pixels (the model saw a w x h resized copy)
    intr_orig = intr_model.copy()
    for i, (W, H) in enumerate(sizes):
        intr_orig[i, 0] *= W / w; intr_orig[i, 1] *= H / h
    np.savez_compressed(os.path.join(a.output, "prediction.npz"), names=np.array(names), extrinsic=extr,
                        intrinsic=intr_orig, intrinsic_model_pixels=intr_model, model_hw=np.array([h, w]),
                        original_wh=np.array(sizes), depth=depth.astype(np.float32),
                        depth_conf=depth_conf.astype(np.float32),
                        world_points=g("world_points").astype(np.float32),
                        world_points_conf=g("world_points_conf").astype(np.float32),
                        images=np.round(imgs.transpose(0, 2, 3, 1) * 255).astype(np.uint8))

    cams, centres = {}, []
    for i, n in enumerate(names):
        R, t = extr[i, :, :3], extr[i, :, 3]
        c = -R.T @ t; centres.append(c)
        W, H = sizes[i]; fx, fy = intr_orig[i, 0, 0], intr_orig[i, 1, 1]
        cams[n] = {"centre": c.round(5).tolist(), "R_world_to_cam": R.round(6).tolist(), "t_world_to_cam": t.round(5).tolist(),
                   "image_size_wh": [W, H], "fx_px": round(float(fx), 2), "fy_px": round(float(fy), 2),
                   "cx_px": W / 2, "cy_px": H / 2, "focal_normalised_by_width": round(float(fx / W), 4),
                   "horizontal_fov_deg": round(float(np.degrees(2 * np.arctan(W / 2 / fx))), 2)}
    with open(os.path.join(a.output, "cameras.json"), "w") as f:
        json.dump({"convention": "OpenCV: x right, y down, z forward; x_cam = R_world_to_cam @ x_world + t. "
                                 "World = first image's camera. Units: VGGT units (arbitrary scale).",
                   "cameras": cams}, f, indent=1)

    # point cloud: predicted depth unprojected with the predicted cameras (VGGT's recommended route)
    pts, cols, conf = [], [], []
    for i in range(S):
        K = intr_model[i]; R, t = extr[i, :, :3], extr[i, :, 3]
        uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        d = depth[i]
        xc = np.stack([(uu - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d], -1).reshape(-1, 3)
        pts.append((xc - t) @ R); cols.append(imgs[i].transpose(1, 2, 0).reshape(-1, 3) * 255); conf.append(depth_conf[i].ravel())
    pts, cols, conf = np.vstack(pts), np.vstack(cols), np.concatenate(conf)
    keep = conf >= np.percentile(conf, 100 - a.keep)
    centres = np.array(centres)
    span = np.linalg.norm(centres[:, None] - centres[None], axis=-1).max() if S > 1 else 0
    L = 0.15 * span if span > 0 else 0.1 * float(np.median(depth))
    P, C = [pts[keep]], [cols[keep]]
    for i in range(S):
        p, c = camera_axes(centres[i], extr[i, :, :3].T, L); P.append(p); C.append(c)
    write_ply(os.path.join(a.output, "pointcloud.ply"), np.vstack(P), np.vstack(C))

    info = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "torch": torch.__version__, "images": names, "model_input_hw": [h, w],
            "seconds_load": round(t_load, 1), "seconds_inference": round(t_inf, 1),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None}
    with open(os.path.join(a.output, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"focal (true lens unknown to VGGT): " + ", ".join(f"{n} {cams[n]['fx_px']:.0f}px/{cams[n]['horizontal_fov_deg']:.0f}deg" for n in names))
    print(f"wrote {a.output}: prediction.npz, cameras.json, pointcloud.ply ({int(keep.sum())} points), run_info.json")


if __name__ == "__main__":
    main()
