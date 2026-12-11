"""Step 1 - render the synthetic test scene and save the true answer next to the images.

Usage:  python tools/make_scene.py            (writes data/synthetic/...)

Output, for each camera set (cams5, cams3, cams2):
    data/synthetic/<set>/images/camK.png       the pictures VGGT will see
    data/synthetic/<set>/ground_truth.json     true intrinsics + pose of every camera
    data/synthetic/ground_truth_scene.ply      the true room as a point cloud, with the 5 cameras drawn as axes
"""
import json, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene
from plyio import camera_axes, write_ply

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "synthetic")


def main():
    K = scene.intrinsics()
    renders, gt = {}, {}
    for name, c in scene.CAMERA_CENTRES.items():
        c = np.array(c, float)
        R = scene.look_at(c)                       # world -> camera
        img, _ = scene.render(c, R, K, scene.WIDTH, scene.HEIGHT)
        renders[name] = img
        gt[name] = {"width": scene.WIDTH, "height": scene.HEIGHT, "K": K.tolist(),
                    "R_world_to_cam": R.tolist(), "t_world_to_cam": (-R @ c).tolist(), "centre": c.tolist()}
        print(f"rendered {name}  centre={c.tolist()}")

    for subset, names in scene.SUBSETS.items():
        d = os.path.join(OUT, subset, "images"); os.makedirs(d, exist_ok=True)
        for old in os.listdir(d):
            os.remove(os.path.join(d, old))
        for n in names:
            Image.fromarray(renders[n]).save(os.path.join(d, n))
        with open(os.path.join(OUT, subset, "ground_truth.json"), "w") as f:
            json.dump({"convention": "OpenCV: x right, y down, z forward; x_cam = R_world_to_cam @ x_world + t",
                       "units": "metres", "cameras": {n: gt[n] for n in names}}, f, indent=1)
        print(f"{subset}: {names}")

    P, C = scene.sample_surface_points()
    for g in gt.values():
        p, c = camera_axes(np.array(g["centre"]), np.array(g["R_world_to_cam"]).T, 0.4)
        P, C = np.vstack([P, p]), np.vstack([C, c])
    write_ply(os.path.join(OUT, "ground_truth_scene.ply"), P, C)
    print("wrote", os.path.join(OUT, "ground_truth_scene.ply"), f"({len(P)} points)")


if __name__ == "__main__":
    main()
