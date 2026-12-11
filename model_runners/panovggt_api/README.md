# panovggt_api

A small, local, programmatic front-end for **PanoVGGT**: give it equirectangular images or a video,
get back depth maps, camera poses and a point cloud as plain numpy arrays (and optional files).
It lives next to the upstream `panovggt/` package and **does not modify any upstream file**.
See `docs/ARCHITECTURE.md` for how the repo and the model work.

## Install

```bash
# 1. PyTorch matching your CUDA (the repo pins 2.5.x)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
# 2. this wrapper + the model code, importable from anywhere (run in the repo root)
pip install -e .
pip install xformers            # optional: faster DINOv2 backbone
# 3. weights (not in the repo)
mkdir -p checkpoints && wget https://huggingface.co/YijingGuo/PanoVGGT/resolve/main/model.pt -O checkpoints/model.pt
```

Without `pip install -e .` it also works when Python runs from the repo root.
gradio, open3d, trimesh, hydra and the training dependencies are **not** needed.

## Quick start

```python
from panovggt_api import PanoVGGT

pano = PanoVGGT.load("checkpoints/model.pt")              # device="auto", bf16 on Ampere+ GPUs

res = pano.reconstruct("examples/yutomms_zeroshot")       # a folder of 2:1 panoramas
res = pano.reconstruct(["a.jpg", "b.jpg", "c.jpg"])       # paths, PIL images or HxWx3 arrays
res = pano.reconstruct("tour.mp4", fps=1, max_frames=12)  # a video

res.names          # ['IMG2148', ...]
res.depth          # (S, H, W)    float32, radial distance along each viewing ray
res.camera_poses   # (S, 4, 4)    float32, camera-to-world (frame 0 == identity)
res.images         # (S, H, W, 3) uint8 RGB actually fed to the network
xyz, rgb = res.point_cloud(voxel_size=0.02, edge_rtol=0.08)
res.save("out/")

for name, r in pano.reconstruct_many(["a.mp4", "b.mp4"], output_dir="out/", fps=1, max_frames=10):
    print(name, r.mean_radial_depth)
```

One-liner with a cached model: `from panovggt_api import reconstruct; res = reconstruct("clip.mp4", "checkpoints/model.pt")`.

CLI: `python -m panovggt_api --checkpoint checkpoints/model.pt --input examples/yutomms_zeroshot --output out/`
(`--input` repeatable; `--images a.jpg b.jpg` = one sequence; see `--help`).

## Reading the outputs

| field | meaning |
|---|---|
| `depth[i]` | **radial** depth: distance from the camera centre along each pixel's ray (not z-depth) |
| `camera_poses[i]` | camera-to-world 4x4, OpenCV axes (x right, y down, z forward) |
| `points_local()` / `points_world()` | `unit_ray * depth` and `pose @ local`, float32 |
| `global_points` | only with `PanoVGGT.load(..., global_points=True)`: the model's optional direct point head |
| `masks` | masks you passed (they filter outputs; the network never sees them) |
| `meta` | resolution, windows, stitch diagnostics, timestamps, timings |

Pixel -> ray: image centre looks along +z, right = +x, top = -y (`panovggt_api.equirect_rays(H, W)`).

* **Not metric.** Depth and translations share one arbitrary scale. `res.normalized()` sets mean depth to 1;
  `res.rescaled(k)` applies your own factor (e.g. from a known distance).
* **Unordered input.** The network has no frame-order signal, so its world frame is arbitrary. Results are
  re-expressed in the first frame's camera by default (`anchor="first"`); `anchor=None` keeps the raw frame.
* **2:1 equirectangular input expected.** Other aspects are stretched (as the reference scripts do) with a
  warning; `strict_aspect=True` raises instead. Fisheye / dual-fisheye / cubemaps are not supported.
* **Sky / far regions** have unreliable depth: use `max_depth=`, `edge_rtol=` or masks when exporting clouds.

## `reconstruct` options

| arg | default | |
|---|---|---|
| `masks` | `None` | folder (matched by stem, `_mask` suffix ok), list, `(S,H,W)` array, or ONE image/array for all frames; black = invalid |
| `fps`, `every_n`, `start`, `end` | `1.0`, -, `0`, - | video sampling; `every_n` also thins image lists |
| `max_frames` | `None` | uniformly thin to N frames (first and last kept) |
| `window_size`, `window_overlap` | `None`, `2` | overlapping windows, merged automatically (below) |
| `anchor` | `"first"` | `"first"` or `None` |
| `keep_images` | `True` | needed for coloured clouds |

`PanoVGGT.load(checkpoint, device="auto", dtype="auto", resolution=(518, 1036), config=None, global_points=False, trust_checkpoint=False, strict_load=False)`

`save()` writes `result.npz`, `poses.json`, `trajectory_tum.txt` (TUM, c2w), `depth_vis/<name>.png`, `pointcloud.ply`
(+ `pointcloud_global.ply`, `per_frame/*.ply`, `viewer.html` on request); it accepts the `point_cloud` filters
(`voxel_size`, `max_points`, `min_depth`, `max_depth`, `edge_rtol`). Reload with `ReconstructionResult.load_npz`.

## Visualising poses and parameters

```bash
python -m panovggt_api.viz out_smoke/yutomms_zeroshot      # any folder written by save(); opens your browser
python -m panovggt_api ... --html                          # or write viewer.html together with the results
```
```python
res.to_html("viewer.html")                                 # or res.save("out/", html=True)
```

`viewer.html` is one self-contained file (no internet, nothing to install). It shows:
* the point cloud with each camera as an axis triad (red = right, green = up, blue = forward) and the trajectory;
  drag to rotate, right-drag or shift-drag to pan, wheel to zoom, click a camera to select it;
* a top-down map with viewing directions;
* a sortable table: position, yaw / pitch / roll, step distance, depth median and range, valid pixels;
* for the selected camera: the full camera-to-world matrix, quaternion, and its RGB and depth thumbnails;
* run parameters (device, precision, timings, windows) and all frames.

Yaw > 0 turns toward +x (right), pitch > 0 looks up, roll is about the viewing axis (`R = Ry(yaw) Rx(pitch) Rz(roll)`).
Options: `--max-points` (default 250k), `--from-depth` (rebuild points from depth instead of `pointcloud.ply`),
`--no-open`.

## Long videos: windows

The network was trained on 2-12 frames per sequence. More frames in one pass is allowed (with a warning) but
outside that regime, and cost grows quadratically. `window_size=8..12` runs overlapping windows: each frame
carries its own depth and pose, so a shared frame fixes the similarity transform between two windows (scale from
the depth ratio, rotation and translation from the two poses). `res.meta["stitch"]` reports how well shared
frames agree; large `scale_spread` / `rot_spread_deg` means increase `window_overlap`. Drift can accumulate
over long chains (no loop closure).

## Hardware

* A GPU is strongly recommended: about 0.9 B parameters (about 3.6 GB fp32 weights), 2,743 tokens per frame at
  518x1036, and every second aggregator block attends across all frames.
* CPU (`device="cpu"`, fp32) is only realistic for 1-3 frames; the attention score matrix alone is roughly
  4 GB at 3 frames. These are estimates from the layer shapes, not measurements.
* CUDA out-of-memory errors are re-raised with advice: use fewer frames, `window_size`, or a smaller `resolution`.

## Differences from `inference.py` / `app.py`

* No network access while building the model (upstream tries to download DINOv2 weights every time).
* Checkpoints load with `weights_only=True` unless `trust_checkpoint=True`.
* World points are derived from depth and poses in float32, rather than from the network's bf16 einsum.
* No "millimetre" uint16 depth PNG (depth is not metric) and no COLMAP export (upstream writes a dummy pinhole camera).

## Tests

```bash
python -m unittest discover -s tests -v     # numpy, opencv, scipy; no torch or weights needed
```
A fake engine stands in for the network; everything else is real code, and the geometry and stitching are
checked against synthetic ground truth. **`engine.py` (the torch side) is not covered**, so run one smoke test on
your machine:

```bash
python -m panovggt_api --checkpoint checkpoints/model.pt --input examples/yutomms_zeroshot --output out_smoke -v
```
