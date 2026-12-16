"""Command line front-end:  python -m panovggt_api --checkpoint checkpoints/model.pt --input DIR_OR_VIDEO --output out/"""
from __future__ import annotations

import argparse
import logging
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="panovggt_api", description="PanoVGGT reconstruction from panoramic images / videos")
    p.add_argument("--checkpoint", required=True, help="path to model.pt")
    p.add_argument("--input", action="append", default=[],
                   help="folder, video file or glob; repeat for several independent sequences")
    p.add_argument("--images", nargs="+", default=None, help="explicit list of image files forming ONE sequence")
    p.add_argument("--output", required=True, help="output directory (one sub-folder per sequence)")
    p.add_argument("--masks", default=None, help="mask folder (matched by stem) or ONE mask image for all frames")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--resolution", type=int, nargs=2, metavar=("H", "W"), default=[518, 1036])
    p.add_argument("--global-points", action="store_true", help="also run the optional global-points head")
    p.add_argument("--fps", type=float, default=1.0, help="video sampling rate (default 1)")
    p.add_argument("--every-n", type=int, default=None, help="frame step (videos) / keep every n-th image")
    p.add_argument("--start", type=float, default=0.0, help="video start (s)")
    p.add_argument("--end", type=float, default=None, help="video end (s)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--window-size", type=int, default=None, help="run in overlapping windows of this many frames")
    p.add_argument("--window-overlap", type=int, default=2)
    p.add_argument("--no-anchor", action="store_true", help="keep the network's raw world frame")
    p.add_argument("--normalize", action="store_true", help="rescale so mean radial depth = 1")
    p.add_argument("--strict-aspect", action="store_true")
    p.add_argument("--voxel-size", type=float, default=None, help="voxel-average the exported cloud (model units)")
    p.add_argument("--max-points", type=int, default=None)
    p.add_argument("--edge-rtol", type=float, default=None, help="drop flying pixels (try 0.05-0.1)")
    p.add_argument("--max-depth", type=float, default=None)
    p.add_argument("--no-ply", action="store_true")
    p.add_argument("--per-frame-ply", action="store_true")
    p.add_argument("--html", action="store_true", help="also write viewer.html (interactive poses + point cloud)")
    p.add_argument("--trust-checkpoint", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    sources = list(args.input)
    if args.images:
        sources.append(list(args.images))
    if not sources:
        print("error: give at least one --input or --images", file=sys.stderr)
        return 2

    from .pipeline import PanoVGGT

    pano = PanoVGGT.load(args.checkpoint, device=args.device, dtype=args.dtype, resolution=tuple(args.resolution),
                         global_points=args.global_points, trust_checkpoint=args.trust_checkpoint)
    cloud = {k: v for k, v in dict(voxel_size=args.voxel_size, max_points=args.max_points,
                                   edge_rtol=args.edge_rtol, max_depth=args.max_depth).items() if v is not None}
    for name, res in pano.reconstruct_many(
        sources, output_dir=None, fps=args.fps, every_n=args.every_n, start=args.start, end=args.end,
        max_frames=args.max_frames, window_size=args.window_size, window_overlap=args.window_overlap,
        anchor=None if args.no_anchor else "first", strict_aspect=args.strict_aspect, masks=args.masks,
    ):
        if args.normalize:
            res = res.normalized()
        out = os.path.join(args.output, name)
        written = res.save(out, ply=not args.no_ply, per_frame_ply=args.per_frame_ply, html=args.html, **cloud)
        t = res.meta["timing_s"]
        print(f"[{name}] {len(res)} frame(s) -> {out}  (inference {t['inference']}s, total {t['total']}s)")
        for k, v in written.items():
            print(f"    {k}: {v}")
    return 0
