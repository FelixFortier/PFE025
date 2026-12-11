"""Interactive, self-contained HTML viewer for a reconstruction (no internet, no extra packages).

    python -m panovggt_api.viz out_smoke/yutomms_zeroshot          # folder written by result.save()
    python -m panovggt_api.viz out_smoke/yutomms_zeroshot/result.npz
    res.to_html("viewer.html")                                     # from Python

The page shows the point cloud with every camera drawn as an axis triad (red = right, green = up,
blue = forward), the trajectory, a top-down map, a table of per-camera parameters, a detail panel
with the full camera-to-world matrix, and RGB / depth thumbnails.
"""
from __future__ import annotations

import argparse
import base64
import datetime as _dt
import json
import logging
import math
import os
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .frames import read_image_rgb, resize_rgb
from .geometry import mat_to_quat_xyzw
from .result import ReconstructionResult, depth_to_color

logger = logging.getLogger("panovggt_api")

THUMB = (192, 384)   # (h, w) of the thumbnails embedded in the page


# --------------------------------------------------------------------------- #
#  small helpers
# --------------------------------------------------------------------------- #
def yaw_pitch_roll_deg(c2w: np.ndarray) -> Tuple[float, float, float]:
    """Heading angles of a camera-to-world pose (OpenCV axes, up = -y), in degrees.

    ``R = Ry(yaw) @ Rx(pitch) @ Rz(roll)``:
    yaw > 0 turns toward +x (right), pitch > 0 looks up, roll rotates about the viewing axis.
    """
    R = np.asarray(c2w, dtype=np.float64)[:3, :3]
    yaw = math.atan2(R[0, 2], R[2, 2])
    pitch = math.asin(float(np.clip(-R[1, 2], -1.0, 1.0)))
    roll = math.atan2(R[1, 0], R[1, 1])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def read_ply(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read the binary PLY written by :func:`panovggt_api.write_ply` (xyz float + rgb uchar)."""
    with open(path, "rb") as f:
        raw = f.read()
    head, sep, body = raw.partition(b"end_header\n")
    if not sep:
        raise ValueError(f"Not a PLY file: {path}")
    lines = head.decode("ascii", "replace").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"Only binary little-endian PLY is supported: {path}")
    n = next(int(l.split()[-1]) for l in lines if l.startswith("element vertex"))
    props = [l.split() for l in lines if l.startswith("property")]
    types = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1"}
    dtype = []
    for p in props:
        if p[1] not in types:
            raise ValueError(f"Unsupported PLY property type '{p[1]}' in {path}")
        dtype.append((p[2], types[p[1]]))
    rec = np.frombuffer(body, dtype=np.dtype(dtype), count=n)
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], -1).astype(np.float32)
    names = rec.dtype.names
    if all(c in names for c in ("red", "green", "blue")):
        rgb = np.stack([rec["red"], rec["green"], rec["blue"]], -1).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 160, np.uint8)
    return xyz, rgb


def _jpeg_data_url(rgb: np.ndarray, quality: int = 82) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _images_from_sources(sources: List[str]) -> Optional[List[Optional[np.ndarray]]]:
    """Re-read the original frames (image paths or ``video#frame=k``) for colouring / thumbnails."""
    out: List[Optional[np.ndarray]] = []
    caps: Dict[str, cv2.VideoCapture] = {}
    found = False
    try:
        for s in sources:
            img = None
            try:
                if "#frame=" in s:
                    vp, k = s.rsplit("#frame=", 1)
                    if os.path.isfile(vp):
                        cap = caps.get(vp) or caps.setdefault(vp, cv2.VideoCapture(vp))
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
                        ok, bgr = cap.read()
                        if ok:
                            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                elif os.path.isfile(s):
                    img = read_image_rgb(s)
            except Exception as exc:  # noqa: BLE001
                logger.info("Could not re-read %s: %s", s, exc)
            found |= img is not None
            out.append(img)
    finally:
        for c in caps.values():
            c.release()
    return out if found else None


def _auto_glyph(centers: np.ndarray, extent: float) -> float:
    if len(centers) > 1:
        d = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        nn = d.min(axis=1)
        nn = nn[np.isfinite(nn) & (nn > 0)]
        if len(nn):
            return float(min(0.45 * np.median(nn), 0.08 * extent)) or 0.05 * extent
    return 0.05 * extent


# --------------------------------------------------------------------------- #
#  data assembly
# --------------------------------------------------------------------------- #
def build_viewer_data(
    result: ReconstructionResult,
    points: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    max_points: int = 250_000,
    edge_rtol: Optional[float] = 0.08,
    title: Optional[str] = None,
    reread_sources: bool = True,
) -> dict:
    n = len(result)
    images = result.images
    point_source = "images"
    reread = None
    if images is None and reread_sources:
        reread = _images_from_sources(result.meta.get("sources") or [])
    if points is None:
        # colour points: model input frames > re-read originals > depth colour map
        if images is None:
            h, w = result.resolution
            imgs = []
            for i in range(n):
                src = reread[i] if reread else None
                imgs.append(resize_rgb(src, h, w) if src is not None else result.depth_color(i))
            point_source = "original images" if reread else "depth colour map"
            tmp = ReconstructionResult(result.names, result.depth, result.camera_poses, np.stack(imgs),
                                       result.masks, result.global_points, result.meta)
        else:
            tmp = result
        xyz, rgb = tmp.point_cloud(edge_rtol=edge_rtol, max_points=max_points)
    else:
        xyz, rgb = points
        point_source = "pointcloud.ply"
        if len(xyz) > max_points:
            sel = np.sort(np.random.default_rng(0).choice(len(xyz), max_points, replace=False))
            xyz, rgb = xyz[sel], rgb[sel]

    centers = result.camera_centers.astype(np.float64)
    if len(xyz):
        c0 = np.median(xyz, axis=0)
        extent = float(np.percentile(np.linalg.norm(xyz - c0, axis=1), 95)) * 2
    else:
        extent = float(np.ptp(centers, axis=0).max()) if n > 1 else 1.0
    extent = extent if extent > 0 else 1.0

    valid = result.valid_depth()
    quats = mat_to_quat_xyzw(result.camera_poses[:, :3, :3])
    ts = result.meta.get("timestamps")
    th, tw = THUMB
    cams, path_len = [], 0.0
    for i in range(n):
        P = result.camera_poses[i].astype(np.float64)
        step = float(np.linalg.norm(centers[i] - centers[i - 1])) if i else 0.0
        path_len += step
        d = result.depth[i][valid[i]]
        stats = (dict(median=float(np.median(d)), p2=float(np.percentile(d, 2)), p98=float(np.percentile(d, 98)),
                      valid=float(valid[i].mean()) * 100) if d.size else dict(median=None, p2=None, p98=None, valid=0.0))
        rgb_src = images[i] if images is not None else (reread[i] if reread else None)
        yaw, pitch, roll = yaw_pitch_roll_deg(P)
        cams.append(dict(
            i=i, name=result.names[i], t=None if ts is None else float(ts[i]),
            c2w=[float(v) for v in P.reshape(-1)], pos=[float(v) for v in centers[i]],
            quat=[float(v) for v in quats[i]], ypr=[yaw, pitch, roll],
            step=step, path=path_len, depth=stats,
            rgb=None if rgb_src is None else _jpeg_data_url(resize_rgb(rgb_src, th, tw)),
            dimg=_jpeg_data_url(resize_rgb(result.depth_color(i), th, tw)),
        ))

    meta = result.meta or {}
    eng = meta.get("engine") or {}
    run = {
        "Frames": n,
        "Network resolution": "x".join(str(v) for v in (meta.get("resolution") or result.resolution)),
        "Device": eng.get("device"),
        "Precision": eng.get("autocast_dtype"),
        "Checkpoint": os.path.basename(str(eng["checkpoint"])) if eng.get("checkpoint") else None,
        "Global-points head": eng.get("global_points"),
        "Anchor": meta.get("anchor"),
        "Windows": len(meta.get("windows") or []) or None,
        "Scale applied": meta.get("applied_scale"),
        "Inference time (s)": (meta.get("timing_s") or {}).get("inference"),
        "Total time (s)": (meta.get("timing_s") or {}).get("total"),
        "Mean radial depth": round(result.mean_radial_depth, 4) if np.isfinite(result.mean_radial_depth) else None,
        "Camera path length": round(path_len, 4),
        "Points shown": int(len(xyz)),
        "Point colours": point_source,
    }
    run = {k: v for k, v in run.items() if v is not None}
    return dict(
        title=title or "PanoVGGT reconstruction",
        generated=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        units="arbitrary (not metric)",
        run=run, stitch=meta.get("stitch") or [],
        points=dict(n=int(len(xyz)),
                    xyz=base64.b64encode(np.ascontiguousarray(xyz, dtype="<f4").tobytes()).decode("ascii"),
                    rgb=base64.b64encode(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()).decode("ascii")),
        cams=cams, glyph=_auto_glyph(centers, extent), extent=extent,
    )


def write_viewer(data: dict, path: str) -> str:
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    title = (data["title"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    html = _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", payload)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def export_html(result: ReconstructionResult, path: str, **kwargs) -> str:
    """Write an interactive viewer for ``result`` to ``path`` (see :func:`build_viewer_data` for options)."""
    return write_viewer(build_viewer_data(result, **kwargs), path)


def export_folder(target: str, out: Optional[str] = None, max_points: int = 250_000,
                  edge_rtol: Optional[float] = 0.08, use_ply: bool = True) -> str:
    """Build ``viewer.html`` for a folder written by ``result.save()`` (or a ``result.npz`` path)."""
    p = Path(target)
    npz = p if p.suffix == ".npz" else p / "result.npz"
    if not npz.is_file():
        raise FileNotFoundError(f"No result.npz found at {npz}")
    res = ReconstructionResult.load_npz(str(npz))
    ply = npz.parent / "pointcloud.ply"
    pts = read_ply(str(ply)) if (use_ply and res.images is None and ply.is_file()) else None
    if pts is not None and len(pts[0]) == 0:
        pts = None
    out = out or str(npz.parent / "viewer.html")
    title = npz.parent.name if p.suffix != ".npz" or npz.name == "result.npz" else npz.stem
    return export_html(res, out, points=pts, max_points=max_points, edge_rtol=edge_rtol, title=title)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m panovggt_api.viz",
                                 description="Build an interactive HTML viewer for PanoVGGT results")
    ap.add_argument("target", nargs="+", help="output folder(s) written by result.save(), or result.npz file(s)")
    ap.add_argument("--out", default=None, help="output .html (only with a single target); default <folder>/viewer.html")
    ap.add_argument("--max-points", type=int, default=250_000)
    ap.add_argument("--edge-rtol", type=float, default=0.08, help="drop flying pixels when rebuilding points")
    ap.add_argument("--from-depth", action="store_true",
                    help="rebuild points from depth instead of reusing pointcloud.ply")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args(argv)
    if a.out and len(a.target) > 1:
        ap.error("--out only works with a single target")
    for t in a.target:
        path = export_folder(t, a.out, a.max_points, a.edge_rtol, use_ply=not a.from_depth)
        print(f"viewer: {path}")
        if not a.no_open:
            webbrowser.open(Path(path).resolve().as_uri())
    return 0


# --------------------------------------------------------------------------- #
#  page template (vanilla JS, software point renderer, no external resources)
# --------------------------------------------------------------------------- #
_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ · PanoVGGT viewer</title>
<style>
:root{--bg:#f6f5f2;--panel:#fff;--ink:#1d1d1b;--muted:#6b6a65;--line:#e3e1db;--accent:#2563eb;--sel:#f59e0b;
--canvas:#ebe9e3;--rx:#dc2626;--gy:#16a34a;--bz:#2563eb;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--panel:#1d1d1b;--ink:#ecebe7;--muted:#9c9a93;--line:#2e2d2a;
--accent:#60a5fa;--canvas:#0d0d0c;--rx:#f87171;--gy:#4ade80;--bz:#60a5fa}}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:18px 20px 6px;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:baseline}
h1{font-size:20px;margin:0;font-weight:650;letter-spacing:-.01em}
.sub{color:var(--muted);font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:6px;padding:0 20px 12px}
.chip{background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:12px;color:var(--muted)}
.chip b{color:var(--ink);font-weight:600}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:14px;padding:0 20px 20px}
@media (max-width:980px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.card h2{font-size:13px;font-weight:600;margin:0;padding:10px 14px;border-bottom:1px solid var(--line);
display:flex;justify-content:space-between;align-items:center;gap:8px}
.card h2 span{color:var(--muted);font-weight:400}
#view{position:relative;height:min(68vh,640px);min-height:340px;background:var(--canvas);touch-action:none}
#view canvas{position:absolute;inset:0;width:100%;height:100%;cursor:grab}
#view canvas.drag{cursor:grabbing}
.hint{position:absolute;left:10px;bottom:8px;font-size:11px;color:var(--muted);pointer-events:none;
background:color-mix(in srgb,var(--canvas) 80%,transparent);padding:2px 6px;border-radius:6px}
.legend{position:absolute;right:10px;top:8px;font-size:11px;display:flex;gap:10px;pointer-events:none;
background:color-mix(in srgb,var(--canvas) 80%,transparent);padding:3px 8px;border-radius:6px}
.legend i{display:inline-block;width:10px;height:3px;margin-right:4px;vertical-align:middle}
.toolbar{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;padding:8px 14px;border-top:1px solid var(--line);font-size:12px}
.toolbar label{display:flex;gap:5px;align-items:center;color:var(--muted)}
.toolbar input[type=range]{width:90px}
button{font:inherit;font-size:12px;border:1px solid var(--line);background:var(--bg);color:var(--ink);
border-radius:7px;padding:3px 9px;cursor:pointer}button:hover{border-color:var(--accent)}
.side{display:flex;flex-direction:column;gap:14px;min-width:0}
#detail .body{padding:12px 14px;display:flex;flex-direction:column;gap:10px}
.thumbs2{display:grid;grid-template-columns:1fr 1fr;gap:6px}.thumbs2 img{width:100%;border-radius:6px;display:block}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;font-size:12px}.kv dt{color:var(--muted)}
.kv dd{margin:0;font-family:var(--mono);text-align:right;overflow-wrap:anywhere}
table.mat{border-collapse:collapse;font-family:var(--mono);font-size:11.5px;width:100%}
table.mat td{padding:2px 4px;text-align:right;border:1px solid var(--line)}
table.mat td.t{background:color-mix(in srgb,var(--accent) 10%,transparent)}
.cap{font-size:11px;color:var(--muted)}
#map{width:100%;height:260px;display:block;cursor:pointer}
.below{grid-column:1/-1;display:flex;flex-direction:column;gap:14px;min-width:0}
main>*,.twocol>*{min-width:0}
@media (max-width:600px){header,.chips{padding-left:16px;padding-right:16px}main{padding:0 16px 16px}.card h2{flex-wrap:wrap}}
.scroll{overflow-x:auto}
table.cams{border-collapse:collapse;width:100%;font-size:12.5px;white-space:nowrap}
table.cams th{font-weight:600;text-align:right;color:var(--muted);padding:7px 10px;border-bottom:1px solid var(--line);
position:sticky;top:0;background:var(--panel);cursor:pointer;user-select:none}
table.cams th:nth-child(2){text-align:left}
table.cams td{padding:5px 10px;text-align:right;font-variant-numeric:tabular-nums;border-bottom:1px solid var(--line)}
table.cams td:nth-child(2){text-align:left;font-weight:500}
table.cams tr{cursor:pointer}table.cams tr:hover td{background:color-mix(in srgb,var(--accent) 6%,transparent)}
table.cams tr.on td{background:color-mix(in srgb,var(--sel) 18%,transparent)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px;padding:12px 14px}
.tile{border:1px solid var(--line);border-radius:9px;overflow:hidden;cursor:pointer;background:var(--bg)}
.tile.on{outline:2px solid var(--sel);outline-offset:-1px}
.tile img{width:100%;display:block}.tile .n{padding:4px 8px;font-size:12px;display:flex;justify-content:space-between}
.tile .n span{color:var(--muted)}
dl.run{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;margin:0;padding:12px 14px;font-size:12.5px}
dl.run dt{color:var(--muted)}dl.run dd{margin:0;text-align:right;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.note{padding:0 14px 12px;font-size:12px;color:var(--muted)}
.twocol{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:14px}
@media (max-width:980px){.twocol{grid-template-columns:1fr}}
</style></head><body>
<header><h1 id="title"></h1><div class="sub" id="sub"></div></header>
<div class="chips" id="chips"></div>
<main>
 <section class="card">
  <h2>3D scene <span>drag = rotate · right-drag / shift-drag = pan · wheel = zoom · click a camera</span></h2>
  <div id="view"><canvas id="cv"></canvas>
   <div class="legend"><span><i style="background:var(--rx)"></i>right</span><span><i style="background:var(--gy)"></i>up</span>
   <span><i style="background:var(--bz)"></i>forward</span></div>
   <div class="hint" id="hint"></div></div>
  <div class="toolbar">
   <button id="reset">Reset view</button><button id="top">Top view</button><button id="fit">Focus selected</button>
   <label>Point size <input type="range" id="psize" min="1" max="4" step="1" value="1"></label>
   <label>Camera size <input type="range" id="gsize" min="-2" max="2" step="0.1" value="0"></label>
   <label><input type="checkbox" id="showPts" checked>points</label>
   <label><input type="checkbox" id="showCams" checked>cameras</label>
   <label><input type="checkbox" id="showPath" checked>path</label>
   <label><input type="checkbox" id="showLbl" checked>labels</label>
  </div>
 </section>
 <aside class="side">
  <section class="card" id="detail"><h2 id="dtitle">Camera</h2><div class="body" id="dbody"></div></section>
 </aside>
 <div class="below">
  <div class="twocol">
   <section class="card"><h2>Top-down map <span>x → right, z ↑ (seen from above) · arrows = viewing direction</span></h2>
    <canvas id="map"></canvas></section>
   <section class="card"><h2>Run parameters</h2><dl class="run" id="run"></dl>
    <div class="note" id="units"></div></section>
  </div>
  <section class="card"><h2>Camera parameters <span>camera-to-world, OpenCV axes (x right, y down, z forward) · click a header to sort</span></h2>
   <div class="scroll"><table class="cams" id="tbl"></table></div></section>
  <section class="card"><h2>Frames <span>input RGB and predicted radial depth (near = cool, far = warm)</span></h2>
   <div class="grid" id="tiles"></div></section>
 </div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("data").textContent);
const $=id=>document.getElementById(id);
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt=(v,d=3)=>v==null||!isFinite(v)?"–":Number(v).toFixed(d);
function b64(s){const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u.buffer}

// ---------- data: world (OpenCV, y down) -> display (rotate 180deg about x: up = +Y, no mirroring) ----------
const N=D.points.n, P=N?new Float32Array(b64(D.points.xyz)):new Float32Array(0), RGB=N?new Uint8Array(b64(D.points.rgb)):new Uint8Array(0);
const X=new Float32Array(N),Y=new Float32Array(N),Z=new Float32Array(N),COL=new Uint32Array(N);
for(let i=0;i<N;i++){X[i]=P[3*i];Y[i]=-P[3*i+1];Z[i]=-P[3*i+2];
 COL[i]=(255<<24)|(RGB[3*i+2]<<16)|(RGB[3*i+1]<<8)|RGB[3*i]}
const cams=D.cams, NC=cams.length;
const toD=v=>[v[0],-v[1],-v[2]];
for(const c of cams){const m=c.c2w; c.C=toD([m[3],m[7],m[11]]);
 c.ax=[toD([m[0],m[4],m[8]]), toD([-m[1],-m[5],-m[9]]), toD([m[2],m[6],m[10]])];}   // right, up, forward
let sel=0;

// ---------- header ----------
$("title").textContent=D.title; $("sub").textContent="generated "+D.generated;
const chips=[["frames",NC],["points",N.toLocaleString()],["resolution",D.run["Network resolution"]],["device",D.run["Device"]],
 ["path length",D.run["Camera path length"]]];
$("chips").innerHTML=chips.filter(c=>c[1]!=null).map(c=>`<span class="chip">${c[0]} <b>${c[1]}</b></span>`).join("");
$("run").innerHTML=Object.entries(D.run).map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join("")+
 (D.stitch.length?`<dt>Window alignment</dt><dd>${D.stitch.map(s=>"±"+s.rot_spread_deg.toFixed(2)+"°").join(", ")}</dd>`:"");
$("units").textContent="Units are "+D.units+": depth and positions share one arbitrary scale. Camera 0 is the origin when the result is anchored.";

// ---------- 3D renderer ----------
const cv=$("cv"), ctx=cv.getContext("2d"), view=$("view");
let W=0,H=0,dpr=1,img=null,buf32=null,zb=null,dirty=true;
const st={yaw:0,pitch:0,dist:1,tx:0,ty:0,tz:0};
function centroid(){let s=[0,0,0];for(const c of cams){s[0]+=c.C[0];s[1]+=c.C[1];s[2]+=c.C[2]}
 return NC?s.map(v=>v/NC):[0,0,0]}
function reset(top){const c=centroid();st.tx=c[0];st.ty=c[1];st.tz=c[2];st.dist=Math.max(D.extent*1.1,1e-3);
 st.yaw=top?0:0.6;st.pitch=top?1.553:0.55;dirty=true}
function resize(){dpr=Math.min(window.devicePixelRatio||1,2);W=Math.max(1,Math.round(view.clientWidth*dpr));
 H=Math.max(1,Math.round(view.clientHeight*dpr));cv.width=W;cv.height=H;img=ctx.createImageData(W,H);
 buf32=new Uint32Array(img.data.buffer);zb=new Float32Array(W*H);dirty=true}
function basis(){const cp=Math.cos(st.pitch),sp=Math.sin(st.pitch),cy=Math.cos(st.yaw),sy=Math.sin(st.yaw);
 const e=[st.tx+st.dist*cp*sy,st.ty+st.dist*sp,st.tz+st.dist*cp*cy];
 const f=[-cp*sy,-sp,-cp*cy];let r=[f[2],0,-f[0]];const rn=Math.hypot(r[0],r[2])||1;r=[r[0]/rn,0,r[2]/rn];
 r=[-r[0],0,-r[2]];const u=[r[1]*f[2]-r[2]*f[1],r[2]*f[0]-r[0]*f[2],r[0]*f[1]-r[1]*f[0]];
 return {e,f,r,u,foc:0.5*H/Math.tan(0.5*50*Math.PI/180)}}
function proj(B,p){const dx=p[0]-B.e[0],dy=p[1]-B.e[1],dz=p[2]-B.e[2];
 const zc=dx*B.f[0]+dy*B.f[1]+dz*B.f[2];if(zc<=1e-6)return null;
 return [W/2+B.foc*(dx*B.r[0]+dy*B.r[1]+dz*B.r[2])/zc, H/2-B.foc*(dx*B.u[0]+dy*B.u[1]+dz*B.u[2])/zc, zc]}
function hexToABGR(h){const c=document.createElement("canvas").getContext("2d");c.fillStyle=h;const s=c.fillStyle;
 let r=0,g=0,b=0;if(s[0]==="#"){r=parseInt(s.slice(1,3),16);g=parseInt(s.slice(3,5),16);b=parseInt(s.slice(5,7),16)}
 return (255<<24)|(b<<16)|(g<<8)|r}
let BG=hexToABGR(css("--canvas"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",()=>{BG=hexToABGR(css("--canvas"));dirty=true;drawMap()});
let screenCams=[];
function render(){
 if(!dirty)return;dirty=false;const B=basis();buf32.fill(BG);zb.fill(Infinity);
 if($("showPts").checked&&N){const ps=+$("psize").value*(dpr>1?2:1),h0=Math.floor(ps/2);
  const ex=B.e[0],ey=B.e[1],ez=B.e[2],fx=B.f[0],fy=B.f[1],fz=B.f[2],rx=B.r[0],ry=B.r[1],rz=B.r[2],ux=B.u[0],uy=B.u[1],uz=B.u[2],foc=B.foc,cx=W/2,cy=H/2;
  for(let i=0;i<N;i++){const dx=X[i]-ex,dy=Y[i]-ey,dz=Z[i]-ez,zc=dx*fx+dy*fy+dz*fz;if(zc<=1e-6)continue;
   const sx=(cx+foc*(dx*rx+dy*ry+dz*rz)/zc)|0,sy=(cy-foc*(dx*ux+dy*uy+dz*uz)/zc)|0;
   if(ps===1){if(sx<0||sy<0||sx>=W||sy>=H)continue;const k=sy*W+sx;if(zc<zb[k]){zb[k]=zc;buf32[k]=COL[i]}}
   else{for(let oy=-h0;oy<ps-h0;oy++){const yy=sy+oy;if(yy<0||yy>=H)continue;
    for(let ox=-h0;ox<ps-h0;ox++){const xx=sx+ox;if(xx<0||xx>=W)continue;const k=yy*W+xx;if(zc<zb[k]){zb[k]=zc;buf32[k]=COL[i]}}}}}}
 ctx.putImageData(img,0,0);
 screenCams=[];const L=D.glyph*Math.pow(2,+$("gsize").value);
 if($("showPath").checked&&NC>1){ctx.strokeStyle=css("--ink");ctx.globalAlpha=.55;ctx.lineWidth=1.5*dpr;ctx.setLineDash([4*dpr,4*dpr]);
  ctx.beginPath();let on=false;for(const c of cams){const s=proj(B,c.C);if(!s){on=false;continue}
   if(on)ctx.lineTo(s[0],s[1]);else{ctx.moveTo(s[0],s[1]);on=true}}ctx.stroke();ctx.setLineDash([]);ctx.globalAlpha=1}
 if($("showCams").checked){const colors=[css("--rx"),css("--gy"),css("--bz")];
  const order=cams.map(c=>c.i).sort((a,b)=>(a===sel)-(b===sel));
  for(const i of order){const c=cams[i],s=proj(B,c.C);if(!s)continue;screenCams.push([i,s[0],s[1]]);
   const big=i===sel?1.6:1;ctx.lineWidth=(i===sel?3:2)*dpr;
   c.ax.forEach((a,k)=>{const t=proj(B,[c.C[0]+a[0]*L*big,c.C[1]+a[1]*L*big,c.C[2]+a[2]*L*big]);if(!t)return;
    ctx.strokeStyle=colors[k];ctx.beginPath();ctx.moveTo(s[0],s[1]);ctx.lineTo(t[0],t[1]);ctx.stroke()});
   ctx.fillStyle=i===sel?css("--sel"):css("--ink");ctx.beginPath();ctx.arc(s[0],s[1],(i===sel?5:3.2)*dpr,0,7);ctx.fill();
   if(i===sel){ctx.strokeStyle=css("--sel");ctx.lineWidth=2*dpr;ctx.beginPath();ctx.arc(s[0],s[1],9*dpr,0,7);ctx.stroke()}
   if($("showLbl").checked){ctx.font=`${(i===sel?12.5:11)*dpr}px system-ui,sans-serif`;ctx.lineWidth=3*dpr;
    ctx.strokeStyle=css("--canvas");const tx=String(i);ctx.strokeText(tx,s[0]+7*dpr,s[1]-7*dpr);
    ctx.fillStyle=i===sel?css("--sel"):css("--ink");ctx.fillText(tx,s[0]+7*dpr,s[1]-7*dpr)}}}
 $("hint").textContent=`${cams[sel]?("selected: #"+sel+" "+cams[sel].name):""}`}
function loop(){render();requestAnimationFrame(loop)}

// interaction
let drag=null;
cv.addEventListener("pointerdown",e=>{cv.setPointerCapture(e.pointerId);cv.classList.add("drag");
 drag={x:e.clientX,y:e.clientY,x0:e.clientX,y0:e.clientY,pan:e.button===2||e.shiftKey}});
cv.addEventListener("pointermove",e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
 if(drag.pan){const B=basis(),k=st.dist*0.0016;st.tx-=(B.r[0]*dx-B.u[0]*dy)*k;st.ty-=(B.r[1]*dx-B.u[1]*dy)*k;st.tz-=(B.r[2]*dx-B.u[2]*dy)*k}
 else{st.yaw-=dx*0.006;st.pitch=Math.max(-1.553,Math.min(1.553,st.pitch+dy*0.006))}dirty=true});
cv.addEventListener("pointerup",e=>{cv.classList.remove("drag");
 if(drag&&Math.hypot(e.clientX-drag.x0,e.clientY-drag.y0)<4){const r=cv.getBoundingClientRect();
  const mx=(e.clientX-r.left)*dpr,my=(e.clientY-r.top)*dpr;let best=-1,bd=14*dpr;
  for(const [i,x,y] of screenCams){const d=Math.hypot(x-mx,y-my);if(d<bd){bd=d;best=i}}if(best>=0)select(best)}drag=null});
cv.addEventListener("contextmenu",e=>e.preventDefault());
cv.addEventListener("wheel",e=>{e.preventDefault();st.dist*=Math.exp(e.deltaY*0.0012);dirty=true},{passive:false});
cv.addEventListener("dblclick",()=>reset(false));
$("reset").onclick=()=>reset(false);$("top").onclick=()=>reset(true);
$("fit").onclick=()=>{const c=cams[sel];if(!c)return;st.tx=c.C[0];st.ty=c.C[1];st.tz=c.C[2];st.dist=Math.max(D.glyph*12,D.extent*0.25);dirty=true};
for(const id of["psize","gsize","showPts","showCams","showPath","showLbl"])$(id).addEventListener("input",()=>{dirty=true;if(id!=="psize")drawMap()});

// ---------- top-down map: x right, world z up on screen ----------
const mp=$("map"),mctx=mp.getContext("2d");
function drawMap(){const r=window.devicePixelRatio||1,w=mp.clientWidth,h=mp.clientHeight;mp.width=w*r;mp.height=h*r;
 mctx.setTransform(r,0,0,r,0,0);mctx.clearRect(0,0,w,h);if(!NC)return;
 const xs=cams.map(c=>c.pos[0]),zs=cams.map(c=>c.pos[2]);let x0=Math.min(...xs),x1=Math.max(...xs),z0=Math.min(...zs),z1=Math.max(...zs);
 const span=Math.max(x1-x0,z1-z0,D.glyph*6,1e-6),pad=34,sc=Math.min((w-2*pad)/span,(h-2*pad)/span);
 const cx=(x0+x1)/2,cz=(z0+z1)/2,S=(x,z)=>[w/2+(x-cx)*sc,h/2-(z-cz)*sc];
 mctx.strokeStyle=css("--line");mctx.lineWidth=1;const g=Math.pow(10,Math.floor(Math.log10(span/2)));
 for(let gx=Math.floor((cx-w/2/sc)/g)*g;gx<cx+w/2/sc;gx+=g){const p=S(gx,0)[0];mctx.beginPath();mctx.moveTo(p,0);mctx.lineTo(p,h);mctx.stroke()}
 for(let gz=Math.floor((cz-h/2/sc)/g)*g;gz<cz+h/2/sc;gz+=g){const p=S(0,gz)[1];mctx.beginPath();mctx.moveTo(0,p);mctx.lineTo(w,p);mctx.stroke()}
 mctx.fillStyle=css("--muted");mctx.font="11px system-ui,sans-serif";mctx.fillText("grid "+g,8,h-8);
 if(NC>1){mctx.strokeStyle=css("--ink");mctx.globalAlpha=.5;mctx.setLineDash([4,4]);mctx.beginPath();
  cams.forEach((c,i)=>{const p=S(c.pos[0],c.pos[2]);i?mctx.lineTo(p[0],p[1]):mctx.moveTo(p[0],p[1])});mctx.stroke();mctx.setLineDash([]);mctx.globalAlpha=1}
 mp._pts=[];const al=22;
 cams.forEach(c=>{const p=S(c.pos[0],c.pos[2]),m=c.c2w,fx=m[2],fz=m[10],n=Math.hypot(fx,fz)||1,on=c.i===sel;
  mctx.strokeStyle=on?css("--sel"):css("--bz");mctx.lineWidth=on?2.5:1.6;
  const ex=p[0]+fx/n*al,ey=p[1]-fz/n*al;mctx.beginPath();mctx.moveTo(p[0],p[1]);mctx.lineTo(ex,ey);mctx.stroke();
  const a=Math.atan2(ey-p[1],ex-p[0]);mctx.beginPath();mctx.moveTo(ex,ey);mctx.lineTo(ex-7*Math.cos(a-.45),ey-7*Math.sin(a-.45));
  mctx.lineTo(ex-7*Math.cos(a+.45),ey-7*Math.sin(a+.45));mctx.closePath();mctx.fillStyle=mctx.strokeStyle;mctx.fill();
  mctx.fillStyle=on?css("--sel"):css("--ink");mctx.beginPath();mctx.arc(p[0],p[1],on?5.5:3.8,0,7);mctx.fill();
  mctx.font=(on?"600 12px":"11px")+" system-ui,sans-serif";mctx.fillText(String(c.i),p[0]+7,p[1]+14);mp._pts.push([c.i,p[0],p[1]])})}
mp.addEventListener("click",e=>{const r=mp.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let b=-1,bd=16;
 for(const [i,px,py] of mp._pts||[]){const d=Math.hypot(px-x,py-y);if(d<bd){bd=d;b=i}}if(b>=0)select(b)});

// ---------- table ----------
const cols=[["#",c=>c.i,0],["name",c=>c.name,null],["t (s)",c=>c.t,2],["x",c=>c.pos[0],3],["y",c=>c.pos[1],3],["z",c=>c.pos[2],3],
 ["yaw°",c=>c.ypr[0],1],["pitch°",c=>c.ypr[1],1],["roll°",c=>c.ypr[2],1],["step",c=>c.step,3],
 ["depth median",c=>c.depth.median,3],["depth p2–p98",c=>c.depth.p2==null?null:[c.depth.p2,c.depth.p98],null],["valid %",c=>c.depth.valid,1]];
const showT=cams.some(c=>c.t!=null);let sortK=0,sortDir=1;
function drawTable(){const vis=cols.filter(c=>c[0]!=="t (s)"||showT);
 const rows=[...cams].sort((a,b)=>{const f=vis[sortK][1],va=f(a),vb=f(b);const A=Array.isArray(va)?va[0]:va,Bv=Array.isArray(vb)?vb[0]:vb;
  return (A>Bv?1:A<Bv?-1:0)*sortDir});
 $("tbl").innerHTML="<thead><tr>"+vis.map((c,k)=>`<th data-k="${k}">${c[0]}${k===sortK?(sortDir>0?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>"+
  rows.map(c=>`<tr data-i="${c.i}" class="${c.i===sel?"on":""}">`+vis.map(col=>{const v=col[1](c);
   let s=Array.isArray(v)?fmt(v[0],3)+" – "+fmt(v[1],3):(col[2]==null?String(v).replace(/</g,"&lt;"):fmt(v,col[2]));return `<td>${s}</td>`}).join("")+"</tr>").join("")+"</tbody>";
 $("tbl").querySelectorAll("th").forEach(th=>th.onclick=()=>{const k=+th.dataset.k;sortDir=k===sortK?-sortDir:1;sortK=k;drawTable()});
 $("tbl").querySelectorAll("tbody tr").forEach(tr=>tr.onclick=()=>select(+tr.dataset.i))}

// ---------- tiles ----------
$("tiles").innerHTML=cams.map(c=>`<div class="tile" data-i="${c.i}">${c.rgb?`<img src="${c.rgb}" alt="">`:""}<img src="${c.dimg}" alt="">
 <div class="n"><b>#${c.i} ${c.name.replace(/</g,"&lt;")}</b><span>${c.t!=null?c.t.toFixed(2)+" s":""}</span></div></div>`).join("");
$("tiles").querySelectorAll(".tile").forEach(t=>t.onclick=()=>{select(+t.dataset.i);window.scrollTo({top:0,behavior:"smooth"})});

// ---------- detail panel ----------
function drawDetail(){const c=cams[sel];if(!c){$("dbody").textContent="No cameras.";return}const m=c.c2w;
 $("dtitle").innerHTML=`Camera #${c.i} <span>${c.name.replace(/</g,"&lt;")}</span>`;
 let mat="<table class='mat'>";for(let r=0;r<4;r++){mat+="<tr>";for(let k=0;k<4;k++)mat+=`<td class="${k===3&&r<3?"t":""}">${fmt(m[4*r+k],4)}</td>`;mat+="</tr>"}mat+="</table>";
 $("dbody").innerHTML=`<div class="thumbs2">${c.rgb?`<img src="${c.rgb}" alt="RGB">`:""}<img src="${c.dimg}" alt="depth" style="${c.rgb?"":"grid-column:1/-1"}"></div>
 <div><div class="cap">camera-to-world matrix (translation highlighted)</div>${mat}</div>
 <dl class="kv"><dt>position x, y, z</dt><dd>${c.pos.map(v=>fmt(v)).join(", ")}</dd>
 <dt>yaw / pitch / roll</dt><dd>${c.ypr.map(v=>fmt(v,1)+"°").join(" / ")}</dd>
 <dt>quaternion x y z w</dt><dd>${c.quat.map(v=>fmt(v,4)).join(" ")}</dd>
 ${c.t!=null?`<dt>timestamp</dt><dd>${fmt(c.t,2)} s</dd>`:""}
 <dt>step from previous</dt><dd>${fmt(c.step)}</dd><dt>path length so far</dt><dd>${fmt(c.path)}</dd>
 <dt>depth median</dt><dd>${fmt(c.depth.median)}</dd><dt>depth p2 – p98</dt><dd>${fmt(c.depth.p2)} – ${fmt(c.depth.p98)}</dd>
 <dt>valid pixels</dt><dd>${fmt(c.depth.valid,1)} %</dd></dl>
 <div class="cap">yaw &gt; 0 turns right, pitch &gt; 0 looks up, roll about the viewing axis.</div>`}

function select(i){sel=i;dirty=true;drawDetail();drawMap();drawTable();
 document.querySelectorAll(".tile").forEach(t=>t.classList.toggle("on",+t.dataset.i===i))}
window.addEventListener("resize",()=>{resize();drawMap()});
resize();reset(false);select(0);loop();
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
