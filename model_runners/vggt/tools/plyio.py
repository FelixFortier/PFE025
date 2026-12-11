"""Write point clouds (with optional camera axes) as PLY files that CloudCompare / MeshLab open directly."""
import numpy as np


def camera_axes(centre, R_cam_to_world, length, n=40):
    """Three short lines of points: red = camera right, green = camera up, blue = viewing direction."""
    pts, cols = [], []
    for axis, colour, sign in [(0, (255, 0, 0), 1), (1, (0, 200, 0), -1), (2, (0, 90, 255), 1)]:
        s = np.linspace(0, length, n)[:, None]
        pts.append(centre + sign * s * R_cam_to_world[:, axis]); cols.append(np.tile(colour, (n, 1)))
    return np.vstack(pts), np.vstack(cols)


def write_ply(path, points, colours):
    """Binary little-endian PLY: x y z (float32) + red green blue (uint8)."""
    points = np.asarray(points, np.float32); colours = np.asarray(colours, np.uint8)
    rec = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                       ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = points.T
    rec["red"], rec["green"], rec["blue"] = colours.T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(rec)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:                     # plain open(): works with any characters in the Windows path
        f.write(header.encode("ascii")); f.write(rec.tobytes())
