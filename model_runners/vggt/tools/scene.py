"""The synthetic test scene: geometry, colours, cameras and a tiny ray caster.

Coordinate convention (same as OpenCV and VGGT): x = right, y = DOWN, z = forward. Units: metres.

    room   : a closed box 8 m wide (x), 3 m high (y), 6 m deep (z); one flat colour per wall
    cube   : 1 m cube standing on the floor in the middle of the room
    prism  : 0.3 x 0.3 m, 1 m tall, standing on top of the cube

Only numpy is needed, so this file can be imported by the evaluation without any extra install.
"""
import numpy as np

FLOOR_Y = 1.5                                   # y points down: the floor is at +1.5, the ceiling at -1.5
ROOM = (np.array([-4.0, -1.5, -3.0]), np.array([4.0, 1.5, 3.0]))
CUBE = (np.array([-0.5, 0.5, -0.5]), np.array([0.5, 1.5, 0.5]))          # 1 m cube on the floor
PRISM = (np.array([-0.15, -0.5, -0.15]), np.array([0.15, 0.5, 0.15]))   # 1 m tall prism on the cube

# One colour per surface (RGB 0-255). Face keys: axis (0=x, 1=y, 2=z) and side (0 = min side, 1 = max side).
ROOM_COLOURS = {
    (0, 0): (200, 60, 60),     # left wall   (x = -4)  red
    (0, 1): (70, 170, 90),     # right wall  (x = +4)  green
    (2, 0): (225, 195, 60),    # wall behind the start cameras (z = -3) yellow
    (2, 1): (60, 95, 205),     # far wall    (z = +3)  blue
    (1, 0): (230, 230, 230),   # ceiling     (y = -1.5) light grey
    (1, 1): (115, 115, 115),   # floor       (y = +1.5) dark grey
}
# The cube and the prism get one shade per face; with a single colour their edges would be invisible.
CUBE_COLOURS = {(0, 0): (235, 135, 40), (0, 1): (190, 100, 25), (2, 0): (250, 165, 70), (2, 1): (160, 85, 20),
                (1, 0): (255, 205, 140), (1, 1): (120, 60, 10)}
PRISM_COLOURS = {(0, 0): (150, 80, 200), (0, 1): (115, 55, 165), (2, 0): (185, 120, 225), (2, 1): (95, 45, 135),
                 (1, 0): (215, 180, 245), (1, 1): (70, 30, 100)}

# Cameras: perspective 1280 x 720 like the Otikas, focal = 640 px = 0.5 x image width -> 90 deg horizontal view.
WIDTH, HEIGHT, FOCAL_PX = 1280, 720, 640.0
LOOK_AT = np.array([0.0, 0.3, 0.0])             # roughly the middle of cube + prism
CAMERA_CENTRES = {                              # eye height ~1.7 m above the floor (y = -0.2)
    "cam0.png": (-3.0, -0.20, -2.2),
    "cam1.png": (-0.8, -0.30, -2.6),
    "cam2.png": (1.8, -0.10, -2.4),
    "cam3.png": (3.2, -0.25, -0.4),
    "cam4.png": (2.6, -0.20, 2.2),
}
SUBSETS = {"cams5": ["cam0.png", "cam1.png", "cam2.png", "cam3.png", "cam4.png"],
           "cams3": ["cam0.png", "cam2.png", "cam4.png"],
           "cams2": ["cam0.png", "cam2.png"]}


def look_at(centre, target=LOOK_AT):
    """Rotation R (world -> camera) for a camera at `centre` looking at `target`, with image 'down' = world +y."""
    z = target - centre; z = z / np.linalg.norm(z)
    x = np.cross(np.array([0.0, 1.0, 0.0]), z); x /= np.linalg.norm(x)   # right
    y = np.cross(z, x)                                                     # down
    return np.stack([x, y, z])                                             # rows = camera axes in world coords


def intrinsics(width=WIDTH, height=HEIGHT, focal=FOCAL_PX):
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])


def _hit_box_outside(o, d, lo, hi):
    """Entry distance into a solid box (inf if missed) and the face hit."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    tn, tf = tmin.max(1), tmax.min(1)
    hit = (tn <= tf) & (tn > 1e-6)
    axis = tmin.argmax(1)
    side = (d[np.arange(len(d)), axis] < 0).astype(int)   # moving towards -axis -> we hit its max side
    return np.where(hit, tn, np.inf), axis, side


def _hit_room_inside(o, d):
    lo, hi = ROOM
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d > 0, (hi - o) / d, (lo - o) / d)
    t = np.where(np.isfinite(t) & (t > 0), t, np.inf)
    axis = t.argmin(1)
    side = (d[np.arange(len(d)), axis] > 0).astype(int)
    return t[np.arange(len(d)), axis], axis, side


def cast(o, d):
    """Cast rays (o: (3,) origin, d: (N,3) directions). Returns distance along d, and colour (N,3) uint8."""
    o = np.broadcast_to(o, d.shape)
    t, ax, sd = _hit_room_inside(o, d)
    col = np.zeros((len(d), 3), np.uint8)
    for (a, s), c in ROOM_COLOURS.items():
        col[(ax == a) & (sd == s)] = c
    for box, colours in [(CUBE, CUBE_COLOURS), (PRISM, PRISM_COLOURS)]:
        tb, axb, sdb = _hit_box_outside(o, d, *box)
        closer = tb < t
        t = np.where(closer, tb, t)
        for (a, s), c in colours.items():
            col[closer & (axb == a) & (sdb == s)] = c
    return t, col


def render(centre, R, K, width, height, supersample=2):
    """Render RGB (H,W,3) uint8 and z-depth (H,W) float32, i.e. distance along the camera's viewing axis."""
    ss = supersample
    u = (np.arange(width * ss) + 0.5) / ss
    v = (np.arange(height * ss) + 0.5) / ss
    uu, vv = np.meshgrid(u, v)
    rays_cam = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1).reshape(-1, 3)
    rays_world = rays_cam @ R                       # R is world->camera, so camera->world is R^T: d_w = R^T d_c
    t, col = cast(np.asarray(centre, float), rays_world)
    img = col.reshape(height, ss, width, ss, 3).astype(np.float32).mean((1, 3))
    depth = t.reshape(height, ss, width, ss).mean((1, 3))      # rays_cam has z = 1, so t is already z-depth
    return np.round(img).astype(np.uint8), depth.astype(np.float32)


def distance_to_surfaces(X):
    """Distance (m) from points X (N,3) to the nearest true surface of the scene."""
    lo, hi = ROOM
    d = np.abs(np.min(np.c_[X - lo, hi - X], 1))
    for blo, bhi in (CUBE, PRISM):
        q = np.maximum(blo - X, X - bhi)
        d = np.minimum(d, np.abs(np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)))
    return d


def sample_surface_points(spacing=0.03):
    """Coloured points on every visible surface, for a ground-truth cloud you can open next to VGGT's."""
    pts, cols = [], []

    def face(lo, hi, axis, value, colour):
        a, b = [i for i in range(3) if i != axis]
        ga = np.arange(lo[a], hi[a] + 1e-9, spacing); gb = np.arange(lo[b], hi[b] + 1e-9, spacing)
        A, B = np.meshgrid(ga, gb)
        P = np.zeros((A.size, 3)); P[:, a] = A.ravel(); P[:, b] = B.ravel(); P[:, axis] = value
        pts.append(P); cols.append(np.tile(colour, (len(P), 1)))

    lo, hi = ROOM
    for (a, s), c in ROOM_COLOURS.items():
        face(lo, hi, a, (lo, hi)[s][a], c)
    for (blo, bhi), colours in [(CUBE, CUBE_COLOURS), (PRISM, PRISM_COLOURS)]:
        for (a, s), c in colours.items():
            face(blo, bhi, a, (blo, bhi)[s][a], c)
    return np.vstack(pts), np.vstack(cols).astype(np.uint8)
