"""Block 4, 3.4: stabilisation (4.8) on a synthetic scene. Test plan U14–U17.
Scene: textured static background at a known depth; the model's depth drifts ±6 % per frame
and is noisy; optionally a textured box (nearer) walks across or stands still."""
import numpy as np
import pytest

from depth.depth_stabilisation import smooth_scales, stabilise

H, W, N, K = 64, 96, 30, 1.1
rng = np.random.default_rng(0)
BACKGROUND = np.repeat(np.repeat(rng.integers(0, 255, (H // 2, W // 2)), 2, 0), 2, 1).astype(np.uint8)
BOX_TEXTURE = np.repeat(np.repeat(rng.integers(0, 255, (6, 6)), 2, 0), 2, 1).astype(np.uint8)
TRUTH = np.linspace(3.0, 6.0, W)[None, :] * np.ones((H, 1))          # metres
DRIFT = 1 + 0.06 * np.sin(2 * np.pi * 2 * np.arange(N) / N)        # the model's scale wobbles (median 1)


def scene(box_x=None):
    """box_x(i) → left column of a 12×12 box at 2 m, or None (no box)."""
    grays, depth = [], np.empty((N, H, W), np.float32)
    for i in range(N):
        gray, truth = BACKGROUND.copy(), TRUTH.copy()
        x = box_x(i) if box_x else None
        if x is not None:
            gray[26:38, x:x + 12] = BOX_TEXTURE
            truth[26:38, x:x + 12] = 2.0
        grays.append(gray)
        depth[i] = truth / (K * DRIFT[i]) * rng.normal(1, 0.01, (H, W))
    valid = np.ones((N, H, W), bool)
    valid[:, :, :3] = False                                          # a masked strip
    return grays, depth, valid


def flicker(stack):
    """Worst per-pixel std/mean over time, as a plain float (short failure messages)."""
    return float((stack.std(axis=0) / stack.mean(axis=0)).max())


def run(grays, depth, valid, single_image=True, reference=None):
    out_depth, out_valid = np.zeros((N, H, W), np.float16), np.zeros((N, H, W), bool)
    stats = stabilise(lambda i: grays[i], depth, valid, K, reference, single_image, out_depth, out_valid,
                      np.arange(N))
    return out_depth.astype(np.float32), out_valid, stats


def test_u14_static_clip_no_flicker_and_k_t_follows_the_drift():
    out, ok, stats = run(*scene())
    walls = out[:, :, 3:]
    worst, error = flicker(walls), float(np.abs(walls.mean(axis=0) / TRUTH[:, 3:] - 1).max())
    assert worst < 0.005, f"flicker {worst:.4f}"                                 # constant per pixel
    assert error < 0.02, f"error {error:.3f}"                                     # and right
    assert not ok[:, :, :3].any() and ok[:, :, 3:].all()                          # masked strip stays invalid
    track = float(np.abs(np.array(stats["k_t"]) / smooth_scales(K * DRIFT) - 1).max())   # = the smoothed drift
    assert track < 0.03, f"k_t off the drift by {track:.3f}"                     # k_t tracks the drift
    assert stats["fallback_frames"] == 0 and stats["moving_share_median"] < 0.01


def test_u15_walking_box_keeps_the_background_and_its_own_depth():
    grays, depth, valid = scene(lambda i: 10 + 2 * i)
    out, ok, _ = run(grays, depth, valid)
    i = 15
    box = out[i, 28:36, 12 + 2 * i:18 + 2 * i]                                    # inside the box
    assert np.median(box) == pytest.approx(2.0, rel=0.05)
    far = out[:, 5:15, 3:]                                                        # never touched by the box
    worst = flicker(far)
    assert worst < 0.005, f"flicker {worst:.4f}"
    error = float(np.abs(out[0, 26:38, 70:80] / TRUTH[26:38, 70:80] - 1).max())
    assert error < 0.03, f"error {error:.3f}"         # box far away at frame 0 (B from fewer frames there)
    edge = out[i, 32, 10 + 2 * i - 6: 10 + 2 * i]                                 # soft border: in between
    assert edge.min() < TRUTH[32, 10 + 2 * i - 6] * 0.99


def test_u16_too_few_static_pixels_falls_back_to_k():
    grays, depth, valid = scene()
    changed = [rng.integers(0, 255, (H, W)).astype(np.uint8) for _ in grays]     # every frame looks different
    _, _, stats = run(changed, depth, valid)
    assert stats["fallback_frames"] > N // 3
    assert smooth_scales(np.full(5, K)) == pytest.approx(np.full(5, K))


def test_u17_known_limit_a_box_standing_still_becomes_background():
    grays, depth, valid = scene(lambda i: 40 if i < 25 else 70)                   # stands for 25 of 30 frames
    out, _, stats = run(grays, depth, valid)
    assert np.median(out[5, 28:36, 42:50]) == pytest.approx(2.0, rel=0.05)       # its depth is the background now
    assert stats["never_static_share"] < 0.05
