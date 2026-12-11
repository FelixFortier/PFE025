"""Phase 4.6: leave-one-out metrics and the render inputs (no TMIV needed)."""
import numpy as np

from tmiv.tmiv_validation import (comparison_image, exposure_normalise, masked_psnr, masked_ssim,
                                  sequence_without)


def test_metrics_ignore_exposure_and_the_masked_area():
    rng = np.random.default_rng(0)
    real = rng.integers(20, 230, (64, 96)).astype(np.uint8)
    darker = (0.8 * real + 5).astype(np.float64)                   # another camera's exposure
    mask = np.ones(real.shape, bool)
    mask[:10, :20] = False                                         # e.g. the timestamp box
    darker[:10, :20] = 0                                           # garbage there must not count
    normalised = exposure_normalise(darker, real, mask)
    psnr, ssim = masked_psnr(normalised, real, mask), masked_ssim(normalised, real, mask)
    shifted_psnr = masked_psnr(np.roll(real, 2, axis=1), real, mask)
    print(f"\nexposure-normalised {psnr:.1f} dB, SSIM {ssim:.3f}; 2 px shift {shifted_psnr:.1f} dB")
    assert psnr > 45 and ssim > 0.99 and shifted_psnr < 20
    assert comparison_image(real, normalised, mask).shape == (192, 96, 3)


def test_sequence_without_keeps_the_target_parameters():
    sequence = {"cameras": [{"Name": n} for n in ("a", "b", "c")], "sourceCameraNames": ["a", "b", "c"],
                "sourceCameraIds": [0, 1, 2]}
    without = sequence_without(sequence, "b")
    assert [c["Name"] for c in without["cameras"]] == ["a", "b", "c"]
    assert without["sourceCameraNames"] == ["a", "c"] and without["sourceCameraIds"] == [0, 1]
    assert sequence["sourceCameraNames"] == ["a", "b", "c"]                   # original untouched
