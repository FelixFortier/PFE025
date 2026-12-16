# Acceptance tests: is this version still good?

Run these, in order, after installing on a new PC or before calling a version final. Each level only
makes sense if the one before passed. Commands run from `PFE025\Synchronisation` unless noted.

Reference values below were measured on the lab PC (RTX A4000 16 GB, 16 cores, 64 GB RAM) on
2026-12-11, branch `version_installable`. Another PC may be slower; quality numbers should match
within the margin given.

## A. Installation — 2 min, no lab needed

```powershell
..\.venv\Scripts\python.exe ..\install\check_install.py --deep
```

Pass: last line `READY: 0 missing`. Each model line shows a torch version followed by `CUDA`
(dap 2.7.1+cu128, video_depth_anything 2.1.1+cu121, panovggt 2.5.1+cu124, vggt 2.7.1+cu128).

## B. Unit tests — 1 min, no lab, no GPU

```powershell
..\.venv\Scripts\python.exe -m pytest -q tests
```

Pass: `144 passed, 14 skipped` (the 14 skipped need lab data, level C). Covers: synchronisation,
camera settings, recording files, lens/pose calibration maths, depth step logic, TMIV conventions,
export, encoding pipeline (with fake TMIV), validation, preview path maths, the install layout
(`test_install.py`: config paths relative, every download in the manifest, requirements pinned,
patches applied).

## C. Real-data tests — about 10 min, needs the reference recording

Needs `recordings\record_20261210_172123` (recordings are not in git: copy it from the lab PC) and
the calibration session `pose_calibration_sessions\20261210_230740` (in git).
Copy `tests\real_data\real_data_paths.example.json` to `real_data_paths.json` with your paths, then:

```powershell
$env:PFE_REAL_DATA=1; ..\.venv\Scripts\python.exe -m pytest -q tests/real_data
```

Pass: all pass. Covers the real DAP + Video-Depth-Anything models on GPU (R4–R12), the recording
selection and rig (R1–R3), and the TMIV export + leave-one-out render with the real TMIV programs.

## D. End to end on a fresh lab recording — 15 min, needs the lab

1. Start the app, `..\.venv\Scripts\python.exe main.py`: all 5 cameras show a picture; record 10–15 s
   with someone walking; close the app. (Known issue: closing can hang after NDI was used; end it
   from Task Manager if so.)
2. ```powershell
   ..\.venv\Scripts\python.exe run_tmiv_end_to_end.py --session pose_calibration_sessions\20261210_230740 --preview
   ```

Pass, compared with the 15 s reference clip `record_20261211_101745` (210 frames at 21 fps):

| Line | Reference | Pass if |
|---|---|---|
| `depth: done [...] failed []` | 5 cameras done | no camera failed |
| `encode: fast, 7 chunk(s) ...` | 2.5 MB, ~2000 kbps | runs; no `warning:` line under it |
| `check ottica_4k_1: ... dB` | 29.8 dB | ≥ 28 dB |
| encode time | 285 s (1.4 s/frame) | same order on this PC |
| leave-one-out, Instas | 15.4 / 15.9 / 14.1 dB | within 1 dB |
| leave-one-out, Otticas | 17.7 / 17.9 dB | within 1 dB |
| `preview: ...mp4` | 84 frames in ~100 s | plays; the room is recognisable, colours normal (not green), the camera glides smoothly |

Also open `tmiv_export\validation\*.jpg`: the rebuilt half should look like the real half.

## E. Pose calibration — 15 min, needs the lab

In the app, run a new pose calibration session (this exercises PanoVGGT on the Insta360s and VGGT on
the Otticas, the two models levels C–D do not run). Pass: both estimates finish without a model error,
the alignment produces `alignment\rig.json`, and the camera positions in its report are within
~10 cm of session `20261210_230740` if the cameras were not moved.
