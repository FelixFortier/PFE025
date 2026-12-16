# PFE025 — final version handoff

Written 2026-12-11 for whoever continues this project, person or AI agent. It says what the project
is, how it is built, what works, what was measured, what is still open, and how to work on it.
Read sections 1–4 first. The rest is reference.

Branch: `version_installable` (it includes everything below). Install: `INSTALL.md`.
To check a version still works: `docs/acceptance_tests.md`. The full design history (long; dated
decisions): `docs/pipeline_plan.md`.

---

## 1. What the project does

PFE025 records synchronised video from a rig of different IP cameras in one room. It then turns the
recording into **MPEG immersive video (MIV)**: each camera's colour, plus a depth map per camera, coded
with **TMIV** (the MPEG reference software). A viewer can then move a virtual camera through the scene.

The chain, from left to right (each step writes files the next step reads: "the folders are the contract"):

```
 cameras ──► live sync + recording ──► pose calibration ──► depth per camera ──► TMIV export ──► TMIV encode ──► .bit
 (RTSP/NDI)   (main app, gui.py)        (where each camera     (DAP, Video-Depth-   (colour + depth   (encoder, VVenC,
                                         is: rig.json)          Anything)            videos, json)     multiplexer)
                                                                                                │
                                                     validation (rebuild each camera from the others) + moving preview
```

### The rig (`Synchronisation/config.json`)

| camera_id | Model | Link | Picture | Notes |
|---|---|---|---|---|
| insta360_pro2_1/2/3 | Insta360 Pro2 (360°) | RTSP | equirectangular 3840×1920 | hang from the ceiling: `flip: true` |
| ottica_4k_1/2 | Ottica 4K | NDI | 1280×720 perspective | lens profiles in `lens_profiles/` |
| suometry | Suometry (360° stereo) | RTSP | top/bottom stereo | **never tested**; disabled in config.json |

Lab PC: Windows 11, NVIDIA RTX A4000 16 GB, 16 cores, 64 GB RAM.

---

## 2. Status at handoff (what works, measured)

| Part | Status | Evidence |
|---|---|---|
| Live view, sync, recording (main app) | works | daily use; recording files per camera + `recording.json` + `snapshots.csv` |
| Lens calibration (separate app) | works | profiles for both Otticas |
| Pose calibration (in the main app) | works, accuracy acceptable | session `20261210_230740`: Instas ±2.5 cm, Otticas ±5/±11 cm; one check tape −4 % |
| Depth from a recording | works | all 5 cameras; scales agree between cameras within 1–2 % |
| TMIV export + encoding (fast mode) | works | 15 s clip, 210 frames: 285 s, 2.5 MB, decode check 29.8 dB |
| Validation (leave-one-out) | works; **quality finding open** | Instas 14–16 dB, Otticas ~18 dB (section 7) |
| Moving-camera preview (MP4) | works | 84 frames in ~100 s |
| Install on a new PC | works | clean clone → `setup.ps1` → READY, 144 tests, real models run |

**Not wired in the app window:** depth, TMIV export/encoding, validation and preview run from the
script `Synchronisation/run_tmiv_end_to_end.py`, not from a button. The colleague's
`TmivEncodeWorker` (branch `origin/auto_tmiv_conversion`) was meant to become a thin Qt wrapper over
`TmivEncodingPipeline`; not done.

---

## 3. How to run it

From `PFE025\Synchronisation`, with the app environment `..\.venv` (made by `install\setup.ps1`):

| What | Command |
|---|---|
| Main app (cameras, recording, pose calibration button) | `..\.venv\Scripts\python.exe main.py` |
| Lens calibration app (Otticas) | `..\.venv\Scripts\python.exe lens_calibration\lens_calibration_app.py` |
| Whole chain on the newest recording | `..\.venv\Scripts\python.exe run_tmiv_end_to_end.py` |
| …reuse depth / export / encode | `--skip-depth`, `--skip-export`, `--skip-encode` |
| …moving preview | `--preview` (two Otticas) or `--preview insta360_pro2_1 ottica_4k_2`, `--preview-frames 120` |
| …other options | `--seconds 10`, `--insta-scale 0.5`, `--ottica-scale 1.0`, `--encoding fast\|reference`, `--skip-check`, `--skip-validation`, `--session <folder>`, `--recording <folder>` |
| Unit tests (1 min) | `..\.venv\Scripts\python.exe -m pytest -q tests` |
| Real-data tests | `$env:PFE_REAL_DATA=1` + `tests\real_data\real_data_paths.json` (copy the `.example`) |
| Install check | `..\.venv\Scripts\python.exe ..\install\check_install.py --deep` |

The order in the lab: (1) lens profiles (once per zoom/focus), (2) pose calibration (once per rig
position), (3) record, (4) `run_tmiv_end_to_end.py`.

Outputs inside a recording folder: `depth/` (depth per camera, `depth_fit.json`, previews),
`tmiv_export/` (`sequences/T01.json`, `T01/*.yuv` inputs, configs, `A<frames>/T01/RP1/*.bit` = the
final stream, `validation/`, `preview/`, `chunks/` scratch).

---

## 4. Working rules (from the user; they override defaults)

1. **Ask before implementing.** Say what files change and why; wait for a yes; build only that.
2. **Git: no git command that changes anything without an explicit yes, per step** (commit, push,
   branch, switch, merge, stash, reset, restore, pull, tag). Read-only git is fine.
3. **Validations never block.** Checks warn and are recorded in the step's report; only an
   unreadable input excludes that one item.
4. Readable code, descriptive names. Logic is Qt-free (Qt only draws and runs steps in a thread);
   a class only where there is state or file ownership; maths as plain numpy functions.
5. **Verify; label what is unverified; report failures honestly.**
6. **Explain simply**: the user is learning. Replies short; tests print one line or a small table
   and their failures explain themselves.
7. Diagnostic runs ≤ ~3 min (benchmarks ≤ 7 min); kill what runs past. Stop only processes you started.
8. Windows: read images with `np.fromfile` + `cv2.imdecode` (never `cv2.imread`); subprocess
   arguments are absolute paths in a list.
9. Shared resources on the lab PC: the GPU, the cameras, the conda environments, `tools/tmiv` (a git
   clone of TMIV: do not change its source without asking).

---

## 5. Code map (`Synchronisation/`)

| Folder / file | What |
|---|---|
| `main.py`, `gui.py`, `settings_window.py` | the main app (PyQt5): live view, sync, recording, settings, pose-calibration button |
| `rtp_camera_stream.py`, `process_camera_stream.py`, `ndi_camera_stream.py`, `stream_aligner.py`, `ntp_clock.py` | camera input and synchronisation (each Insta in its own process) |
| `recording_files/` | recorder: files per camera, `recording.json` manifest, `snapshots.csv`, `RecordingFolder` (reading + issues) |
| `shared/` | `camera_settings`, `camera_rig` (rig.json), `geometry`, `image_preparation` (turn, undistort, masks, resize for a model), `external_tool_runner` (runs models/TMIV, cancel kills the tree), `progress`, `step_folder`, `views`, `install_paths` |
| `intrinsics/`, `lens_calibration/` | lens calibration (checkerboard or field of view) → `lens_profiles/<camera>.json` |
| `models/` | `model_environment` (where each model env is, from config.json), `model_adapters` (PanoVGGT, VGGT, DAP, VDA: inputs, command, outputs) |
| `workflow/` | `WorkflowController`: step states read from files (locked/available/completed/stale), runs steps in a thread |
| `pose_calibration/` | session folder, Capture, Estimate (PanoVGGT on Instas, VGGT on Otticas), alignment by **bundle adjustment** (clicked points in every camera + tapes + floor points) → `alignment/rig.json`; window + point picker |
| `depth/` | depth from a recording: timeline (clip fps, which frame per tick), camera-moved check, inference in chunks, scale fit against the calibration, temporal stabilisation, report |
| `tmiv/` | TMIV: conventions (pose/camera conversion), textures, depth videos, export folder + configs, commands, encoding pipeline (fast/reference), validation, preview, tool paths |
| `run_tmiv_end_to_end.py` | the whole post-recording chain from the command line |
| `tests/` | unit tests (fake models/TMIV), `tests/real_data/` (needs a real recording) |
| `../model_runners/` | thin scripts run INSIDE each model environment: `run_dap.py`, `run_video_depth_anything.py`, `vggt/` (VGGT runner + vendored VGGT code), `panovggt_api/` (copied into the PanoVGGT clone by setup) |
| `../install/` | `setup.ps1`, `check_install.py`, `manifest.json`, pinned requirements per env, patches, `build_tmiv.bat` |

---

## 6. Key technical decisions (and why)

### Models (one environment each; they conflict in one)

| Model | Used for | Env | Notes |
|---|---|---|---|
| PanoVGGT | pose + depth of the Instas at calibration | py 3.11, torch 2.5.1 cu124 | our fp16 attention patch; `panovggt_api` add-on |
| VGGT-1B | pose + depth of the Otticas at calibration | py 3.12, torch 2.7.1 cu128 | 518×294 input; its focal is unreliable → lens profiles |
| DAP (Depth Any Panoramas) | depth of the Instas | py 3.12, torch 2.7.1 cu128 | 1024×512, fp16, metres = 100·raw, radial; replaced RePer360 (2026-12-10: faster 0.12 s/frame, better) |
| Video-Depth-Anything metric Large | depth of the Otticas | py 3.10, torch 2.1.1 cu121 | input 392, fp16, whole clip per call (chunks of 300, 32 overlap) |

Models run with the env's `python.exe` directly (not `conda run`), with `PYTHONNOUSERSITE=1` (see 8.3).

### Pose calibration
- Capture stills → Estimate (models give each group's poses in its own frame and unit) → the user
  clicks the same points in every camera that sees them (~20 points) + tape measures + floor points
  → **bundle adjustment** (numpy Levenberg-Marquardt, angular residuals, Huber) → `rig.json`.
- Why BA: the first method (depth at a click + Sim3 per group) could not fix errors between cameras
  of one group; result was 14–35 px off. BA: Ottica rms 2.3/1.6 px.
- The Otticas' real focal is ≈ 805 px (the checkerboard profiles said 767/734); the solve offers a
  free focal scale per Ottica and asks before using it.

### Depth
- Clip fps = slowest camera's real rate; one frame per tick; repeated frames copied.
- Scale per camera fitted against the calibration's depth (Huber on log ratio). Found k: Instas
  0.98–1.09, Otticas 0.89–0.92; cross-camera agreement 0.99–1.02.
- Stabilisation: static background depth + per-frame scale k_t, moving objects detected and kept at
  their own depth.

### TMIV
- TMIV 24.0.0 built locally (MSVC 2022, one compiler fix `auto`→`bool` in `Encoder.cpp`).
- CTC config `miv_main_anchor` A_1 as the base; QPs tex 26/30/38/51, geo 7/10/16/27 (RP1–RP4).
- Otticas: textures are **undistorted** (TMIV has no distortion model). Insta textures at **half
  resolution** by default (full: views do not fit the level's atlas size; 20.8 dB vs 29.7 dB).
- **Fast encoding (default)**: no pruning, no view optimiser, patch margin off, atlases sized to fit
  whole views (`fit_atlas_sizes`), 32-frame chunks encoded by several encoder processes at once
  (as many as free memory allows), VVenC preset `faster` with all atlases in parallel, chunks
  joined into one stream (later parts without their first byte). About 20× faster than the CTC
  reference at the same quality. `--encoding reference` keeps the CTC path.
- **Chroma scaling OFF**: with 8-bit sources TmivDecoder returned the colour planes 4× too small
  (green picture). The decoder check also compares colour.
- VVenC: `--TicksPerSecond` adjusted when the fps does not divide 90 000 (21 fps clip failed);
  `-o ""` so parallel runs do not write `rec.yuv` debug files.

---

## 7. Open issues and limits (most important first)

1. **Leave-one-out quality is low**: rebuilding a camera from the others gives Instas 14–16 dB,
   Otticas ~18 dB (a camera rendering itself: 46 dB, so the renderer is fine). Measured cause:
   **position/depth (parallax) error**, not rotation: objects at 2–4 m are shifted 12–20 px, beyond
   4 m 2.5–10 px; insta_1 also ~2° rotation. The ceiling and floor are barely rebuilt (cameras hang
   ~0.7 m below the ceiling: grazing angles). A "seen by others" mask raises scores only 0.3–0.6 dB.
   Next steps: better pose calibration (more points at different heights), check per-camera depth
   scale near vs far (DAP under-reads far walls ~8 %), cross-camera depth agreement.
2. **Recording frame rate**: with all cameras the app records ~21–24 distinct frames/s
   (Insta timestamps irregular; separate issue, `docs/handoff_stream_performance.md`).
3. **NDI exit hang**: after NDI receivers were used, closing the main app can hang > 40 s
   (NDI library unload). The lens app ends with `TerminateProcess`; the main app does not (fix not
   approved). NDIlib must be imported **before** PyQt5 (else access violation).
4. **Suometry never tested** (`stereo_eye: "top"` is a guess); disabled in config.json.
5. **Depth, TMIV, preview not in the app window** (section 2).
6. Insta timestamps are ~14 s ahead of the host clock; the aligner compensates.
7. One Insta still once had a black bottom third (cause unknown); the black-band mask covers it.
8. DAP temporal flicker and the stabiliser's false movers (insta_1 flags 6.8 % in a static clip):
   check on longer lab clips.
9. Decoding the whole stream with TmivDecoder is slow (~12 s/frame): the run only decodes the
   first chunk's first frame as a check; the preview renders from the export instead.

---

## 8. Install and environment (what bit us)

1. **Everything outside the repo** is listed in `install/manifest.json` and installed by
   `install/setup.ps1` into `PFE025/external/` (gitignored): model code at pinned commits, envs,
   weights (12 GB, size-checked), TMIV build. `config.json` paths are relative to `PFE025`.
2. **Lab PC**: `external/*` are **junctions** to the original folders (`Travail_PFE/Model/DAP`,
   miniconda envs, `tools/tmiv`, `PanoVGGT`, weight folders). Remove a junction with
   `cmd /c rmdir`, never a recursive delete (that deletes the target's files). A full clean install
   was tested in `Travail_PFE/PFE025_install_test` (~35 GB, can be deleted).
3. **Personal site-packages**: `AppData\Roaming\Python\Python312` (an old app install) is visible to
   every Python 3.12 environment. The dap env used to rely on it, and installing the VGGT env
   removed numpy/pillow/markupsafe from it. Fixed: setup and every model run set
   `PYTHONNOUSERSITE=1`; `check_install.py --deep` checks each env that way.
4. `setup.ps1` never changes an environment it did not create (dry run + report);
   `-UpdateEnvironments` aligns them on purpose.
5. Building TMIV: Miniconda must not be on PATH (CMake picks conda's fmt); `build_tmiv.bat` resets PATH.
6. Python 3.14 for the app; `NDIlib.cp313-win_amd64.pyd` in the repo is ignored by 3.14 (the PyPI
   `ndi-python` wheel is used). The repo's `Processing.NDI.Lib.x64.dll` is still looked up next to
   the scripts.
7. Licences: DAP and the VDA metric weights CC BY-NC 4.0, VGGT-1B weights non-commercial. Weights
   are downloaded, never committed.

---

## 9. Data

- **In git**: calibration sessions (`Synchronisation/pose_calibration_sessions/<time>/`: session,
  estimate .json/.npz, alignment picks/measurements/report, `rig.json`; not the pictures, point
  clouds or model scratch) and lens profiles (`lens_profiles/*.json`, not the capture pictures).
- **Not in git**: recordings (`Synchronisation/recordings/`), everything made from them, logs.
- Reference data on the lab PC: recording `record_20261210_172123` (old, 2 fps clip; real-data
  tests), `record_20261211_101745` (15 s, 21 fps; the end-to-end reference), session
  `20261210_230740` (the good calibration).

---

## 10. Reference numbers (lab PC, 2026-12-11)

| Measure | Value |
|---|---|
| End to end, 15 s clip (210 frames, 21 fps), Instas ×0.5 | export 110 s, encode 285 s (7 chunks, 7 encoders), decode check 160 s, validation 37 s |
| Stream | 2.5 MB, ~2 000 kbps, check 29.8 dB, colour U/V ≈ 128 |
| Leave-one-out | insta 15.4 / 15.9 / 14.1 dB, ottica 17.7 / 17.9 dB |
| Encoder speed study | TmivEncoder 23 → 7.5 s/frame (no pruning, no patch margin); VVenC medium 2.36 → faster 0.35 s/frame (−0.4 dB); 14 parallel encoders 0.79 s/frame |
| Full-res Instas (3 frames) | encoder 243 s, check 20.8 dB (does not fit: 37.4 M luma samples wanted, 17.7 M room) |
| Depth | DAP 0.12 s/frame, VDA 0.167 s/frame (12.7 GB GPU reserved) |
| Calibration (session 20261210_230740) | Insta ±2.5 cm, ottica_4k_1 ±5 cm, ottica_4k_2 ±11 cm; Ottica rms 2.3 / 1.6 px |
| Tests | 144 unit tests pass, 14 skipped (real data) |

---

## 11. Branches

| Branch | What |
|---|---|
| `version_installable` | **the final version**: everything below + install |
| `tmiv_fast_encoding` | fast TMIV encoding, fixes, preview (merged into the line above) |
| `calibration_mi_sesssion` | phases 1–4 (calibration, depth, TMIV reference encoding) |
| `stream_optimisation` | each Insta in its own process (merged into calibration_mi_sesssion) |
| `main`, colleagues' branches (`auto_tmiv_conversion`, `tmiv_saver`, `felix_mi_session`, …) | earlier work; `main` does not contain this pipeline yet |

Merging `version_installable` into `main` has not been done (user's decision).

---

## 12. Suggested next steps

1. Improve leave-one-out quality (section 7.1): recalibrate with more, better-spread points; check
   depth scale near vs far per camera; then re-measure.
2. Wire depth → TMIV → preview into the app window (thin Qt wrapper over the existing steps).
3. Fix the recording frame rate (separate handoff) and the NDI exit hang (needs the user's OK).
4. Test the Suometry when it is online.
5. Merge into `main` once the user is happy.
