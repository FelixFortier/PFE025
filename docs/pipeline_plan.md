# PFE025 — Pose calibration → depth → TMIV: implementation plan

Written 2026-12-10 from the design sessions on the dev PC. **Nothing in this plan is built yet.**
This file is the single source of truth for the design. When a design decision changes during the build, update this file in the same commit (with the user's OK, see rule 3).

---

## 0. How to use this document (read this part fully, then only the sections of the current phase)

The document is long (about 130 KB). Do NOT load it all at once.
1. Read sections 0–3 now.
2. For each phase in section 2, read only the sections it lists, then work on that phase.
3. Section 4 onward is the reference material:
   - A. Data contract and prohibitions: the rules every file and function must respect. **Flag any violation you see**, in new or existing code.
   - B. Pipeline decisions.
   - C. Environment constraints.
   - D. Model environments + E0 results (lab PC measurements, DAP test plan).
   - E. Architecture: classes, signatures, call traces, changes to existing code.
   - F. Blocks 1–3 spec (Capture, Estimate, Alignment).
   - G. Blocks 4–5 spec (recorder prerequisites, Depth, TMIV export).
   - H. TMIV source reference.

Where the reference sections disagree, the more recent statement wins. Each change is dated, and the last dated change is 2026-12-10. If it is still unclear, ask the user; don't pick silently.

Paths: paths starting with `C:\Users\Ahnthony\` are on the dev PC and don't exist on the lab PC (lab user folder: `C:\Users\AS94440\Documents\Travail_PFE\`). Files cited from the dev PC (handoffs, E0 report) are summarised here; ask the user if you need the original.

Names: "calibration" in the existing app means TIME sync (FlashCalibrator). Geometry calibration is called **pose calibration** everywhere in this plan.

---

## 1. Working rules (from the user; they override your defaults)

1. **Ask before implementing.** Explain the plan for a step briefly (what files, what changes, why), wait for an explicit yes, then build. Don't build beyond what was agreed.
2. **Reason before build.** Point out problems with the plan or with the user's assumptions instead of silently working around them. Don't be agreeable for its own sake, and don't add complexity that isn't needed.
3. **Git: no git command that changes anything without asking and getting an explicit yes.** That includes commit, stash, checkout/switch, branch, merge, rebase, pull, push, reset, restore, tag. Read-only commands (status, branch --show-current, log, diff, show) are fine. **The user pushes themself.**
4. **Validations never block.** Every check (camera moved, fit quality, resolution or fingerprint mismatch, leave-one-out...) warns, and its result is stored in the step's report (depth_fit.json, export.json...). Only an input that cannot be read at all excludes that one item; the rest continues. No "accept" gates.
5. **Readable code, descriptive names and parameters.** Logic is Qt-free (Qt only draws windows and runs steps in a thread). A class only where there is state or file ownership; maths stays as plain numpy functions.
6. **Verify, and label what is unverified.** Several facts in this plan are marked unverified; test them, don't hard-code them as true. Report test results honestly, including failures.
7. **Explain simply.** The user is learning: structured, plain-language explanations, top-down.
8. Windows paths: read images with `np.fromfile` + `cv2.imdecode` (not `cv2.imread`, which fails on non-ASCII paths). Pass absolute paths as list arguments to subprocesses.

---

## 2. Build phases (each ends with a real-data check and a commit the user makes)

Order matters: each phase produces the files the next one reads ("folders are the contract").

**Phase 0 — Lab PC setup** (sections C, D)
- Install Python 3.14 for the app (per-user installer, own venv; leave C:\Python312 alone). Check that NDI loads on 3.14: the repo ships `NDIlib.cp313-win_amd64.pyd`.
- Fill `config.json` → `model_environments` (PanoVGGT, VGGT, RePer360, VDA: python or conda env, repo folder, checkpoint) and `tmiv` (keep the existing keys, add the decoder and renderer).
- Put the two existing thin runners (`model_runners/run_reper360.py`, `model_runners/run_video_depth_anything.py`, currently untracked on the lab PC) in the repo. First apply the 3 VDA runner fixes:
  - the expected fp16 "WARNING" line becomes normal output;
  - the memory-overflow check compares with the free GPU memory measured at start;
  - save the npz uncompressed.
  Then ask the user to commit.
- Measure PanoVGGT and VGGT memory and time on the A4000 16 GB.
- Build or locate TMIV v24 (TmivEncoder, TmivMultiplexer, TmivDecoder/Renderer) and vvencapp.
- **DAP test** (section D, "DAP fit check", tests a–g) side by side with RePer360. Report to the user before any design change; switch only by the stated rule.
- Re-take the Insta_3 still (its bottom third was black).

**Phase 1 — Shared base + recorder prerequisites** (sections A, E Shared/Recorder, G "R. Recorder prerequisites")
- Move `calibration/views.py` and the checkerboard code out of `Synchronisation/calibration/` first. The old package is deleted only after the move.
- `CameraSettings`, `CameraImagePreparer`, geometry functions, `CameraRig`, `ExternalToolRunner`, the model adapters, `WorkflowController`.
- Recorder R1–R8:
  - files named by camera_id;
  - `recording.json` + `snapshots.csv`;
  - repeated frames flagged;
  - NDI `flip`.
  Use the duplicate-free RecordingWorker. No legacy-recording support.
- Check: record 10 s with all cameras; every file has the same frame count, and the manifest is correct.

**Phase 2 — Pose calibration, blocks 1–3** (sections B, E Blocks 1–3, F)
- Capture → Estimate (PanoVGGT for the panoramas, VGGT for all Otticas as one group) → 2D picking → Umeyama → tape scale → floor levelling → `rig.json`, plus `rig_camera_choices.json` (Suometry include/exclude).
- Check: tape distances that were not used in the fit come out within a few cm; cameras sit where they are in the room.

**Phase 3 — Depth, block 4** (sections E Block 4, G Block 4)
- Check: on one short clip, `depth_fit.json` looks sane (scales within [0.7, 1.4], flat ratio maps), and the previews show no flicker on static walls.

**Phase 4 — TMIV export + encoding, block 5** (sections E Block 5, G Block 5, H)
- The colleague's `TmivEncodeWorker` (branch origin/auto_tmiv_conversion) becomes a thin wrapper over our `TmivEncodingPipeline`. The user decided this 2026-12-10, see section E.
  - Keep: their config keys, their progress parsing, kill-on-cancel, and atlas-name parsing.
  - Fix:
    - encode the geometry atlases too;
    - `--format yuv420_10` and the real fps for VVenC;
    - a mux test point ≠ RP0;
    - absolute paths.
  - Rename the result signal to `pipeline_finished`.
- When merging the colleague's branches: keep what is real work, replace only the placeholders (e.g. the placeholder `T01.json` poses and "all Perspective").
- Check: synthetic test (5.6.1), smoke test (8 frames through decode), then leave-one-out renders.

**Later (not v1):** block 0 intrinsics tool (VGGT focal is the fallback), the cross-camera agreement map (v1 passes None / weight 1), ICP, cross-camera scale refinement, smooth spatial correction.

---

## 3. Open items and things to verify during the build

Decided and closed: everything in sections A–H marked as decided. The user still has to **review the signatures in section E**; small adjustments during the build are fine if they respect section A.

Verify during the build (tests exist or it is a measurement; not design discussions):
- Suometry: horizon on the middle row, eye layout, flip over NDI. **The Suometry has never been tested.**
- The Ottica 1280×720 crop for VGGT (e.g. 1268×720 → 518×294): arithmetic, do it at build.
- TMIV rotation direction and rounding: synthetic test 5.6.1.
- PanoVGGT/VGGT memory on 16 GB.
- NDI on Python 3.14.
- RePer360's 10 m saturation. The room is 11.78 m long and RePer360 overestimates by 12–24%, so far walls will have holes. The depth report shows how many. The DAP test may solve it.
- Processing time: about 41 min for a 30 s clip, of which RePer360 is ~75%. Possible levers: DAP (faster), RePer360 at a lower frame rate, batching, dropping the Suometry if the leave-one-out test says it adds nothing.
- Expected scales: ~0.8–0.9 for RePer360, ~1.15–1.2 for VDA. Warnings near the edges are normal.

---

# Reference sections (copied from the design memory, 2026-12-10)


---

## A. Data contract and prohibitions

Agreed and verified (source code, numeric tests) by 2026-12-09; names and decisions brought in line with section E on 2026-12-10. Related: section B, section C, section G.

Old name → new name (2026-12-10): `calibration_sessions/` → `pose_calibration_sessions/`, `CameraCalibrationSettings` → `CameraSettings`, `preparation_hash` → `preparation_fingerprint`, `model_stage` → `model_record`, `depth_to_metres` → `to_metres`.

### Conventions (single source of truth)
- **Pixels:** pixel i spans [i, i+1], so its centre is at i+0.5. This is the convention of TMIV and PanoVGGT. OpenCV/VGGT intrinsics use integer pixel centres, so add 0.5 to cx, cy when converting them.
- **Camera axes in our files:** OpenCV (x right, y down, z forward). Equirect: the centre column is +z; longitude grows to the right; the top row is up.
  - ERP ray: lon = ((u+0.5)/W − 0.5)·2π, lat = π/2 − (v+0.5)/H·π, ray = (cos lat sin lon, −sin lat, cos lat cos lon). This equals PanoVGGT and the existing `views.erp_pixels_to_rays` (which only handles ±90°; the Suometry and any partial latitude range use the new `geometry.unproject_erp(pixel_centres, width, height, lat_range)`).
- **World in rig.json:** metres, x forward (the reference camera's heading), y left, z up. Origin = the centre of the reference 360 camera (an Insta, never the Suometry). Store `floor_z`.
- **Poses** are stored camera_to_world 4×4 everywhere (invert VGGT's world-to-camera).
- **Depth kind:** ERP = radial; perspective = planar (z). Never mix them without converting. Video Depth Anything output = planar (verified 2026-12-10 in its code; the 4.7 flatness test still double-checks it).
- **Scale:** each model run has arbitrary units.
  - `to_metres` = k·s_g: k = metres per reference-group unit (from tape measurements), s_g = Umeyama scale of the group (1 for the panorama/reference group).
  - Final pose: R_w = R_L·R_g·R_c, C_w = R_L·(k·(s_g·R_g·C_c + t_g) − O).
- **TMIV conversion (Export only):**
  - R_tmiv = R_cv·M, with M = [[0,-1,0],[0,0,-1],[1,0,0]];
  - Rotation = yaw/pitch/roll in degrees with R = Rz·Ry·Rx;
  - Perspective uses Focal + Principle_point; Equirectangular uses Hor_range/Ver_range;
  - depth is 16-bit, x = round(65535·near/d) with Depth_range [near, "inf"] ("inf" is a valid string in TMIV JSON); 0 = invalid; U and V planes = 32768;
  - TMIV rejects depth ≥ 999.999 m.

### Block contracts
1. **Capture** → `pose_calibration_sessions/<id>/frames/<camera_id>.png` (raw frame as stored by the app, after the flip, lossless) + `session.json` (a snapshot of each `CameraSettings` + resolution + timestamp + `preparation_fingerprint`).
   - Frames come from `stream.get_buffer_snapshot()[-1]`, copied. `latest_frame()` is delayed by the display/calibration delays.
   - The session folder is created at the first save.
2. **Estimate** (app-side `PoseDepthEstimationStep`; models run through their existing CLIs in their own envs):
   - `GroupEstimation` per group: camera ids, camera_to_world (model units), depth (model resolution, unfiltered), depth kind, confidence (VGGT only), valid masks, preparation records, full-resolution intrinsics;
   - the panorama group is the reference; all Otticas form ONE VGGT group;
   - cross-camera depth agreement map: DEFERRED (user 2026-12-10). v1 passes None (weight 1 everywhere).
3. **Alignment:** 2D image picking (clicks in the camera images; Open3D only for viewing), sequential (reference first, then the Ottica group, same order), Umeyama with residuals, optional ICP, tape measurements (fit/check roles), floor levelling → `rig.json` (`CameraRig`).
   - Per camera: id, name, projection, preparation record, texture resolution + source resolution, intrinsics + source (lens profile > VGGT), camera_to_world in metres, depth reference {estimation folder, group_name, index, kind, model_record, to_metres, metric p1/p99}, valid mask path, calibration still path.
   - Globals: k, s_g, R_g, t_g, R_L, O, residuals.
   - rig.json stays untouched after block 3. The Suometry include/exclude choice (from leave-one-out 5.6.3) goes in a small file next to it: `rig_camera_choices.json`, per camera_id {included: bool, reason, date, source: "leave-one-out 5.6.3"} (user 2026-12-10). Block 4.1 reads it.
4. **Depth / 5. Export:** see section G. Key rules (2026-12-09):
   - **Recording** (after the recorder changes):
     - `<camera_id>.yuv` (raw I420) + `<camera_id>.csv` (frame_idx, ntp_timestamp, mean_luma, repeated);
     - `snapshots.csv` (row, reference_ntp, aligner_enabled, dropped_before, per camera ntp/residual/repeated);
     - `recording.json` (per camera_id: resolution, flip, eye, fingerprint, files; the reference camera; aligner offsets and delays);
     - recording starts only once all cameras are live; a missing frame repeats the last one, flagged;
     - the recorder writes NO T01.json.
   - **Depth:** `<recording>/depth/<camera_id>.npy` metres at the model grid + `_valid.npy` + `depth_fit.json` + `timeline.json` + `calibration_rig.json`.
   - **Export:** `<recording>/tmiv_export/`:
     - `sequences/T01.json`;
     - `T01/<camera_id>_texture_<W>x<H>_yuv420p.yuv`;
     - `T01/<camera_id>_depth_<W>x<H>_yuv420p16le.yuv`;
     - encode/mux/decode configs from repo templates (TMIV v24 CTC A_1/A_3/A_4);
     - `export.json`.
   - The rig's cx, cy are ALREADY in the i+0.5 convention: never add 0.5 again at export (TMIV also uses centre i+0.5).
   - TMIV ignores `Depthmap` / `Background`. Texture-only mode is an encoder-config switch (`haveGeometryVideo`), not a camera field.
   - **RePer360** (Matterport checkpoint): the output is a sigmoid in [0, 1], so metres = 10·output (verified in code: dpt.py never applies max_depth at inference; train/validate multiply by 10). It saturates at 10 m: cut on the RAW value (raw ≥ 0.95, i.e. ×10 ≥ 9.5 m → invalid) BEFORE any scale fit, because the fitted scale (~0.8–0.9) moves the ceiling.
   - **Video Depth Anything:** thin runner on a PNG folder → npz key `depths` (fp16, vitl, input_size 392), planar.

### PROHIBITED — flag these whenever seen in code, files or proposals
- A file called "TMIV-ready" (e.g. `tmiv_saver` T01.json) with any of: placeholder pose 0/0/0, guessed focal, every camera "Perspective" (the Instas and the Suometry are Equirectangular), `Depthmap` 0 while depth is expected, `Depth_range` not [near, "inf"], cameras with different frame counts or a variable fps, odd dimensions, or depth not encoded as above.
- Matching cameras by display name or file order instead of camera_id. The recorder names files by `safe_name`; mapping must go through the settings.
- Matching frames across cameras by frame index instead of `ntp_timestamp` (late-starting cameras, gaps).
- Comparing poses from two model runs directly. Each run anchors frame 0 = the first input file; compare relative poses.
- Feeding VGGT a stretched image (its loader rounds the height to a multiple of 14). Crop symmetrically to the model aspect first. Include the Ottica timestamp crop (the frames are 1280×720 with a burned-in timestamp at the bottom-left).
- Giving any model or TMIV an upside-down image. The `flip` setting only works for RTSP, not NDI.
- Using pixels from the Suometry's black pole band, the tripod/base, the Ottica timestamp or ceiling areas without the valid mask / reliability weighting.
- Treating the Suometry stereo frame as one image: crop ONE eye (top/bottom half; the flip swaps the halves). Each eye is a full-sphere 2:1 equirect stored at half height.
- Running our own code inside the model envs, or loading models in the app's Python 3.14 env. **Accepted exception (user 2026-12-10):** one thin runner script per model, `model_runners/run_reper360.py` and `model_runners/run_video_depth_anything.py`. They only call the model repo's own inference function on a PNG folder and save the npz/npy. No app logic, no imports from our app packages.
- Picking 3D points from a filtered or downsampled cloud as the source of truth. Picks come from unfiltered depth + pose.
- Using a calibration on a recording whose camera moved, or whose resolution or preparation fingerprint differs from the rig, WITHOUT a warning (the app warns and records it, never blocks: section 1 rule 4).
- Encoding only the `_tex_c` atlases when depth is sent (the `_geo_c` atlases are needed too); feeding VVenC 10-bit atlases without `--format yuv420_10`; mux test point = RP0 (input = output path).
- Reading a recording's .yuv without checking size == frames·w·h·1.5 (the colleague's branch wrote every frame twice).
- Implementing anything without the user's explicit permission (section 1).


---

## B. Pipeline decisions

Decisions for the new pipeline (replaces the checkerboard extrinsics approach):
- Blocks: Capture (live app screenshot) -> Estimate (PanoVGGT for panoramas, VGGT for perspective) -> Merge+scale (Umeyama on user-picked pairs, ICP, one global scale from all tape measurements, floor levelling) -> rig.json -> validation render -> Depth (RePer360 panos, metric Video Depth Anything perspectives, fitted to calibration depth) -> TMIV export.
- Point picking: **sequential** (panorama/reference first, then the Ottica group, same points same order). The user rejected side-by-side as too risky. The picking itself is 2D, in the camera images (see the "Picking" line below); the earlier Open3D-window picking is replaced.
- Calibration and recording are kept separate (the user wants that for end users). If a camera moves, recalibrate.
- Ottica lens distortion: the user checked it in the lab and judges it small but not zero, so the Ottica skips undistortion. The pipeline must stay modular, though: the lens-profile tool remains an optional per-camera block, because other cameras will need it. Every stage must apply the same per-camera "frame preparation" (eye crop, optional undistortion).
- Suometry: use one eye only. The camera is "Omnipolar" (3 cameras, likely multi-viewpoint omnistereo).
- All Ottica (perspective) cameras go in ONE VGGT group (user decision 2026-12-09). The panoramas are the reference group in PanoVGGT.
- Capture: single frame per camera (no multi-frame median, it was judged useless). The stereo eye choice lives in config.json.
- Suometry stream: two eyes stacked top/bottom. Each eye is a full 2:1 equirect squashed to half height, so stretching the height x2 restores 2:1 (user, 2026-12-09). The camera is mounted upside down and its base hides one pole, so mask that zone; no padding is needed (still to verify: the horizon falls on the middle row).
- Intrinsics: a separate app that writes a per-camera intrinsics (lens profile) file. Three ways to make it: checkerboard (reusing the existing code), manual entry with sanity checks, and other simple methods. Estimate uses the file when present; otherwise it falls back to VGGT's focal.
- Picking: the user chose **2D picking**, clicking in the camera images (2026-12-09). The 3D point comes from that camera's depth plus its pose. The Open3D 3D view is kept for viewing only.
- Black-band test (2026-12-09). Runs: `AAAPOINTCLOUDS\Info\im55` (3 Instas, one with a black band) vs `AAAPOINTCLOUDS\im5` (no band, different file order).
  - Relative poses agree within 0.4° and 0.3%, so the band does NOT hurt PanoVGGT poses. The band is filled with a plausible floor; mask it out of clouds and depth.
  - Ceiling depth disagrees between cameras by 10–30% in BOTH runs, so ceiling depth is unreliable in that scene.
  - PanoVGGT anchors frame 0 = the first file in its input order, so poses from different runs must be compared by relative poses.
- The Suometry sample shows the hidden pole as pure black (value 0), so the mask can be auto-detected.
- Class design direction (user): a calibration workflow controller, an image preparation class, one model interface for PanoVGGT/VGGT, one class per block, math kept light (plain numpy functions, in the same style as views.py).
- One machine (lab A4000 16 GB), so no separate app is needed. The models run in their own Python env as subprocesses (two depth envs: `reper360` py3.9 torch 2.7.1+cu128, `vda` py3.10 torch 2.1.1+cu121).
- The new pose calibration replaces `Synchronisation/calibration/`, but first MOVE what is reused: `views.py` → shared package; the checkerboard code (`pattern.py` + the intrinsic part of `parameter_engine`) → `intrinsics/`. Only then delete the old package (and the old `CalibrationWindow` / `ParameterFindingEngine`).

- Decisions 2026-12-10 (user):
  - the Suometry include/exclude choice goes in `rig_camera_choices.json` next to rig.json (per camera_id: included, reason, date, source = leave-one-out 5.6.3). rig.json is not touched after block 3; block 4.1 reads the choices file;
  - thin runner scripts (`model_runners/run_reper360.py`, `model_runners/run_video_depth_anything.py`) are an accepted exception to "no own code in model envs": one small script per model, no app logic. VDA = thin runner on a PNG folder → npz key `depths` (fp16, vitl, input_size 392);
  - the block-2 cross-camera agreement map is deferred: v1 passes None (weight 1);
  - git: see section 1 rule 3.

- Blocks 4–5 decisions (2026-12-09):
  - send depth (not texture-only);
  - the recorder changes are allowed (start when all cameras are live, repeat the last frame flagged, files by camera_id + manifest, `snapshots.csv`);
  - block 5 writes a separate `tmiv_export/`, and the Encode button takes that folder;
  - recording errors → a warning when a recording is selected for encoding;
  - RePer360 checkpoint = Matterport;
  - use our duplicate-free RecordingWorker (8371f89);
  - the colleague's T01.json/encode chain are placeholders we may replace, reusing what exists.
- Ottica stream resolution = 1280×720 (user confirmed 2026-12-09; '1218' was a typo). The blocks 1–3 VGGT crop must be recomputed (e.g. crop to 1268×720 → 518×294).

**Why:** these were agreed in design discussion with the user. Related: section 1, section C
**How to apply:** build on these; don't re-litigate them unless new facts break them.
- 2026-12-10 user decisions:
  - Static masks are painted by the user in any image editor on a captured still (`static_masks/<camera_id>.png`, black = ignore); the app only loads them. No in-app paint tool.
  - NO legacy-recording support: drop `read_camera_log`, the display-name→id mapping for old recordings, and rebuilding the snapshot log from CSVs. Block 4 requires recording.json (missing → that recording is reported as unusable, with a clear message).


---

## C. Environment constraints

Checked 2026-12-03 on the user's Windows 10 machine:
- App Python is 3.14 (C:\Python314), PyQt5 5.15, OpenCV 5.0, numpy 2.5, torch 2.9 **CPU-only**. Python 3.11 is also installed (`py -3.11`) and conda is available.
- Dev machine GPU: GTX 950, 2 GB (too small for the models). **Decided 2026-12-08: everything (app + models) runs on a dedicated lab computer with an RTX A6000 (48 GB).** **Corrected 2026-12-10: the lab GPU is an RTX A4000, 16 GB (Ampere), not an A6000.** Video Depth Anything Large at its default size won't fit; the E0 handoff has a trial order (smaller input_size, fp16, then vitb/vits). PanoVGGT/VGGT memory on 16 GB is unchecked too. Lab PC (checked 2026-12-10): Windows 11 Enterprise, 63.7 GB RAM, had Python 3.12 only; decided to install 3.14 there for the app. The repo ships NDIlib built for cp313 (`Synchronisation/NDIlib.cp313-win_amd64.pyd`): NDI on 3.14 must be checked. Depth-model envs (E0 done): `reper360` py3.9 torch 2.7.1+cu128, `vda` py3.10 torch 2.1.1+cu121.
- Model pins: VGGT torch 2.3.1 + numpy<2 (py>=3.10); PanoVGGT torch 2.5.0, py3.11, xformers; Video Depth Anything torch 2.1.1, numpy 1.24, xformers 0.0.23. They cannot live in the app's 3.14 env, so the models run in separate env(s) via subprocess/files.
- Working installs already exist (from another chat's handoff, at C:\Users\Ahnthony\Desktop\AAAPOINTCLOUDS\Info\Handof):
  - PanoVGGT + `panovggt_api` wrapper: torch 2.5.1+cu124. CLI: `python -m panovggt_api --checkpoint ... --images/--input ... --output ... [--masks]`. Writes result.npz (depth, camera_poses c2w with frame 0 = identity, names, masks).
  - `vggt_test`: its own .venv, Python 3.12, torch 2.7.1+cu128, numpy 2.2.6. CLI: `tools/run_vggt.py <images> <out>`. Writes prediction.npz with intrinsics already in original pixels.
  - The user's own PC has an RTX A4000 (17 GB).
- Ottica real stream frames (from the handoff) are 1280x720 with a burned-in timestamp at the bottom-left. The handoff cropped 60 px from top and bottom for VGGT.
- Open3D 0.20.0 (Sep 2026) has Windows wheels for Python 3.10–3.14.

**Why:** the user asked me to remember restrictions for future tool choices.
**How to apply:** verify any new library against these before recommending it. Related: section 1


---

## D. Model environments and E0 results

**The sendable version (with the must-NOT rules, the thin-runner risk and tests R1–R8 / P1–P4) is C:\Users\Ahnthony\Desktop\AAAPOINTCLOUDS\Info\Handof\DepthModels_E0_handoff.md (2026-12-10). It takes precedence over this summary.** Written 2026-12-10 so a separate chat can do E0 and come back correct. Neither model has been run yet. Related: section G, section C, section E.

### Multiple Python versions: not a problem in itself
Each model gets its own env and interpreter. The app (Python 3.14, numpy 2.5) only launches commands and exchanges FILES: PNG in, .npy/.npz float32 out. numpy-1.x .npy/.npz files load in numpy 2 as long as nothing is pickled (never use allow_pickle).

The real constraints:
- one NVIDIA driver new enough for the newest CUDA build used (cu128 needs driver ≥ 570, cu126 ≥ 560, cu121 ≥ 530);
- run the models one at a time on the A4000 (16 GB: see the handoff section 5b);
- on Windows a conda env must be either "activated" or called via `conda run -n <env> --no-capture-output python ...` (or env\python.exe with `<env>\Library\bin` prepended to PATH), otherwise DLLs can fail to load. Record which way works.

### Chosen: TWO separate conda envs (a shared one conflicts): `reper360` py3.9 torch 2.7.1+cu128, `vda` py3.10 torch 2.1.1+cu121
- RePer360 pins torch 2.7.1 / numpy 1.26.4; VDA pins torch 2.1.1 / numpy 1.24 / xformers 0.0.23.
- (Not used: the shortcut of running RePer360 in the vggt_test .venv.)
- Never install into conda base or into the app's Python 3.14.

### RePer360 (panoramas)
- Code: a local copy at Documents/Ecole/A2026/PFE/Other/RePer360 (no checkpoint).
- Python 3.9 (README: `conda create -n reper360 python=3.9`). 3.10 is also fine for torch 2.7.1.
- Install: FIRST the CUDA build of torch, `pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126` (or cu128). Plain `pip install -r requirements.txt` on Windows gives a CPU-only torch. THEN the requirements: numpy==1.26.4, opencv-python==4.9.0.80, matplotlib==3.8.4, einops, pillow, tensorboard. xformers is optional (try/except fallback in dinov2_layers); skip it.
- Checkpoint: `matterport_metric_depth.pth` (README table, folder `checkpoint/`). We pass `--load-from <absolute path>`, so the location is free.
- Command (from the repo root): `python run.py --img-path <folder> --outdir <out> --encoder vitl --load-from <ckpt> --depth-type metric --input-size 504 --save-numpy --pred-only`
- The input folder must contain ONLY the images: run.py globs `**/*` recursively and would try to read subfolders or other files.
- Output per image: `<stem>_raw_depth_meter.npy`, float32 (H, W) = the input image size, values in [0, 1].
  - **metres = 10 × value.** Verified in code: Sigmoid head, max_depth unused at inference, train/validate multiply by 10. Depth saturates at 10 m.
  - It also writes a vis png per image (acceptable).
- Our input: the prepared 2:1 panorama, 1008×504 PNG (the network input is a 504 lower bound keeping the aspect).

### Video Depth Anything (Otticas, 1280×720)
- Repo: https://github.com/DepthAnything/Video-Depth-Anything
- Python not stated; torch 2.1.1 supports 3.8–3.11, so use **3.10**.
- Install:
  - FIRST `pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121` (or cu118);
  - then numpy==1.24.0, opencv-python, pillow, imageio==2.37.0, imageio-ffmpeg==0.4.7, einops==0.4.1, easydict, tqdm, **matplotlib<3.9** (dc_utils calls cm.get_cmap, removed in 3.9);
  - optional: xformers==0.0.23 (plain-attention fallback exists), decord (cv2 fallback exists; often hard on Windows), OpenEXR (only for --save_exr);
  - **open3d** is required if the CLI is used with --metric (imported in that branch).
- Checkpoint: `metric_video_depth_anything_vitl.pth` from https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Large/resolve/main/metric_video_depth_anything_vitl.pth into `<repo>/checkpoints/`. get_weights.sh does NOT fetch the metric ones. run.py loads `./checkpoints/...` relative to the cwd, so always run from the repo root. Large is licensed CC-BY-NC-4.0 (fine for a school project, note it).
- Official CLI, reference only (NOT used; we use the thin runner below): `python run.py --input_video clip.mp4 --output_dir out --encoder vitl --metric --save_npz --fp32 --max_res 1280`
  - → `<stem>_depths.npz`, key `depths`, (N, H, W), H×W = the input after max_res (1280×720 stays 1280×720).
  - It also ALWAYS writes `_src.mp4` and `_vis.mp4`, and with --metric one `point####.ply` per frame (about 0.9 M points each: huge).
  - The whole video is loaded into RAM.
  - Windows: INFER_LEN 32, OVERLAP 10; metric mode does no per-window scale alignment.
- DECIDED (user 2026-12-10, decision #30 closed): thin runner `model_runners/run_video_depth_anything.py` calls `VideoDepthAnything.infer_video_depth(...)` on a PNG folder and saves only the npz, key `depths`; vitl, fp16, input_size 392. No mp4, no --fp32, no --max_res. Accepted exception to "no own code in model envs" (one small script per model, no app logic).
- GPU: the README says Large is 26.7 GB fp32 / 23.6 GB fp16 for 32×518×518 on an A100. Our 16:9 input becomes about 518×924, so it is bigger. E0 result: only fp16 + input_size 392 fits (see below).

### Environment settings the app's ExternalToolRunner will use
- cwd = the model repo root;
- PYTHONUNBUFFERED=1 and PYTHONIOENCODING=utf-8 (line-by-line progress);
- CUDA_VISIBLE_DEVICES=0;
- absolute paths everywhere, passed as list arguments (spaces are OK);
- the config.json `model_environments` entry per model: python_executable or conda_env_name, repository_folder, checkpoint_path.

### Report back from E0 (fill in)
Per model:
- the env name/path, and whether `conda run` or the direct python.exe works;
- Python, torch, CUDA build, driver version;
- the exact command used;
- time per frame (RePer360 on 1 and on 50 panoramas; VDA on a 64-frame and a ~900-frame 1280×720 clip);
- peak GPU memory, peak RAM;
- output file names, shape, dtype, min/max (RePer360 must be in [0, 1]; VDA plausibly in metres, e.g. 1–8 m indoors);
- any errors and the fixes applied.

Also: the lab machine OS (Windows or Linux; never checked) and its Python/conda.

### E0 RESULTS (run on the lab PC 2026-12-10; full report: C:\Users\Ahnthony\Documents\Ecole\A2026\E0_report.md)
- Lab PC: Windows 11, RTX A4000 16 GB (driver 596.71), 63.7 GB RAM, user folder C:\Users\AS94440\Documents\Travail_PFE\. App Python there was 3.12. **Decided 2026-12-10: install Python 3.14 on the lab PC for the app** (per-user installer, own venv, leave C:\Python312 alone): no app code changes, same as the dev machine. Caveat: the repo ships `Synchronisation/NDIlib.cp313-win_amd64.pyd` (built for Python 3.13), so NDI on 3.14 must be checked (rebuild or another NDI binding).
- Envs: `reper360` (py3.9, torch 2.7.1+cu128) and `vda` (py3.10, torch 2.1.1+cu121, **setuptools<81** needed by imageio-ffmpeg). Both `conda run` and python.exe+PATH work.
- RePer360: passes; 2.8 GB GPU; ~0.87 s/frame incl. preview png writes; output max 0.90–0.975 on the 3 Insta stills (9–9.75 m: close to the 10 m saturation). A subfolder in the input folder crashes it after partial output.
- VDA: **vitl / fp16 / input_size 392** is the only vitl config that fits (10 GB allocated, 13.5 GB with the desktop). 0.155 s/frame; 900 frames ≈ 5 min wall, 13 GB RAM. Thin runner exists on the lab PC (PFE025\model_runners\, untracked), bit-identical to the official CLI, deterministic, no seam jumps.
- **Windows CUDA sysmem fallback hides OOM**: too-big configs run 12–25× slower instead of failing. The runner warns when max_memory_allocated > VRAM; the adapter must treat that warning as a failure/warning.
- Tape/room check (room ≈ 8.03 × 11.78 m): RePer360 ×10 OVERestimates ≈ +12..+24%; VDA UNDERestimates ≈ −14..−18%. Both inside ±25% → per-camera scale fit is essential; expected scales ≈ 0.8–0.9 (RePer360) and ≈ 1.15–1.2 (VDA). Because RePer360 overestimates, its 10 m ceiling is reached at ≈ 8–9 m real distance: cut raw ≥ 0.95 (×10 ≥ 9.5 m) BEFORE scaling. The scale warning range is widened to [0.7, 1.4] (spec 4.7) so these expected scales don't warn every time.
- images\Insta_3.png (captured 2026-12-09) has its bottom third black; the 2026-12-04 recording of Insta_3 does not. Check that camera/still before using it.
- **Final (2026-12-10): BOTH models get thin runners** (the accepted exception, see section A), on the lab PC in PFE025\model_runners\ (untracked): `run_reper360.py` (fp16 = 0.52 s/frame, median 0.04% from run.py; fp32 bit-identical) and `run_video_depth_anything.py`. RePer360's 10 m ceiling is hit in practice (a far wall at ~10.5 m). PanoVGGT/VGGT ran on the lab PC at least once (user). The full report for the main chat is in the side-session notes: E0-results-summary.md.

### Panorama depth alternatives (web research 2026-12-10, not tested; reported by a helper, not independently verified)
- **DAP – Depth Any Panoramas** (Insta360 Research, CVPR'26): ERP-native, metric, 100 m head (no 10 m cap), ~0.10 s and ~3.7 GB at 1024×512, Py3.12 / torch 2.7.1, CC BY-NC 4.0. github.com/Insta360-Research-Team/DAP. First candidate to test against RePer360 on the 3 Insta stills + tape measurements. **To be tested on the lab PC first**; the design keeps RePer360 until then. Check the output units (×100?).
- PaGeR-metric-depth (ETH): most accurate indoors on paper, but 10–13 GB VRAM and Linux-only testing.
- DepthAnyCamera: light (MIT), but older torch 1.13 with custom ops.
- No released metric panoramic VIDEO depth model was found.

### DAP fit check (2026-12-10, code read, nothing run): FITS WITH CAVEATS — lab chat must TEST before any design change
- I/O: RGB/255 (no ImageNet norm), no mask or intrinsics; H, W multiples of 16; resize to 512×1024 (trained size; also try 1024×2048, never native 3840×1920). Output = sigmoid 0..1, **metres = raw×100, RADIAL** (depth2point uses unit rays), same size as input. `pred_mask` (validity) exists but the scripts don't save it: the runner must export it.
- No 10/20/50/100 m selector in the released code (single mask head). "--vis 10m" only changes the PNG.
- Env: py3.12, torch 2.7.1/torchvision 0.22.1, no xformers; the runner's cwd = repo root (hard-coded relative dinov3 path); `load_state_dict(strict=False)` → check that no keys are missing. Weights `Insta360-Research/DAP-weights/model.pth` 1.46 GB, CC BY-NC 4.0. Speed/VRAM unknown.
- Caveats: weak indoors by the authors' own admission (issue #10); black pole band unhandled (#7); 0–13 m uses ~13% of the output range.
- Lab tests: (a) install + no missing keys; (b) time/VRAM at 512×1024 and 1024×2048; (c) ×100 vs tape incl. 10–13 m walls, side by side with RePer360; (d) what pred_mask flags indoors / on the band; (e) band effect on nearby rows (vs cropped/inpainted); (f) pass radial depth to TMIV unchanged; (g) indoor point-cloud quality.
- Switch rule: adopt only if at least as close to tape at short/mid range AND clearly better beyond 8 m. Possible hybrid (RePer360 < 8 m, DAP beyond) only if the test calls for it.
- Colleague's TmivEncodeWorker comparison (2026-12-10): theirs encodes only `_tex_c` atlases (no geometry = bug), passes no `--format yuv420_10` to VVenC (bug), hard-codes fps 30, mux RP0 with the same in/out folder, relative paths, own QThread whose finished(bool,str) shadows QThread.finished. Keep: their config keys, progress regex parsing, kill on cancel, atlas name parsing. DECIDED by user 2026-12-10 ("use our changes"): move onto TmivEncodingPipeline + ExternalToolRunner, fix the 2 bugs, add decoder/renderer keys.


---

## E. Architecture: classes, signatures, call traces

The user confirmed the classes on 2026-12-10. The concrete signatures and call traces below were written the same day and **revised 2026-12-10 after a consistency review** (see section 3). **User approval of the signatures is still pending.** Nothing is built. Supersedes the names in the superseded old class names: "pose calibration", CameraSettings, ExternalToolRunner, ModelAdapter, WorkflowController. Related: section G, section F, section A, section D, section 1 rule 4, section 1 rule 3.

## Full pipeline architecture, blocks 0–5 (proposal for confirmation, 2026-12-10; nothing built)

Scope: the intrinsics tool (block 0), pose calibration (blocks 1–3), the recorder, depth (block 4), TMIV export and encoding (block 5).
- The specs are in memory (blocks 1–3 spec, blocks 4–5 spec v4).
- None of the new names below exist yet on any branch (checked 2026-12-10).
- Existing classes are only extended where noted (list in "Changes to existing code").

### Design rules
1. **Folders are the contract.** Each step reads one folder and writes another, so it can be resumed, redone or inspected. Step folders share one `StepFolder` interface.
2. **Logic is Qt-free.** Qt only draws windows and runs steps in a thread.
3. **A class only for state or file ownership.** Maths stays as plain functions.
4. **Validations warn and are recorded; they never block.**
5. **Models and TMIV tools run as external commands through one runner.** No app code runs in their environments. **Accepted exception (user 2026-12-10):** one thin runner script per depth model, `model_runners/run_reper360.py` and `model_runners/run_video_depth_anything.py`: it only calls the model repo's own inference function on a PNG folder and saves the npz/npy. No app logic, no imports from our packages.

### Changes vs earlier designs
- "Calibration" already means TIME sync in this app (FlashCalibrator, calib_delay). Geometry calibration is therefore named **pose calibration**:
  - `PoseCalibrationSessionFolder`, `PoseCalibrationWindow`;
  - the folder is `pose_calibration_sessions/`.
- `CameraCalibrationSettings` → **`CameraSettings`**: one camera's config entry, used by every block, not only calibration.
- `ModelEnvironmentProcess` (a QProcess) → **`ExternalToolRunner`** (Qt-free, subprocess). Steps are Qt-free, so they can't own a QProcess. The same runner also drives the TMIV tools.
- The 4 model adapters share one base, **`ModelAdapter`**.
- `CalibrationWorkflowController` → **`WorkflowController`** (generic). The pose-calibration window and the recording-to-TMIV window both use it.
- Old file-field names: `preparation_hash` → `preparation_fingerprint`, `model_stage` → `model_record`, `depth_to_metres` → `to_metres`.

### Changes to existing code (the only ones)
- `Synchronisation/calibration/` is replaced, but FIRST moved: `views.py` → the shared package; the checkerboard code (`pattern.py` + the intrinsic part of `parameter_engine.py`) → `intrinsics/`. Then the old package is deleted, including the old `CalibrationWindow` and `ParameterFindingEngine`.
- `RecordingWorker.__init__` takes a `RecordingFileWriter` instead of rec_paths/csv_paths; its queue item becomes `(snapshot, aligner_enabled)`.
- `NdiCameraStream.__init__` gets an optional `flip: bool = False` (spec R7), like `RtpCameraStream`. No effect on existing configs.
- `MainWindow`: builds the writer in `_on_record_toggle`; `_push_snapshot_to_rec` keeps incrementing `self._rec_worker.dropped` on a full queue (gui.py:1000); the "Encode TMIV" button becomes "Recording → TMIV".
- `TmivEncodeWorker` (colleague's, branch origin/auto_tmiv_conversion, tmiv_saver.py): DECIDED 2026-12-10 (user: "use our changes"): the logic moves into `TmivEncodingPipeline` on `ExternalToolRunner`; keep the colleague config keys (encoder_exe, vvenc_exe, mux_exe, encode_cfg, mux_cfg) + add decoder/renderer, keep their progress-line parsing, kill-on-cancel and atlas-name parsing; encode texture AND geometry atlases, pass --format yuv420_10 and the real fps to VVenC, mux test point != RP0, absolute paths; `TmivEncodeWorker` becomes a thin QThread wrapper whose result signal is renamed `pipeline_finished(bool, str)`.

### Packages and classes (under Synchronisation/)

#### Shared
| Module | Name | Kind | Responsibility / key methods |
|---|---|---|---|
| progress.py | `ProgressReporter` | Protocol | `__call__(pct: int, msg: str)` + `log(line: str)`. Passed to every long step method |
| camera_stream.py | `CameraStream` | Protocol | `camera_id`, `name`, `get_buffer_snapshot()`; matched by the existing `RtpCameraStream` / `NdiCameraStream` |
| step_folder.py | `StepFolder` | Protocol | `open(path)` (classmethod), `completed_steps()`, `archive_outputs_after(step_id)`. Implemented by `PoseCalibrationSessionFolder`, `DepthFolder`, `TmivExportFolder` |
| camera_settings.py | `CameraSettings` | dataclass | One camera from config.json: id, name, model, protocol, projection, resolution, flip, stereo_eye, lat range, ndi_bandwidth, lens_profile_path, static_mask_path. `preparation_fingerprint()` |
| | `load_camera_settings(config)` | function | → `dict[camera_id, CameraSettings]` |
| image_preparation.py | `CameraImagePreparer` | class | `prepare(frame_bgr, target)` → `PreparedImage`: eye crop, flip check, pole/timestamp/static masks, undistortion, model crop/resize |
| | `PreparationTarget`, `PreparedImage`, `ImagePreparationRecord` | dataclasses | target = full resolution or a model input; image + valid mask + record (eye rows, crop box, scales) |
| | `load_static_mask(settings)` / `save_static_mask(settings, mask)` | functions | `static_masks/<camera_id>.png` (source resolution, white = valid; user-painted once, optional) |
| geometry.py | functions | — | umeyama_sim3, `unproject_erp(pixel_centres, width, height, lat_range)` (replaces using `views.erp_pixels_to_rays`, which only does ±90°), unproject_perspective, fit_plane_ransac, metric_scale_from_measurements, rotation_fit_from_rays, model_intrinsics_to_full_resolution, … |
| views.py | (existing, MOVED from calibration/) | — | `erp_pixels_to_rays` (±90° only), ViewRenderer |
| camera_rig.py | `CameraRig`, `CameraRigEntry`, `DepthReference` | dataclasses | rig.json: `load`, `save`, `entry(camera_id)`. Not modified after block 3 |
| | `RigCameraChoices`, `CameraChoice` | dataclasses | `rig_camera_choices.json` next to rig.json (Suometry include/exclude from 5.6.3): `load(rig_path)`, `save(rig_path)`, `is_included(camera_id)` |
| external_tool_runner.py | `ExternalToolRunner` | class | `run(command, working_folder, on_output_line, extra_environment)` → exit code; `cancel()`. Used by all model adapters and the TMIV pipeline |
| models/model_environment.py | `ModelEnvironmentSettings` | dataclass | Per model (config.json `model_environments`): env python or conda env, repo folder, checkpoint |
| | `check_model_environment(settings, runner)` | function | → `EnvironmentCheckResult` (torch, CUDA, GPU memory, checkpoint present) |
| models/model_adapters.py | `ModelAdapter` | base class | `__init__(environment)`, `output_type`, `depth_kind`, `preparation_target()`, `write_inputs(images, names, folder)`, `build_command(input_folder, output_folder)`, `working_folder()`, `read_outputs(output_folder, names)` |
| | `PanoVGGTAdapter`, `VGGTAdapter` | subclasses | `read_outputs` → `SceneReconstructionResult` (poses c2w, depth, confidence, intrinsics, names) |
| | `RePer360Adapter`, `VideoDepthAnythingAdapter` | subclasses | `read_outputs` → `DepthPrediction` (RePer360 raw ×10 with the raw ≥ 0.95 cut, radial; VDA planar). Commands call the thin runners |
| workflow/workflow_controller.py | `WorkflowController`, `WorkflowStep`, `StepState` | class + dataclass + enum | The ordered steps and their state (locked/available/running/completed/stale), redo, cancel, discard. Locked only when an INPUT FILE is missing, never because of a warning |
| workflow/step_runner_thread.py | `StepRunnerThread` | QThread | Runs one job with a `ProgressReporter` that emits progress(int, str) and log(str); finished_with(result), failed(str) |

#### Block 0 — intrinsics tool (intrinsics/)
| Name | Kind | Responsibility |
|---|---|---|
| `CameraIntrinsicsProfile` | dataclass | lens_profiles/<camera_id>.json: fx, fy, cx, cy (i+0.5), distortion, source |
| `CheckerboardIntrinsicsCalibrator` | class | Collects checkerboard views (live or files) → profile; reuses the checkerboard code MOVED from calibration/ (pattern.py + intrinsic part of parameter_engine) |
| `IntrinsicsToolWindow` | Qt | Live stream picker, capture, manual entry, sanity checks, save |

#### Blocks 1–3 — pose calibration (pose_calibration/)
| Name | Kind | Responsibility / key methods |
|---|---|---|
| `PoseCalibrationSessionFolder` | class (StepFolder) | pose_calibration_sessions/<id>/: `create`, `open`, paths, session.json, picks.json, measurements.json, `completed_steps()`, `archive_outputs_after(step)` |
| `CameraCaptureStep` | class | Block 1: `check_streams()`, `capture(camera_ids, countdown_s, progress)` (two frames, a motion check) → frames/*.png + session.json |
| `GroupEstimation` | dataclass | Block 2 output per group: poses, depth, confidence, valid, records, full-resolution intrinsics; `save(folder)`, `load(folder, group_name)` |
| `PoseDepthEstimationStep` | class | Block 2: `estimate_group(group, progress)` (prepare → adapter + runner), `build_agreement_map()` (DEFERRED: v1 returns None), `write_report()` |
| `CorrespondencePick`, `TapeMeasurement`, `AlignmentResult`, `ScaleResult`, `PlaneCandidate` | dataclasses | Block 3 data |
| `RigAlignmentStep` | class | Block 3, interactive: `point_from_click`, `save_picks`/`load_picks`, `align_ottica_group` → `AlignmentResult`, `refine_with_icp()` (optional), `reference_cloud_overlay(camera_id)`, `show_merged_cloud()` (Open3D, viewing only), `apply_metric_scale` → `ScaleResult`, `save_measurements`/`load_measurements`, `find_floor_candidates`, `level_from_floor_clicks`, `level_floor`, `choose_origin_camera`, `write_rig()` → rig.json |
| `PoseCalibrationWindow` | Qt | Step list + pages + file panel, driven by `WorkflowController` |
| Pages | Qt | `CameraCapturePage`, `EstimationProgressPage`, `CorrespondencePickingPage` (×2), `MetricScalePage`, `FloorLevellingPage`, `RigSummaryPage` |
| `ImagePointPickerWidget` | Qt | Zoom/pan full-resolution image; signal `clicked(float, float)` = pixel-centre coordinates; numbered markers |

#### Recorder (recording_files/ + existing gui.py)
| Name | Kind | Responsibility |
|---|---|---|
| `RecordingWorker` (EXISTING, gui.py) | thread | Unchanged role (queue → write). Queue item = `(snapshot, aligner_enabled)`. Delegates the format to the writer; passes its `dropped` total |
| `RecordingFileWriter` | class | `__init__(folder, cameras, aligner)`, `write_snapshot(snapshot, aligner_enabled, dropped_total)` (waits until all cameras are live, repeats the last frame of a missing camera, computes the drop delta), `note_aligner_recalibration(offsets, delays)`, `close()` → snapshots.csv + recording.json (`RecordingManifest`) |
| `RecordingManifest`, `RecordedCameraInfo` | dataclasses | recording.json (spec R5) |
| `RecordingFolder` | class | Read side: `path`, `manifest`, `camera_ids()`, `open_video(camera_id)`, `read_snapshot_log()`, `read_camera_log(camera_id)`, `find_issues(settings)` (no legacy support, user 2026-12-10) |
| `RawI420Video` | class | Memory-mapped `read_bgr(index)`, `read_planes(index)`, `frame_count` |
| `SnapshotLogRow`, `CameraLogRow`, `RecordingIssue` | dataclasses | one snapshots.csv row; one `<camera_id>.csv` row; one warning |

#### Block 4 — depth (depth/)
| Name | Kind | Responsibility |
|---|---|---|
| `DepthJobSettings` | dataclass | clip + camera subset (defaults from `RigCameraChoices`) |
| `check_recording_against_rig(recording, rig)` | function | 4.1 → warnings |
| `estimate_disk_and_time(recording, rig, job, timings)` | function | 4.1.6 → `DiskAndTimeEstimate` |
| `RecordingTimeline` | dataclass | 4.2: per-camera rate, the lowest common fps, ticks → frame index per camera, sync quality; `build_from(rows, job)`, save/load |
| `measure_camera_movement(still, frame, projection)` | function | 4.3, tick 0 → `CameraMovement` |
| `build_reference_depth(entry, target_grid_record, agreement_weight, floor_z)` | function | 4.6 → `ReferenceDepth` |
| `find_static_pixels(frame_gray, background_gray, valid, depth_window, weight)`, `fit_depth_scale(...)` | functions | 4.7 → `DepthScaleFit` (with `apply(pred)` → metres) |
| `build_background_texture(luma_frames)`, `build_background_depth(...)` | functions | 4.8 steps 1–3 → luma median; `StaticBackground` |
| `DepthStabilizer` | class | 4.8 steps 4–6 (state over time): `__init__(global_fit, background, median_moving_pixels, saturation_m)`, `stabilize(predicted, frame_gray, valid)` |
| `cross_reproject(...)`, `depth_precision_table(near)` | functions | 4.9 report |
| `DepthFolder` | class (StepFolder) | depth/: raw + final depth arrays (.npy via `np.lib.format.open_memmap`), model records, raw input hashes, timeline, depth_fit.json, rig copy + choices copy; `load_rig()`, `load_timeline()`, `model_record(camera_id)` |
| `RecordingDepthStep` | class | Orchestrator: `validate()`, `build_timeline()`, `check_cameras_not_moved()`, `estimate_depth(camera_id, progress)` (resume by input hash), `fit_and_stabilize(camera_id, progress)`, `write_report()`, `run_all(progress)` |

#### Block 5 — TMIV (tmiv/)
| Name | Kind | Responsibility |
|---|---|---|
| `opencv_pose_to_tmiv`, `choose_near`, `depth_to_tmiv_levels` | functions | 5.1, 5.2, 5.4 conventions |
| `build_tmiv_camera`, `build_sequence_config` | functions | 5.2, 5.5 → dicts |
| `write_texture_video`, `upsample_depth_to_texture`, `write_depth_video` | functions | 5.3, 5.4 |
| `TmivConfigTemplates` | class | tmiv/templates/*.json → filled encode/mux/decode configs |
| `TmivExportFolder` | class (StepFolder) | tmiv_export/: paths (`texture_path`, `depth_path`, `sequence_path`, `config_path`, `atlas_folder`, `bitstream_path`), export.json |
| `TmivExportStep` | class | Orchestrator: `choose_near_per_camera()`, `write_camera_parameters()`, `write_textures()`, `write_depths()`, `write_configs()`, `run_all()`. Reads the rig and timeline through `DepthFolder.load_rig()` / `load_timeline()` |
| `run_synthetic_tmiv_test`, `run_leave_one_out`, `warp_view_precheck` | functions | 5.6 (5.6.3 writes `RigCameraChoices`) |
| `TmivToolPaths` | dataclass | config.json "tmiv" |
| `TmivEncodingPipeline` | class | 5.7: `run_smoke_test()`, `run()`: encoder → VVenC (every tex/geo atlas) → mux, through `ExternalToolRunner` |
| `TmivEncodeWorker` (EXISTING, colleague's) | QThread | Thin QThread wrapper over `TmivEncodingPipeline` (decided 2026-12-10), signals progress/status/pipeline_finished |
| `RecordingToTmivWindow` + pages | Qt | `RecordingSelectionPage`, `DepthProgressPage`, `DepthReviewPage`, `TmivExportPage`, `TmivEncodePage`, driven by `WorkflowController` |

### Interactions (who calls whom, with what)

#### Entry points (existing MainWindow)
- "Intrinsics" button → `IntrinsicsToolWindow(runtime.streams, camera_settings)`.
- "Pose calibration" button → `PoseCalibrationWindow(runtime.streams, camera_settings, model_environments)`.
- "Record" button → `RecordingWorker(queue, RecordingFileWriter(...))` (existing flow).
- "Recording → TMIV" button (replaces "Encode TMIV") → `RecordingToTmivWindow(camera_settings, model_environments, tmiv_tool_paths)`.

#### Pose calibration
1. Window → `WorkflowController` → `StepRunnerThread` → `CameraCaptureStep.capture(ids, countdown_s, progress)`:
   - reads `stream.get_buffer_snapshot()[-1]`;
   - writes through `PoseCalibrationSessionFolder`.
2. → `PoseDepthEstimationStep.estimate_group(g, progress)`:
   - `CameraImagePreparer.prepare(frame, adapter.preparation_target())` per camera;
   - `adapter.write_inputs` → `ExternalToolRunner.run(adapter.build_command(...))` → `adapter.read_outputs` → `SceneReconstructionResult`;
   - model intrinsics → full resolution (`geometry.model_intrinsics_to_full_resolution`), unless a lens profile exists;
   - → `GroupEstimation.save`. Agreement map: deferred (None).
3. Pages call `RigAlignmentStep` directly (fast maths, no thread):
   - `CorrespondencePickingPage` → `ImagePointPickerWidget.clicked` → `point_from_click` → `save_picks`;
   - then `align_ottica_group(picks)` (geometry.umeyama_sim3) → residuals shown; `reference_cloud_overlay` per Ottica; optional `show_merged_cloud()`;
   - `MetricScalePage` → `apply_metric_scale` → `save_measurements`;
   - `FloorLevellingPage` → `find_floor_candidates` / `level_from_floor_clicks` → `level_floor`; `choose_origin_camera`;
   - `RigSummaryPage` → `write_rig()` → `CameraRig.save`.

#### Recording
- `MainWindow._push_snapshot_to_rec` → queue `(snapshot, aligner_enabled)` (full queue → `worker.dropped += 1`) → `RecordingWorker` → `RecordingFileWriter.write_snapshot(snapshot, aligner_enabled, worker.dropped)` → `<camera_id>.yuv/.csv`, `snapshots.csv`; at stop `close()` → recording.json.

#### Recording → TMIV
1. `RecordingSelectionPage`:
   - `RecordingFolder(path).find_issues(settings)` + `check_recording_against_rig(recording, CameraRig.load(...))` → warnings;
   - camera defaults from `RigCameraChoices.load(rig_path)`; `estimate_disk_and_time(...)` shown;
   - the user picks the clip and cameras.
2. `StepRunnerThread` → `RecordingDepthStep.run_all(progress)`:
   - `DepthFolder.save_rig_copy(rig_path)` (4.1.7);
   - `build_timeline` (`RecordingFolder.read_snapshot_log` → `RecordingTimeline`);
   - `check_cameras_not_moved` (`RawI420Video.read_bgr` + `CameraImagePreparer` + `measure_camera_movement`);
   - per camera:
     - `estimate_depth` (prepare → `ModelAdapter` + `ExternalToolRunner` → `DepthPrediction`, in chunks; skipped if the raw input hash matches);
     - `fit_and_stabilize` (`build_reference_depth`, `find_static_pixels`, `fit_depth_scale`, `build_background_texture`, `build_background_depth`, `DepthStabilizer`) → `DepthFolder`;
   - `write_report`.
3. `DepthReviewPage` reads `DepthFolder` (report, previews, warnings).
4. `StepRunnerThread` → `TmivExportStep.run_all(progress)`:
   - reads `DepthFolder` (`load_rig`, `load_timeline`, `model_record`) + `RecordingFolder`;
   - uses the tmiv functions;
   - writes `TmivExportFolder`;
   - `TmivConfigTemplates` fills the configs.
5. `TmivEncodePage`:
   - optional `run_synthetic_tmiv_test` / `run_leave_one_out` (5.6.3 → `RigCameraChoices.save`);
   - then `TmivEncodingPipeline.run()` → `ExternalToolRunner` (via the `TmivEncodeWorker` wrapper).

```mermaid
flowchart LR
  subgraph Shared
    CS[CameraSettings] --> CIP[CameraImagePreparer]
    ETR[ExternalToolRunner]
    MA[ModelAdapter ×4] --> ETR
    WC[WorkflowController] --> SRT[StepRunnerThread]
  end
  IT[IntrinsicsToolWindow] --> LP[(lens_profiles/)]
  LP --> CIP
  PCW[PoseCalibrationWindow] --> WC
  SRT --> CAP[CameraCaptureStep] --> PCSF[(pose_calibration_sessions/)]
  SRT --> EST[PoseDepthEstimationStep] --> MA
  EST --> PCSF
  PCW --> ALN[RigAlignmentStep] --> RIG[(rig.json CameraRig)]
  CH[(rig_camera_choices.json)] --> RDS
  REC[RecordingWorker] --> RFW[RecordingFileWriter] --> RF[(recordings/rec/)]
  RTW[RecordingToTmivWindow] --> WC
  SRT --> RDS[RecordingDepthStep]
  RF --> RDS
  RIG --> RDS
  RDS --> MA
  RDS --> DF[(depth/)]
  SRT --> TES[TmivExportStep]
  DF --> TES --> TEF[(tmiv_export/)]
  TEF --> TEP[TmivEncodingPipeline] --> ETR
  TEP -. 5.6.3 .-> CH
```

### Later (not now)
- Test the workflow: the depth models on a real clip (E0 is done; DAP to test on the lab PC first).


---

## Concrete signatures and call traces, blocks 0–5 (logical check 2026-12-10, revised the same day after a consistency review; user approval pending; nothing built)

Companion to architecture-final-v1.md. Types: `Path`; `np.ndarray` with its shape in comments; `CameraId = str`.
Section 3 lists what the checks found and changed (★ in the code = first check).

**Pixel conventions in signatures (binding):**
- `PixelCentres = np.ndarray  # (N, 2) float64 (u, v), pixel-centre coordinates: pixel i spans [i, i+1], centre i+0.5`
- `PixelIndices = np.ndarray  # (N, 2) int (column, row) array indices`
- Every signature that takes or returns pixels names one of the two. Clicks, picks, intrinsics and record mappings use pixel centres; masks and array lookups use indices (`index = floor(centre)`).

### 1. Signatures

#### Shared
```python
# progress.py
class ProgressReporter(Protocol):
    def __call__(self, pct: int, msg: str) -> None: ...   # 0..100
    def log(self, line: str) -> None: ...                 # one raw output line (e.g. from ExternalToolRunner)

# camera_stream.py — matched structurally by the EXISTING RtpCameraStream and NdiCameraStream
class CameraStream(Protocol):
    camera_id: str
    name: str
    def get_buffer_snapshot(self) -> list[TimestampedFrame]: ...   # existing gst_camera_stream.TimestampedFrame

# step_folder.py
class StepFolder(Protocol):
    path: Path
    @classmethod
    def open(cls, path: Path) -> "StepFolder": ...
    def completed_steps(self) -> list[str]: ...
    def archive_outputs_after(self, step_id: str) -> None: ...     # moves later outputs to _discarded/

# camera_settings.py
@dataclass
class CameraSettings:
    camera_id: str; name: str; model: str; protocol: str      # "rtsp" | "ndi"
    projection: str                                              # "perspective" | "equirect" | "equirect_stereo_tb"
    resolution: tuple[int, int]; flip: bool; stereo_eye: str | None
    lat_top_deg: float; lat_bottom_deg: float; ndi_bandwidth: str | None
    lens_profile_path: Path | None
    static_mask_path: Path | None                                # static_masks/<camera_id>.png, source resolution
    def preparation_fingerprint(self) -> str: ...                # hash of the fields (and mask/profile files) that change pixels
def load_camera_settings(config: dict) -> dict[CameraId, CameraSettings]: ...

# image_preparation.py
@dataclass
class PreparationTarget:
    kind: str                                  # "full_resolution" | "model_input"
    model_size: tuple[int, int] | None         # (W, H) of the model input
    crop_to_aspect: bool                       # crop symmetrically to the model's aspect (VGGT, VDA)
    stretch_eye_to_2_1: bool                   # Suometry for RePer360 / PanoVGGT
FULL_RESOLUTION = PreparationTarget("full_resolution", None, False, False)
@dataclass
class ImagePreparationRecord:
    camera_id: str; source_size: tuple[int, int]
    eye_rows: tuple[int, int] | None           # rows of the chosen eye in the stored (flipped) frame; source of write_texture_video's eye_rows
    crop_box: tuple[int, int, int, int]; output_size: tuple[int, int]
    scale_x: float; scale_y: float; undistorted: bool
    def output_to_source_pixel(self, uv: PixelCentres) -> PixelCentres: ...
    def source_to_output_pixel(self, uv: PixelCentres) -> PixelCentres: ...
@dataclass
class PreparedImage:
    image_bgr: np.ndarray       # (H, W, 3) uint8
    valid_mask: np.ndarray      # (H, W) bool, indexed by PixelIndices: pole, base, timestamp, static masks
    record: ImagePreparationRecord
class CameraImagePreparer:
    def __init__(self, settings: CameraSettings, static_mask: np.ndarray | None = None,
                 lens_profile: "CameraIntrinsicsProfile | None" = None): ...
    def prepare(self, frame_bgr: np.ndarray, target: PreparationTarget) -> PreparedImage: ...
def load_static_mask(settings: CameraSettings) -> np.ndarray | None: ...   # (H, W) bool at source resolution
def save_static_mask(settings: CameraSettings, mask: np.ndarray) -> Path: ...

# geometry.py (plain functions; only the ones with a pixel argument are spelled out)
def unproject_erp(pixel_centres: PixelCentres, width: int, height: int,
                  lat_range_deg: tuple[float, float]) -> np.ndarray: ...   # (N, 3) unit rays, OpenCV axes. Replaces views.erp_pixels_to_rays (±90° only)
def unproject_perspective(pixel_centres: PixelCentres, intrinsics: dict) -> np.ndarray: ...  # (N, 3) rays with z = 1
def model_intrinsics_to_full_resolution(intrinsics_model: np.ndarray, record: ImagePreparationRecord) -> dict: ...  # 2.5: fx, fy, cx, cy (i+0.5) at source resolution

# camera_rig.py
@dataclass
class DepthReference:
    estimation_folder: Path; group_name: str           # → GroupEstimation.load(estimation_folder, group_name)
    index_in_group: int; depth_kind: str
    model_record: ImagePreparationRecord; to_metres: float
    metric_depth_p1: float; metric_depth_p99: float
@dataclass
class CameraRigEntry:
    camera_id: str; name: str; projection: str
    preparation_fingerprint: str
    texture_resolution: tuple[int, int]   # what TMIV gets (Suometry: one eye, W×H/2)
    source_resolution: tuple[int, int]    # the stream frame as stored by the app
    intrinsics: dict | None          # fx, fy, cx, cy (pixel centres, i+0.5) at texture resolution, source
    lat_range_deg: tuple[float, float] | None
    camera_to_world: np.ndarray      # (4, 4) metres, OpenCV camera axes
    depth_reference: DepthReference
    valid_mask_path: Path
    calibration_still_path: Path     # ★ needed by 4.3 and 4.7 (block 4 compares against the still)
@dataclass
class CameraRig:
    session_id: str; floor_z: float; reference_camera_id: str
    cameras: list[CameraRigEntry]; alignment: dict
    def entry(self, camera_id: CameraId) -> CameraRigEntry: ...
    @classmethod
    def load(cls, path: Path) -> "CameraRig": ...
    def save(self, path: Path) -> None: ...
@dataclass
class CameraChoice:
    included: bool; reason: str; date: str; source: str       # source = "leave-one-out 5.6.3" (or "user")
@dataclass
class RigCameraChoices:                                       # rig_camera_choices.json next to rig.json; rig.json is never rewritten
    choices: dict[CameraId, CameraChoice]
    @staticmethod
    def path_for(rig_path: Path) -> Path: ...
    @classmethod
    def load(cls, rig_path: Path) -> "RigCameraChoices": ...  # missing file = every camera included
    def save(self, rig_path: Path) -> None: ...
    def is_included(self, camera_id: CameraId) -> bool: ...

# external_tool_runner.py
class ExternalToolRunner:
    def run(self, command: list[str], working_folder: Path,
            on_output_line: Callable[[str], None] | None = None,   # usually progress.log
            extra_environment: dict[str, str] | None = None) -> int: ...  # returns the exit code
    def cancel(self) -> None: ...

# models/model_environment.py
@dataclass
class ModelEnvironmentSettings:
    model_name: str              # "panovggt" | "vggt" | "reper360" | "video_depth_anything"
    python_executable: Path      # the env's python.exe (or conda_env_name + "conda run")
    conda_env_name: str | None
    repository_folder: Path; checkpoint_path: Path
    def command_prefix(self) -> list[str]: ...  # ["conda","run","-n",env,"--no-capture-output","python"] or [python_executable]
@dataclass
class EnvironmentCheckResult:
    ok: bool; torch_version: str; cuda_available: bool; gpu_name: str; gpu_memory_gb: float; messages: list[str]
def check_model_environment(settings: ModelEnvironmentSettings, runner: ExternalToolRunner) -> EnvironmentCheckResult: ...

# models/model_adapters.py
@dataclass
class SceneReconstructionResult:
    image_names: list[str]; camera_to_world: np.ndarray  # (S, 4, 4) model units
    depth: np.ndarray                                    # (S, H, W) float32
    confidence: np.ndarray | None; intrinsics_model: np.ndarray | None   # (S, 3, 3), model pixels, converted to i+0.5
@dataclass
class DepthPrediction:
    frame_names: list[str]; depth_metres: np.ndarray     # (S, H, W) float32; NaN where the raw saturation cut applies
    depth_kind: str; output_type: str
    warnings: list[str]                                  # e.g. "max_memory_allocated > VRAM" from the runner
class ModelAdapter:
    output_type: str            # "metric_depth" | "depth_up_to_scale" | "affine_disparity" | "pose_and_depth"
    depth_kind: str             # "radial" | "planar"
    def __init__(self, environment: ModelEnvironmentSettings): ...
    def preparation_target(self) -> PreparationTarget: ...
    def write_inputs(self, images: list[PreparedImage], names: list[str], input_folder: Path) -> None: ...  # PNG folder, images only
    def build_command(self, input_folder: Path, output_folder: Path) -> list[str]: ...
    def working_folder(self) -> Path: ...                # ★ VDA loads ./checkpoints relative to cwd
    def read_outputs(self, output_folder: Path, names: list[str]) -> SceneReconstructionResult | DepthPrediction: ...
class PanoVGGTAdapter(ModelAdapter):                     # read_outputs → SceneReconstructionResult; radial
    output_type = "pose_and_depth"; depth_kind = "radial"
class VGGTAdapter(ModelAdapter):                         # read_outputs → SceneReconstructionResult; planar
    output_type = "pose_and_depth"; depth_kind = "planar"
class RePer360Adapter(ModelAdapter):                     # thin runner model_runners/run_reper360.py; ×10; raw ≥ 0.95 → NaN BEFORE scaling
    output_type = "metric_depth"; depth_kind = "radial"; RAW_SATURATION = 0.95
class VideoDepthAnythingAdapter(ModelAdapter):           # thin runner model_runners/run_video_depth_anything.py; PNG folder → npz "depths"; vitl fp16 input_size 392
    output_type = "metric_depth"; depth_kind = "planar"

# workflow/
class StepState(Enum): LOCKED, AVAILABLE, RUNNING, COMPLETED, STALE
@dataclass
class WorkflowStep:
    step_id: str; title: str; required_inputs: Callable[[], list[Path]]
    produced_outputs: Callable[[], list[Path]]
class WorkflowController(QObject):
    def __init__(self, steps: list[WorkflowStep], folder: StepFolder): ...
    def refresh_states(self) -> dict[str, StepState]: ...   # LOCKED only if a required input file is missing
    def run(self, step_id: str, job: Callable[[ProgressReporter], object]) -> None: ...  # starts StepRunnerThread
    def cancel(self) -> None: ...
    def redo(self, step_id: str) -> None: ...               # folder.archive_outputs_after(step_id)
class StepRunnerThread(QThread):
    progress = pyqtSignal(int, str); log_line = pyqtSignal(str)
    finished_with = pyqtSignal(object); failed = pyqtSignal(str)
    def __init__(self, job: Callable[[ProgressReporter], object]): ...   # builds a ProgressReporter that emits progress / log_line
```

#### Block 0 — intrinsics
```python
@dataclass
class CameraIntrinsicsProfile:
    camera_id: str; resolution: tuple[int, int]; fx: float; fy: float
    cx: float; cy: float                        # pixel centres (i+0.5)
    distortion: list[float]; source: str        # "checkerboard" | "manual"
    @classmethod
    def load(cls, path: Path) -> "CameraIntrinsicsProfile": ...
    def save(self, path: Path) -> None: ...
class CheckerboardIntrinsicsCalibrator:          # reuses the moved pattern.py / parameter_engine intrinsic code
    def __init__(self, settings: CameraSettings, board_size: tuple[int, int], square_mm: float): ...
    def add_view(self, frame_bgr: np.ndarray) -> bool: ...      # True if the board was found
    def solve(self) -> tuple[CameraIntrinsicsProfile, float]: ...  # profile (cx, cy converted to i+0.5) + RMS reprojection error
class IntrinsicsToolWindow(QWidget):
    def __init__(self, streams: dict[CameraId, CameraStream], settings: dict[CameraId, CameraSettings],
                 parent: QWidget | None = None): ...
```

#### Blocks 1–3 — pose calibration
```python
class PoseCalibrationSessionFolder:              # implements StepFolder
    path: Path
    @classmethod
    def create(cls, root: Path) -> "PoseCalibrationSessionFolder": ...
    @classmethod
    def open(cls, path: Path) -> "PoseCalibrationSessionFolder": ...
    def frame_path(self, camera_id) -> Path; def estimation_folder(self) -> Path
    def alignment_folder(self) -> Path; def rig_path(self) -> Path
    def picks_path(self) -> Path; def measurements_path(self) -> Path       # alignment/picks.json, alignment/measurements.json
    def write_session_json(self, cameras: list[CameraSettings], timestamps: dict) -> None: ...
    def completed_steps(self) -> list[str]; def archive_outputs_after(self, step_id: str) -> None

class CameraCaptureStep:
    def __init__(self, streams: dict[CameraId, CameraStream], settings: dict[CameraId, CameraSettings],
                 session: PoseCalibrationSessionFolder): ...
    def check_streams(self, camera_ids: list[CameraId]) -> list[str]: ...     # warnings
    def capture(self, camera_ids: list[CameraId], countdown_s: float, progress: ProgressReporter) -> list[str]: ...

@dataclass
class GroupEstimation:
    group_name: str; camera_ids: list[CameraId]; camera_to_world: np.ndarray  # (S,4,4)
    depth: np.ndarray; confidence: np.ndarray | None; valid: np.ndarray
    records: list[ImagePreparationRecord]; intrinsics_full: dict[CameraId, dict]; depth_kind: str
    def save(self, folder: Path) -> None: ...
    @classmethod
    def load(cls, folder: Path, group_name: str) -> "GroupEstimation": ...

class PoseDepthEstimationStep:
    def __init__(self, session: PoseCalibrationSessionFolder, settings: dict[CameraId, CameraSettings],
                 adapters: dict[str, ModelAdapter], runner: ExternalToolRunner): ...
    def estimate_group(self, group_name: str, progress: ProgressReporter) -> GroupEstimation: ...
    def build_agreement_map(self, panorama_group: GroupEstimation) -> None: ...   # DEFERRED (user 2026-12-10): v1 returns None = weight 1
    def write_report(self) -> Path: ...

@dataclass
class CorrespondencePick:
    point_label: str                 # "P1", "P2"… same label in both pickings
    camera_id: CameraId
    pixel_full_res: tuple[float, float]   # pixel-centre coordinates at source resolution
    point_group_units: np.ndarray    # (3,)
@dataclass
class TapeMeasurement:
    kind: str            # "points" | "cameras"
    first: str; second: str          # point labels or camera ids
    metres: float; role: str         # "fit" | "check"
@dataclass
class AlignmentResult:
    scale: float; rotation: np.ndarray; translation: np.ndarray       # Sim3 Ottica group → reference (s_g, R_g (3,3), t_g (3,))
    residuals_by_label: dict[str, float]                              # % of the reference median camera-to-point distance
    residuals_by_camera: dict[CameraId, float]; flagged_labels: list[str]
    refined_with_icp: bool; warnings: list[str]
@dataclass
class ScaleResult:
    metres_per_unit: float                       # k = exp(mean log(D/d)) over the fit measurements
    median_ratio: float                          # cross-check
    deviation_by_measurement: dict[str, float]   # % per measurement (fit and check)
    check_passed: bool | None; warnings: list[str]
@dataclass
class PlaneCandidate:
    normal: np.ndarray; offset: float            # n·x + offset = 0, n oriented with n·up > 0
    inlier_count: int; below_cameras: bool; source: str   # "ransac" | "clicks"

class RigAlignmentStep:
    def __init__(self, session: PoseCalibrationSessionFolder): ...     # loads both GroupEstimations
    def point_from_click(self, point_label: str, camera_id: CameraId,
                         pixel_full_res: tuple[float, float]) -> CorrespondencePick | str: ...   # pixel centres; str = the reason it was refused
    def save_picks(self, reference_picks: list[CorrespondencePick], ottica_picks: list[CorrespondencePick]) -> None: ...
    def load_picks(self) -> tuple[list[CorrespondencePick], list[CorrespondencePick]]: ...
    def align_ottica_group(self, reference_picks, ottica_picks) -> AlignmentResult: ...   # Sim3 + residuals
    def refine_with_icp(self) -> AlignmentResult: ...
    def reference_cloud_overlay(self, ottica_camera_id: CameraId) -> np.ndarray: ...      # (H, W, 3) BGR: reference cloud projected into the Ottica image
    def show_merged_cloud(self) -> None: ...                                              # Open3D window, viewing only (frustums)
    def apply_metric_scale(self, measurements: list[TapeMeasurement]) -> ScaleResult: ...
    def save_measurements(self, measurements: list[TapeMeasurement]) -> None: ...
    def load_measurements(self) -> list[TapeMeasurement]: ...
    def find_floor_candidates(self) -> list[PlaneCandidate]: ...
    def level_from_floor_clicks(self, clicks: list[tuple[CameraId, tuple[float, float]]]) -> PlaneCandidate: ...  # ≥ 3 pixel centres
    def level_floor(self, plane: PlaneCandidate) -> None: ...
    def choose_origin_camera(self, camera_id: CameraId) -> None: ...   # default: the reference Insta, never the Suometry
    def write_rig(self) -> CameraRig: ...                                # also writes report.json, merged.ply

# Qt
class ImagePointPickerWidget(QWidget):
    clicked = pyqtSignal(float, float)            # pixel-centre coordinates at source resolution
    def __init__(self, parent: QWidget | None = None): ...
    def set_image(self, image_bgr: np.ndarray, valid_mask: np.ndarray | None) -> None: ...
    def set_markers(self, markers: list[tuple[str, float, float]]) -> None: ...   # label, u, v
class PoseCalibrationWindow(QMainWindow):
    def __init__(self, streams: dict[CameraId, CameraStream], settings: dict[CameraId, CameraSettings],
                 model_environments: dict[str, ModelEnvironmentSettings], parent: QWidget | None = None): ...
# pages: each __init__(self, step: <the step class it drives>, controller: WorkflowController, parent=None)
```

#### Recorder
```python
@dataclass
class RecordedCameraInfo:                          # spec R5, per camera
    camera_id: CameraId; name: str; model: str; projection: str
    resolution: tuple[int, int]; flip: bool; stereo_eye: str | None
    ndi_bandwidth: str | None; preparation_fingerprint: str
    video_file: str; log_file: str; frame_count: int
    flagged: list[str]                             # frame-size change, reconnect…
@dataclass
class RecordingManifest:                           # recording.json, spec R5
    format_version: int; start_time: str; stop_time: str
    snapshot_count: int; dropped_total: int; reference_camera_id: CameraId
    aligner_offsets: list[dict]                    # at start and at each recalibration: {time, offsets, delays}
    cameras: dict[CameraId, RecordedCameraInfo]
class RecordingFileWriter:
    FORMAT_VERSION = 2
    def __init__(self, folder: Path, cameras: list[CameraSettings], aligner: StreamAligner): ...
    def write_snapshot(self, snapshot: AlignedSnapshot, aligner_enabled: bool,
                       dropped_total: int) -> bool: ...   # False while waiting for all cameras; dropped_before = dropped_total − last total
    def note_aligner_recalibration(self, offsets: dict, delays: dict) -> None: ...
    def close(self) -> RecordingManifest: ...
class RawI420Video:
    def __init__(self, path: Path, width: int, height: int): ...
    frame_count: int
    def read_bgr(self, index: int) -> np.ndarray: ...
    def read_planes(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
@dataclass
class SnapshotLogRow:
    row: int; reference_ntp: float; aligner_enabled: bool; dropped_before: int
    camera_ntp: dict[CameraId, float]; residual_ms: dict[CameraId, float]; repeated: dict[CameraId, bool]
@dataclass
class CameraLogRow: frame_idx: int; ntp_timestamp: float; mean_luma: float; repeated: bool
@dataclass
class RecordingIssue: camera_id: CameraId | None; message: str; excludes_camera: bool
class RecordingFolder:
    def __init__(self, path: Path): ...  # requires recording.json (no legacy support)
    path: Path
    manifest: RecordingManifest
    def camera_ids(self) -> list[CameraId]: ...
    def open_video(self, camera_id) -> RawI420Video: ...
    def read_snapshot_log(self) -> list[SnapshotLogRow]: ...
    def read_camera_log(self, camera_id) -> list[CameraLogRow]: ...   # <camera_id>.csv
    def find_issues(self, settings: dict[CameraId, CameraSettings]) -> list[RecordingIssue]: ...
```

#### Block 4 — depth
```python
@dataclass
class DepthJobSettings: clip_start_s: float; clip_end_s: float; camera_ids: list[CameraId]   # defaults: RigCameraChoices
def check_recording_against_rig(recording: RecordingFolder, rig: CameraRig) -> list[RecordingIssue]: ...
@dataclass
class DiskAndTimeEstimate: disk_bytes: int; seconds: float; per_camera: dict[CameraId, tuple[int, float]]
def estimate_disk_and_time(recording: RecordingFolder, rig: CameraRig, job: DepthJobSettings,
                           seconds_per_frame: dict[str, float]) -> DiskAndTimeEstimate: ...   # 4.1.6; E0 timings per model
@dataclass
class RecordingTimeline:
    fps: int; tick_times: np.ndarray                  # (T,) reference_ntp
    frame_index: dict[CameraId, np.ndarray]           # (T,) frame index into the .yuv
    is_repeat: dict[CameraId, np.ndarray]             # (T,) bool: same frame as the previous tick
    camera_rates: dict[CameraId, float]; sync_quality_ms: np.ndarray
    @classmethod
    def build_from(cls, rows: list[SnapshotLogRow], job: DepthJobSettings) -> "RecordingTimeline": ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "RecordingTimeline": ...
@dataclass
class CameraMovement:
    camera_id: CameraId; projection: str
    rotation_deg: float | None                        # panorama: rotation fit from matched rays
    shift_px: float | None                            # perspective: homography shift
    match_count: int; moved: bool                     # moved = above 0.3° / 2 px (a warning only)
    message: str
def measure_camera_movement(still: PreparedImage, frame: PreparedImage, projection: str) -> CameraMovement: ...
@dataclass
class ReferenceDepth: depth_metres: np.ndarray; weight: np.ndarray   # both (H, W) on the target (model) grid
def build_reference_depth(entry: CameraRigEntry, target_grid_record: ImagePreparationRecord,
                          agreement_weight: np.ndarray | None, floor_z: float) -> ReferenceDepth: ...
    # loads GroupEstimation.load(entry.depth_reference.estimation_folder, entry.depth_reference.group_name);
    # pose from entry.camera_to_world; agreement_weight None = 1 (deferred)
def find_static_pixels(frame_gray: np.ndarray, background_gray: np.ndarray, valid: np.ndarray,
                       depth_window: np.ndarray,       # (2k+1, H, W) predicted depth around the tick (±2 ticks)
                       weight: np.ndarray,             # (H, W) reference weight; static needs weight > 0
                       ncc_threshold: float = 0.9, max_depth_change: float = 0.03) -> np.ndarray: ...  # (H, W) bool
@dataclass
class DepthScaleFit:
    output_type: str; scale: float; shift: float; residual: float; flatness: float
    static_fraction: float; warnings: list[str]       # k outside [0.7, 1.4] → warning only
    def apply(self, predicted: np.ndarray) -> np.ndarray: ...   # → metres (depth: scale·pred; disparity: 1/(scale·pred + shift))
def fit_depth_scale(predicted: np.ndarray, reference: ReferenceDepth, static: np.ndarray,
                    output_type: str) -> DepthScaleFit: ...          # inputs: (N, H, W) samples
@dataclass
class StaticBackground: luma: np.ndarray; depth_metres: np.ndarray; seen_static: np.ndarray   # (H, W) each
def build_background_texture(luma_frames: Sequence[np.ndarray]) -> np.ndarray: ...   # (H, W) uint8 temporal median (every 3rd tick)
def build_background_depth(predicted_frames: Sequence[np.ndarray], fit: DepthScaleFit,
                           static_masks: Sequence[np.ndarray], background_luma: np.ndarray,
                           valid: np.ndarray, reference: ReferenceDepth) -> StaticBackground: ...  # median of fit.apply(pred) over static ticks; never-static → reference
class DepthStabilizer:
    def __init__(self, global_fit: DepthScaleFit, background: StaticBackground,
                 median_moving_pixels: bool,          # 3-tick median on moving pixels (RePer360)
                 saturation_m: float | None): ...     # informational; the raw cut is already applied by the adapter
    def stabilize(self, predicted: np.ndarray, frame_gray: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...  # uses global_fit.apply
def cross_reproject(source: CameraRigEntry, target: CameraRigEntry, source_depth: np.ndarray,
                    source_image: np.ndarray, target_image: np.ndarray) -> dict: ...
def depth_precision_table(near_m: float, distances_m=(1, 3, 5, 10)) -> dict: ...
class DepthFolder:                                    # implements StepFolder
    def __init__(self, recording_folder: Path): ...
    path: Path
    @classmethod
    def open(cls, path: Path) -> "DepthFolder": ...
    def completed_steps(self) -> list[str]; def archive_outputs_after(self, step_id: str) -> None
    def save_rig_copy(self, rig_path: Path) -> None: ...          # copies rig.json → calibration_rig.json + rig_camera_choices.json
    def load_rig(self) -> CameraRig: ...
    def save_timeline(self, t: RecordingTimeline) -> None: ...
    def load_timeline(self) -> RecordingTimeline: ...
    def save_model_record(self, camera_id, record: ImagePreparationRecord) -> None: ...
    def model_record(self, camera_id) -> ImagePreparationRecord: ...   # the 4.4 model-grid record
    def raw_input_hash(self, camera_id) -> str | None; def save_raw_input_hash(self, camera_id, h: str) -> None
    def raw_depth_writer(self, camera_id, shape: tuple[int, int, int]) -> np.memmap: ...   # float16, np.lib.format.open_memmap (.npy with header)
    def final_depth_writer(self, camera_id, shape) -> tuple[np.memmap, np.memmap]: ...     # depth float16, valid bool, open_memmap
    def open_depth(self, camera_id) -> tuple[np.memmap, np.memmap]: ...                    # np.load(mmap_mode="r")
    def save_fit_report(self, report: dict) -> None; def load_fit_report(self) -> dict
class RecordingDepthStep:
    def __init__(self, recording: RecordingFolder, rig: CameraRig, rig_path: Path, depth_folder: DepthFolder,
                 settings: dict[CameraId, CameraSettings], adapters: dict[CameraId, ModelAdapter],
                 runner: ExternalToolRunner, job: DepthJobSettings): ...
    def validate(self) -> list[RecordingIssue]: ...
    def build_timeline(self) -> RecordingTimeline: ...
    def check_cameras_not_moved(self) -> dict[CameraId, CameraMovement]: ...
    def estimate_depth(self, camera_id, progress: ProgressReporter) -> None: ...   # skipped when raw_input_hash matches (resume)
    def fit_and_stabilize(self, camera_id, progress: ProgressReporter) -> DepthScaleFit: ...
    def write_report(self) -> dict: ...
    def run_all(self, progress: ProgressReporter) -> dict: ...   # save_rig_copy, then the order above; per-camera failures become warnings
```

#### Block 5 — TMIV
```python
def opencv_pose_to_tmiv(camera_to_world: np.ndarray) -> tuple[list[float], list[float]]: ...  # position, [yaw, pitch, roll] in degrees
def choose_near(depth: np.memmap, valid: np.memmap, tick_slice: slice) -> float: ...
def depth_to_tmiv_levels(depth_metres: np.ndarray, valid: np.ndarray, near_m: float) -> np.ndarray: ...  # uint16
def build_tmiv_camera(entry: CameraRigEntry, near_m: float) -> dict: ...      # size = entry.texture_resolution
def build_sequence_config(cameras: list[dict], fps: int, frame_count: int, content_name: str) -> dict: ...
def write_texture_video(video: RawI420Video, frame_indices: np.ndarray, eye_rows: tuple[int, int] | None, path: Path) -> None: ...
    # eye_rows = texture_record.eye_rows (pixel indices, even offset)
def upsample_depth_to_texture(depth: np.ndarray, valid: np.ndarray, guide_gray: np.ndarray,
                              model_record: ImagePreparationRecord, texture_record: ImagePreparationRecord) -> tuple[np.ndarray, np.ndarray]: ...
    # mapping through pixel centres (i+0.5)
def write_depth_video(level_frames: Iterable[np.ndarray], path: Path) -> None: ...   # yuv420p16le, UV = 32768
class TmivConfigTemplates:
    def __init__(self, template_folder: Path): ...
    def encoder_config(self, export: "TmivExportFolder", sizes: dict) -> dict: ...
    def multiplexer_config(self, export) -> dict: ...; def decoder_config(self, export) -> dict: ...
class TmivExportFolder:                               # implements StepFolder
    def __init__(self, recording_folder: Path, content_id: str = "T01"): ...
    path: Path
    @classmethod
    def open(cls, path: Path) -> "TmivExportFolder": ...
    def completed_steps(self) -> list[str]; def archive_outputs_after(self, step_id: str) -> None
    def texture_path(self, camera_id, w, h) -> Path; def depth_path(self, camera_id, w, h) -> Path
    def sequence_path(self) -> Path; def config_path(self, name: str) -> Path
    def atlas_folder(self) -> Path; def bitstream_path(self) -> Path
    def save_export_report(self, report: dict) -> None
class TmivExportStep:
    def __init__(self, depth_folder: DepthFolder, recording: RecordingFolder, export: TmivExportFolder,
                 templates: TmivConfigTemplates, settings: dict[CameraId, CameraSettings],
                 camera_ids: list[CameraId]): ...     # rig = depth_folder.load_rig(); timeline = depth_folder.load_timeline()
    def choose_near_per_camera(self) -> dict[CameraId, float]: ...
    def write_camera_parameters(self) -> list[dict]: ...
    def write_textures(self, progress: ProgressReporter) -> None
    def write_depths(self, progress: ProgressReporter) -> None
    def write_configs(self) -> None; def run_all(self, progress: ProgressReporter) -> dict
@dataclass
class TmivToolPaths: encoder: Path; multiplexer: Path; decoder: Path; renderer: Path | None; vvenc: Path
class TmivEncodingPipeline:
    def __init__(self, export: TmivExportFolder, tools: TmivToolPaths, runner: ExternalToolRunner,
                 qp_texture: int = 30, qp_geometry: int = 20): ...
    def run_smoke_test(self, progress: ProgressReporter) -> bool: ...           # 8 frames, through the decoder
    def run_encoder(self, progress: ProgressReporter) -> list[Path]: ...        # the atlas .yuv files (_tex_c##, _geo_c##) in export.atlas_folder()
    def encode_atlases(self, atlases: list[Path], progress: ProgressReporter) -> list[Path]: ...  # VVenC --format yuv420_10
    def run_multiplexer(self, progress: ProgressReporter) -> Path: ...          # test point "R1" ≠ RP0 → export.bitstream_path()
    def run(self, progress: ProgressReporter) -> Path: ...
def run_synthetic_tmiv_test(tools: TmivToolPaths, runner: ExternalToolRunner, work_folder: Path) -> dict: ...
def run_leave_one_out(export: TmivExportFolder, tools: TmivToolPaths, runner: ExternalToolRunner,
                      camera_id: CameraId, ticks: list[int]) -> dict: ...
    # 5.6.3 (Suometry with/without) → RigCameraChoices(...).save(rig_path)
def warp_view_precheck(depth_folder: DepthFolder, rig: CameraRig, source_id, target_id, tick: int) -> dict: ...

# Qt
class RecordingToTmivWindow(QMainWindow):
    def __init__(self, settings: dict[CameraId, CameraSettings], model_environments: dict[str, ModelEnvironmentSettings],
                 tmiv_tools: TmivToolPaths, parent: QWidget | None = None): ...
# pages: each __init__(self, controller: WorkflowController, parent=None); the step objects are created after RecordingSelectionPage
# TmivEncodeWorker (colleague's): thin wrapper, decided 2026-12-10
```

### 2. Call traces

#### A. Pose calibration (PoseCalibrationWindow)
```python
settings = load_camera_settings(load_config_json())
session  = PoseCalibrationSessionFolder.create(ROOT / "pose_calibration_sessions")   # or .open(existing) to resume
runner   = ExternalToolRunner()
controller.run("capture", lambda p: CameraCaptureStep(runtime_streams, settings, session).capture(ids, 10.0, p))
    # inside: frame = stream.get_buffer_snapshot()[-1].frame.copy(); cv2.imwrite(session.frame_path(id), frame)
estimation = PoseDepthEstimationStep(session, settings,
                {"panorama": PanoVGGTAdapter(envs["panovggt"]), "ottica": VGGTAdapter(envs["vggt"])}, runner)
controller.run("estimate", lambda p: [estimation.estimate_group(g, p) for g in ("panorama", "ottica")])
    # inside estimate_group:
    #   prepared = [CameraImagePreparer(settings[id], load_static_mask(settings[id]), profile).prepare(cv2.imread(path), adapter.preparation_target()) for id in group]
    #   adapter.write_inputs(prepared, ids, in_dir)
    #   runner.run(adapter.build_command(in_dir, out_dir), adapter.working_folder(), on_output_line=p.log)
    #   result = adapter.read_outputs(out_dir, ids)          → SceneReconstructionResult
    #   intrinsics_full = profile or model_intrinsics_to_full_resolution(result.intrinsics_model[i], prepared[i].record)
    #   GroupEstimation(..., result.camera_to_world, result.depth, ...).save(session.estimation_folder())
    #   agreement map: deferred (None)
alignment = RigAlignmentStep(session)                       # GUI thread, fast maths
pick = alignment.point_from_click("P1", "insta360_pro2_1", (1932.5, 811.5))   # from ImagePointPickerWidget.clicked (pixel centres)
alignment.save_picks(reference_picks, ottica_picks)
result = alignment.align_ottica_group(reference_picks, ottica_picks)
overlay = alignment.reference_cloud_overlay("ottica_1")
scale  = alignment.apply_metric_scale([TapeMeasurement("points", "P1", "P4", 3.215, "fit"), ...])
alignment.level_floor(alignment.find_floor_candidates()[0])   # or level_from_floor_clicks([...3 clicks])
alignment.choose_origin_camera("insta360_pro2_1")
rig = alignment.write_rig()                                 # → session.rig_path()
```

#### B. Recording (existing MainWindow + RecordingWorker)
```python
writer = RecordingFileWriter(record_dir, [settings[s.camera_id] for s in runtime.streams], runtime.aligner)
worker = RecordingWorker(queue, writer)                 # ★ the constructor changes: it takes the writer instead of rec_paths/csv_paths
# MainWindow._push_snapshot_to_rec: queue.put_nowait((copied, aligner_enabled)); on queue.Full: worker.dropped += 1 (gui.py:1000)
# RecordingWorker.run: while (item := queue.get()) is not None: snap, enabled = item; writer.write_snapshot(snap, enabled, self.dropped)
# on stop: manifest = writer.close()
```

#### C. Recording → TMIV (RecordingToTmivWindow)
```python
recording = RecordingFolder(path, settings); rig = CameraRig.load(rig_path)
issues = recording.find_issues(settings) + check_recording_against_rig(recording, rig)   # shown, never blocking
choices = RigCameraChoices.load(rig_path)                                                # Suometry default from 5.6.3
job = DepthJobSettings(clip_start_s=5.0, clip_end_s=35.0,
                       camera_ids=[c for c in recording.camera_ids() if choices.is_included(c)])   # user can override (warning)
estimate = estimate_disk_and_time(recording, rig, job, seconds_per_frame={"reper360": 0.52, "video_depth_anything": 0.155})
envs = {name: ModelEnvironmentSettings(**cfg) for name, cfg in config["model_environments"].items()}
for env in (envs["reper360"], envs["video_depth_anything"]):
    check = check_model_environment(env, runner)        # shown on RecordingSelectionPage
adapters = {cid: RePer360Adapter(envs["reper360"]) if rig.entry(cid).projection.startswith("equirect")
                 else VideoDepthAnythingAdapter(envs["video_depth_anything"]) for cid in job.camera_ids}
depth_folder = DepthFolder(recording.path)
step = RecordingDepthStep(recording, rig, rig_path, depth_folder, settings, adapters, runner, job)
controller.run("depth", step.run_all)
    # run_all:
    #   depth_folder.save_rig_copy(rig_path)            (4.1.7)
    #   timeline = step.build_timeline()                 → RecordingTimeline.build_from(recording.read_snapshot_log(), job); depth_folder.save_timeline
    #   step.check_cameras_not_moved()                   → still = preparer.prepare(cv2.imread(entry.calibration_still_path), adapter.preparation_target())
    #                                                       frame = preparer.prepare(video.read_bgr(timeline.frame_index[cid][0]), adapter.preparation_target())
    #                                                       measure_camera_movement(still, frame, entry.projection)
    #   for cid in job.camera_ids:
    #     step.estimate_depth(cid):
    #        if depth_folder.raw_input_hash(cid) == hash(inputs): skip   (resume)
    #        for chunk in chunks(timeline, cid, adapter):      # RePer360: ~200 frames; VDA: the whole clip (temporal windows)
    #           frames = [preparer.prepare(video.read_bgr(i), adapter.preparation_target()) for i in unique_indices]
    #           depth_folder.save_model_record(cid, frames[0].record)
    #           adapter.write_inputs(frames, names, in_dir); runner.run(adapter.build_command(in_dir, out_dir), adapter.working_folder(), p.log)
    #           prediction = adapter.read_outputs(out_dir, names); raw[chunk_ticks] = prediction.depth_metres (repeats copied; RePer360 cut already applied on raw)
    #        depth_folder.save_raw_input_hash(cid, hash(inputs))
    #     step.fit_and_stabilize(cid):
    #        reference = build_reference_depth(entry, depth_folder.model_record(cid), None, rig.floor_z)
    #        luma_bg = build_background_texture(luma of every 3rd tick)
    #        samples = 50 non-repeated ticks; static = find_static_pixels(gray_t, luma_bg, valid, raw[t-2:t+3], reference.weight)
    #        fit = fit_depth_scale(raw[samples], reference, static, adapter.output_type)
    #        background = build_background_depth(raw[every 3rd tick], fit, static masks, luma_bg, valid, reference)
    #        stabilizer = DepthStabilizer(fit, background, median_moving_pixels=isinstance(adapter, RePer360Adapter),
    #                                     saturation_m=9.5 if isinstance(adapter, RePer360Adapter) else None)
    #        for t in ticks: depth[t], valid[t] = stabilizer.stabilize(raw[t], gray_t, prepared_valid)
    #   step.write_report()                              → cross_reproject(...) on 5 ticks, depth_precision_table, warnings
export = TmivExportFolder(recording.path)
export_step = TmivExportStep(depth_folder, recording, export, TmivConfigTemplates(APP / "tmiv" / "templates"), settings, job.camera_ids)
controller.run("export", export_step.run_all)
    # rig = depth_folder.load_rig(); timeline = depth_folder.load_timeline()
    # near = export_step.choose_near_per_camera()       (choose_near per camera)
    # cams = [build_tmiv_camera(rig.entry(c), near[c]) for c in camera_ids]
    # json.dump(build_sequence_config(cams, timeline.fps, len(ticks), "T01"), export.sequence_path())
    # texture_record = CameraImagePreparer(settings[c]).prepare(first_frame, FULL_RESOLUTION).record
    # write_texture_video(recording.open_video(c), timeline.frame_index[c], texture_record.eye_rows, export.texture_path(c, w, h))
    # for t: d, v = upsample_depth_to_texture(depth[t], valid[t], guide, depth_folder.model_record(c), texture_record)
    #        level = depth_to_tmiv_levels(d, v, near[c]) → write_depth_video(..., export.depth_path(c, w, h))
    # templates.encoder_config / multiplexer_config / decoder_config → export.config_path(...)
pipeline = TmivEncodingPipeline(export, TmivToolPaths(**config["tmiv"]), runner)
# who runs pipeline.run_smoke_test(p) then pipeline.run(p) in a thread: TmivEncodeWorker (thin wrapper) runs them
```

### 3. What the checks found and changed

#### First check (★, 2026-12-10)
1. **`CameraRigEntry.calibration_still_path` was missing.** Block 4 compares against the calibration still (4.3, 4.7) but had no path to it.
2. **`ModelAdapter.working_folder()`:** VDA loads `./checkpoints/...` relative to the working folder, so commands must run from the repo root.
3. **The `RecordingWorker` constructor changes** (it takes a writer). `MainWindow._on_record_toggle` builds the writer. (Full list of changed existing signatures: "Changes to existing code" above.)
4. **VDA chunks must be the whole clip:** VDA's temporal consistency only holds inside one call. RePer360 can use any chunk size.
5. **The background texture** reads the luma of the whole clip. Every 3rd tick keeps memory bounded (900 × 1280×720 bytes ≈ 0.8 GB at full rate).
6. **VDA input — CLOSED (user 2026-12-10, decision #30):** the CLI only takes a video and writes a .ply per frame plus two mp4s. Decision: the thin runner `model_runners/run_video_depth_anything.py` on a PNG folder → npz key `depths` (vitl, fp16, input_size 392). RePer360 also uses a thin runner (`model_runners/run_reper360.py`). Both are the accepted exception to design rule 5.

#### Consistency review (revised 2026-12-10)
- `ProgressReporter` defined (callable(pct, msg) + log(line)) and used everywhere instead of `ProgressCallback`/untyped `progress`.
- New dataclasses: `CameraMovement`, `AlignmentResult`, `ScaleResult`, `PlaneCandidate`, `RecordingManifest`, `RecordedCameraInfo`, `CameraLogRow`, `DiskAndTimeEstimate`, `RigCameraChoices`/`CameraChoice`; `RecordingFolder.path`.
- `CameraStream` Protocol (camera_id, name, get_buffer_snapshot) matches the existing stream classes.
- `ModelAdapter`: `__init__(environment)`, `preparation_target()`, `output_type`/`depth_kind` on the base, typed `read_outputs`.
- `CorrespondencePick.point_label`.
- `DepthFolder.load_rig()`, `load_timeline()`, `model_record(camera_id)`; `save_rig_copy` called first in `run_all` (4.1.7); `TmivExportStep` reads through them. Texture record = `prepare(..., FULL_RESOLUTION).record`; `eye_rows` come from it.
- Agreement map deferred (None). `DepthReference` stores the estimation folder + group_name.
- `build_reference_depth`: duplicated camera_to_world argument dropped; `model_record` argument renamed `target_grid_record`.
- `DepthScaleFit.apply(pred)` → metres, used by the background depth and the stabilizer.
- `build_static_background` split into `build_background_texture` and `build_background_depth`; `find_static_pixels` gets `depth_window` and `weight`.
- `CameraRigEntry.texture_resolution` + `source_resolution` (replaces `resolution`).
- Pixel conventions stated in every pixel signature; `geometry.unproject_erp(pixel_centres, width, height, lat_range)` instead of `views.erp_pixels_to_rays` (±90° only) for the Suometry.
- `.npy` memmaps via `np.lib.format.open_memmap`.
- Recorder: queue item `(snapshot, aligner_enabled)`; the writer computes the drop delta from `worker.dropped`.
- Renames: `TmivExportStep.choose_range` → `choose_near_per_camera`; `DepthStabilizer.per_frame_model` → `median_moving_pixels` + `saturation_m`.
- `StepFolder` interface for the session, depth and export folders (`PoseCalibrationSessionFolder.open` added).
- Block 3: picks/measurements save+load, reference-cloud overlay, merged-cloud view, `level_from_floor_clicks`, `choose_origin_camera`.
- `rig_camera_choices.json` read/write; resume by input hash (4.5); `estimate_disk_and_time` (4.1.6); `model_intrinsics_to_full_resolution` (2.5); static masks in `static_masks/<camera_id>.png` via `CameraSettings.static_mask_path`.
- `TmivExportFolder.atlas_folder()`, `bitstream_path()`; Qt window/page constructors; `ImagePointPickerWidget.clicked`.
- Existing-code changes listed (RecordingWorker, NdiCameraStream flip R7, MainWindow, the move then removal of `calibration/` incl. `CalibrationWindow`/`ParameterFindingEngine`).
- Colleague's TmivEncodeWorker: decided 2026-12-10, see the Changes-to-existing-code section.


---

## F. Blocks 1-3 spec (Capture, Estimate, Alignment)

Superseded details (cleaned up in the text 2026-12-10): picking = 2D image picking (decided; Open3D only for viewing, no `_cloud.ply`); the Suometry eye is a full sphere with a pole mask, so NO padding, no ceiling band, no pad_top/pad_bottom; the Ottica stream is 1280×720 (not 3806×2160); models run via existing CLIs or thin runners, with app-side adapters. Class and file names follow section E.
Old name → new name: `calibration_sessions/` → `pose_calibration_sessions/`, `CameraCalibrationSettings` → `CameraSettings`, `preparation_hash` → `preparation_fingerprint`, `model_stage` → `model_record`, `depth_to_metres` → `to_metres`. See section A.

## Blocks 1–3, revised (v2): Capture → Estimate → Alignment → rig.json

Status: design only, nothing built. Each change from v1 is marked **[new]** or
**[changed]**. A source tag says where it came from: (U) user, (R1) the
basic-assumptions review, (R2) the maths review, (R3) the tool-claims review.
**[pending]** marks a decision the user still has to make.

---

### 0. Conventions (one place, used by every block)

- **Pixel coordinates.** Pixel i covers [i, i+1], so its centre is at i + 0.5. This is
  what TMIV and PanoVGGT both use [new, R2/R3]. VGGT's own unprojection uses integer
  indices; we don't use it, we rebuild the points ourselves with +0.5. That causes a
  0.5 px offset at 518 px, which is negligible.
- **Camera axes inside our files:** x right, y down, z forward (OpenCV). Conversion to
  TMIV axes happens only in Export.
- **World axes in rig.json:** x forward (the reference camera's heading), y left,
  z up, in metres. This is identical to TMIV's world axes.
- **ERP pixel → ray** (same as PanoVGGT `panovggt_model.py:264-272`, and same as the
  existing `views.erp_pixels_to_rays` for ±90°; the new `geometry.unproject_erp` takes
  the lat range):
  - longitude = ((u+0.5)/W − 0.5)·2π;
  - latitude = lat_top − (v+0.5)/H·(lat_top − lat_bottom);
  - ray = (cos lat·sin lon, −sin lat, cos lat·cos lon).

  PanoVGGT itself always assumes lat_top = +90° and lat_bottom = −90°.
- **Depth kind:** radial for ERP, planar for perspective, in models and TMIV alike.
- **Key for every camera:** the fixed config `id`, not its display name [changed, R1].

### 1. Config additions (config.json) [new]

Per model:
- `resolution` [W, H]: the expected stream resolution. Capture warns on any other size (never blocks).
- `projection`, as today.

Per camera:
- `flip`, as today. This must become a config error on NDI cameras until NDI
  supports it [R1].
- `stereo_eye` ("top" or "bottom"): the eye **as stored by the app, after the flip**.
  For the upside-down Suometry, the flip swaps the halves, so the original left eye
  ends up at the "bottom" [R2].
- `lat_top_deg`, `lat_bottom_deg`: the vertical coverage of the chosen eye after the
  flip.
  - Suometry: [+90, −90]. Each eye is a full-sphere 2:1 equirect stored at half height
    (stretch height ×2). The base hides one pole: a pole mask (pure black, auto-detected),
    not a missing band. [superseded the earlier "ceiling band" idea, U 2026-12-09]
- `lens_profile`: a path or null (block 0).

### 2. Block 1 — Capture (app)

**Input:** config.json, live streams.

**Output:** `pose_calibration_sessions/<id>/`
- `frames/<camera_id>.png`: raw frame as stored by the app (after the flip), lossless.
- `session.json`: session id, time. Per camera:
  - a snapshot of the camera config (projection, flip, eye, lat range, lens profile);
  - resolution, frame timestamp;
  - `preparation_fingerprint`, a hash of the fields that change pixels [new, R1].

**Steps:**
1. The user ticks the cameras.
2. Automatic checks per camera: a frame newer than 1 s, not black, resolution ==
   config resolution.
3. Checklist shown to the user [changed, R1]:
   - room static; furniture is fine, people out of view;
   - the lighting of the recording;
   - Insta stabilisation/horizon-levelling OFF;
   - exposure, focus and zoom locked;
   - optional: 8–12 tape crosses or printed markers on the walls and floor.
4. Countdown (default 10 s) so the operator can leave the 360 cameras' view [new, R1].
5. Grab two frames per camera about 1 s apart. If they differ beyond noise, something
   moved: warn and offer a retry. Keep the second frame [new, R1].
6. Save; show thumbnails for the user to eyeball; retake per camera or all.

### 3. Block 2 — Estimate (subprocess, model env)

**Input:** the session folder, passed explicitly.

**Output:** `estimate/`
- `estimate.json`:
  - index → camera_id table;
  - per camera: projection, prepared resolution, `model_record` (an
    `ImagePreparationRecord`: crop box, model W×H, scale_x, scale_y) [new, R1], depth kind;
  - perspective only: `intrinsics_model`, `intrinsics_full` + source;
  - filter report.
- `<group>.npz`, one array per field:
  - `camera_to_world` (S,4,4) float64;
  - `depth` (S,H,W) float32, unfiltered;
  - `confidence` (S,H,W) float32, VGGT only;
  - `valid` (S,H,W) bool;
  - `images` (S,H,W,3) uint8 RGB.
- (dropped: `<group>_cloud.ply` / `_cloud_origin.npy`; picking is 2D.)
- cross-camera agreement map: deferred (v1: None, weight 1).

**Steps:**
1. Load the session. Check every file exists, its resolution, and that the
   `preparation_fingerprint` matches the current config (warn).
2. Prepare each frame:
   - crop the eye;
   - optional undistortion;
   - Suometry: stretch the eye height ×2 → full 2:1 equirect (no padding);
   - build the `valid` mask (pole mask, Ottica timestamp box).

   Static masks for the camera bases and tripods go into `valid` too
   (user-painted once, optional) [new, R1].
3. Groups: the panorama group = all equirect cameras (the reference). The Ottica
   group = all perspective cameras (U).
4. Panorama group:
   - resize to 1036×518 (INTER_AREA), BGR→RGB, /255 float [changed, R3];
   - run PanoVGGT;
   - `depth` comes out as (S,H,W,1): squeeze it [R3];
   - checks: shapes, rotations orthonormal, depth > 0 on valid pixels.
5. Ottica group:
   - stream is 1280×720: crop symmetrically to the model aspect (e.g. 1268×720), then
     resize (e.g. 518×294); the exact numbers are computed at build. This must be done
     BEFORE VGGT's loader, or call the model directly [R2/R3];
   - BGR→RGB;
   - run VGGT;
   - invert the extrinsics (camera 0 is near identity, not exactly) [R3];
   - full-res fx = fx_m·crop_W/model_W, fy = fy_m·crop_H/model_H (e.g. 1268/518,
     720/294), principal point = (W/2, H/2) of the full 1280×720 frame in the +0.5
     convention;
   - check fx ≈ fy within 2%;
   - **intrinsics source:** block 0's checkerboard profile if present (recommended for
     the Ottica), otherwise VGGT [changed, R1].
6. Rebuild points from depth + pose with the conventions of §0. Compare once with
   PanoVGGT's `world_points`: they must match to float precision [R3].
7. (dropped: 3D-picking cloud filtering.)
8. Save + sanity report (top-down plot of the camera centres, depth ranges).

### 4. Block 3 — Alignment (app)

**Input:** `estimate/`; optional previous `picks.json` / `measurements.json`.

**Output:** `alignment/`
- `picks.json`: per pair: camera_id, pixel (u, v) at full resolution, and the 3D point
  in group units;
- `measurements.json`: {kind cameras|points, a, b, metres, role fit|check};
- `report.json`;
- `merged.ply`;
- **`rig.json`**.

**Steps** (2D picking, decided U 2026-12-09):
1. Brief: what makes a good point (tape crosses, room corners, wall/floor/ceiling
   junctions; avoid protruding object edges), spread in depth and height, fixed order.
2. **Picking 1 (reference):** the user picks a panorama camera from a dropdown and
   clicks points in its full-resolution image (zoom/pan in Qt). They may switch panos
   between points.
   - Each click → nearest-pixel depth from the unfiltered depth of that camera (model
     grid) → 3D point in group units.
   - Refuse clicks on invalid pixels or on depth edges.
   - Check immediately: ≥ 3 points, not collinear; warn if nearly coplanar.
3. **Picking 2 (Ottica group):** the same points in the same order, on the Ottica
   images. Numbered reminder thumbnails of picking 1 are shown alongside. The counts
   must match.
4. Umeyama Sim3 (with a reflection guard) maps the Ottica group → reference.
   - Residual per pair, as % of the reference median camera-to-point distance.
   - Flag > 3× the median.
   - Residuals are also split by source Ottica, to catch a bad VGGT relative pose.
5. ICP: optional "Refine" button, off by default [changed, R1]. If used: rigid with
   the scale fixed; compose (s, R_i·R, R_i·t + t_i); accept only if the pick
   residuals don't worsen.
6. Visual check: merged cloud in a normal (non-picking) Open3D window, which accepts
   several objects, so camera frustums can be drawn. Plus **[new, R1]** an overlay of
   the reference cloud projected into each Ottica image.
7. Measurements:
   - prefer distances between two picked points (e.g. two tape crosses);
   - camera-to-camera distances only with a defined reference point per camera model
     [R2];
   - each measurement has a role, "fit" or "check";
   - require ≥ 1 fit; recommend at least one check involving an Ottica centre [R1/R2],
     because VGGT's camera and depth heads may disagree on scale;
   - k = exp(mean log(Dᵢ/dᵢ)), with the median shown as a cross-check [changed, R2];
   - show the deviation per measurement; warn > 3%.
8. Levelling:
   - RANSAC planes on the metric cloud;
   - up hint = the mean of −R[:,1] over the panorama cameras;
   - floor candidate = normal·up > 0.9 and below the cameras;
   - user confirms, or Next surface, or clicks 3 floor points;
   - orient n·up > 0 [R2];
   - R_L = tilt + yaw (+x = the reference camera's forward, projected);
   - origin = the reference camera's centre (default: an Insta, never the Suometry)
     [R1/R2];
   - store `floor_z`.
9. Compose:
   - R_w = R_L·R_g·R_c;
   - C_w = R_L·(k·(s_g·R_g·C_c + t_g) − O);
   - to_metres = k·s_g (reference group: s_g = 1).

   Verified numerically [R2].
10. Write `rig.json`.

### 5. rig.json (the contract)

- **Top level:**
  - `version`, `session_id`, `created`;
  - `units: "metres"`, `pixel_convention: "centre at i+0.5"`;
  - `world` {axes "x forward, y left, z up", origin_camera, floor_z}.
- **`cameras[]`:**
  - `camera_id`, `name`, `projection`, `source_projection`;
  - `preparation` {flip, stereo_eye, eye rows, lat range, lens_profile,
    preparation_fingerprint};
  - `texture_resolution` (what TMIV gets; Suometry = one eye W×H/2) and
    `source_resolution` (the stream frame);
  - perspective: `intrinsics` {fx, fy, cx, cy, source};
  - ERP: `hor_range`, `ver_range`;
  - `camera_to_world` 4×4 (metres, OpenCV camera axes);
  - `depth_reference` {estimation folder, group_name, index, kind, model_record,
    to_metres, metric depth p1/p99} [new, R1];
  - `valid_mask` path [new, R1]; `calibration_still_path`.
- rig.json is not modified after block 3. The Suometry include/exclude choice lives in
  `rig_camera_choices.json` next to it (U 2026-12-10).
- **`alignment`:**
  - k, s_g, R_g, t_g (after ICP), R_L, O;
  - pick residuals (cm), measurement deviations, the check-measurement result.

### 6. Known limits (accepted)

- **Omnistereo eye is not single-viewpoint:** about 0.5° at 4 m, about 1.8° at 1 m
  [R2]. Never the reference.
- **Stitched Insta panoramas** also have seam parallax for objects closer than about
  1 m.
- **PanoVGGT was trained on full spheres.** The Suometry's black pole zone (masked)
  may still degrade it. Fallback: treat the Suometry as its own group, aligned with picks like
  the Ottica.

### 7. Checks to do on the real hardware

- **Suometry stereo layout:** is each eye 2:1 or shorter? Is row 0 of the raw eye the
  camera's pole (the whole row smeared)? A horizontal edge at lens height must be a
  straight line on the horizon row.
- **Insta Pro2 live stream:** resolution; whether stabilisation is on.
- **Model environment:** PanoVGGT and VGGT already have working separate installs
  (see section C); a shared env is not needed.


---

## G. Blocks 4-5 spec (recorder prerequisites, Depth, TMIV export)

v3 was agreed 2026-12-09. v4 (2026-12-10) applies the user's feedback: lowest common fps, 4.3 reduced to a warning, validations never block, E0 env setup. Consistency pass 2026-12-10: E0 done (two envs), thin runners accepted, `rig_camera_choices.json`, agreement map deferred, RePer360 raw cut, scale warning range [0.7, 1.4]. Classes and signatures: section E. E0 details: section D. Related: section A, section H, section F, section 1, section 1 rule 4.

## Blocks 4–5: substeps v4 (2026-12-10; nothing built)

v4 changes from v3, after user feedback:
- the clip runs at the lowest common fps;
- 4.3 is reduced to a tick-0 warning;
- **no validation ever blocks the workflow**; only an unreadable input excludes that one camera;
- new E0: set up and time the depth-model environments before building block 4.

Conventions: see the data contract in memory. The TMIV facts were verified in the TMIV v24 source (reference-tmiv-source).

### R. Recorder prerequisites (the colleague's recorder)
- R1. Write nothing until every enabled camera has delivered a frame.
- R2. When a camera is missing from a snapshot, write its last frame again, with `repeated = 1` in its CSV. So row k = snapshot k for every camera.
- R3. Files are named by camera id: `<camera_id>.yuv`, `<camera_id>.csv` (frame_idx, ntp_timestamp, mean_luma, repeated).
- R4. `snapshots.csv`, one row per written snapshot:
  - row, reference_ntp, aligner_enabled, dropped_before;
  - per camera: ntp, residual_ms, repeated.
- R5. `recording.json`, written at stop:
  - format version, start and stop time, snapshot count, drops, reference camera id;
  - aligner offsets and delays (at start and at each recalibration);
  - per camera: id, name, model, projection, resolution, flip, stereo_eye, ndi_bandwidth ("lowest" can lower the NDI resolution, config.py), settings fingerprint, files, frame count.
- R6. Guards:
  - odd width/height → refuse to start;
  - a frame-size change or reconnect → stop that camera's file and flag it;
  - aligner disabled → GUI warning and flagged rows.
- R7. NdiCameraStream gets an optional `flip` (default False), like RTSP. No effect on existing configs.
- R8. The recorder writes no T01.json. Use our duplicate-free RecordingWorker.

### E0. Model environments (DONE on the lab PC 2026-12-10; details in section D)
1. TWO envs were chosen (a shared one conflicts):
   - `reper360`: py3.9, torch 2.7.1+cu128;
   - `vda`: py3.10, torch 2.1.1+cu121 (setuptools<81).
2. Checkpoints: `matterport_metric_depth.pth` (RePer360) and `metric_video_depth_anything_vitl.pth`.
3. Both run through thin runners (`model_runners/run_reper360.py`, `model_runners/run_video_depth_anything.py`): RePer360 ~0.52 s/frame fp16, 2.8 GB; VDA vitl fp16 input_size 392, 0.155 s/frame, ~10 GB (the only vitl config that fits 16 GB).
4. Record the env python paths, repo and checkpoint in config.json (`model_environments`), shared with PanoVGGT/VGGT.
5. Candidate replacement for RePer360: DAP (Depth Any Panoramas, no 10 m cap). To be tested on the lab PC first, against RePer360 on the Insta stills + tape measurements; nothing changes in the design until then.

### Block 4 — Depth (output: `<recording>/depth/`)

#### 4.1 Select and validate
1. The user picks a recording and a calibration session (rig.json).
2. Load recording.json. A recording without it (made before the recorder fix) is reported as unusable with a clear message; no legacy support (user 2026-12-10).
3. Per camera:
   - `.yuv` size = frames·w·h·1.5;
   - CSV rows = frames;
   - equal frame counts.
4. Rig ↔ recording: same ids, same resolution, same preparation fingerprint. Extra cameras are excluded with a warning.
5. Every issue is a warning, shown at selection and stored in depth_fit.json / export.json. Nothing blocks.
   - A camera whose file can't be read is excluded (the others continue).
   - A wrong file size → read floor(size / frame bytes) frames and warn.
   - Resolution or fingerprint mismatch → warn that the result is probably wrong, and continue.
6. The user chooses the clip (default ≤ 30 s) and the camera subset; show the disk and time estimate (`estimate_disk_and_time`, using the E0 timings).
   - Camera defaults come from `rig_camera_choices.json` next to rig.json (the Suometry include/exclude decision from 5.6.3). No file = all included. The user can still override, with a warning.
7. Copy rig.json → `depth/calibration_rig.json` (`DepthFolder.save_rig_copy`), and the choices file next to it.

#### 4.2 Timeline
1. Snapshot time = `reference_ntp`.
2. Per camera, its real rate = non-repeated frames / clip duration.
3. **Clip fps = the lowest common rate:** floor(the slowest camera's rate), an integer. Ticks sit on a regular grid at that fps; each tick takes the nearest snapshot row.
   - Snapshots run at about the reference camera's rate (polled at 30 Hz), so faster cameras would otherwise get repeated frames.
   - This also cuts the depth work.
3. Report: drops, rows with the aligner off, repeated frames (from the column only), and sync quality = max |residual_ms| per tick (flag above 1/(2·fps)).
4. Save `timeline.json`.

#### 4.3 Camera-moved check (tick 0 only, warning only)
- Compare the prepared frame with the prepared calibration still, masked:
  - panorama: feature matches → rays → rotation fit;
  - perspective: feature homography → shift in px.
- Warn above 0.3° / 2 px.
- Why keep it: it costs seconds, and it is the only check that names WHICH camera moved. The later checks (4.9, 5.6) show that something is wrong, not whether it is a moved camera or bad depth.

#### 4.4 Decode and prepare
1. Frame k at byte offset k·w·h·1.5 (I420) → BGR.
2. `CameraImagePreparer`, target = the depth-model input:
   - Suometry: eye crop, pole mask, height ×2 → 2:1;
   - Ottica: timestamp mask + model crop.
3. Model inputs in chunks: a PNG folder for both (RePer360, 1008×504; VDA, the cropped Ottica frames, the whole clip in one call).
4. Repeated ticks are not inferred; they copy the previous depth.

#### 4.5 Depth inference (CLIs in the model envs)
- Both models run through thin runner scripts in our repo (accepted exception to "no own code in model envs", user 2026-12-10): `model_runners/run_reper360.py`, `model_runners/run_video_depth_anything.py`. One small script per model, no app logic.
- RePer360, Matterport checkpoint:
  - metres = 10·output (the network ends in a sigmoid; run.py never scales);
  - radial; saturates at 10 m: raw ≥ 0.95 (= 9.5 m before scaling) → invalid. The cut is applied to the RAW ×10 value, before the scale fit (the expected scale ~0.8–0.9 would otherwise move the ceiling to ~8 m);
  - output = the size of the fed image.
- Video Depth Anything: thin runner on a PNG folder → npz key `depths` (N, H, W); vitl, fp16, input_size 392 (decision #30 closed 2026-12-10). No mp4, no `--fp32`, no `--max_res`.
  - Planar (verified 2026-12-10, still checked in 4.7); 32-frame windows, no seam jumps seen in E0.
  - The runner warns when max_memory_allocated > VRAM (Windows sysmem fallback hides OOM); the adapter turns that line into a warning.
- Each adapter declares `output_type` (metric_depth / depth_up_to_scale / affine_disparity) and `depth_kind`.
- Raw output → `depth/raw/<camera_id>.npy` float16. Resume per camera via an input hash; cancel kills the process.

#### 4.6 Reference depth
1. Calibration depth × `to_metres`, resampled onto the depth-model grid through both preparation records.
2. Same depth kind (assert).
3. Weight = valid × the block-2 agreement weight (DEFERRED: v1 passes None = 1) × no depth edge × cos(latitude) for ERP.
4. Floor anchor where the floor is visible: the ray ∩ the plane z = floor_z.

#### 4.7 Global fit per camera (~50 non-repeated ticks)
1. Static pixels: 7×7 zero-mean NCC (frame vs still) > 0.9, weight > 0, and the model depth stable over ±2 ticks (< 3%).
2. The fit follows `output_type`, with a robust (Huber) fit:
   - depth ≈ k·pred, plus a shift check;
   - or 1/ref ≈ a·pred + b for disparity outputs.
3. Checks:
   - tile ratio flatness < 10% on well-weighted tiles (a radial/planar mix-up shows here);
   - metric k in [0.7, 1.4] (widened 2026-12-10: E0 expects ~0.8–0.9 for RePer360 and ~1.15–1.2 for VDA, at the edges of the old [0.8, 1.25]); outside → warning only;
   - static fraction > 5%.
4. Optional:
   - a smooth spatial correction if the flatness check fails;
   - cross-camera scale refinement on overlapping static pixels.

#### 4.8 Stabilisation (in order)
1. Background texture = the per-pixel temporal median of luma over the clip.
2. Static mask per tick = NCC(frame, background texture) > 0.9.
3. Background depth B = the temporal median of k·pred over the static ticks. Pixels never static use the calibration reference.
4. k_t = k × the median of B / (k·pred_t) over the static pixels; fall back to k if < 2% are static. Then a 5-tick median, then an EMA (α 0.3).
5. Static pixels → B. Moving pixels (dilated, with a 5-tick hysteresis, soft border) → k_t·pred_t. For RePer360, a 3-tick median on moving pixels.
6. Invalid = preparation mask ∪ pred ≤ 0 ∪ non-finite ∪ RePer360 raw ≥ 0.95 (the 4.5 cut, before scaling).
7. Known limit: someone standing still for most of the clip becomes background.

#### 4.9 Save, report, gate
1. `depth/<camera_id>.npy` float16 metres (S, h, w) on the model grid, `_valid.npy`. Delete raw/.
2. `depth_fit.json`: per camera k, the k_t stats, static fraction, flatness, model, kind, grid record; cross-camera agreement on 10 ticks.
3. Previews.
4. Precision table per camera (the 10-bit atlas step at 1, 3, 5, 10 m for its near).
5. Check: cross-reprojection on tick 0 + 4 ticks (masked, exposure-normalised error + images). Shown for review, never blocking. Block 5 is always available.

### Block 5 — TMIV export (output: `<recording>/tmiv_export/`)

#### 5.1 Select and range
1. Any recording with depth/. Warnings from blocks 4–5 are shown and stored in export.json.
2. The clip and cameras come from 4.1 (they can only be narrowed). Frames_number = the tick count.
3. near PER CAMERA = 0.9 × its 0.5th percentile of valid depth. far = "inf". Valid pixels closer than near clip to 65535 (reported); ≥ 999 m → invalid.

#### 5.2 Camera parameters (from `depth/calibration_rig.json`)
1. R_tmiv = R_cv·M, M = [[0,-1,0],[0,0,-1],[1,0,0]]; Position = C_w.
2. yaw = atan2(R10, R00), pitch = asin(−R20), roll = atan2(R21, R22), in degrees. Round-trip check; warn |pitch| > 89°. (Verified numerically against TMIV's formulas.)
3. Perspective: Focal [fx, fy]; Principle_point = the rig cx, cy as-is (already i+0.5).
4. Equirect: Hor_range [-180, 180]; Ver_range = the rig lat range (±90). The Suometry eye stays W×H/2 (TMIV accepts non-square pixels).
5. Fields:
   - Resolution = the texture resolution, which must be even;
   - BitDepthColor 8, BitDepthDepth 16, HasInvalidDepth true, Depth_range [near, "inf"];
   - Name = camera_id;
   - Depthmap 1, Background 1 (ignored by TMIV).

#### 5.3 Texture videos
- Copy the I420 frames of the clip. Suometry: crop the Y, U and V planes directly at an even row offset.
- → `T01/<camera_id>_texture_<W>x<H>_yuv420p.yuv`

#### 5.4 Depth videos
1. Model grid → texture resolution:
   - work in inverse depth, edge-aware (nearest across > 10% jumps, bilinear elsewhere), clamped to the min/max of the low-resolution neighbourhood;
   - the mask uses nearest;
   - Suometry: undo the ×2 with the pixel-centre mapping (i+0.5)·s − 0.5;
   - Ottica: put the crop back into the full frame; outside the crop and the timestamp box → invalid.
2. level = round(65535·near/d), clipped to [1, 65535]; invalid → 0.
3. Y = level (uint16 LE), U = V = 32768 → `T01/<camera_id>_depth_<W>x<H>_yuv420p16le.yuv`

#### 5.5 Sequence and configs
1. `sequences/T01.json`:
   - Version "4.0", Content_name, Fps (integer), Frames_number;
   - BoundingBox_center = camera centroid, lengthsInMeters true;
   - sourceCameraNames, cameras[].
2. `tmiv_encode.json`, `tmiv_mux.json`, `tmiv_decode.json`, filled from repo templates (TMIV v24 CTC A_1/A_3/A_4):
   - texture and geometry on;
   - our path formats, all output path formats explicit;
   - check maxAtlases and maxLumaPictureSize;
   - the mux test point ≠ RP0.
3. `export.json`: sources, range, near per camera, warnings, hashes, TMIV version.

#### 5.6 Validation
1. A synthetic test once per TMIV build: a known pose and plane through the real TMIV renderer. It confirms the rotation direction and the rounding.
2. Leave-one-out: render camera i from the others (TMIV renderer, our warp as the pre-check). Masked, exposure-normalised PSNR/SSIM plus images. Advisory.
3. The Suometry decision, once per rig setup: leave-one-out on ~5 ticks with and without it. Stored in `rig_camera_choices.json` next to rig.json (per camera_id: included, reason, date, source = "leave-one-out 5.6.3"); rig.json itself is not touched. 4.1 reads it.
4. On failure, look in order: rig → depth fit → encoding.

#### 5.7 Encode
1. A smoke test first: 8 frames, low QP, through decode.
2. TmivEncoder (-s T01 -n N -f 0) → VVenC on every `_tex_c##` and `_geo_c##` atlas (`--format yuv420_10 --size --frames --fps <int> --qp <per type>`) → TmivMultiplexer (-r ≠ RP0).
3. Fail if there is no geometry atlas.

### Open
- Ottica stream = 1280×720 (confirmed by the user). The blocks 1–3 Ottica model crop (e.g. 1268×720 → 518×294) and the VDA crop are computed at build.
- DAP as a RePer360 replacement: test on the lab PC first (see E0 item 5).
- VDA depth is PLANAR (z), verified 2026-12-10 (~85%): run.py --metric back-projects with z=1 rays; DAv2 metric training converts Hypersim radial distance to planar z, VKITTI2 is z-buffer. The 4.7 flatness test still double-checks it.


---

## H. TMIV source reference

TMIV source: gitlab.com/mpeg-i-visual/tmiv. It's public, default branch **master** (not main), VERSION 24.0.0 (checked 2026-12-09).
- Web /-/tree/main URLs return 404. Use the API instead: `https://gitlab.com/api/v4/projects/mpeg-i-visual%2Ftmiv/repository/files/<url-encoded path>/raw?ref=master` and `.../repository/tree?path=...&ref=master`.
- The API rate-limits heavy reading (HTTP 429, Retry-After about 48 min).

Verified facts (file paths in the source):
- Per-camera JSON keys read: MivBitstream/src/ViewParamsList.cpp. Depthmap, Background, ColorSpace and DepthColorSpace are NOT read.
- Depth quantisation and invalid = 0: DepthOccupancyTransform.h/.hpp/.cpp. "inf" is parsed by Common/Json.hpp.
- Projections and axes: Renderer/include/TMIV/Renderer/Projector.h.
- Euler angles: Common/Quaternion.h (qy·qp·qr; quat2euler matches our extraction).
- Pixel centre at +0.5: Renderer/src/ViewWeightingSynthesizer.cpp and Rasterizer.cpp.
- Input file formats: IO/src/load.cpp and IO.cpp (YUV420 fixed; bit depth from BitDepthColor/BitDepthDepth).
- Depth ≥ 999.999 m is invalid: Renderer/src/ProjectionHelper.cpp.
- CTC configs: config/ctc/miv_main_anchor/A_1 (encode), A_3 (mux), A_4 (decode). Atlases are 10-bit, named `_tex_c##` and `_geo_c##`. The mux refuses an output path equal to its input (`requireUnequalBitstreamPaths`).

Still unverified: whether the rotation maps camera → world, and the rounding in quantizeValue. The synthetic test in spec step 5.6e covers both.

Related: section G, section A.
