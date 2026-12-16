# PFE025 — Pose calibration → depth → TMIV: implementation plan

Written 2026-12-10 from the design sessions on the dev PC. **Phase 0 (lab PC setup) is done (2026-12-10, see section 2); phase 1 steps 1–5 are built (steps 1–4 committed in 2672e53, step 5 not committed). Since 2026-12-10 this branch is worked on in the worktree `Travail_PFE\PFE025_calibration`; `PFE025` itself is on `stream_optimisation` (stream-performance session).** Panorama depth = DAP since 2026-12-10 (it replaced RePer360 after the lab test).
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
   - D. Model environments + E0 results (lab PC measurements, DAP test results: DAP replaces RePer360, 2026-12-10).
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
Status 2026-12-10: phase 0 is DONE except the user's commit.
- DONE: Python 3.14.10 per-user (`%LOCALAPPDATA%\Programs\Python\Python314`, not on PATH), app venv `Travail_PFE\app_venv314` (outside the repo). NDI works on 3.14 through the PyPI `ndi-python` cp314 wheel (already in requirements.txt), checked with both live Otticas through `NdiCameraStream` (1280×720, ~60 fps). Python 3.14 ignores the repo's `NDIlib.cp313-win_amd64.pyd` (kept for 3.13 users).
- DONE: `config.json` → `model_environments` (panovggt, vggt, dap, video_depth_anything: model_name, conda_env_name, python_executable, repository_folder, checkpoint_path) and `tmiv` (the colleague's keys `encoder_exe`, `mux_exe`, `vvenc_exe`, `encode_cfg`, `mux_cfg` + new `decoder_exe`, `renderer_exe`). The paths are specific to the lab PC. **Phase 4:** `TmivToolPaths` fields (encoder, multiplexer, decoder, renderer, vvenc) are filled by mapping these keys (encoder_exe→encoder, mux_exe→multiplexer, …), not by `TmivToolPaths(**config["tmiv"])`.
- DONE: thin runners `model_runners/run_dap.py` and `model_runners/run_video_depth_anything.py` (untracked until the user commits). The 3 VDA fixes are applied and tested (output bit-identical to E0):
  - the fp16 "WARNING" line is gone (the precision is on the `config:` line);
  - the memory-overflow check compares peak RESERVED memory with the free GPU memory measured at start (peak allocated misses spills: at input 448, allocated 14.7 GB < 16 GB free, reserved 20.2 GB);
  - the npz is saved uncompressed.
  All runners read images with np.fromfile + cv2.imdecode (rule 8). `run_reper360.py` is superseded by `run_dap.py` (not part of the design; the user decides whether to commit it).
- SKIPPED (user 2026-12-10): PanoVGGT/VGGT memory and time; they run fine on the A4000.
- DONE: TMIV 24.0.0 (TmivEncoder, TmivMultiplexer, TmivDecoder, TmivRenderer; 277/277 unit tests pass) and vvencapp 1.12.0 built locally in `Travail_PFE\tools\` (`build_tmiv.bat`, notes in `TMIV_BUILD_NOTES.md`: Miniconda must be off PATH, one `auto`→`bool` patch for MSVC 17.0). Paths in config.json `tmiv`.
- DONE: DAP test a–g + tape check. **DAP replaces RePer360** (user decision 2026-12-10). See section D, "DAP results".
- DONE: the clean Insta_3 still is `AAAPOINTCLOUDS\im5_im\3_cut.png` (same capture as `images\Insta_3.png`, black rows 1289–1919 filled). The CAUSE of the black bottom third is unknown: watch for it in recordings (the black-region auto-mask in 4.4 step 2 covers it).

**Phase 1 — Shared base + recorder prerequisites** (sections A, E Shared/Recorder, G "R. Recorder prerequisites")
- Move `calibration/views.py` and the checkerboard code out of `Synchronisation/calibration/` first. The old package is deleted only after the move.
- `CameraSettings`, `CameraImagePreparer`, geometry functions, `CameraRig`, `ExternalToolRunner`, the model adapters, `WorkflowController`.
- Recorder R1–R8:
  - files named by camera_id;
  - `recording.json` + `snapshots.csv`;
  - repeated frames flagged, with the reason: `repeated_missing` (no frame from that camera for the snapshot) or `repeated_same_frame` (the aligner handed over the same frame again; normal for a camera slower than the snapshot rate) (user 2026-12-10);
  - NDI `flip`.
  Use the duplicate-free RecordingWorker. No legacy-recording support.
- Check: record 10 s with all cameras; every file has the same frame count, and the manifest is correct.
- Status 2026-12-10, step 1 (recorder) DONE, not committed: `shared/camera_settings.py`, `recording_files/` (writer + RecordingFolder), NDI `flip`, `StreamAligner.reference_camera_id`, gui.py wiring (no T01.json; aligner changes and flash-calib changes logged in recording.json; the label names the cameras the recording waits for), config.json `resolution` per model + per-camera `stereo_eye`, `lat_*_deg`, `lens_profile`, `static_mask`; 11 unit tests (`Synchronisation/tests`, pytest from `requirements-dev.txt`). Live check (Suometry offline, 5 cameras): 35 snapshots, equal frame counts, file sizes exact, manifest/flags correct. NOT changed: the NDI "→" print (main.py already makes stdout UTF-8, so the app can't crash on it). R6 deviation: a timestamp going backwards is FLAGGED, not a file stop (an aligner recalibration can also move a camera's chosen frame back; stopping would lose good data); only a frame-size change stops a file.
- Status 2026-12-10, step 2 (move + removal of `calibration/`) DONE, not committed: `calibration/views.py` → `shared/views.py` (unchanged); `calibration/pattern.py` → `intrinsics/checkerboard_pattern.py` (unchanged); the checkerboard detection and lens-calibration maths of `parameter_engine.py` → `intrinsics/checkerboard_detection.py` as plain functions (`detect_checkerboard_in_frame`, `calibrate_perspective_intrinsics`, `intrinsics_for_image_size`; no engine, threads or files; nothing calls them until block 0). `calibration/` deleted with `CalibrationWindow` and `ParameterFindingEngine` (incl. its checkerboard EXTRINSIC code, replaced by the new pose calibration); the "▦ Calibration" button and its handlers removed from gui.py. 3 tests added (17 pass); the app starts with live cameras.
- Status 2026-12-10, step 3 (shared basics) DONE, not committed: `shared/progress.py`, `camera_stream.py`, `step_folder.py` (Protocols), `shared/geometry.py` (`unproject_erp`, `unproject_perspective`, `model_intrinsics_to_full_resolution`, + `opencv_camera_matrix_to_pixel_centre`; the alignment maths waits for phase 2 as agreed), `shared/image_preparation.py` (`CameraImagePreparer`, `read_colour_image`, `load/save_static_mask`), `shared/camera_rig.py` (`CameraRig`, `RigCameraChoices`). 10 tests added (27 pass); checked on the Insta stills and a recorded Ottica frame. Choices made at build (differences from section E):
  - **Ottica timestamp box** = config per model `"timestamp_box": [x, y, width, height]` (Ottica 4K: [0, 668, 380, 52]; text measured at x 6–362, y 677–707 on both Otticas, +margin) → `CameraSettings.timestamp_box`, in the fingerprint only when set.
  - **Black-region mask narrowed:** masking every pure-black region (as 4.4 step 2 said) hid 15–25 % of the Insta stills: the lab ceiling is black, and so are switched-off screens. Now only black BANDS are masked: whole rows at the top/bottom edge of the panorama (or eye) that are ≥ 98 % black (max channel ≤ 2), plus black pixels touching them within 1 % of the height. Insta_3's band → 33 % masked; Insta 1 and 2 → 0 %.
  - `PreparationTarget` has a 5th field `resize_method` ("area" default for PanoVGGT/VGGT, "cubic" for DAP, the tested path).
  - The preparer never flips (frames are stored flipped). Undistortion: built with block 0 (below).
  - `ImagePreparationRecord.crop_box` is (x0, y0, x1, y1) in SOURCE-frame pixel edges (the Suometry eye rows included), and the record has a `notes` list (size mismatch etc.). Ottica for VGGT: crop (6, 0, 1274, 720) → 518×294.
  - `CameraRigEntry` has 2 more fields: `source_projection` and `preparation` {flip, stereo_eye, eye_rows, lens_profile}, so rig.json can hold §F5's `preparation` block; `hor_range`/`ver_range` are written from the latitude range. Paths inside the rig folder are stored relative to rig.json.
  - VDA preparation target, decided at step 4: FULL_RESOLUTION (no crop; VDA resizes internally to 392 and returns depth at the input size).
- **Block 0 (lens calibration tool) built 2026-12-10 at the user's request, before step 4** (not committed): `intrinsics/intrinsics_profile.py` (`CameraIntrinsicsProfile` → `lens_profiles/<camera_id>.json`, `check_intrinsics_profile`, `profile_from_field_of_view`, `load_lens_profile`), `intrinsics/checkerboard_calibrator.py` (`CheckerboardIntrinsicsCalibrator`, coverage map + advice), `intrinsics/intrinsics_tool_window.py` + the **separate app `lens_calibration/lens_calibration_app.py`** (own folder, next to `models/`; moved 2026-12-10 at the user's request) (as decided in section B; the first build put a toolbar button in the main app by mistake, removed the same day). Run from `Synchronisation/`: `..\..\app_venv314\Scripts\python.exe lens_calibration\lens_calibration_app.py`; it opens only the enabled perspective cameras, with a local clock (no NTP wait). Window: live view with the detected board, Capture with a customisable countdown (0–60 s, default 3; big digits + beep; press again to cancel) → `lens_profiles/<camera_id>_captures/*.png` reloaded next time, Add images…, Delete → `_deleted/`, Solve, Field of view / manual tab, Save → profile + config `lens_profile`; restart the main app to use it). The preparer now undistorts perspective frames with the profile (same size, new camera matrix = the profile's, so rays use the profile's fx, fy, cx, cy; pixels without a source are invalid). 5 tests added (32 pass); live check with both Otticas (window, live view, refused capture without a board, field-of-view profile). Not yet done: a real checkerboard calibration (needs a hand-held board; the wall boards are too oblique/occluded to be detected as 11×7).
  - Differences from section E: a third source **"field_of_view"** (fx = (W/2)/tan(HFOV/2), also vertical/diagonal; square pixels, centred, no distortion; flagged approximate, valid only at that zoom); the profile also stores rms, per-picture errors, board, field_of_view and a free `note` (zoom/focus used: a profile is only valid at the zoom/focus it was measured at); `CheckerboardIntrinsicsCalibrator(settings, pattern: PatternSpec)` (instead of board_size, square_mm); `IntrinsicsToolWindow(streams, settings, parent, app_folder, config_saver)`.
- Status 2026-12-10, step 4 (external tools + model adapters) DONE, not committed:
  - `shared/external_tool_runner.py` `ExternalToolRunner.run(command, working_folder, on_output_line, extra_environment)`: list arguments, stdout+stderr merged line by line, PYTHONUNBUFFERED/PYTHONIOENCODING=utf-8/CUDA_VISIBLE_DEVICES=0, a PATH entry is prepended; `cancel()` kills the whole process tree (taskkill /T) → `CANCELLED_EXIT_CODE`; if the line callback raises, the program is killed too (found live: otherwise a model could keep the GPU).
  - `models/model_environment.py`: `load_model_environments(config)` (config `model_environments`), `check_model_environment` = file checks only (python, repo, checkpoint, runner script); nothing is launched. Models run with the env's python.exe directly, with the folders `conda activate` adds prepended to PATH (not `conda run`).
  - `models/model_adapters.py`: `PanoVGGTAdapter` (`python -m panovggt_api … --resolution 518 1036 --no-ply`, 1036×518 area), `VGGTAdapter` (`tools/run_vggt.py`, Ottica 518×294; extrinsics world→camera inverted to camera→world; model intrinsics kept: principal point w/2, h/2 = already pixel-centre), `DepthAnyPanoramasAdapter` (`model_runners/run_dap.py --input-height 512 --fp16`, 1024×512 cubic, metres = 100·raw, radial), `VideoDepthAnythingAdapter` (`model_runners/run_video_depth_anything.py --encoder vitl --input-size 392 --fp16`, FULL_RESOLUTION, whole clip in one call, frame names must sort in time order). `run_model(adapter, runner, images, names, input_folder, output_folder, on_output_line)` → `SceneReconstructionResult` / `DepthPrediction`; the input folder must hold no other PNG; non-finite depth → NaN; only the runners' `WARNING: peak reserved GPU memory` line becomes a warning (xformers/Triton noise ignored); errors carry the last 20 output lines.
  - 11 tests with fake models writing the real output formats (44 pass). Live on the lab PC through the adapters (frames prepared by `CameraImagePreparer`): DAP 3 Insta stills 20 s, 3.3 GB, medians 2.05/2.10 m (Insta_3 0.91 m: the still's black third); PanoVGGT 3 stills 18 s, frame 0 = identity; VGGT 2 Ottica stills 16 s — its focal differs a lot between the two identical Otticas (327 vs 503 px at 518 wide): another reason for lens profiles; VDA 64 frames 1280×720 22 s, 0.167 s/frame, 12.7 GB reserved, **bit-identical to E0's T3 output**; cancelling a real PanoVGGT run leaves no process and frees the GPU.
- Status 2026-12-10, step 5 (workflow controller) DONE, not committed: `workflow/workflow_controller.py` (`StepState`, `WorkflowStep`, plain functions `compute_step_state(s)`, `WorkflowController(QObject)`), `workflow/step_runner_thread.py` (`StepRunnerThread`). Choices made at build (the spec was silent):
  - states come from FILES only: LOCKED = a required input missing; COMPLETED = all produced outputs exist; STALE = completed but an input is newer than the oldest output; AVAILABLE otherwise (a step listing no outputs is never completed). No separate "done" list that could disagree with the files; a cancelled/failed step's partial files are left in place and the step is not completed.
  - `run(step_id, job, cancel=None)` → (started, reason): refused while another step runs or when an input is missing (the reason names the file). `cancel` is e.g. `ExternalToolRunner.cancel`; the step then ends with `step_cancelled`. Signals: `states_changed`, `step_progress`, `step_log`, `step_finished`, `step_failed`, `step_cancelled` (delivered on the GUI thread, tested).
  - `redo(step_id)` = `folder.archive_outputs_after(step_id)`; it does not run the step. No separate "discard" (redo covers it).
  - A job's exception becomes `step_failed("Type: message")` + the traceback as log lines; the app never crashes on it.
  - 5 tests (49 pass), with a fake 3-step folder and a real external program cancelled. No real-data check possible yet: the first real StepFolder (`PoseCalibrationSessionFolder`) comes in phase 2.
- Also fixed 2026-12-10 (existing code): the settings window saved only the camera/model selected when Apply was pressed; edits to other rows were lost (settings_window.py, 3 tests).

**Phase 2 — Pose calibration, blocks 1–3** (sections B, E Blocks 1–3, F)
- Before calibrating, make a lens profile for each Ottica (recommended; without one, VGGT's focal is used). **How to get a lens profile (block 0):** run the separate app from `Synchronisation/`: `..\..\app_venv314\Scripts\python.exe lens_calibration\lens_calibration_app.py` → pick the Ottica → Checkerboard tab (15–25 captures of a hand-held board, tilted, covering the corners; countdown available) → Solve → Save; or the Field of view / manual tab (approximate). Saved to `Synchronisation/lens_profiles/<camera_id>.json` and set as the camera's `lens_profile` in config.json; restart the main app after saving. A profile is only valid at the zoom/focus it was made at (write it in the Note).
- Phase 2 plan agreed 2026-12-10 (user): 2.1 session folder + Capture, 2.2 Estimate, 2.3 alignment maths + `RigAlignmentStep` (no window), 2.4 windows (`ImagePointPickerWidget`, `PoseCalibrationWindow`, the main-app button last), 2.5 full real calibration. Decisions on the plan's problems:
  1. perspective intrinsics: group points are ALWAYS rebuilt with VGGT's own (model-grid) intrinsics, because VGGT's depth and poses were computed with them; the lens profile (when present) goes to `intrinsics_full` → rig.json, depth, TMIV.
  2. warn when VGGT's focals of one camera model differ > 10 % (zoom differs, or VGGT unreliable), and when VGGT's focal differs > 10 % from the camera's lens profile (zoom changed since the profile?). A zoomed camera is fine for pose calibration as long as the zoom stays the same for the recording (and its lens profile was made at that zoom).
  3. ICP "Refine" IS built in 2.3 (user: implement, test, and leave it off if it doesn't help, as planned), WITHOUT Open3D (not in the app env, which the stream session shares): numpy + OpenCV's FLANN nearest neighbours. The Open3D viewer is not built; `merged.ply` + the 2D overlay instead.
  4. the main-app button comes in 2.4; a merge conflict in gui.py with `stream_optimisation` is accepted (user).
  5. the Suometry-specific checks (section F §7) are skipped until the very end of the project (user).
  6. measurements: point-to-point (tape crosses) + camera centres measured to the FRONT OF THE LENS (user OK).
- Status 2026-12-10, 2.1 (session folder + Capture) DONE, not committed: `pose_calibration/session_folder.py` (`PoseCalibrationSessionFolder`: `create/open`, paths, `write_camera_captures` merges per camera so a retake keeps the others, `completed_steps` from session.json / estimate/estimate.json / alignment/rig.json, `archive_outputs_after` → `_discarded/<time>/`), `pose_calibration/capture_step.py` (`CameraCaptureStep.check_streams/capture/cancel`, `CAPTURE_CHECKLIST`; checks: no frame, frame > 1 s old, black, size ≠ config, frozen (same frame twice); motion = share of pixels changed > 25 grey levels at 320 px wide, clock box + static mask left out, warn > 0.5 %). `pose_calibration_sessions/` is gitignored. 5 tests. Live (lab, 2026-12-10, Suometry offline): 5 cameras captured in 7 s (3 s countdown), no warnings; a static room measures ≈ 0 changed pixels away from people (the 1–2 % seen in later pairs was a person at a desk, checked on a change map), so 0.5 % stays.
- Status 2026-12-10, 2.2 (Estimate) DONE, not committed: `pose_calibration/estimation_step.py` (`GroupEstimation` save/load as section F §3 + `camera_points/group_points`, `check_group_estimation`, `PoseDepthEstimationStep.camera_groups/check_session/estimate_group/run_all/cancel`), `shared/geometry.py` + `depth_to_camera_points`, `transform_points`, `is_rotation_matrix`. estimate.json is written last (= done); a failing group raises. Model scratch folders: `estimate/_model_work/<group>/`. 5 tests. Live on the real session: 3 Instas (PanoVGGT) + 2 Otticas (VGGT) in 30 s; only warnings = the two "no lens profile" lines with the how-to; Ottica VGGT focals 831/816 px (full frame, ≈ 75° HFOV) now agree; **our ERP point rebuild = PanoVGGT's own `points_world` to 2e-6 (scene ≈ 5 units)**: pixel-centre/ray/pose conventions confirmed (section F §3 step 6).
- Status 2026-12-10, 2.3 (alignment maths + `RigAlignmentStep`, no window) DONE, not committed: `pose_calibration/alignment_maths.py` (plain functions: `point_at_model_pixel`, `local_surface_fit`, `bilinear_inverse_depth`, `point_configuration_problems`, `umeyama_alignment` with the reflection guard, `apply_similarity`, `flag_outliers`, `icp_rigid` (numpy + OpenCV FLANN), `metric_scale`, `measurement_deviation`, `PlaneCandidate`, `fit_plane`, `find_planes` (sequential RANSAC), `floor_candidates`, `levelling_rotation`, `compose_world_pose`, `write_ply`), `pose_calibration/alignment_step.py` (`CorrespondencePick`, `TapeMeasurement`, `AlignmentResult`, `ScaleResult`, `RigAlignmentStep`: `point_from_click`, `check_picks`, `save/load_picks`, `align_ottica_group`, `refine_with_icp`, `reference_cloud_overlay`, `model_distance`, `apply_metric_scale`, `save/load_measurements`, `up_hint`, `find_floor_candidates`, `level_from_floor_clicks`, `level_floor`, `default_origin_camera`, `choose_origin_camera`, `write_rig` → rig.json (last) + report.json + merged.ply + `valid_masks/<camera_id>.png` at texture resolution). Differences from section F, found with the tests:
  - **depth at a click:** NOT the nearest pixel's (section F step 2): on surfaces seen at a steep angle that was off by up to 5 % of the distance. The 5×5 window is fitted with 1/depth = q·ray, exact for any plane in both projections (planar perspective depth with z = 1 rays, radial ERP depth with unit rays); a flat window (all pixels within 0.2 %) is read at the exact click from that fit, a bent one (wall junction, room corner) by bilinear interpolation of 1/depth between the 4 nearest pixels, a window with a pixel off by > 5 % is a depth EDGE and the click is refused.
  - **outlier flag:** > 3× the median residual AND > 1 % (otherwise a near-perfect fit flags its least-perfect point).
  - ICP pairs farther than 5 % of the reference median point distance are ignored; ICP kept only if the mean pick residual does not grow. The overlay is drawn on the Ottica's MODEL image (518×294, ×2), with VGGT's model intrinsics.
  - `fit_plane` must use the reduced SVD (`full_matrices=False`): the full one built an N×N matrix (82 GB) on a real-size cloud.
  - Tests (7): a synthetic box room (8×12×3 m, 2 panoramas + 2 perspective cameras, ray-cast depth, each group in its first camera's frame and its own unit) → clicks exact, Sim3 scale to 0.1 %, k to 0.5 %, floor to 0.0005°, every camera within 1 cm and 0.1° of the truth, floor_z within 5 mm; refused clicks; mismatched picks; mirror never returned; ICP kept only when it helps. 66 tests pass.
  - Real-data check (session 20261210_214632, no picking yet): random clicks refused as depth edges 0.5–1 % (Instas) and 2–3.5 % (Otticas), + ~3 % masked (Ottica clock); about half of the real clicks are read by interpolation (real depth is not flat to 0.2 %). The floor search's first candidate is horizontal (normal·up 1.000) and below all three Instas; the ceiling planes are found above them. The end-to-end real check (picks, tape, overlay) needs the 2.4 window → 2.5.
- Status 2026-12-10, 2.4 (windows) DONE, not committed: `pose_calibration/image_point_picker.py` (`ImagePointPickerWidget`: full-resolution image, wheel zoom around the mouse, right/middle-drag pan, right double-click fit, clicks in pixel-centre source coordinates, masked pixels tinted red, numbered markers, a status line saying why a click was refused), `pose_calibration/pose_calibration_window.py` (`PoseCalibrationWindow`: New/Open session, the 3 steps with their state from the files (WorkflowController), Capture page (camera ticks, checklist, countdown, Check streams, thumbnails with warnings), Estimate page, Alignment page with 6 tabs: reference points (P1, P2… in click order, any panorama), Ottica points (the next point is pre-selected, with a crop of the reference click as a reminder), Align + ICP + overlay, tape measurements table, floor candidates or 3+ clicked floor points + origin camera, Write rig.json; capture, models, ICP, floor search and rig writing run in the background with progress, log and Cancel). Picks and measurements are saved at each change and reloaded with the session. The images clicked are the frames prepared at full resolution exactly as for the model (undistorted with a lens profile, Suometry eye cropped). `gui.py`: one toolbar button "Pose calibration" that opens the window with the app's live streams (read at each capture, so a stream restart is picked up); closing the main app closes it (a running model is cancelled). Tests (4, offscreen): picker coordinates and zoom; the whole synthetic room aligned through the window (clicks → rig.json, every camera within 1 cm); a refused click shows its reason and a reopened session keeps its picks; capture through the window with fake streams. 70 tests pass. Real session check (window opened by the main app's handler, no cameras): all 3 Insta + 2 Ottica frames load, clicks are accepted on both. NOT verified yet: real mouse use, and a capture through the window with the live cameras → 2.5.
- Status 2026-12-11, 2.5 (first real calibration, session 20261210_230740, done by the user with the 2.4 window): result NOT good enough. Ottica reprojection 14–35 px after alignment, pick residuals 1.6–8.4 %, the check tape insta_3–ottica_4k_1 off by +15.9 %, ottica_4k_2 never checked (all Ottica clicks were in ottica_4k_1). Reasons: (1) each 3D point came from one depth map (a few % off at 5–8.5 m), and the scale from two such points; (2) a Sim3 per group can never change the poses INSIDE a group (relative rotations are invariant under it), so the PanoVGGT/VGGT errors between cameras of one group (1–2.5°) stay. Ottica lens profiles made 2026-12-10 (checkerboard, rms 0.48 / 0.71 px) → `Synchronisation/lens_profiles/`.
- Decision 2026-12-11 (user), 2.6 alignment by bundle adjustment. It replaces depth-at-click + Sim3 + ICP + floor candidates in the Alignment page (the old code stays):
  - picking: points P1, P2…, each clicked in EVERY camera that sees it (≥ 2 Instas per point; aim ≈ 20 points, ≥ 8 per Ottica, spread over all walls, floor and heights); once a point has 2 clicks, the app draws where it should be in the other cameras; clicks are in the prepared frames (Otticas undistorted with the lens profile, which then gives the Ottica's fixed intrinsics);
  - start: Insta poses from PanoVGGT; points = where their Insta rays meet; each Ottica by PnP on those points;
  - bundle adjustment (numpy Levenberg-Marquardt, angular residuals, Huber weights so a bad click counts less): every camera pose + every point; gauge = origin camera fixed; scale from the "fit" tapes (camera–camera or point–point); "check" tapes are only compared;
  - report: mismatch per click and per camera (px), each camera's uncertainty (cm, °) from the solution's covariance, with a warning when large (points on one wall etc.: the mismatch alone can't show it), tape deviations;
  - floor: ≥ 3 clicked points ticked "on the floor" → plane; origin = insta_1 as before; rig.json as before (depth scale per camera = median of BA distance / model depth at its clicks);
  - simulation (scratch, 10×8×3 m room, this rig): perfect clicks → exact poses; 20 points at 1 px → ≈ 3 cm / 0.25° (worst camera), held-out tape 0.3 %; 10 points at 2 px → ≈ 10 cm / 0.75°; points on one wall → 1–2 m wrong while the mismatch still looks fine (hence the uncertainty report);
  - the 23:07 session can be reused (frames are raw; the lens profile is applied when loading): redo Estimate, then click. Condition: the Ottica zoom/focus did not change between 23:07 and the checkerboard.
- Status 2026-12-11, 2.6 built, not committed: `pose_calibration/bundle_adjustment.py` (`triangulate`, `ray_angle_deg`, `pose_from_rays` (SQPnP + refine), `bundle_adjust`: LM, numeric Jacobian, Huber, covariance → per-camera uncertainty; per-click redundancy + standardised mismatch), `alignment_step.py` (`PointClick`, `StartSolution`, `BundleSummary`; `ray_of`, `radians_per_pixel`, `project`, `start_solution`, `guides`, `save/load_clicks` (picks.json keys `clicks`, `floor_points`), `solve`, `level_from_floor_points`; `write_rig` uses the adjusted poses, depth scale per camera = median adjusted distance / model depth at its clicks), window Alignment page = 5 tabs (Points, Tape measurements, Solve, Floor + origin, Write rig.json; old picking/Sim3/ICP/floor-search tabs removed from the window, their step code kept), Estimate's capture check says "lens profile changed, fine" instead of "capture again" when only the profile changed. Found while testing: with 3 cameras per point a wrong click mostly moves the point (21 px wrong → 1.8 px mismatch), so suspicious clicks are flagged by mismatch ÷ expected mismatch, and points seen by too few cameras are reported as "can't be checked". 83 tests pass (4 new + 2 window tests rewritten). Real session: click → ray → pixel round trip exact (< 0.01 px) on all 5 cameras. NOT verified yet: Estimate redone with the lens profiles, real clicking, a real solve.
- Status 2026-12-11, 2.6 real data (session 20261210_230740, re-Estimated with the lens profiles, 25 points / 89 clicks by the user): works; additions made while checking it:
  - **floor points** in 1 camera take their position from that camera's depth × the solve's depth scale (2+ cameras: the solved position); the Floor tab lists how each ticked point was used; ticks of deleted points are dropped at load; a new point never reuses a number a tape still names.
  - **tapes:** a pair measured twice (either order) or a point to itself is refused at Save/Solve. Each solve re-checks the 'fit' tapes: clicks + one tape fix the shape, each fit tape proposes a scale, the median is kept, a tape off > 3 % from it is named (leave-one-out was tried first and blamed good tapes too). Found: the tape P17–P14 = 7.24 m was wrong (clicks: 11.3 m; same value as P17–P13), it had pushed its error onto a good click (305 px).
  - **Ottica focal length:** each solve also tries a free focal scale per Ottica (≥ 6 clicks); when the clicks want > 3 % (and > 2σ) a dialog asks before using it (saved in picks.json `focal_scale`, used for rays/guides/rig.json intrinsics, undo button; distortion stays from the profile). Real: both Otticas want ≈ 805 px (profiles 767 / 734, VGGT 791 / 792): the checkerboards likely missed the image edges (cameras not moved, user). With it: Ottica rms 5.1/6.5 → 2.3/1.6 px, check insta2–ottica_4k_2 −26 % → −4 %, Insta ± 2.5 cm, ottica_4k_1 ± 5 cm, ottica_4k_2 ± 11 cm.
  - BA stop rule: also stops on a negligible gain (Huber weights move a hair each round on real clicks).
  - Left (not blocking): check insta2–ottica_4k_2 −4 %; tape P12–P13 −5 % vs clicks; Insta clicks 6–12 px around room corners (stitching / corner height); P9, P10 seen by 2 cameras; floor from one camera's depth. 86 tests pass.
- Capture → Estimate (PanoVGGT for the panoramas, VGGT for all Otticas as one group) → 2D picking → Umeyama → tape scale → floor levelling → `rig.json`, plus `rig_camera_choices.json` (Suometry include/exclude).
- Check: tape distances that were not used in the fit come out within a few cm; cameras sit where they are in the room.

**Phase 3 — Depth, block 4** (sections E Block 4, G Block 4)
- The Ottica frames are undistorted with the camera's lens profile (if any) by `CameraImagePreparer`; to make one, see "How to get a lens profile" in phase 2.
- Test plan for phases 3–4 (offline U tests, R tests on the 17:21 recording, L tests for the lab, and how the temporary ones are removed): `docs/test_plan_phase3_4.md`.
- Status 2026-12-11, 3.1 (selection, validation, timeline) DONE, not committed: package `depth/` — `recording_timeline.py` (`DepthJobSettings`, `RecordingTimeline.build_from/save/load` + `report`/`warnings`), `depth_job.py` (`model_for`, `default_job`, `check_recording_against_rig`, `check_settings_against_rig`, `estimate_disk_and_time`), `depth_folder.py` (`DepthFolder`: open, completed_steps (timeline, depth), archive_outputs_after, save_rig_copy, load_rig, save/load_timeline), `recording_depth_step.py` (`RecordingDepthStep.validate`, `build_timeline`); `recording_folder.py`: `find_issues` splits the fingerprint (recorded-pixel fields resolution/flip/eye/NDI bandwidth vs preparation-time fields: info only), `read_bgr_as_configured` + the marked OLD-RECORDING COMPAT `frame_as_configured` (turns frames 180° when the recorded flip ≠ config). Choices made at build:
  - a camera's real rate is measured from the times its image CHANGES ((changes − 1) / (last − first change)): counting frames in the clip over-counted slow cameras (4 frames of a 2.5 fps camera in 1 s); clip fps = floor(slowest × 1.03) (rates on the snapshot grid are off by ~1 row per clip; without slack 24 fps read 23.8 → 23);
  - a repeat = same image as the previous TICK (content id per row: new unless the row is flagged repeated or the file stopped); frame index = the first row holding that image, so a stopped file never points past its end;
  - the rig copy is re-saved from the loaded rig, so its paths become absolute (relative ones would point inside depth/);
  - `DepthJobSettings` lives in `recording_timeline.py`; disk estimate = raw float16 per inferred frame + final float16 + valid bool per tick at the model grid (DAP 1024×512, VDA the recorded size), time = E0 s/frame + one model start (DAP 15 s, VDA 11 s).
  - Tests: `tests/synthetic_recording.py` writes recordings with the REAL `RecordingFileWriter` (per-camera rates, missing rows, residuals, drops, aligner off, frame number in the pixels); `test_depth_selection.py` 6 tests (U1–U4, U6); temporary `tests/real_data/` (skipped unless `PFE_REAL_DATA=1`, paths in gitignored `real_data_paths.json`): R1–R3 pass on the 17:21 recording: Instas "flip False → turned", Otticas "preparation settings changed (fine)", no camera excluded, current settings = the rig's; clip fps 2 (rates 2.27–3.13), 23 ticks, 19–22 frames to infer per camera, sync max 193 ms < 250 ms; estimate 377 MB, ~81 s. 92 tests pass (+2 skipped real-data).
- Status 2026-12-11, 3.2 (decode, prepare, inference, resume, cancel) + 4.3 camera-moved check DONE, not committed:
  - **Clips of any length** (user: not limited to 30 s; 30 s is only the default clip): the runners load every frame of a call into memory (VDA also its whole output: ~6 GB of RAM per minute of Ottica clip), so `depth/depth_inference.py` runs both models in chunks (`plan_chunks`): DAP 300 frames/call, VDA 300 frames with 32 frames of overlap; each VDA chunk is rescaled to the previous one by the median depth ratio on the overlap (`overlap_ratio`; a jump > 10 % is reported) and its overlap frames are dropped. Input PNGs are written one by one (`ModelAdapter.write_input`; `run_model` split into write + `run_model_on_folder`), only one chunk on disk at a time.
  - `RecordingDepthStep`: `read_prepared` (recording → turned as configured → `CameraImagePreparer` with the camera's static mask and lens profile), `frames_to_infer` (non-repeated ticks, time order), `input_hash` (camera, model, checkpoint, preparation target, settings fingerprint, recording identity, frames, chunk sizes), `estimate_depth` → `depth/raw/<camera>.npy` float16 (N, H, W) + `_valid.npy` (preparation mask ∩ finite ∩ > 0) + `<camera>.json` written LAST (record, frames, chunks, overlap ratios, warnings, hash) = done; same hash → reused; `cancel()` stops between frames and kills the model; a crash or cancel leaves the camera not done; scratch PNGs deleted. Windows: a raw file still memory-mapped can't be rewritten → a clear error.
  - `depth/camera_movement.py`: `measure_camera_movement(camera_id, still, frame, projection, lat_range_deg)` (ORB + ratio test; panorama: rays → Kabsch rotation, refitted on inliers; perspective: RANSAC homography, median inlier shift; < 20 matches → "can't tell"); `check_cameras_not_moved` compares the tick-0 frame with the still, both prepared for the camera's depth model. Differs from section E: camera_id and lat range are parameters.
  - Tests: `test_depth_inference.py` (5, fake DAP/VDA that read the frame number drawn in each PNG): only new frames, once, in time order, result i = frame i; chunks of 4; reuse, a changed clip reruns; VDA chunks joined at one scale (later chunks ×2 → ratios 0.5, no jump); cancel and crash leave the camera not done; camera moved (ERP 2 px roll = 0.70°, perspective 5 px) vs not moved vs blank "can't tell". Real (`tests/real_data/test_old_recording_depth.py`, R4–R8, writes into `<recording>/depth/`): no camera moved (0.00° / 0.0 px, 2 600–3 300 matches), a 1° roll / 5 px shift caught; prepared frame vs prepared still mean abs diff 4.6–4.7 (Instas), 2.2–2.6 (Otticas); real DAP + VDA: valid 100 % / 98.5–98.9 %, medians Instas 2.08 / 2.12 / 1.51 m, Otticas 5.50 / 5.49 m, no memory warning; first run 115 s (the estimate said 81 s: PNG writing and 4K preparation not counted), rerun 0.1 s; GPU memory back to idle. 97 tests pass (+5 skipped real-data).
- Status 2026-12-11, 3.3 (4.6 reference + 4.7 global fit) DONE, not committed:
  - `depth/depth_fit.py` (numpy): `resample_to_grid` (nearest, through both preparation records), `build_reference_depth` (kind mismatch → ValueError; weight = valid × no depth edge (3×3 spread > 5 %) × cos(lat) for ERP; agreement weight and floor anchor DEFERRED), `static_pixels` (7×7 NCC > 0.9, OR both patches textureless (std < 4) with the same brightness: plain walls), `fit_depth_scale` (Huber on log ratio, then mean over inliers |r| < 15 %: far outliers out; shift fit only when depths spread > 5 %; tile flatness on inliers, 8×4 tiles, max − min; k per distance band 0–3/3–6/6–9/9+ m; warnings: k range, flatness WITH its pattern (upper/lower half; perspective: centre/edges = mix-up), static < 5 %, shift > 0.25 m). `RecordingDepthStep.reference_depth`, `fit_scale` (≤ 50 frames spread over the clip, ±2-frame stability < 3 %, stride 2) → `depth_fit.json` per camera.
  - Tests: `test_depth_fit.py` (4: grid move/poles/edges/kind error; k 1.12 recovered despite noise + a 7 % outlier person; mix-up named vs ceiling/floor tilt not; static pixels). Real R9 (read-back exact) + R10 table: k Instas 0.975 / 1.087 / 0.981, Otticas 0.889 / 0.916; static 92–97 %; Instas: one k leaves ±5–9 % between upper and lower half (DAP vs PanoVGGT disagree ceiling/floor, not a mix-up); ottica_4k_2 shift −0.40 m, k 0–3 m 0.81 vs 0.94 far. OPEN: VDA k ≈ 0.9 here (reads ~10 % long vs the tape-scaled reference), E0 tape said VDA reads 14–18 % short → check with the 3.5 cross-camera agreement. Flatness is reported, not asserted.
- Status 2026-12-11, 3.4 (4.8 stabilisation) DONE, not committed:
  - `depth/depth_stabilisation.py` `stabilise(read_gray, depth, valid, k, reference, single_image_model, out_depth, out_valid, frame_of_row, moving_store)`: any clip length (background texture and B from ≤ 50 frames spread over the clip; moving masks packed in a scratch memmap; frames read one at a time). Static = same rule as the fit vs the background texture; B needs ≥ 3 static samples, else the calibration reference, else the frame's own depth; k_t on static pixels (fallback k < 2 %), 5-frame median + EMA 0.3; moving: opening 3×3, dilation 1 % of width, hysteresis ±2 frames, soft border (blur 1 % of width) from real movers only (a never-valid strip used to bleed into its neighbours: fixed); DAP: 3-frame median on moving pixels. `RecordingDepthStep.stabilise_depth` → `depth/<camera>.npy` (S ticks, h, w) float16 metres + `_valid.npy` (repeated ticks copy the previous frame), stats under `stabilisation` in depth_fit.json. raw/ is kept (deleting it is 3.5).
  - Tests `test_depth_stabilisation.py` U14–U17 (4): static clip no flicker (< 0.5 %), k_t = the smoothed drift; walking box at its own depth, background steady, soft border; random frames → fallback to k; a box standing for 25/30 frames becomes background (the known limit). Note: k_t lags a fast drift (smoothing), and B is biased up to ~2.5 % where a mover covered some samples.
  - Real R11: 23 ticks each, k_t within 0.2–0.55 % of k, flicker p99 0–0.15 % (max 0.3–3.7 % on a few pixels flagged moving), 4–10 s per camera; insta_1 flags 6.8 % of pixels as moving in a static clip (false movers: noted, check on the lab clip L5).
- Status 2026-12-11, 3.5 (4.9 save, report, previews) DONE, not committed:
  - `depth/depth_report.py`: `grid_points` / `project_to_grid` (model grid ↔ world through the rig: ERP with lat range and Suometry eye rows, perspective with the rig intrinsics brought to the record's source size), `sample_bilinear` (1/depth between the 4 nearest pixels; any invalid → NaN), `cross_reproject` (A's depth seen by B: median ratio, median error, share within 5 %, only ratios within ±30 %: occlusions out), `depth_precision_table(near)` (10-bit step d²/(near·1023)), `report_near` (95 % of the 0.5th percentile: for the table only, block 5 chooses the TMIV near), `depth_preview` (turbo on disparity).
  - `RecordingDepthStep.report` (10 ticks; per camera: record, grid, ticks, `scale_vs_other_cameras` (> 5 % off → warning), precision table, 3 previews; `_cross_camera` pairs) and `run_all(progress, delete_raw=True)` (validate, timeline, moved check (an unreadable still → "can't tell", never a stop), per camera estimate → fit → stabilise, a failing camera → `cameras_failed` + warning, cancel raises; report; raw ARRAYS deleted (the raw json with the grid record stays; a missing array = not done, so a rerun recomputes); `_summary` in depth_fit.json).
  - Tests `test_depth_report.py` (4): precision numbers; grid ↔ world round trip both projections (< 1e-6 px); U21 true rig median error 0.002 % (nearest-pixel reading gave 0.44 %: hence the bilinear reading), 1° TILT → 2.5 %, B 10 % long → ratio 1.10; a 1° turn about the vertical does NOT show (floor/ceiling distances unchanged: the 4.3 check catches turns); U18/U19 the whole block with fake models: 2 Instas done, the Ottica's kind mismatch is a warning, outputs (S, 512, 1024) float16, k 0.8, every report field, raw arrays deleted, 3 previews.
  - Real R12 (`run_all(delete_raw=False)`, 60 s with the raw depth reused): 5/5 cameras done; **scale vs the other cameras 0.99–1.02 for all five: the Otticas' metres agree with the Instas', so the VDA k ≈ 0.9 is right for this rig (the E0 tape expectation came from another setup): OPEN question closed.** Pairwise median error 2.5–9.7 %, within 5 % on 25–85 % of the shared points (worst: insta_2 / insta_3 pairs, ottica_4k_2 → insta_3): pose or depth-shape differences between cameras, to watch on the lab clip. Report near: Otticas 2.1–2.25 m, Instas 0.65 m, insta_2 0.30 m (something close to it): its 10-bit step is 324 mm at 10 m. Previews: `depth/previews/`, all five on one sheet in `depth/previews_all.jpg`.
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
- **Plan 2026-12-11 (details checked in the local TMIV 24 source + CTC configs, `Travail_PFE/tools/tmiv`):**
  - Findings that change the spec:
    1. **Otticas: the texture must be UNDISTORTED** (rig `undistorted: true`, intrinsics = lens profile K × focal scale; TMIV has no distortion model). Spec 5.3 "copy the I420 frames" is only right for the Instas. Undistort with the same maps as `CameraImagePreparer` (Y at full size, U/V with half-size maps).
    2. **Old recording:** the texture copy must also apply the OLD-RECORDING COMPAT 180° turn (Y, U, V planes), or the texture is upside down vs its depth.
    3. **VVenC like TMIV's own `encode.py`:** `vvencFFapp` (not `vvencapp`) with `share/config/vvenc/randomaccess_*.cfg`, `-q` per type, `--InputBitDepth/--OutputBitDepth 10`, `--IntraPeriod/--GOPSize` = the encoder's intraPeriod (32), `--POC0IDR 1`, `--SEIDecodedPictureHash 1`; geometry also `--VuiParametersPresent 1 --VideoFullRange 1 --TransferCharacteristics linear` and (colorized geometry, on in A_1) `--CbQpOffset 6 --CrQpOffset 6`. Checked by comparing our command lines with `encode.py --dry-run`. The vvencFFapp path is taken from the `vvenc_exe` folder (same bin).
    4. **QPs:** geometry needs much lower QPs than texture (CTC A01, also ERP: tex 26/30/38/51, geo 7/10/16/27 for RP1–RP4). We write `T01` rows with these as the start.
    5. **Rendering a source view** (leave-one-out, decode check): decoder/renderer `-v <camera_id>` uses that camera's entry in the sequence json; no "viewport" camera needed (only for `-P` pose traces, optional later). Leave-one-out = a copy of T01.json whose `sourceCameraNames` leaves camera i out, rendered by `TmivRenderer` (best_reference R_1) without encoding.
    6. A_1 has `geometryScaleEnabledFlag` (geometry atlases at half size), `dynamicDepthRange` (TMIV re-ranges depth on the content: our 16-bit near matters less), `maxAtlases 2`, `maxLumaPictureSize 8 912 896` (an Insta view is 7 372 800: fits; the encoder log line "Maximum luma samples per frame" is checked), level 3.5.
    7. TMIV reads `BitDepthColor` (8 is fine), requires even sizes, accepts fx ≠ fy (ours 804/801, 806/796). Frames_number need not be a multiple of the intra period (checked in the smoke test, unverified).
    8. **Disk:** full-resolution YUV inputs ≈ 30 GB per Insta and 4 GB per Ottica per 30 s at 30 fps (≈ 100 GB for the rig; 321 GB free now). Shown before the export; inputs kept until the encode passed (option to delete after).
    9. ERP depth upsampling must wrap across the 0°/360° seam (columns 0 and W−1 are neighbours).
  - Steps (each: offline tests with synthetic data, then the old recording):
    - **4.1 Conventions + camera parameters + sequence json** (`tmiv/tmiv_conventions.py`: `opencv_pose_to_tmiv`, `choose_near`, `build_tmiv_camera`, `build_sequence_config`) and the **synthetic TMIV test 5.6.1 FIRST**: a known plane + pose through the real TmivRenderer (confirms rotation direction and rounding before anything else is built on it). Tests U23.
    - **4.2 Textures** (`write_texture_video`): one frame per tick from the timeline rows (repeats copied), compat turn, Ottica undistortion, Suometry eye crop; streamed frame by frame.
    - **4.3 Depth** (`upsample_depth_to_texture`, `depth_to_tmiv_levels`, `write_depth_video`): model grid → texture size in inverse depth, edge-aware, ERP seam wrap; levels round(65535·near/d) in [1, 65535], invalid 0, U = V = 32768; streamed.
    - **4.4 Configs** (`TmivConfigTemplates` from the local CTC A_1/A_3/A_4 + our path formats, QP csv) + `TmivExportFolder` + `export.json` + `TmivExportStep.run_all`. Tests U24 (command lines vs encode.py --dry-run), U25 (atlas-name / progress parsing).
    - **4.5 Encoding** (`TmivToolPaths` from the colleague's keys, `TmivEncodingPipeline`: encoder → vvencFFapp per tex/geo atlas → mux RP1 → decoder `-v` render): smoke test 8 frames, then the full clip. The colleague's worker becomes a thin QThread wrapper (only `tmiv_saver.py` is on origin/auto_tmiv_conversion: look in their gui.py for the worker when wiring the UI).
    - **4.6 Validation:** leave-one-out renders (masked, exposure-normalised PSNR/SSIM + images), advisory. Suometry decision later (no Suometry in the rig now).
  - Real runs are CPU-heavy (TMIV encoder, VVenC): run in the background, 8-frame smoke tests first, report time per frame before a full clip.
  - Status 2026-12-11, 4.1 DONE, not committed: `tmiv/tmiv_conventions.py` (`opencv_pose_to_tmiv` (R_cv·M, Euler round trip warned > 1e-4: a saved rig rounds to ~1e-6), `rotation_from_euler`, `choose_near` (0.9 × p0.5 over ≤ 50 ticks), `build_tmiv_camera`, `build_sequence_config` (integer fps, sourceCameraIds 0..n−1), `depth_to_tmiv_levels`), `tmiv/tmiv_tools.py` (`TmivToolPaths.from_config` with the colleague's keys; vvencFFapp and share/config found next to the bin), `tmiv/tmiv_synthetic_test.py` (5.6.1). **Real TmivRenderer check PASSED: a tilted pinhole (yaw 25, pitch −8, roll 4, fx ≠ fy, off-centre principal point) rendered from a panorama matches its own image at 43.8 dB on 100 % of the view; the same with the pose 3° off: 14.0 dB.** This confirms the axes, Euler order, ERP direction, principal point as is, planar/radial depth and the level formula. Found: TMIV reads the sequence / viewport json relative to **`configDirectory`** (not inputDirectory): the export sets configDirectory = the export folder; the renderer writes the texture at the target camera's BitDepthColor (8 → yuv420p). Tests `test_tmiv_conventions.py` (3 + 1 real with PFE_TMIV=1). Real rig: near Instas 0.63 / 0.29 / 0.61 m, Otticas 2.13 / 1.99 m; Otticas pitch +12…+15° (looking down).
  - Status 2026-12-11, 4.2 DONE, not committed: `tmiv/tmiv_textures.py` `write_texture_video(video, frame_indices, path, turn, undistortion_maps, eye_rows, expected_size)`: one frame per tick (timeline.frame_index), streamed to a `.partial` then renamed; turn = OLD-RECORDING COMPAT (recorded flip ≠ config); Ottica undistortion with `CameraImagePreparer.undistortion_maps` (new public method, the depth path uses it too: same maps), chroma through `chroma_maps` (maps resampled at 2j + 0.5, then (m − 0.5)/2), border Y 0 / chroma 128; Suometry eye crop at even rows (`CameraImagePreparer.eye_rows`); size checked against the rig's texture resolution. Tests `test_tmiv_textures.py` (4): frames per tick, turn, size refusal, eye crop chroma, chroma maps follow a luma shift, and with the REAL ottica_4k_1 lens profile the texture's Y/U match the depth preparation within p99 3 / 4 levels. Real (`tests/real_data/test_old_recording_tmiv.py`): 23 frames per camera, Instas turned (254 MB each), Otticas undistorted (32 MB), frame 0 vs the prepared still NCC 0.997–0.998 (Instas), 0.987 / 0.992 (Otticas), 1 s per camera.
  - Status 2026-12-11, 4.3 DONE, not committed: `tmiv/tmiv_depth.py` `DepthUpsampler.build(model_record, texture_size, eye_top_row, wraps)` (lookup built once per camera: texture pixel centre → source (+ eye row) → model grid; 4 neighbours bilinear in INVERSE depth when all valid and within 10 %, else the nearest grid pixel (sharp edges, invalid stays invalid); 360° grids wrap at the seam; outside the model crop → invalid) and `write_depth_video(depth, valid, upsampler, near, path)` (levels via `depth_to_tmiv_levels`, U = V = 32768, `.partial` then renamed; reports the share invalid / closer than near). Tests `test_tmiv_depth.py` (4): same size exact, a plane in 1/depth upsampled exactly (< 1e-5), edges stay two-valued, seam blends only with wrap, crop outside invalid, eye rows map back, video levels/chroma/clipping. Real: depth videos 23 frames, Instas 509 MB each (12 s: ~0.5 s per 3840×1920 frame → ~7.5 min per Insta per 900 frames), Otticas 64 MB; invalid 0 % (Instas) / 1.1–1.5 % (Otticas: timestamp box, lens borders); closer than near ≤ 0.09 %. **Leave-one-out with the real TmivRenderer** (no encoding): ottica_4k_1 rendered from the other four, 31 s, 17.9 dB exposure-normalised luma PSNR on 100 % of the view (`tmiv_export/leave_one_out_ottica_4k_1.jpg`): the far wall (TV, posters, both checkerboards) lands in place; near objects (the cart and screen on the right, the small table on the left) are displaced and the ceiling edge is warped: depth/pose errors near this camera (matches the 3–10 % cross-camera errors of 3.5). Advisory, to compare on the lab clip and after any rig refinement.
  - Status 2026-12-11, 4.4 DONE, not committed: `tmiv/tmiv_export.py` (`TmivExportFolder`: CTC-format paths inside `<recording>/tmiv_export/` (sequences/T01.json, T01/…yuv, tmiv_encode/mux/decode.json, qp.csv, export.json, `bitstream_path`, `vsb_info_path`); `TmivConfigTemplates` from the TMIV build's `share/config/ctc/miv_main_anchor` A_1/A_3/A_4 (only the sequence / viewport / pose-trace path formats changed); `check_encoder_limits`; `write_qp_file` / `read_qp_file` (CTC A01 QPs: tex 26/30/38/51, geo 7/10/16/27)), `tmiv/tmiv_commands.py` (encoder, vvencFFapp per video sub-bitstream from the encoder's **vsb info json** (`…RP0.json`, written by TmivEncoder: atlas id, type, size, bit depth: no file-name guessing), multiplexer (RP0 refused), decoder `-v`), `tmiv/tmiv_export_step.py` (`TmivExportStep.run_all`: done cameras only (narrowing allowed), disk check (4.5 B per pixel per tick + 10 %), near per camera, sequence json, texture + depth videos, configs, QP table, `export.json` written last = complete). **U24: our encoder, the 3 VVenC calls (tex/geo/tex) and the mux command are IDENTICAL to TMIV's own encode.py** (its MivVvencEncoder run with the same inputs, subprocesses captured). Tests `test_tmiv_export.py` (3: U24, templates/QPs/limits, run_all on the synthetic recording: files sizes, sequence, depth levels decode back to the fitted 1.6 m). Real: run_all on the 17:21 recording: 5 cameras, 23 frames at 2 fps, 2.48 GB, 41 s; warnings = the depth ones + "24.0 M luma samples for 2 atlases of 8.9 M: prune ≥ 26 %".
  - Status 2026-12-11, 4.5 DONE, not committed: `tmiv/tmiv_encoding.py` `TmivEncodingPipeline` (encoder → vvencFFapp per atlas listed in the vsb info json → multiplexer RPn → decoder rendering one source view, PSNR vs that camera's texture; a .log per program, one-line errors, cancel; `run_smoke_test` = 8 frames). **Resolution choice per camera** (`TmivExportStep(scales={camera: 1.0 | 0.5 | 0.25})`, recorded in export.json): textures area-averaged after turn/undistort/crop, depth sampled at (i + 0.5)/scale, focal × scale, principal point (c + 0.5)·scale − 0.5. Tests: `test_tmiv_encoding.py` (3, fake programs), scaling test in `test_tmiv_depth.py`, run_all with a half-size camera. **Benchmarks, 3 frames, 16 CPUs, RP1:** full resolution: encoder 243 s (atlases 3840×2304 ×2; 37.4 M luma samples per frame wanted vs 17.7 M room: heavy pruning), VVenC 51 s, mux 4 s, decoder 60 s, total 6 min, **check render of ottica_4k_1 20.8 dB**; Instas at half: encoder 71 s, VVenC 42 s, decoder 33 s, total 2.5 min, **29.7 dB**. Rough per-frame extrapolation for 900 frames (unverified): full ≈ 20 h encoder + ~4 h VVenC; half ≈ 5 h + ~3.5 h. **Smoke test (8 frames, Instas half, Otticas full) PASSED:** encoder 179 s (~21 s per frame after ~10 s start), VVenC 46 s (4 atlases; the first, intra frame costs most), mux 0.1 s, decoder 74 s, total 5 min, 651 kbps at RP1, check render of ottica_4k_1 from the decoded stream 29.7 dB; picture matches the real view (`tmiv_export/smoke8_ottica_4k_1.jpg`), the timestamp box (invalid depth) is filled from the floor, thin strips at the left/right edges. Revised rough 900-frame estimate, half-res Instas: ~5 h encoder + ~1–2 h VVenC (unverified).
  - Speed study 2026-12-11 (4.5 encoding ~30× faster; measured, NOT yet in the pipeline): baseline per frame (Instas half): TmivEncoder ~22 s (1–1.5 cores used of 16) + VVenC medium ~5.6 s (4 atlases) ≈ 27.6 s → ~7 h per 900 frames. Where the encoder time goes (TMIV log + variants, encoder only): ServerSideInpainter view ~2.8 s, HierarchicalPruner ~6.5 s, then ~12.5 s per frame after packing, single-threaded: the patch-margin filter stage 5 s, the rest = atlas building (`constructVideoFrames`: 5 per-pixel passes) ~7.5 s; informationPruning / packer options / quantizer / downscaler / colouriser: no measurable cost. Steps measured: (1) no pruning (`NoPruner` + `NoViewOptimizer`; fits because the half-res views total 7.4 M < 2 atlases of 8.9 M) 23 → 12.5 s; (2) `patchMarginEnabledFlag` false 12.5 → 7.5 s; (3) `overrideAtlasFrameSizes` [[1920, 2688] ×2] (58 % of the area; must be multiples of blockSize 64; too tight → 'Failed to pack basic view') same encoder time, 42 % less for VVenC; (4) **parallel encoder processes on separate frame ranges** (-f/-n, own outputDirectory): 14 processes = 0.79 s/frame (9× one process); memory ~0.35 GB + 0.1 GB per frame per process ⇒ 32-frame chunks ~3.6 GB (≈ 9 processes in 36 GB free) or 16-frame chunks; **separately muxed chunks JOIN into one stream** (second file without its 1-byte sample-stream header) and TmivDecoder decodes it (4 frames, 29.5–29.7 dB each); (5) VVenC `randomaccess_faster`: 7× faster than medium, −0.4 dB Y-PSNR, +5 % bits; 4 atlases at once (4 threads each) 1.75× faster than one by one with 16 threads. **End-to-end, same 8 frames:** encoder 179 → 58 s (one process), VVenC 46 → 2.8 s, 651 → 666 kbps, ottica_4k_1 check 29.75 → 29.55 dB. Projection 900 frames: ~0.8 s encoder (14 processes) + ~0.3 s VVenC + mux ≈ 1.2 s/frame ≈ 18 min (~23×); 32-frame chunks with 9 processes ≈ 18×. Caveats: no pruning needs the views to fit the atlases (full-res Instas do not); the decoder check costs ~12 s per decoded frame (check one short chunk only); intraPeriod 16 chunks' bitrate cost not measured; remaining ~7 core-s per frame is TMIV's atlas-building code (only a TMIV source change would cut it).
  - Status 2026-12-11, FAST ENCODING on branch `tmiv_fast_encoding` (not on calibration_mi_sesssion): `TmivExportStep(encoding="fast" | "reference")` (default fast; export.json "encoding"); `fast_encode_config` = the CTC config + NoPruner, NoViewOptimizer, patch margin off, information pruning off, `overrideAtlasFrameSizes` from `fit_atlas_sizes` (views stacked tallest-first on the least-filled atlas, rounded to blockSize + one spare block row: our half-res rig → 2 × 1920×2496), or the reference config + a warning when the views do not fit whole (full-res Instas). `TmivEncodingPipeline.run_fast`: chunks of 32 frames (= intraPeriod), `encoder_workers` (one per chunk, ≤ cpus − 2, ≤ 80 % of free memory / (0.35 + 0.1 GB per frame)), per chunk (`ChunkFolder`: own output folder, sources/configs from the export) TmivEncoder → all atlases through VVenC `faster` at once (4 threads each) → mux → raw atlases deleted; `join_bitstreams` (later chunks without their 1-byte header) → the export's A<frames>/T01/RP1 bitstream; decoder check on the first chunk only. Tests: fake-tool chunk/join/check test, `fit_atlas_sizes`/`fast_encode_config` test; U24 unchanged. Manual end-to-end script `Synchronisation/run_tmiv_end_to_end.py` (depth → export → encode → validation, one line per stage).
  - Status 2026-12-11, 4.6 BUILT, a finding OPEN, not committed: `tmiv/tmiv_validation.py` `TmivValidation.run_all(progress, frame=middle)`: per camera TmivRenderer from the OTHER cameras (uncompressed export; own sequence file `validation/T01_without_<camera>.json`, the export's T01.json untouched), metrics masked to the camera's own valid depth, exposure-normalised (gain + offset), luma PSNR + SSIM, image real / render / |diff|×3, `validation/validation.json`. Pure functions `exposure_normalise`, `masked_psnr`, `masked_ssim`, `comparison_image`, `sequence_without`; tests `test_tmiv_validation.py` (2). **Real (frame 11, Instas half, Otticas full, 6–9 s per camera):** insta 1/2/3 15.4 / 16.2 / 14.2 dB (SSIM 0.56–0.64), ottica 1/2 18.0 / 18.1 dB (SSIM 0.72–0.74). **Finding: rendered from the others, an Insta panorama only gets its middle band (roughly ±25° elevation); its ceiling and floor are inpainting streaks** — this dominates the Insta scores. Checked: Insta 1 from ITS OWN data → 46.4 dB / SSIM 0.999 (TMIV's ERP handling and our files are right); from Insta 2 alone → same missing ceiling/floor; ViewWeightingSynthesizer stretchFactor 100 → 1000 / 10000: no change (not triangle stretching). Cause still unknown: candidates = the Insta depth of ceiling/floor (3.3: upper/lower-half ±5–9 %), or another renderer rule. **Check (our 3.5 reprojection, insta_2's depth → insta_1's grid, frame 11):** share of insta_1's pixels that get any insta_2 sample per elevation band: 60–90° 0.1 %, 30–60° 1.2 %, 10–30° 18 %, ±10° 58 %, −10..−30° 59 %, −30..−60° 29 %, below −60° 4 %. World heights from both cameras' depth: ceiling ≈ +0.7 m above the cameras, floor ≈ −2.1 m. ⇒ mainly GEOMETRY: the cameras hang ~0.7 m under the ceiling and 3–5 m apart, so the ceiling (and the floor right under a camera) around one camera is seen by the others only at grazing angles, a few pixels: nothing to rebuild it from. Leave-one-out is therefore pessimistic for Insta ceiling/floor (in normal viewing TMIV takes them from the camera itself). Real depth issue on top: at 10–30° (ceiling-wall junction) insta_1 measures 17 % closer than insta_2's depth says (median ratio 0.83; other bands 0.95–1.01). **Impact of a 'seen by the others' mask (measured, not adopted):** projecting all other cameras' depth (no occlusion test, 3×3 dilation, < 1 s per camera) keeps 65–67 % of an Insta, 95–98 % of an Ottica; rescoring the same renders: insta 1/2/3 15.4→16.0, 16.2→16.5, 14.2→14.6 dB (SSIM +0.01–0.05), Otticas unchanged. ⇒ the missing ceiling is NOT what keeps the scores low: the errors are in the areas every camera sees (misplaced objects = depth/pose disagreement). Also: the floor under an Insta IS reached by the Otticas' depth, yet TMIV left it smeared (open). Mask caveats: built from the depth being judged (circular), no occlusion test (counts hidden points), scattered single points make speckle (would need a density rule). **Shift measured (DIS optical flow real → render, textured + forward/backward-consistent pixels only: 0–9 % of each view, so ROUGH; Insta band ±30°):** median shift insta 1/2/3 10.8 / 3.3 / 20.9 px (2.0 / 0.6 / 3.9°; insta 3 nearly no reliable pixels), ottica 1/2 3.2 / 7.1 px (0.2 / 0.5°). By distance: objects 2–4 m away shift 12–20 px in every camera, beyond 4 m 2.5–10 px ⇒ the error GROWS for nearer objects = depth / camera-position (parallax) disagreement, not a rotation error (a rotation would shift all distances alike); fits the 2.5–10 % cross-camera depth errors of 3.5. Insta 1 is the exception (similar at both distances: some rotation too, ~2°).

**Later (not v1):** the cross-camera agreement map (v1 passes None / weight 1), ICP, cross-camera scale refinement, smooth spatial correction.

---

## 3. Open items and things to verify during the build

Decided and closed: everything in sections A–H marked as decided. The user still has to **review the signatures in section E**; small adjustments during the build are fine if they respect section A.

Verify during the build (tests exist or it is a measurement; not design discussions):
- Suometry: horizon on the middle row, eye layout, flip over NDI. **The Suometry has never been tested** (offline on 2026-12-10: RTSP connection refused). config.json `stereo_eye: "top"` is a guess.
- **Recording throughput (found 2026-12-10, existing app, not caused by phase 1) → separate issue and branch, see `docs/handoff_stream_performance.md`.** Diagnosed 2026-12-10: no single step is too slow; the threads of all cameras + GUI wait on each other for Python's GIL in one process (Instas 15 fps with 3 Instas alone, ~9 fps with all cameras). Original note: with 5 cameras the app writes only ~3–5 snapshots/s (old and new recorder alike, 3 A/B runs each) and drops ~30–60 % of snapshots; the Instas decode only 6–12 fps. Block 4's clip fps = the slowest camera's rate, so this caps the TMIV frame rate. To investigate before real recordings (CPU decoding of three 4K H.264 streams + 4K previews in one process?). **SOLVED 2026-12-10 on branch `stream_optimisation`** (details: `docs/handoff_stream_performance.md` §7): each Insta runs in its own process (`process_camera_stream.py`, config `"separate_process": true`), lighter preview, recorder no longer copies snapshots. Result with 5 cameras + GUI: Instas 30 fps, Otticas 60 fps, recording 29.5 snapshots/s with 0 dropped. Data contract: frames still BGR and flipped; separate-process frames are read-only and must be copied if kept >1 s after leaving the buffer.
- **Repeated Insta frames in recordings (found 2026-12-10, open):** 19–22 % of `snapshots.csv` rows reuse the previous Insta frame, so a clip has ~23–24 different Insta frames/s instead of 30, which caps the TMIV clip rate. Cause: irregular Insta timestamps (spacing median 30.8 ms, gaps up to ~127 ms). Unchecked lead: `RtpCameraStream._timestamp` falls back to arrival times when the RTP timestamp is the sentinel. Separate issue.
- **Insta timestamps (found 2026-12-10):** Insta frames are stamped ~14 s IN THE FUTURE of the host clock (age_last ≈ −14 s), and the aligner offsets for the Instas moved from about −8 s to −13 s within 10 s. Existing behaviour; affects sync quality.
- **Instas recorded upside down (found 2026-12-10):** all three hang from the ceiling and config.json has `flip: false`, so recordings store them upside down (prohibited input for every model). Fix = `flip: true` for the Instas (RTSP flip already works), user to confirm. **DONE 2026-12-10 (user): `flip: true` for the three Instas in config.json.**
- **NDI + PyQt5 (found 2026-12-10):** `NDIlib` must be imported BEFORE PyQt5, otherwise the process dies with an access violation when NDIlib loads (main.py and lens_calibration/lens_calibration_app.py import in that order). And after NDI receivers were used, a normal process exit (even `os._exit`) hangs > 40 s in the NDI library's unload; `lens_calibration/lens_calibration_app.py` ends with `TerminateProcess`. Probably the cause of the `NdiCameraStream.stop()` "hang" below; the main app's exit was not changed.
- The Ottica 1280×720 crop for VGGT (e.g. 1268×720 → 518×294): arithmetic, do it at build.
- TMIV rotation direction and rounding: synthetic test 5.6.1.
- PanoVGGT/VGGT memory on 16 GB: not measured (user: they run fine).
- NDI on Python 3.14: works (PyPI `ndi-python` cp314). Found while testing, not fixed (existing app code): a `print` with "→" raises UnicodeEncodeError when stdout is not UTF-8 (redirected output), which breaks the NDI capture loop; and `NdiCameraStream.stop()` hung > 60 s in a test script.
- DAP far range: no cap, but it mildly under-reads far walls (one wall: −7.7 % after the per-camera scale at 10.7 m). depth_fit.json logs ref/pred by distance bin (4.9) to see whether one scale per camera is enough.
- Processing time: ESTIMATE ~17 min for a 30 s clip (was ~41 min with RePer360 at ~75 %; DAP is 0.12 s/frame vs 0.52). Derived, not measured: time a real clip. Levers if needed: lower fps, dropping the Suometry if the leave-one-out test says it adds nothing.
- Expected scales: ~1.0–1.1 for DAP (tape check ×0.99, ×1.11, ×1.07), ~1.15–1.2 for VDA. Warnings near the edges are normal.
- DAP temporal flicker on video: untested (single-image model). Check on ~100 frames of a static clip (per-pixel temporal std) before tuning the 4.8 stabiliser.
- The Suometry with DAP (half-height eye stretched ×2, black pole): untested.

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
     - `<camera_id>.yuv` (raw I420) + `<camera_id>.csv` (frame_idx, ntp_timestamp, mean_luma, repeated_missing, repeated_same_frame);
     - `snapshots.csv` (row, reference_ntp, aligner_enabled, dropped_before, per camera ntp/residual/repeated_missing/repeated_same_frame);
     - `recording.json` (per camera_id: resolution, flip, eye, fingerprint, files; `time_reference_camera_id` = the aligner's time reference, null when alignment is off — NOT the rig's space reference; aligner offsets and delays);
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
   - **DAP – Depth Any Panoramas** (replaces RePer360, user 2026-12-10): thin runner `model_runners/run_dap.py` (cwd = DAP repo root) on a flat PNG folder of prepared 2:1 ERP images, 1024×512. The runner resizes to exactly 1024×512 (INTER_CUBIC; a no-op when the preparer already did it) and normalises RGB/255 + ImageNet mean/std (the repo's training/eval path; `test/infer.py` skips the normalisation and reads ~6–8 % short). Output `<stem>_dap_raw.npy` float32 (512, 1024), sigmoid raw 0..1; **metres = 100·raw, RADIAL** (verified 2026-12-10: the floor is flat to ~1 cm when read as radial). No 10 m cap, so no raw cut. DAP's `pred_mask` is not used (it flags 0 % indoors, even on black pixels): validity comes only from our masks. (History: RePer360 ×10 saturated at 10 m and needed a raw ≥ 0.95 cut; superseded.)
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
- Running our own code inside the model envs, or loading models in the app's Python 3.14 env. **Accepted exception (user 2026-12-10):** one thin runner script per model, `model_runners/run_dap.py` and `model_runners/run_video_depth_anything.py`. They only call the model repo's own inference function on a PNG folder and save the npz/npy. No app logic, no imports from our app packages.
- Picking 3D points from a filtered or downsampled cloud as the source of truth. Picks come from unfiltered depth + pose.
- Using a calibration on a recording whose camera moved, or whose resolution or preparation fingerprint differs from the rig, WITHOUT a warning (the app warns and records it, never blocks: section 1 rule 4).
- Encoding only the `_tex_c` atlases when depth is sent (the `_geo_c` atlases are needed too); feeding VVenC 10-bit atlases without `--format yuv420_10`; mux test point = RP0 (input = output path).
- Reading a recording's .yuv without checking size == frames·w·h·1.5 (the colleague's branch wrote every frame twice).
- Feeding DAP any input size other than 1024×512, or without the ImageNet normalisation (both change the metric scale: 2048×1024 reads 15–20 % short, no normalisation 6–8 % short).
- Implementing anything without the user's explicit permission (section 1).


---

## B. Pipeline decisions

Decisions for the new pipeline (replaces the checkerboard extrinsics approach):
- Blocks: Capture (live app screenshot) -> Estimate (PanoVGGT for panoramas, VGGT for perspective) -> Merge+scale (Umeyama on user-picked pairs, ICP, one global scale from all tape measurements, floor levelling) -> rig.json -> validation render -> Depth (DAP panos, metric Video Depth Anything perspectives, fitted to calibration depth) -> TMIV export.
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
- One machine (lab A4000 16 GB), so no separate app is needed. The models run in their own Python env as subprocesses (two depth envs: `dap` py3.12 torch 2.7.1+cu128, `vda` py3.10 torch 2.1.1+cu121; `reper360` py3.9 stays on disk unused).
- The new pose calibration replaces `Synchronisation/calibration/`, but first MOVE what is reused: `views.py` → shared package; the checkerboard code (`pattern.py` + the intrinsic part of `parameter_engine`) → `intrinsics/`. Only then delete the old package (and the old `CalibrationWindow` / `ParameterFindingEngine`).

- Decisions 2026-12-10 (user):
  - the Suometry include/exclude choice goes in `rig_camera_choices.json` next to rig.json (per camera_id: included, reason, date, source = leave-one-out 5.6.3). rig.json is not touched after block 3; block 4.1 reads the choices file;
  - thin runner scripts (`model_runners/run_dap.py` (RePer360's runner until 2026-12-10), `model_runners/run_video_depth_anything.py`) are an accepted exception to "no own code in model envs": one small script per model, no app logic. VDA = thin runner on a PNG folder → npz key `depths` (fp16, vitl, input_size 392);
  - the block-2 cross-camera agreement map is deferred: v1 passes None (weight 1);
  - git: see section 1 rule 3.

- Blocks 4–5 decisions (2026-12-09):
  - send depth (not texture-only);
  - the recorder changes are allowed (start when all cameras are live, repeat the last frame flagged, files by camera_id + manifest, `snapshots.csv`);
  - block 5 writes a separate `tmiv_export/`, and the Encode button takes that folder;
  - recording errors → a warning when a recording is selected for encoding;
  - ~~RePer360 checkpoint = Matterport~~ superseded 2026-12-10: panorama depth = DAP `model.pth` (section D);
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
- Dev machine GPU: GTX 950, 2 GB (too small for the models). **Decided 2026-12-08: everything (app + models) runs on a dedicated lab computer with an RTX A6000 (48 GB).** **Corrected 2026-12-10: the lab GPU is an RTX A4000, 16 GB (Ampere), not an A6000.** Video Depth Anything Large at its default size won't fit; the E0 handoff has a trial order (smaller input_size, fp16, then vitb/vits). PanoVGGT/VGGT memory on 16 GB: not measured (user: they run fine). Lab PC (checked 2026-12-10): Windows 11 Enterprise, 63.7 GB RAM, had Python 3.12 only; decided to install 3.14 there for the app. The repo ships NDIlib built for cp313 (`Synchronisation/NDIlib.cp313-win_amd64.pyd`): NDI on 3.14 works via the PyPI `ndi-python` cp314 wheel (2026-12-10). Depth-model envs: `dap` py3.12 torch 2.7.1+cu128 (replaces `reper360`), `vda` py3.10 torch 2.1.1+cu121.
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

**The sendable version (with the must-NOT rules, the thin-runner risk and tests R1–R8 / P1–P4) is C:\Users\Ahnthony\Desktop\AAAPOINTCLOUDS\Info\Handof\DepthModels_E0_handoff.md (2026-12-10). It takes precedence over this summary.** Written 2026-12-10 so a separate chat can do E0 and come back correct (E0 is done, results below). Related: section G, section C, section E.

### Multiple Python versions: not a problem in itself
Each model gets its own env and interpreter. The app (Python 3.14, numpy 2.5) only launches commands and exchanges FILES: PNG in, .npy/.npz float32 out. numpy-1.x .npy/.npz files load in numpy 2 as long as nothing is pickled (never use allow_pickle).

The real constraints:
- one NVIDIA driver new enough for the newest CUDA build used (cu128 needs driver ≥ 570, cu126 ≥ 560, cu121 ≥ 530);
- run the models one at a time on the A4000 (16 GB: see the handoff section 5b);
- on Windows a conda env must be either "activated" or called via `conda run -n <env> --no-capture-output python ...` (or env\python.exe with `<env>\Library\bin` prepended to PATH), otherwise DLLs can fail to load. Record which way works.

### Chosen: one conda env per depth model (a shared one conflicts): `dap` py3.12 torch 2.7.1+cu128 (panoramas, 2026-12-10), `vda` py3.10 torch 2.1.1+cu121. (`reper360` py3.9 was the E0 env, superseded.)
- DAP: torch 2.7.1+cu128 + torchmetrics + DINOv3's requirements (ftfy omegaconf regex scikit-learn submitit termcolor); VDA pins torch 2.1.1 / numpy 1.24 / xformers 0.0.23.
- Never install into conda base or into the app's Python 3.14.

### DAP — Depth Any Panoramas (panoramas, decided 2026-12-10)
- Repo `Travail_PFE\Model\DAP` (github.com/Insta360-Research-Team/DAP, commit 595492d). Weights `Travail_PFE\Model\DAP_weights\model.pth` (HF Insta360-Research/DAP-weights, 1.46 GB, sha256 247f3375…7bc7d3). CC BY-NC 4.0 (fine for a school project, note it).
- Env `dap`: see above. cwd MUST be the repo root (relative DINOv3 path). Checkpoint: 0 missing keys (the runner fails if any are missing).
- Command: `python run_dap.py --frames-dir <flat PNG dir> --output-dir <dir> --checkpoint <model.pth> --input-height 512 --fp16`.
- Reads only `*.png` directly in the folder (subfolders ignored, no crash), checks 2:1, prints the free GPU memory at start and a `WARNING: peak reserved GPU memory …` line if the peak exceeds it.
- Output per image `<stem>_dap_raw.npy` float32 (512, 1024), raw 0..1, metres = 100·raw, radial. pred_mask not saved or used.
- fp16: 0.12 s/frame, 3.3 GB peak reserved; fp32 0.30 s/frame, 2.5 GB; fp16 vs fp32 median 0.1–0.25 %, worst pixel 0.9 %.

### RePer360 (panoramas) — SUPERSEDED 2026-12-10 by DAP; history only, not part of the design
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
- **Windows CUDA sysmem fallback hides OOM**: too-big configs run 12–25× slower instead of failing. The runners (VDA and DAP) print `WARNING: peak reserved GPU memory …` when the peak reserved memory exceeds the free GPU memory measured at start; the adapter must treat that line as a warning (recorded in the step report).
- Tape/room check (room ≈ 8.03 × 11.78 m): RePer360 ×10 OVERestimates ≈ +12..+24%; VDA UNDERestimates ≈ −14..−18%. Both inside ±25% → per-camera scale fit is essential; expected scales ≈ 0.8–0.9 (RePer360) and ≈ 1.15–1.2 (VDA). Because RePer360 overestimates, its 10 m ceiling is reached at ≈ 8–9 m real distance: cut raw ≥ 0.95 (×10 ≥ 9.5 m) BEFORE scaling. The scale warning range is widened to [0.7, 1.4] (spec 4.7) so these expected scales don't warn every time.
- images\Insta_3.png (captured 2026-12-09) has its bottom third black; the 2026-12-04 recording of Insta_3 does not. Check that camera/still before using it.
- **Final (2026-12-10): BOTH models get thin runners** (the accepted exception, see section A), on the lab PC in PFE025\model_runners\ (untracked): `run_reper360.py` (fp16 = 0.52 s/frame, median 0.04% from run.py; fp32 bit-identical) and `run_video_depth_anything.py`. RePer360's 10 m ceiling is hit in practice (a far wall at ~10.5 m). PanoVGGT/VGGT ran on the lab PC at least once (user). The full report for the main chat is in the side-session notes: E0-results-summary.md.
- **Superseded for the panoramas 2026-12-10:** the RePer360 lines above (expected scale 0.8–0.9, raw ≥ 0.95 cut, 10 m ceiling, `run_reper360.py`) no longer apply; DAP replaces RePer360 (see "DAP results" below). The memory check in both runners now compares peak RESERVED memory with the free memory at start.

### Panorama depth alternatives (web research 2026-12-10; DAP since tested and adopted, the others not tested)
- **DAP – Depth Any Panoramas** (Insta360 Research, CVPR'26): ERP-native, metric, 100 m head (no 10 m cap), Py3.12 / torch 2.7.1, CC BY-NC 4.0. github.com/Insta360-Research-Team/DAP. → TESTED and ADOPTED 2026-12-10, see "DAP results" below (×100 confirmed).
- PaGeR-metric-depth (ETH): most accurate indoors on paper, but 10–13 GB VRAM and Linux-only testing.
- DepthAnyCamera: light (MIT), but older torch 1.13 with custom ops.
- No released metric panoramic VIDEO depth model was found.

### DAP results (lab PC 2026-12-10, full report `AAAPOINTCLOUDS\E0_tests\dap\DAP_test_report.md`) → ADOPTED
- (a) Install OK, 0 missing keys. (b) 1024×512 fp16: 0.12 s/frame, 3.3 GB; 2048×1024 is slower AND shrinks all depths 15–20 %, so the input stays 1024×512.
- (c) Tape (each Insta to its walls + camera heights): mean error 6.7 % before scaling; per-camera scales ×0.99/×1.11/×1.07; after the scale rms 5.2 %, worst 10.9 % (RePer360: 10.7 % / 25.4 %). Far wall 10.71 m: −7.7 % after scale (mild compression, not a cap). Camera height under-read −2.5..−11 % (RePer360 was better on height alone). The result holds for every wall band tried in the test (−20..+20° to −4..−1°).
- (d) pred_mask flags 0 % indoors, even on black pixels → not used. (e) A black band changes depth elsewhere by 1–5 % (RePer360 10–35 %). (f) Radial confirmed (floor rms 0.5–1.2 cm): passes to TMIV unchanged. (g) Straight walls, wall noise 7.5–9 cm (RePer360 12–14 cm).
- **I/O correction:** RGB/255 + ImageNet mean/std. The old "no ImageNet norm" below came from test/infer.py and reads 6–8 % short.
- Switch rule met; the hybrid idea (RePer360 < 8 m) is dropped: DAP is also better at short range.

### DAP fit check (2026-12-10, code read before the test; superseded by "DAP results" above)
- I/O: RGB/255 (no ImageNet norm: WRONG, see above), no mask or intrinsics; H, W multiples of 16; resize to 512×1024 (trained size; also try 1024×2048, never native 3840×1920). Output = sigmoid 0..1, **metres = raw×100, RADIAL** (depth2point uses unit rays), same size as input. `pred_mask` (validity) exists but the scripts don't save it (not needed: it flags nothing indoors).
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
5. **Models and TMIV tools run as external commands through one runner.** No app code runs in their environments. **Accepted exception (user 2026-12-10):** one thin runner script per depth model, `model_runners/run_dap.py` and `model_runners/run_video_depth_anything.py`: it only calls the model repo's own inference function on a PNG folder and saves the npz/npy. No app logic, no imports from our packages.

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
| image_preparation.py | `CameraImagePreparer` | class | `prepare(frame_bgr, target)` → `PreparedImage`: eye crop, flip check, pole/timestamp/static masks, black (value-0) region mask on ERP cameras, undistortion, model crop/resize |
| | `read_colour_image(path)` | function | np.fromfile + cv2.imdecode (rule 8); used everywhere instead of cv2.imread |
| | `PreparationTarget`, `PreparedImage`, `ImagePreparationRecord` | dataclasses | target = full resolution or a model input; image + valid mask + record (eye rows, crop box, scales) |
| | `load_static_mask(settings)` / `save_static_mask(settings, mask)` | functions | `static_masks/<camera_id>.png` (source resolution, white = valid; user-painted once, optional) |
| geometry.py | functions | — | umeyama_sim3, `unproject_erp(pixel_centres, width, height, lat_range)` (replaces using `views.erp_pixels_to_rays`, which only does ±90°), unproject_perspective, fit_plane_ransac, metric_scale_from_measurements, rotation_fit_from_rays, model_intrinsics_to_full_resolution, … |
| views.py | (existing, MOVED from calibration/ to `shared/views.py`, done 2026-12-10) | — | `erp_pixels_to_rays` (±90° only), ViewRenderer |
| camera_rig.py | `CameraRig`, `CameraRigEntry`, `DepthReference` | dataclasses | rig.json: `load`, `save`, `entry(camera_id)`. Not modified after block 3 |
| | `RigCameraChoices`, `CameraChoice` | dataclasses | `rig_camera_choices.json` next to rig.json (Suometry include/exclude from 5.6.3): `load(rig_path)`, `save(rig_path)`, `is_included(camera_id)` |
| external_tool_runner.py | `ExternalToolRunner` | class | `run(command, working_folder, on_output_line, extra_environment)` → exit code; `cancel()`. Used by all model adapters and the TMIV pipeline |
| models/model_environment.py | `ModelEnvironmentSettings` | dataclass | Per model (config.json `model_environments`): env python or conda env, repo folder, checkpoint |
| | `check_model_environment(settings)` | function | → `EnvironmentCheckResult`: file checks only, nothing is launched (env python.exe, repo folder, checkpoint, runner script exist). Simplified 2026-12-10 (user): the runners already report GPU memory and missing checkpoints |
| models/model_adapters.py | `ModelAdapter` | base class | `__init__(environment)`, `output_type`, `depth_kind`, `preparation_target()`, `write_inputs(images, names, folder)`, `build_command(input_folder, output_folder)`, `working_folder()`, `read_outputs(output_folder, names)` |
| | `PanoVGGTAdapter`, `VGGTAdapter` | subclasses | `read_outputs` → `SceneReconstructionResult` (poses c2w, depth, confidence, intrinsics, names) |
| | `DepthAnyPanoramasAdapter`, `VideoDepthAnythingAdapter` | subclasses | `read_outputs` → `DepthPrediction` (DAP raw ×100, radial, no raw cut; VDA planar). Commands call the thin runners |
| workflow/workflow_controller.py | `WorkflowController`, `WorkflowStep`, `StepState` | class + dataclass + enum | The ordered steps and their state (locked/available/running/completed/stale), redo, cancel, discard. Locked only when an INPUT FILE is missing, never because of a warning |
| workflow/step_runner_thread.py | `StepRunnerThread` | QThread | Runs one job with a `ProgressReporter` that emits progress(int, str) and log(str); finished_with(result), failed(str) |

#### Block 0 — intrinsics tool (intrinsics/)
| Name | Kind | Responsibility |
|---|---|---|
| `CameraIntrinsicsProfile` | dataclass | lens_profiles/<camera_id>.json: fx, fy, cx, cy (i+0.5), distortion, source |
| `CheckerboardIntrinsicsCalibrator` | class | Collects checkerboard views (live or files) → profile; reuses the checkerboard code MOVED from calibration/ (pattern.py + intrinsic part of parameter_engine), now `intrinsics/checkerboard_pattern.py` + `intrinsics/checkerboard_detection.py` (2026-12-10) |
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
| `DepthStabilizer` | class | 4.8 steps 4–6 (state over time): `__init__(global_fit, background, median_moving_pixels)`, `stabilize(predicted, frame_gray, valid)` |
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
    stretch_eye_to_2_1: bool                   # Suometry for DAP / PanoVGGT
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
    model_name: str              # "panovggt" | "vggt" | "dap" | "video_depth_anything"
    python_executable: Path      # the env's python.exe (or conda_env_name + "conda run")
    conda_env_name: str | None
    repository_folder: Path; checkpoint_path: Path
    def command_prefix(self) -> list[str]: ...  # [python_executable] — the env's python.exe directly, never "conda run" (it rejects multi-line -c and can buffer output); the env's DLL folder (Library\bin) is added to PATH
@dataclass
class EnvironmentCheckResult:
    ok: bool; messages: list[str]                 # one message per missing file
def check_model_environment(settings: ModelEnvironmentSettings) -> EnvironmentCheckResult: ...   # file checks only, launches nothing

# models/model_adapters.py
@dataclass
class SceneReconstructionResult:
    image_names: list[str]; camera_to_world: np.ndarray  # (S, 4, 4) model units
    depth: np.ndarray                                    # (S, H, W) float32
    confidence: np.ndarray | None; intrinsics_model: np.ndarray | None   # (S, 3, 3), model pixels, converted to i+0.5
@dataclass
class DepthPrediction:
    frame_names: list[str]; depth_metres: np.ndarray     # (S, H, W) float32 metres before the scale fit; NaN only where the runner output is non-finite
    depth_kind: str; output_type: str
    warnings: list[str]                                  # e.g. the runner's "WARNING: peak reserved GPU memory …" line (sysmem spill)
class ModelAdapter:
    output_type: str            # "metric_depth" | "depth_up_to_scale" | "affine_disparity" | "pose_and_depth"
    depth_kind: str             # "radial" | "planar"
    def __init__(self, environment: ModelEnvironmentSettings): ...
    def preparation_target(self) -> PreparationTarget: ...
    def write_inputs(self, images: list[PreparedImage], names: list[str], input_folder: Path) -> None: ...  # PNG folder, images only
    def build_command(self, input_folder: Path, output_folder: Path) -> list[str]: ...
    def working_folder(self) -> Path: ...                # ★ VDA (./checkpoints) and DAP (relative DINOv3 path) need cwd = repo root
    is_video_model: bool                                 # True: temporal model (VDA, whole clip per call); False: single-image (DAP)
    def read_outputs(self, output_folder: Path, names: list[str]) -> SceneReconstructionResult | DepthPrediction: ...
class PanoVGGTAdapter(ModelAdapter):                     # read_outputs → SceneReconstructionResult; radial
    output_type = "pose_and_depth"; depth_kind = "radial"
class VGGTAdapter(ModelAdapter):                         # read_outputs → SceneReconstructionResult; planar
    output_type = "pose_and_depth"; depth_kind = "planar"
class DepthAnyPanoramasAdapter(ModelAdapter):            # thin runner model_runners/run_dap.py (cwd = DAP repo root); PNG 1024×512 → <stem>_dap_raw.npy; metres = 100·raw; no raw cut; pred_mask unused
    output_type = "metric_depth"; depth_kind = "radial"; is_video_model = False; METRES_PER_RAW = 100.0; MODEL_INPUT_SIZE = (1024, 512)
    # preparation_target() = PreparationTarget("model_input", (1024, 512), crop_to_aspect=False, stretch_eye_to_2_1=True); the preparer resizes with INTER_CUBIC (the tested path)
class VideoDepthAnythingAdapter(ModelAdapter):           # thin runner model_runners/run_video_depth_anything.py; PNG folder → npz "depths"; vitl fp16 input_size 392
    output_type = "metric_depth"; depth_kind = "planar"; is_video_model = True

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
    snapshot_count: int; dropped_total: int
    time_reference_camera_id: CameraId | None     # the aligner's time reference (its first camera); None when alignment is off. Not the rig's space reference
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
    camera_ntp: dict[CameraId, float]; residual_ms: dict[CameraId, float]
    repeated_missing: dict[CameraId, bool]; repeated_same_frame: dict[CameraId, bool]
@dataclass
class CameraLogRow:
    frame_idx: int; ntp_timestamp: float; mean_luma: float
    repeated_missing: bool        # no frame from this camera for the snapshot: its last frame was written again
    repeated_same_frame: bool     # the aligner handed over the same frame as the previous row (camera slower than the snapshot rate)
    @property
    def repeated(self) -> bool: ...   # either reason; block 4 skips inference on both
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
                 median_moving_pixels: bool): ...     # 3-tick median on moving pixels (single-image models: DAP)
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
    #   prepared = [CameraImagePreparer(settings[id], load_static_mask(settings[id]), profile).prepare(read_colour_image(path), adapter.preparation_target())   # np.fromfile + cv2.imdecode (rule 8) for id in group]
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
estimate = estimate_disk_and_time(recording, rig, job, seconds_per_frame={"dap": 0.12, "video_depth_anything": 0.155})   # inference only; add PNG writes and one weight load per call
envs = {name: ModelEnvironmentSettings(**cfg) for name, cfg in config["model_environments"].items()}
for env in (envs["dap"], envs["video_depth_anything"]):
    check = check_model_environment(env)                # file checks only; shown on RecordingSelectionPage
adapters = {cid: DepthAnyPanoramasAdapter(envs["dap"]) if rig.entry(cid).projection.startswith("equirect")
                 else VideoDepthAnythingAdapter(envs["video_depth_anything"]) for cid in job.camera_ids}
depth_folder = DepthFolder(recording.path)
step = RecordingDepthStep(recording, rig, rig_path, depth_folder, settings, adapters, runner, job)
controller.run("depth", step.run_all)
    # run_all:
    #   depth_folder.save_rig_copy(rig_path)            (4.1.7)
    #   timeline = step.build_timeline()                 → RecordingTimeline.build_from(recording.read_snapshot_log(), job); depth_folder.save_timeline
    #   step.check_cameras_not_moved()                   → still = preparer.prepare(read_colour_image(entry.calibration_still_path), adapter.preparation_target())
    #                                                       frame = preparer.prepare(video.read_bgr(timeline.frame_index[cid][0]), adapter.preparation_target())
    #                                                       measure_camera_movement(still, frame, entry.projection)
    #   for cid in job.camera_ids:
    #     step.estimate_depth(cid):
    #        if depth_folder.raw_input_hash(cid) == hash(inputs): skip   (resume)
    #        for chunk in chunks(timeline, cid, adapter):      # DAP: any size, prefer large (each call reloads the 1.46 GB weights); VDA: the whole clip (temporal windows)
    #           frames = [preparer.prepare(video.read_bgr(i), adapter.preparation_target()) for i in unique_indices]
    #           depth_folder.save_model_record(cid, frames[0].record)
    #           adapter.write_inputs(frames, names, in_dir); runner.run(adapter.build_command(in_dir, out_dir), adapter.working_folder(), p.log)
    #           prediction = adapter.read_outputs(out_dir, names); raw[chunk_ticks] = prediction.depth_metres (repeats copied)
    #        depth_folder.save_raw_input_hash(cid, hash(inputs))
    #     step.fit_and_stabilize(cid):
    #        reference = build_reference_depth(entry, depth_folder.model_record(cid), None, rig.floor_z)
    #        luma_bg = build_background_texture(luma of every 3rd tick)
    #        samples = 50 non-repeated ticks; static = find_static_pixels(gray_t, luma_bg, valid, raw[t-2:t+3], reference.weight)
    #        fit = fit_depth_scale(raw[samples], reference, static, adapter.output_type)
    #        background = build_background_depth(raw[every 3rd tick], fit, static masks, luma_bg, valid, reference)
    #        stabilizer = DepthStabilizer(fit, background, median_moving_pixels=not adapter.is_video_model)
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
2. **`ModelAdapter.working_folder()`:** VDA loads `./checkpoints/...` and DAP loads its DINOv3 code by a relative path, so commands must run from the repo root.
3. **The `RecordingWorker` constructor changes** (it takes a writer). `MainWindow._on_record_toggle` builds the writer. (Full list of changed existing signatures: "Changes to existing code" above.)
4. **VDA chunks must be the whole clip:** VDA's temporal consistency only holds inside one call. DAP can use any chunk size (prefer large: the weights load once per call).
5. **The background texture** reads the luma of the whole clip. Every 3rd tick keeps memory bounded (900 × 1280×720 bytes ≈ 0.8 GB at full rate).
6. **VDA input — CLOSED (user 2026-12-10, decision #30):** the CLI only takes a video and writes a .ply per frame plus two mp4s. Decision: the thin runner `model_runners/run_video_depth_anything.py` on a PNG folder → npz key `depths` (vitl, fp16, input_size 392). DAP also uses a thin runner (`model_runners/run_dap.py`; RePer360's until 2026-12-10). Both are the accepted exception to design rule 5.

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
- Renames: `TmivExportStep.choose_range` → `choose_near_per_camera`; `DepthStabilizer.per_frame_model` → `median_moving_pixels` + `saturation_m` (2026-12-10 later: `saturation_m` dropped with RePer360).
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
   - **How to get a lens profile (block 0):** run the separate app from `Synchronisation/`: `..\..\app_venv314\Scripts\python.exe lens_calibration\lens_calibration_app.py` → pick the Ottica → Checkerboard tab (15–25 captures of a hand-held board, tilted, covering the corners; countdown available) → Solve → Save; or the Field of view / manual tab (approximate). Saved to `Synchronisation/lens_profiles/<camera_id>.json` and set as the camera's `lens_profile` in config.json; restart the main app after saving. A profile is only valid at the zoom/focus it was made at (write it in the Note). When a perspective camera has no profile, Estimate must say so in its warning and give this how-to in one line.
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

v3 was agreed 2026-12-09. v4 (2026-12-10) applies the user's feedback: lowest common fps, 4.3 reduced to a warning, validations never block, E0 env setup. Consistency pass 2026-12-10: E0 done (two envs), thin runners accepted, `rig_camera_choices.json`, agreement map deferred, RePer360 raw cut, scale warning range [0.7, 1.4]. Later 2026-12-10: RePer360 replaced by DAP (no raw cut, expected scale ~1.0–1.1). Classes and signatures: section E. E0 details: section D. Related: section A, section H, section F, section 1, section 1 rule 4.

## Blocks 4–5: substeps v4 (2026-12-10; nothing built)

v4 changes from v3, after user feedback:
- the clip runs at the lowest common fps;
- 4.3 is reduced to a tick-0 warning;
- **no validation ever blocks the workflow**; only an unreadable input excludes that one camera;
- new E0: set up and time the depth-model environments before building block 4.

Conventions: see the data contract in memory. The TMIV facts were verified in the TMIV v24 source (reference-tmiv-source).

### R. Recorder prerequisites (the colleague's recorder)
- R1. Write nothing until every enabled camera has delivered a frame.
- R2. When a camera is missing from a snapshot, write its last frame again, with `repeated_missing = 1` in its CSV. When the aligner hands over the same frame as the previous row (same ntp_timestamp), write it and set `repeated_same_frame = 1`. So row k = snapshot k for every camera. Two columns so a recording can tell "the stream struggled" from "the camera is just slower" (user 2026-12-10).
- R3. Files are named by camera id: `<camera_id>.yuv`, `<camera_id>.csv` (frame_idx, ntp_timestamp, mean_luma, repeated_missing, repeated_same_frame).
- R4. `snapshots.csv`, one row per written snapshot:
  - row, reference_ntp, aligner_enabled, dropped_before;
  - per camera: ntp, residual_ms, repeated_missing, repeated_same_frame.
- R5. `recording.json`, written at stop:
  - format version, start and stop time, snapshot count, drops, `time_reference_camera_id` (the aligner's time reference, null when alignment is off);
  - aligner offsets and delays (at start and at each recalibration);
  - per camera: id, name, model, projection, resolution, flip, stereo_eye, ndi_bandwidth ("lowest" can lower the NDI resolution, config.py), settings fingerprint, files, frame count.
- R6. Guards:
  - odd width/height → refuse to start;
  - a frame-size change or reconnect → stop that camera's file and flag it;
  - aligner disabled → GUI warning and flagged rows.
- R7. NdiCameraStream gets an optional `flip` (default False), like RTSP. No effect on existing configs.
- R8. The recorder writes no T01.json. Use our duplicate-free RecordingWorker.

### E0. Model environments (DONE on the lab PC 2026-12-10; details in section D)
1. One env per depth model (a shared one conflicts):
   - `dap`: py3.12, torch 2.7.1+cu128 (replaces `reper360` py3.9, 2026-12-10);
   - `vda`: py3.10, torch 2.1.1+cu121 (setuptools<81).
2. Checkpoints: `DAP_weights\model.pth` (DAP) and `metric_video_depth_anything_vitl.pth`.
3. Both run through thin runners (`model_runners/run_dap.py`, `model_runners/run_video_depth_anything.py`): DAP 1024×512, ImageNet norm, fp16, 0.12 s/frame, 3.3 GB; VDA vitl fp16 input_size 392, 0.155 s/frame, ~10 GB (the only vitl config that fits 16 GB).
4. DONE: env python paths, repo and checkpoint in config.json (`model_environments`: panovggt, vggt, dap, video_depth_anything).
5. DAP tested and adopted 2026-12-10 (section D, "DAP results"); RePer360 is no longer part of the design.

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
2. Per camera, its real rate = non-repeated frames (neither repeated column set) / clip duration.
3. **Clip fps = the lowest common rate:** floor(the slowest camera's rate), an integer. Ticks sit on a regular grid at that fps; each tick takes the nearest snapshot row.
   - Snapshots run at about the time reference camera's rate (polled at 30 Hz), so faster cameras would otherwise get repeated frames.
   - This also cuts the depth work.
3. Report: drops, rows with the aligner off, repeated frames per reason (from the two columns only), and sync quality = max |residual_ms| per tick (flag above 1/(2·fps)).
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
   - every ERP camera (Insta, Suometry): auto-mask black BANDS at the top/bottom edge, like the Suometry pole (DAP fills them with plausible depth and its pred_mask flags nothing; an Insta black band was seen in images\Insta_3.png). Narrowed 2026-12-10: not every black region, the lab ceiling is black (see phase 1 step 3 status);
   - DAP input: resize to exactly 1024×512 with INTER_CUBIC (the tested path);
   - Ottica: timestamp mask + model crop.
3. Model inputs in chunks: a PNG folder for both (DAP, exactly 1024×512 ERP; VDA, the cropped Ottica frames, the whole clip in one call).
4. Repeated ticks are not inferred; they copy the previous depth.

#### 4.5 Depth inference (CLIs in the model envs)
- Both models run through thin runner scripts in our repo (accepted exception to "no own code in model envs", user 2026-12-10): `model_runners/run_dap.py`, `model_runners/run_video_depth_anything.py`. One small script per model, no app logic.
- DAP (replaces RePer360, 2026-12-10):
  - RGB/255 + ImageNet mean/std inside the runner; the adapter writes plain PNGs;
  - metres = 100·raw (sigmoid output); radial; no cap, so no raw cut;
  - output = 512×1024 always (the model grid); pred_mask unused.
- Both runners print the free GPU memory at start and `WARNING: peak reserved GPU memory …` when the peak exceeds it (Windows sysmem fallback hides OOM); the adapter turns that line into a warning.
- Video Depth Anything: thin runner on a PNG folder → npz key `depths` (N, H, W); vitl, fp16, input_size 392 (decision #30 closed 2026-12-10). No mp4, no `--fp32`, no `--max_res`.
  - Planar (verified 2026-12-10, still checked in 4.7); 32-frame windows, no seam jumps seen in E0.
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
   - metric k in [0.7, 1.4] (widened 2026-12-10: expected ~1.0–1.1 for DAP (tape ×0.99/×1.11/×1.07) and ~1.15–1.2 for VDA (E0), at the edges of the old [0.8, 1.25]); outside → warning only;
   - static fraction > 5%.
4. Optional:
   - a smooth spatial correction if the flatness check fails;
   - cross-camera scale refinement on overlapping static pixels.

#### 4.8 Stabilisation (in order)
1. Background texture = the per-pixel temporal median of luma over the clip.
2. Static mask per tick = NCC(frame, background texture) > 0.9.
3. Background depth B = the temporal median of k·pred over the static ticks. Pixels never static use the calibration reference.
4. k_t = k × the median of B / (k·pred_t) over the static pixels; fall back to k if < 2% are static. Then a 5-tick median, then an EMA (α 0.3).
5. Static pixels → B. Moving pixels (dilated, with a 5-tick hysteresis, soft border) → k_t·pred_t. For single-image models (DAP), a 3-tick median on moving pixels.
6. Invalid = preparation mask ∪ pred ≤ 0 ∪ non-finite. (No raw cut: DAP has no ceiling.)
7. Known limit: someone standing still for most of the clip becomes background.

#### 4.9 Save, report, gate
1. `depth/<camera_id>.npy` float16 metres (S, h, w) on the model grid, `_valid.npy`. Delete raw/.
2. `depth_fit.json`: per camera k, the k_t stats, static fraction, flatness, model, kind, grid record; the median ref/pred ratio per distance bin (0–3, 3–6, 6–9, ≥ 9 m: shows whether one k per camera is enough, DAP under-reads far walls a little); cross-camera agreement on 10 ticks.
3. Previews.
4. Precision table per camera (the 10-bit atlas step at 1, 3, 5, 10, 15 m for its near; DAP returns depths beyond 10 m).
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
- Ottica stream = 1280×720 (confirmed by the user). Insta stream = 3840×1920 (measured live 2026-12-10). The blocks 1–3 Ottica model crop (e.g. 1268×720 → 518×294) and the VDA crop are computed at build.
- DAP far range: no cap, but a mild under-read of far walls (one wall, −7.7 % after scale at 10.7 m); the depth_fit.json distance bins (4.9) show whether one k per camera is enough. Add a depth-dependent correction only if real clips show a consistent trend.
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
