# Test plan — phases 3 (depth) and 4 (TMIV export), 2026-12-11

Written while the lab is dark. Three kinds of tests:

- **R tests** use the existing recording `recordings/record_20261210_172123` (made at 17:21) with the rig of session `20261210_230740`.
- **U tests** are offline unit tests with synthetic data. They stay in the suite for good.
- **L tests** need the lab. Each states what we expect to see.

The last section explains how the R and L tests (and any code that exists only for the old recording) are removed after the lab check.

---

## 1. What the existing recording is, and how it differs from a recording made today

Checked 2026-12-11 with the current code (`RecordingFolder`, `RecordingManifest`) and the current config.json:

| | This recording (17:21) | Today's recorder + config |
|---|---|---|
| Manifest `format_version` | 2 | 2. It loads with the current code; same fields. |
| `snapshots.csv` / `<camera>.csv` columns | as in the code | same |
| Video files | raw I420; sizes exact (35 frames each) | same |
| **Insta `flip`** | **false**: frames stored upside down | **true** (changed 2026-12-10 evening): frames stored upright |
| Ottica `lens_profile` | none (profiles made later) | ottica_4k_1/2.json |
| Ottica `timestamp_box` | not in config yet | (0, 668, 380, 52) |
| Insta stream path | in-process RTSP | **one process per Insta** (`separate_process`, commit c30181c, 22:44). **Never used for a recording yet.** |
| Rate | 35 snapshots in 11.1 s (~3/s), 28 dropped | expected 29.5/s, 0 dropped (handoff_stream_performance.md §7) |
| Repeated frames (no new frame) | Instas 4–7 / 35, ottica_4k_2 1 / 35 | expected ~20 % of Insta rows (open issue) |
| Content | **nothing moves** (0.0–0.1 % pixels change) | — |

**Why the fingerprints differ (found by re-computing them):**
- Insta: only `flip`.
- Ottica: only `lens_profile` + `timestamp_box`.
- `lens_profile` and `timestamp_box` act at preparation time, not on the recorded pixels, so they are harmless for a raw recording.
- `flip` does change the recorded pixels. Rotating the frame 180° matches the 23:07 still exactly: NCC 0.998–0.999, shift < 0.5 px.

**Cameras did not move between 17:21 and 23:07:** recording frame 0 vs calibration still, after the flip, gives shift < 1 px and NCC ≥ 0.99 on all 5 cameras.

**Consequences for the build:**
1. The "settings changed" check (`RecordingFolder.find_issues`) should split the fingerprint into two parts:
   - **recorded-pixel** fields (resolution, flip, stereo_eye, ndi_bandwidth): a difference is a real problem, or handled (flip);
   - **preparation-time** fields (lens_profile, static_mask, timestamp_box, lat range): the current values are simply used, with an info line.
2. A recording whose `flip` ≠ the rig's `flip` is rotated 180° when read. Only the old recording needs this (see §5: it is kept in one marked place).

---

## 2. R tests — with the existing recording (static room, ~3 fps, 35 frames)

They cover everything except moving people. Each has an expected result.

| # | Block | Test | Expected |
|---|---|---|---|
| R1 | 4.1 | select recording + rig: issues listed, nothing blocks | the split fingerprint check from §1: Insta "flip differs → rotated", Ottica "lens profile / timestamp box added → current ones used"; dropped 28; repeated 1–7 per camera |
| R2 | 4.1 | `depth/calibration_rig.json` copy, camera choices default = all 5 | file identical to rig.json |
| R3 | 4.2 | timeline | slowest real rate = (35 − 9) / 11.1 s ≈ 2.3 → clip fps = 2. Report: repeated per reason; sync max\|residual\| 199 ms < 1/(2·fps) = 250 ms → not flagged; written to `timeline.json` |
| R4 | 4.3 | camera-moved check on tick 0 | **no warning** on all 5 (known-good negative: < 0.3° / 2 px) |
| R5 | 4.3 | same with the frames shifted on purpose (ERP rolled by 1°, Ottica shifted 5 px; done in the test, not on disk) | a warning naming exactly that camera |
| R6 | 4.4 | decode + prepare tick 0 | the prepared tick-0 frame ≈ the prepared calibration still (mean abs diff < 3 grey levels on valid pixels); clock box masked on Otticas; Insta black-band mask matches the still's |
| R7 | 4.5 | DAP on the Instas, VDA on the Otticas | runs with no memory warning; repeated ticks are not inferred (the runner gets only the non-repeated frames); time recorded for the estimate |
| R8 | 4.5 | resume + cancel | second run: no model call (input hash); cancel mid-run: no process left, GPU freed |
| R9 | 4.6 | reference depth onto the model grid | tick-0 reference vs the calibration depth × to_metres, read back through both preparation records: identical (< 0.1 %) |
| R10 | 4.7 | global fit per camera | static fraction > 80 % (empty room); k in [0.7, 1.4], expected DAP ~1.0–1.1 and VDA ~1.15–1.2; tile flatness < 10 %; median ratio per distance bin flat within ~5 % |
| R11 | 4.8 | stabilisation on a static clip | output depth per pixel constant across ticks (std/mean < 0.5 % on valid pixels); k_t = k within 1 % |
| R12 | 4.9 | outputs | `depth/<camera>.npy` float16 (S, h, w), `_valid.npy`, `depth_fit.json` with every field of 4.9.2, raw/ deleted, previews written |
| R13 | 4.9 | **cross-reprojection on tick 0**: the first real test of rig + depth together. Each camera's pixels → world → other cameras | on walls, the warped image agrees with the real one (masked, exposure-normalised error map). Expected: misalignment of a few px Insta↔Insta, ≲ 10 px Insta↔Ottica (the rig's ±5–11 cm). The error images are kept for review. |
| R14 | 5 | TMIV export of 8 ticks (all 5 cameras) | sequence json + yuv written; encoder, multiplexer and decoder run (TMIV is built locally); geometry atlases encoded too; yuv420_10; real fps |
| R15 | 5 | leave-one-out render: drop ottica_4k_1, render its view from the rest, compare with its real frame | renders without error; the PSNR on walls is the **baseline number** to compare with the lab clip (L8) |

None of these needs the lab or new data. They need the GPU (R7, R8, R14, R15) and run for minutes, not hours (35 frames).

---

## 3. U tests — offline unit tests, synthetic, permanent

Built on what already exists:
- the synthetic box room of `tests/test_alignment.py` (ray-cast depth, 2 panoramas + 2 perspective cameras, a known rig);
- the fake model runners of phase 1 step 4 (they write the real output formats).

**New helper `tests/synthetic_recording.py`:** writes a tiny recording folder (I420 files, csv logs, manifest) from that room, typically 64×32 ERP and 48×27 perspective, 12–40 ticks. Options:
- per-camera rate and repeated rows of each reason;
- dropped snapshots, residuals, a short (stopped) file, extra bytes;
- flip;
- a "person" box moving through the room on some ticks;
- one camera rotated/shifted (moved).

Every frame encodes its index in a corner pixel, so decode offsets are checked exactly.

| Step | Tests (expected) |
|---|---|
| 3.1 select/validate/timeline | U1 exact sizes / short file / extra bytes → frame count + warning, nothing blocks · U2 rig ↔ recording: extra camera excluded with a warning; missing camera; resolution mismatch warns · U3 the fingerprint split of §1: recorded-pixel vs preparation-time differences give different messages · U4 timeline: rates 30/30/24 → fps 24; ticks on a regular grid take the nearest row; repeated counts per reason from the two columns only; sync flag above 1/(2·fps) |
| 3.2 decode/prepare/infer | U5 frame k decodes to the frame whose corner says k (offsets) · U6 a flip ≠ rig is rotated 180° (old-recording path, §5) · U7 the fake runner gets only non-repeated ticks; repeated ticks copy the previous depth · U8 resume by input hash; a changed input reruns · U9 cancel → `CANCELLED_EXIT_CODE`, no partial output counted as done |
| 3.3 reference + fit | U10 reference resampling round trip, both projections (known depth in → same depth out) · U11 fake pred = truth / 1.10 + noise → k = 1.10 ± 0.5 %; disparity output → a, b recovered · U12 radial given as planar (perspective) → flatness check fails · U13 an almost fully "moving" clip → static fraction < 5 % warns |
| 3.4 stabilisation | U14 static clip → no flicker (std/mean < 0.5 %) · U15 moving box: background pixels stay = B, box pixels = k_t·pred_t, soft border, 5-tick hysteresis · U16 < 2 % static → k_t falls back to k · U17 a box that stands still for most of the clip becomes background (the documented limit, asserted so a later change shows) |
| 3.5 save/report | U18 npy dtype/shape, `_valid`, raw/ deleted · U19 `depth_fit.json` schema (every 4.9.2 field) · U20 precision table numbers (10-bit step at 1, 3, 5, 10, 15 m) · U21 cross-reprojection error ≈ 0 with the true rig, large with one camera rotated 1° |
| 3.6 camera moved | U22 a shifted / rotated synthetic camera warns, the others don't (ERP: rotation fit; perspective: homography shift) |
| 4 TMIV | U23 sequence json from a rig (synthetic): camera params, depth ranges, conventions of section A · U24 command lines: geometry atlases encoded, `--format yuv420_10`, real fps, absolute paths, mux test point ≠ RP0 · U25 atlas-name parsing and progress parsing on captured tool output · U26 smoke test: 8 synthetic frames through encode → mux → decode with the real local TMIV build (marked slow, still offline) |

They run in the normal suite. Each stays under a few seconds, except U26.

---

## 4. L tests — when the lab is available again

Run in this order. Each test says what we expect, so a surprise is noticed on the spot.

| # | What to do | Expected |
|---|---|---|
| L1 | **Record 30 s with the current app**, all cameras, one person walking a loop through the room (first time the separate-process Instas are used for a recording) | manifest Insta `flip: true`; Insta frames upright (NCC vs the still **without** rotation > 0.95); fingerprints = the rig's (no flip difference left; Ottica lens/box same as now); ~29.5 snapshots/s, 0 dropped; equal frame counts; repeated Insta rows ~20 % (open issue, only noted) |
| L2 | Camera-moved check (4.3) on L1 | no warning (if one appears, the camera was bumped: redo the calibration capture for it) |
| L3 | Lens profiles again, board covering the **corners** of the image | ottica_4k_1/2 fx ≈ 805 px (what the clicks gave); if so, accept the new profiles, and the alignment's focal suggestion disappears. Otherwise the clicks' value stays. |
| L4 | Floor points: click P18–P20 (or new ones) in a 2nd camera | floor tilt changes < 0.5°, camera heights < 3 cm |
| L5 | Depth on L1 (3.1–3.5) | as R10–R12, plus: static walls don't flicker (std/mean < 2 %); the person is NOT absorbed into the background while walking |
| L6 | **Taped distances:** the person stands on 2–3 tape crosses on the floor at known distances from an Insta (e.g. 2, 4, 6 m) for 3 s each | depth at the person's feet/torso within 5 % of the tape |
| L7 | Cross-reprojection (4.9.5) on L1 | about as good as R13 (if worse: sync, since people now move) |
| L8 | TMIV export + leave-one-out render of each Ottica on L1 | runs end to end; PSNR on walls ≥ R15's baseline − 1 dB; the person appears in the right place |
| L9 | Close the app after recording (NDI exit hang, memory `ndi-exit-hang`) | note whether it hangs; the TerminateProcess fix is still waiting for approval |

The results are written into the plan (`pipeline_plan.md`, phase 3/4 status lines) the same day.

---

## 5. Making these tests disappear afterwards

Goal: once L1–L8 pass, everything tied to the old recording or to one lab day goes away in one small commit, and nothing permanent depends on it.

1. **One folder for everything temporary:** `Synchronisation/tests/real_data/`.
   - It holds the R tests and the automatable part of the L tests (L1 file checks, L2, L5–L7 numbers).
   - Its own `conftest.py`:
     - registers the marker `real_data`;
     - reads the paths from `real_data_paths.json` (gitignored, next to it: recording folder, session folder);
     - **skips the whole folder** unless the environment variable `PFE_REAL_DATA=1` is set and the paths exist.

   So the normal `pytest Synchronisation/tests` never runs or needs them, and no private paths are committed. Run them with:
   `$env:PFE_REAL_DATA=1; ..\..\app_venv314\Scripts\python.exe -m pytest -q Synchronisation/tests/real_data`
2. **Code that exists only for the old recording** (rotating frames when the recording's flip ≠ the rig's) is kept in ONE function:
   - in `recording_files/recording_folder.py`;
   - with the comment `# OLD-RECORDING COMPAT (record_20261210_172123): remove after the lab check`;
   - with one U test (U6) marked the same way.

   Removal = delete the function, its single call, and U6; a `grep -rn "OLD-RECORDING COMPAT"` must then find nothing.
   The fingerprint split (§1, U3) is NOT temporary: it is correct for every recording, so it stays.
3. **The L checklist** (§4) is a section of this file. After the lab day:
   - its results go into `pipeline_plan.md`;
   - this file is deleted;
   - the plan keeps a one-line pointer to the commit that removed it.
4. **Scratch scripts** used for one-off checks stay in the scratchpad, never in the repo.
5. **Removal commit** (after the user's OK):
   - delete `tests/real_data/`;
   - delete the OLD-RECORDING COMPAT function + U6;
   - delete this file;
   - the normal suite must still pass with the same count minus U6.
