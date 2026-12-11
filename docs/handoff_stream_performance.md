# Handoff: live stream performance (Insta 360 Pro2 frame rate)

Written 2026-12-10. This is a **separate issue from the pose-calibration → depth → TMIV build** (that work is in `docs/pipeline_plan.md`, on branch `calibration_mi_sesssion`). Work on it on **its own branch**.

---

## 0. Rules (from the user; they override your defaults)

1. **Git: no git command that changes anything without asking and getting an explicit yes.** That includes branch creation, checkout/switch, commit, stash, merge, rebase, pull, push, reset, restore and tag. Read-only git (status, log, diff, show, branch --show-current) is fine. **The user commits and pushes themself.** The first thing to settle with the user: which branch to create, and from which commit (see section 6).
2. **Ask before implementing.** Explain the plan for a change (files, what, why), wait for an explicit yes, and build only what was agreed.
3. **Reason before building.** Point out problems with the plan or the user's assumptions, and don't add complexity that isn't needed.
4. **Verify, and label what is unverified.** Report measurements honestly, including failures and runs that didn't work.
5. **Explain simply.** The user is learning: structured, plain-language explanations, top-down.
6. **Diagnostics are short.** No single test may run longer than ~3 minutes; plan around it and kill anything that runs past that. Stop only processes you started.
7. Readable code with descriptive names; logic Qt-free where possible. Windows paths: read images with `np.fromfile` + `cv2.imdecode`, never `cv2.imread`; pass absolute paths as list arguments to subprocesses.

---

## 1. Project context

PFE025 is a desktop app (PyQt5) that receives several IP cameras live, time-synchronises them, and records synchronised clips. Those clips later go through pose calibration, depth estimation and MPEG TMIV (immersive video) export. That pipeline is not part of this issue.

Cameras (`Synchronisation/config.json`):

| camera_id | Model | Protocol | Stream | Notes |
|---|---|---|---|---|
| ottica_4k_1, ottica_4k_2 | Ottica 4K | NDI (`ndi-python`) | 1280×720, ~60 fps from the camera | perspective |
| insta360_pro2_1/2/3 | Insta 360 Pro2 | RTSP over TCP, H.264 | **3840×1920**, ~30 fps (32 access units/s measured) | 360° equirect; hung upside down from the ceiling, so `flip: true` |
| suometry | Suometry | RTSP | unknown | stereo 360; **offline** (connection refused), never tested |

Lab PC: Intel i9-11900K (8 cores / 16 threads), RTX A4000 16 GB, 64 GB RAM, NVMe at ~2 GB/s, Windows 11.

App Python: 3.14.10, venv `C:\Users\AS94440\Documents\Travail_PFE\app_venv314` (run with `app_venv314\Scripts\python.exe`). Has PyQt5, numpy, OpenCV, PyAV 19.0.2, ndi-python, pytest.

### Folder structure (what matters for this issue)

```
C:\Users\AS94440\Documents\Travail_PFE\
├─ app_venv314\                    app Python venv (outside the repo)
├─ stream_performance_probes\      the diagnostic scripts from section 4 (outside the repo)
└─ PFE025\                         git repo
   ├─ docs\pipeline_plan.md        the main build plan (other issue; section 3 has a "Recording throughput" open item)
   ├─ docs\handoff_stream_performance.md   this file
   └─ Synchronisation\             the app
      ├─ main.py                   MainRuntime: loads config, creates the NTP clock, the streams, StreamAligner, MainWindow
      ├─ config.json / config.py   cameras, models, buffer and fps settings
      ├─ rtp_camera_stream.py      RtpCameraStream: RTSP/RTP for the Instas (colleague's code; details below)
      ├─ ndi_camera_stream.py      NdiCameraStream: the Otticas
      ├─ gst_camera_stream.py      TimestampedFrame dataclass (frame, ntp_timestamp, capture_monotonic, ...)
      ├─ ntp_clock.py              NTPClock: now() = time.time() + NTP offset, resync every 30 s
      ├─ stream_aligner.py         StreamAligner: picks one frame per camera for a common time (get_aligned_frames)
      ├─ dynamic_aligner.py, flash_calibrator.py, sync_metrics.py   time-sync helpers that read the stream buffers
      ├─ gui.py                    MainWindow: previews (15 Hz timer), metrics (2 Hz), flash (10 Hz), recording push loop (30 Hz thread) + RecordingWorker
      ├─ recording_files\          RecordingFileWriter: raw I420 .yuv per camera + csv + recording.json
      ├─ shared\camera_settings.py CameraSettings (per-camera settings, incl. flip)
      └─ tests\                    pytest unit tests (run: app_venv314\Scripts\python.exe -m pytest PFE025\Synchronisation\tests)
```

### How a frame travels today (all in ONE Python process)

**Insta (`rtp_camera_stream.py`), per camera:**
1. A reader thread parses RTSP/RTP packets in Python (`_reader_loop_tcp`, `read_interleaved`, `_H264RTPReassembler`), about 1,300 packets/s per camera. It also reads the RTCP Sender Reports (the camera clock) for the timestamps (`_RTCPClock`: a sliding median of host−camera offsets).
2. Each complete H.264 access unit goes into `au_queue` (maxsize 8) through `_submit_au` (line ~879). **When the queue is full** it drops the oldest unit and discards everything until the next keyframe (IDR), or for up to 200 ms. This turns a small slowdown into a large loss.
3. A decoder thread (`_decoder_loop` → `_decode_au`, line ~934):
   - PyAV h264 with 4 threads (FRAME threading);
   - `frame.to_ndarray(format="bgr24")`: YUV→BGR, a new 22 MB array;
   - `if self._flip: img = cv2.flip(img, -1)` (line ~948): a second new 22 MB array;
   - `TimestampedFrame` appended to a 5 s deque (150 frames, ~3.3 GB per Insta).

**Otticas:** an NDI receive thread per camera (`ndi_camera_stream.py`), with a copy and an optional flip.

**Consumers in the same process:**
- GUI preview (`gui.py` `_refresh_video` ~line 918, every 66 ms): `aligner.get_aligned_frames()` or `latest_frame()`, then `_cv_to_pixmap` (~line 113), which resizes each **full 4K frame** with `INTER_AREA`, converts BGR→RGB, and builds a QImage + copy.
- Metrics at 2 Hz, flash calibration at 10 Hz (luma means), the recording push loop at 30 Hz (copies the 5 frames of a snapshot) and the RecordingWorker (BGR→I420 + disk).

---

## 2. The problem

With all 5 cameras live, the **Instas deliver only ~9 frames/s instead of 30**, and the Qt main loop runs only about 2–3 times per second, so the GUI feels frozen. Recordings get ~3–5 snapshots/s and drop 30–60 % of snapshots. The clip frame rate for TMIV equals the slowest camera's rate, so this caps it.

---

## 3. Measurements (2026-12-10, live cameras)

All tests ran headless (no GUI) with the 3 Instas unless noted, using the app's own classes; each ran 10 s of warm-up and then 15 s of measurement. "Per frame" = time inside `_decode_au` per access unit. "Resyncs" = keyframe skips in 15 s.

| Test | Insta frames/s (each) | Per frame | Resyncs | Process CPU |
|---|---|---|---|---|
| **Today's code** (3 Instas) | **15** | 50–60 ms | ~40 | ~3 cores |
| Reader only (no decoding) | keeps up: 32 packets/s | — | 0 | 0.8 core |
| Decode only (no BGR conversion, no flip, no buffer) | **30** | 10 ms | 0 | 2.1 cores |
| No BGR conversion (flip on a dummy array) | 22–24 | 38 ms | ~20 | 2.7 |
| **No flip** | **23–26** | 32–34 ms | ~15 | 3.5 |
| Preallocated ring of reused arrays (I420 planes → cv2 into it) | 15–17 | 50 ms | ~38 | 3.3 (page faults/s 500k → 164k) |
| 0.5 s buffer instead of 5 s | 16 | 50 ms | ~36 | 3.3 |
| GIL switch interval 0.5 ms (`sys.setswitchinterval(0.0005)`) | 22–23 | 13.5 ms | **0** | **5.9** — but the reader only read 24 of 32 packets/s (falling behind) |
| GIL switch interval 50 ms | 13–14 | 56–68 ms | ~43 | 3.0 |
| 5 cameras (+ 2 Otticas over NDI) | **8–10** (Otticas 24) | 67–74 ms | ~53 | 2.7 |
| Full app with GUI, alignment off / on | 9 / 9 (Otticas 23–27) | — | — | 2.7 / 3.1; Qt 10 ms timer fired ~2.5×/s (median lateness 330–390 ms) |
| FFmpeg does RTSP + decode (PyAV `av.open`), Python converts + flips, 3 Instas | 20–24 | conversion 35–43 ms | — | 3.4 |

Offline conversion benchmark for one 3840×1920 frame (synthetic), 1 thread vs 3 threads in parallel:

| Method | 1 thread | 3 threads (per thread) |
|---|---|---|
| Today: `to_ndarray("bgr24")` + `cv2.flip` | 11.1 ms | 20.3 ms |
| I420 planes → `cv2.cvtColor`, new arrays | 14.5 ms | 26.1 ms |
| I420 planes → `cv2.cvtColor` + flip into **reused** arrays | 6.2 ms | 11.8 ms |
| Allocate + fill a new 22 MB array | 4.3 ms | 6.6 ms |
| Fill a reused 22 MB array | 1.0 ms | 1.8 ms |

Isolated costs measured earlier: 4K BGR→I420 11.1 ms; Y-plane mean 8.9 ms; disk write 2.08 GB/s. One 5-camera snapshot = 35.9 MB, so 30 snapshots/s needs ~1.1 GB/s of disk.

Earlier, more heavily instrumented probes gave 6–9 fps for the Instas. Use the table above as the reference.

### What the numbers say

- **No single step is too slow.** For one camera alone, decode (10 ms) + convert + flip fits the 33 ms budget, and the decoder alone reaches 30 fps for all three cameras.
- **The cause is threads waiting on each other in one process (Python's GIL).** Every step hands the GIL back and forth, and each hand-off costs milliseconds when ~10 threads compete: 3 readers, 3 decoders, 2 NDI receivers, GUI, push loop, recorder. Evidence:
  - a shorter GIL switch interval cuts the per-frame time from 50 to 13.5 ms;
  - adding the 2 Otticas drops the Instas from 15 to 9 fps;
  - removing any one step helps partly, removing all of them gives 30.
- **Ruled out:** the decoder, the network/cameras, buffer size, memory allocation, the aligner, the disk.
- **The GUI is a victim, not the cause** of the Insta rate (same fps with or without it). It is starved itself: the main loop runs ~2.5 times/s. Which GUI handler takes the time was **not measured**.
- `_submit_au`'s skip-to-keyframe policy amplifies every slowdown (~40 resyncs per 15 s).

### Not tested

- Decoder thread settings (`thread_count`, FRAME vs SLICE): can't be changed after the codec opens, so it needs a code change.
- GIL switch interval 1–2 ms.
- Windows power plan and antivirus scanning.
- Which GUI handler starves the main loop.
- NVDEC hardware decoding. The colleague warned that GOP buffering jitter breaks flash calibration.

---

## 4. Diagnostic scripts (in `C:\Users\AS94440\Documents\Travail_PFE\stream_performance_probes\`)

They are copies of throw-away probes; they monkeypatch the app's classes at runtime and **change no app file**. Run them from `C:\Users\AS94440\Documents\Travail_PFE` with `app_venv314\Scripts\python.exe`, and always wrap them in `timeout 170` (Git Bash), so no run exceeds 3 minutes.

- `diag.py APP_DIR MODE CAMERA_IDS [SECONDS]`: headless; prints frames/s, ms per frame, resyncs, CPU and page faults per camera. `APP_DIR` = absolute path of `PFE025\Synchronisation` (it must be absolute: `os.add_dll_directory` fails on relative paths). Modes: `base`, `readeronly`, `decodeonly`, `noconv`, `noflip`, `pool`, `bigbuf_off`, `thr1` (does NOT work: thread_count can't be changed after open), `sw_fast` (0.5 ms), `sw_slow` (50 ms).
  Example: `timeout 170 app_venv314/Scripts/python.exe stream_performance_probes/diag.py "C:/Users/AS94440/Documents/Travail_PFE/PFE025/Synchronisation" base insta360_pro2_1,insta360_pro2_2,insta360_pro2_3`
- `gui_fps.py APP_DIR [align]`: starts the real app with its GUI (Suometry disabled in memory only), measures frames/s per camera and Qt main-loop lateness over 15 s, then exits.
- `bench_convert.py`: offline conversion benchmark (synthetic frame).
- `probe_ffmpeg_rtsp.py CONFIG_JSON`: 3 Instas read and decoded by FFmpeg through `av.open`.

---

## 5. Options

None of these is decided. The user wants to see the options and the size of each change before choosing.

### A. Small changes (each a few lines; partial gains)

1. **Move the flip out of the decode thread.** Today `rtp_camera_stream.py` ~948 does `img = cv2.flip(img, -1)` on every frame (30/s per Insta): a second full 22 MB copy in the per-camera thread. Without it the 3 Instas went 15 → 23–26 fps. The flip would then be applied by each consumer, on less data:
   - the preview flips the small resized image in `_cv_to_pixmap` (negligible);
   - the recorder flips only the frames it writes, inside its BGR→I420 conversion;
   - pose-calibration capture flips its single still.

   **Trade-off:** today the plan's data contract says frames are stored "after the flip" (pipeline_plan.md section A). Every consumer would have to apply it, and one that forgets gives upside-down data. The 5-camera + GUI gain was not measured.
   A smaller variant that keeps the contract: convert and flip into reused arrays. That was 6.2 vs 11.1 ms offline, but the live "pool" test showed no gain, so this alone is not enough.
2. **Shorter GIL switch interval.** One line at startup in `main.py`, e.g. `sys.setswitchinterval(0.002)`. At 0.5 ms: no resyncs and 22–23 fps, but CPU doubled and the reader fell behind (24 of 32 packets/s; it would build latency and backlog over time). 1–2 ms is untested. Cheap to try; needs a longer run to check the reader keeps up.
3. **Lighter preview.** `_cv_to_pixmap` (gui.py ~113) resizes each full 4K frame with `INTER_AREA` at 15 Hz. Take every 4th pixel first (`frame[::4, ::4]`, a free view) or use `INTER_NEAREST`/`INTER_LINEAR`, and/or refresh the Instas less often. This targets the frozen GUI. Measure first which handler starves the main loop.
4. **Less aggressive skip-to-keyframe** in `_submit_au`: a bigger queue or no IDR skip. This only reduces the damage when decoding falls behind; it doesn't make decoding faster.

### B. One process per Insta (direct fix for the measured cause)

Each Insta runs the colleague's `RtpCameraStream` **unchanged** in its own child process, which has its own GIL. A stand-in class in the main app (`ProcessCameraStream`) exposes the same methods, so the aligner, flash calibration, metrics, GUI and recorder stay unchanged.

- **What the app uses from a stream:** `camera_id`, `name`, `model`, `latest_frame()`, `get_buffer_snapshot()`, `frame_at()`, `start()`, `stop()`, `is_connected`, `actual_fps`, `last_ntp_timestamp`, `sr_count`, `timestamp_source`, `display_delay_sec`, `calib_delay_sec`, `dynamic_delay_sec`, `effective_delay_sec`, `set_calibration_delay()`, `set_dynamic_delay()`, and `_seq` (diagnostics).
- **Frames:** the child writes each frame into a ring of shared-memory slots (`multiprocessing.shared_memory`), sized to the 5 s buffer + 1 s spare (180 slots × 22 MB ≈ 4 GB per Insta, ~12 GB for 3, out of 64 GB). The main app's `TimestampedFrame.frame` is a numpy view on a slot: zero copies. The child sends only the timestamps and slot index through a pipe or queue. The child keeps a tiny own buffer (0.5 s).
- **Clock:** the child does NOT run its own NTP sync. The main app forwards `NTPClock`'s offset whenever it changes (checked twice a second), so the child's `ntp_clock.now()` = `time.time()` + the same offset, and all cameras keep one time reference. `capture_monotonic` (`time.monotonic()`) is QueryPerformanceCounter on Windows and is shared across processes, so the comparisons in flash calibration still hold.
- **Delays** (display, calibration, dynamic) stay in the main app's stand-in; they only change which buffered frame `latest_frame()` picks.
- **Lifecycle:**
  - reconnects stay inside the child (the existing loop);
  - if the child dies: `is_connected = False`, log it, restart once;
  - a size change means new shared memory, announced to the main app;
  - stop: a message, wait 8 s, then terminate.
- **Changes:**
  - new `process_camera_stream.py` (~250 lines);
  - `rtp_camera_stream.py`: an optional `on_frame` callback (~4 lines);
  - `main.py` (~5 lines);
  - config per model: `"separate_process": true` (off = today's behaviour);
  - ~100 lines of tests with a fake child.
- **Risks:** Windows starts each child as a fresh interpreter (~1–2 s, re-imports PyAV/OpenCV); shared-memory cleanup after crashes; frame lifetime (a consumer that keeps a frame >1 s after it leaves the buffer could see it overwritten; today the recorder copies, the preview converts immediately, and calibration copies its still).
- **Expected:** one Insta alone in today's code reached ~25 fps (32 ms per frame), so ~25 fps per Insta is the realistic ceiling. The Otticas and the GUI also lose competition.
- **Proof of equal timestamps:** run with `separate_process` off and on; compare the aligner offsets, the residuals in `snapshots.csv`, and a flash-calibration result.

### C. FFmpeg reads the RTSP stream (C instead of the Python packet reader)

Measured 20–24 fps for the 3 Instas in one process, with no other change. **Problem: timestamps.**
- `container.start_time_realtime` came out nonsensical (≈ −7×10⁸ s; the Insta clocks are not on real time; Insta frames already appear ~14 s "in the future" in today's app).
- It would only use the first RTCP report. FFmpeg gives each frame's RTP time (`pts`) but not the later Sender Reports, which the colleague's `_RTCPClock` uses (a sliding median).

So the camera-to-PC offset would have to be estimated another way (e.g. from packet arrival times), which is weaker sync. Can be combined with B.

### D. Record the compressed H.264 stream, decode later (standard practice for multi-4K capture)

Store each Insta's access units plus their RTP/NTP timestamps while recording, and decode them offline when the clip is processed. Recording then no longer depends on live decode speed (30 fps on disk, small files); the live preview can stay slow.
- **Changes the recording format** in pipeline_plan.md (today raw I420 `.yuv` per camera, frame k at a fixed offset, one row per aligned snapshot). The snapshot selection (which frame of each camera goes with which time) moves offline.
- The Otticas (NDI) would keep raw recording.
- A bigger design change touching the recorder in `recording_files/` (built in phase 1 of the main plan). Needs the user's decision and a plan update.

### E. Not promising

- Free-threaded Python 3.14t: PyQt5 and ndi-python wheels are unlikely to exist.
- Lower Insta resolution (e.g. 1920×960): about 4× less work, at the cost of TMIV texture quality. A user decision, not a fix.

### Usual advice for large video streams (general practice, not researched for this project)

1. Keep pixels in the camera's compressed or YUV form as long as possible; convert once, at the end, and only what is needed.
2. Avoid full-frame copies: reuse memory, pass references.
3. In Python, do CPU-heavy work in separate processes or C code; threads are for waiting on I/O.
4. Use bounded queues with a counted drop policy; don't throw away whole groups of frames on a short stall.
5. Use hardware decoding (NVDEC) for several 4K streams.
6. The GUI never touches full-resolution frames: downscaled previews at 10–15 Hz.
7. Give capture, processing, display and storage separate stages, each with its own time budget, measured separately.
8. Record the compressed stream; decode later.

---

## 6. Starting point and branch

- The main build branch is `calibration_mi_sesssion`. As of 2026-12-10 it has **uncommitted** phase 1 step 1 work (recorder, `shared/`, `recording_files/`, `tests/`, the Insta `flip: true` in config.json, a settings-window fix). This issue should branch from a commit that contains that work, so **ask the user to commit first**, then ask which branch name to create. Do not create, switch or commit yourself without an explicit yes.
- Recording throughput is also listed as an open item in `docs/pipeline_plan.md` section 3. If this issue changes the recording format (option D) or the data contract (option A1), that plan must be updated, with the user's OK.
- First step for the new session: present the options above to the user, with sizes and trade-offs, and let them choose. Don't start coding.

---

## 7. Outcome (2026-12-10, branch `stream_optimisation`)

Built: option B (one process per Insta) + A3 (lighter preview), then two recorder fixes (below). A1, A2 and A4 were not needed.

- `Synchronisation/process_camera_stream.py`: `ProcessCameraStream` (main-app stand-in, same API as `RtpCameraStream`) and the child side. The child reuses `RtpCameraStream` through a subclass that overrides only `_decode_au`. It converts and flips straight into a shared-memory ring slot (OpenCV I420→BGR matches PyAV's bgr24 within 3 grey levels on a live frame). `rtp_camera_stream.py` is unchanged.
- `config.json`: `"separate_process": true` on the Insta model (remove it to go back to in-process). `main.py` picks the class from it.
- `gui.py` `_cv_to_pixmap`: keeps every n-th pixel (at least 2× the tile size) before the area resize.
- **Data contract:** frames are still BGR and flipped. New: a frame from a separate-process stream is a **read-only** view. A consumer that keeps a frame longer than ~1 s after it leaves the buffer must copy it. The recorder keeps frames only ~0.3 s, and flash calibration and the intrinsics tool copy what they keep.

Measured live (15–25 s windows):

| Test | Before | After |
|---|---|---|
| 3 Instas headless | 13–14 fps, ~50 resyncs / 15 s | **30 fps each, 0 resyncs, reader 32 AU/s** |
| 5 cameras headless | Instas 8–10, Otticas 24 | **Instas 30, Otticas 60** |
| Full GUI (alignment off / on) | Instas 9, Qt 10 ms timer ~2.5×/s | **Instas 30, Otticas 60, timer ~1000 of 1500 ticks, median lateness 0 ms** |
| Newest-frame age, 1 Insta | in-process 28 / 83 ms (2 runs) | separate process 18 / 21 ms; frame spacing identical (30.8 ms) |

Also measured: GIL switch interval 1 ms gave 20–21 fps but the reader fell behind (29 of 32 AU/s); 2 ms gave ~15 fps. Before the change, `_refresh_video` took ~240 ms per call, ~48 ms per camera in `_cv_to_pixmap`.

Found on the way: `RtpCameraStream`'s decoder teardown (PyAV freeing the codec when `_session_loop` returns, after the RTSP TEARDOWN) sometimes hangs **while holding the GIL** (2 of 3 clean stops in one run). In the old single process this can freeze the whole app on exit or on a reconnect. The child process handles it as follows:
- the main app terminates a child that hasn't stopped within 3 s;
- a child that is silent for 10 s is terminated and restarted once;
- a child whose main app is gone ends itself with `TerminateProcess`.

### Recording throughput

Measured with the real app, GUI and alignment on, recording 10 s through the GUI's own record handler (`rec_probe.py`):

| Variant | Snapshots written/s | Dropped | Different Insta frames/s in the file |
|---|---|---|---|
| Before (snapshot copy + numpy mean), with disk | 19.0 | 0 | 18–18.5 |
| **After (no copy + `cv2.mean`), 2 runs** | **29.6 / 29.4** | **0 / 0** | 23.0–23.9 |

After the change: Instas 30 fps and Otticas 60 fps during recording; disk 1.06 GB/s (the disk does ~2 GB/s); writer 27 ms median per 5-camera snapshot (budget 33 ms); machine 58–60 % busy across its 16 logical CPUs.

What changed:
- `gui.py` `_push_snapshot_to_rec` no longer copies the 5 frames (~72 MB, 48–52 ms per snapshot, which capped recording at ~19/s). The comment there explains why this is safe: no stream writes into a buffered frame; separate-process frames are read-only; a ring slot lives ~6 s and the queue holds ~0.3 s.
- `recording_file_writer.py`: the mean luma uses `cv2.mean` (same value, 0.2 instead of 4.4 ms per 4K frame).

Checked and **not** changed: the YUV→BGR (Insta process) → I420 (recorder) round trip. Nothing depends on it, but every live consumer uses BGR: preview, flash calibration, intrinsics tool, pose-calibration capture, `CameraImagePreparer`. Removing it would take a second ring, a new `TimestampedFrame` field and a recorder special case, to save about 0.2–0.6 of a core. Not worth it.

### Open points

- **Insta frames repeat in recordings:** 19–22 % of rows reuse the previous Insta frame, so a clip has ~23–24 different Insta frames/s, not 30. The cause is Insta timestamp irregularity (median spacing 30.8 ms, gaps up to ~127 ms; the "timestamp went backwards" flag also appears once per recording). One unchecked lead: `_timestamp` falls back to arrival times when the camera sends no RTP timestamp. This now caps the TMIV clip rate. Separate issue.
- A flash-calibration result in both modes (`separate_process` on/off).
- Long sessions with Insta reconnects (the decoder-teardown hang above).

Probes added in `stream_performance_probes\`: `process_fps.py` (fps, CPU incl. children, frame age, stop time), `gui_handlers.py` (time per GUI handler), `crash_probe.py` (children must exit when the main app vanishes; dumps child stacks), `rec_probe.py` (recording throughput; options `nodisk`, `nocopy`, `fastmean`; recordings go to a folder you pass, not the repo). `diag.py` accepts `sw_<ms>`. Probes that start the app must keep their `if __name__ == "__main__":` guard, because each child re-imports the launching script.
