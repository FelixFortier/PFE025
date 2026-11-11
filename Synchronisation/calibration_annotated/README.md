# Calibration module – annotated copy

This folder is a **documentation copy** of `Synchronisation/calibration/`.
The Python code is identical to the real module; only comments were added.
The app never imports this folder. When the real module changes, this copy
must be updated by hand, otherwise the two drift apart.

- This README explains the module as a whole: what it does, how the files
  work together, the concepts it relies on, and every class.
- The `.py` files in this folder explain the code itself, function by
  function and block by block. Known issues are marked `KNOWN ISSUE:` at
  the place where they happen.

---

## 1. What the module does

The synchronisation app already receives video from every camera. This
module uses those same streams to find the **geometric parameters** of
each camera from a checkerboard shown to them:

- **Intrinsic parameters** (perspective cameras only): focal length,
  principal point (optical centre in the image) and lens distortion.
- **Extrinsic parameters** (every camera): where the camera is and how it
  is rotated, relative to the checkerboard.

A camera that never sees the board is simply left without parameters.
Everything is saved to `Synchronisation/calibration_data/calibration.json`,
together with the captured pictures.

### Where it plugs into the existing app

| Place | What was added |
|---|---|
| `gui.py` | The **Calibration** button in the title bar. `_on_calibration()` opens one `CalibrationWindow`, giving it `runtime.streams` and the projection of each camera. The window is closed when the streams are rebuilt (`rebuild_grid`) and when the app closes (`closeEvent`). |
| `config.json` | A `"projection"` attribute on each camera **model**: `perspective`, `equirect` or `equirect_stereo_tb`. |
| `settings_window.py` | A **Projection** dropdown in the Models tab, to edit that attribute. |

The module only **reads** frames from the streams, through
`stream.latest_frame()`. It never changes the streams, the
synchronisation or the recording.

---

## 2. The files and how they work together

| File | Responsibility | Uses |
|---|---|---|
| `pattern.py` | Describes the checkerboard (`PatternSpec`), finds its corners in an image, draws them. | OpenCV only |
| `views.py` | Everything geometric: the three projections, the virtual "views" cut out of panoramas, conversions between pixels and directions (rays), and the pose solver. | OpenCV, numpy |
| `parameter_engine.py` | The brain. Keeps the list of cameras, runs the background detection, takes and saves captures, runs the calibrations, reads and writes `calibration.json`. No Qt. | `pattern.py`, `views.py` |
| `calibration_window.py` | The operator window (Qt). Shows cameras, preview, buttons and lists, and calls the engine. Contains no calibration logic. | `parameter_engine.py`, `pattern.py`, `views.py` |
| `__init__.py` | Makes the folder a Python package and exposes `ParameterFindingEngine` and `PatternSpec`. | |

The dependencies only go one way:

```
gui.py  ──>  calibration_window.py  ──>  parameter_engine.py  ──>  views.py
                                                         └──────>  pattern.py
```

Why the split matters:
- `pattern.py` and `views.py` know nothing about cameras, files or threads.
  They only take images and numbers in and give results back, so they can
  be tested alone. During development they were tested on the saved
  pictures of `Calibration/Pictures` and on synthetic panoramas; those test
  scripts are not in the repository.
- `parameter_engine.py` knows nothing about Qt. It could be driven by a
  script or another interface.
- `calibration_window.py` only displays and forwards clicks. If a number
  is wrong, the bug is in the engine or below, never in the window.

### What passes between them

1. The **window** asks the engine for a preview image and the detection
   state of each camera (timers, 10 and 2 times per second).
2. The **engine** gets frames from the streams, asks `views.py` to turn
   them into view images, and asks `pattern.py` to find the board in them.
3. On **Capture**, the engine detects the board precisely, converts the
   corner positions to pixels of the original frame (`views.py`), saves
   the picture and a `Capture` record.
4. On **Calibrate**, the engine converts the saved corner pixels into rays
   (`views.py`), solves the camera pose (`views.solve_pose`) or the
   intrinsics (OpenCV), and writes the result to `calibration.json`.
5. The **window** shows the result.

---

## 3. Concepts the code relies on

**Board frame.** A coordinate system attached to the checkerboard. Origin
= first inner corner (drawn as a red dot in the preview), X along a row of
corners, Y along a column (downwards on a wall), Z into the board. Units:
metres. All camera positions are given in this frame.

**Camera frame.** A coordinate system attached to the camera: X right,
Y down, Z forward (where the camera looks). For a panorama, "forward" is
the centre column of the image and "up" is the top row.

**Inner corners vs squares.** OpenCV counts the points where four squares
meet, not the squares. A board of 12 × 8 squares has 11 × 7 inner corners,
which is what `PatternSpec.cols` and `rows` hold.

**Intrinsics.** How a perspective camera turns a direction into a pixel:
- the **camera matrix** holds the focal length in pixels (fx, fy) and the
  principal point (cx, cy);
- the **distortion coefficients** (k1, k2, p1, p2, k3) describe how the
  lens bends straight lines. Here p1 = p2 = 0 (no tangential distortion),
  like the old MATLAB code.
They are found from many pictures of the board at different angles
(`cv2.calibrateCamera`).

**Extrinsics (pose).** A rotation and a translation that move a point from
the board frame to the camera frame:
`point_in_camera = rotation_board_to_camera @ point_on_board + translation`.
The camera position in the board frame is then
`-rotation_board_to_camera.T @ translation`.

**Ray.** A unit vector (length 1) giving the direction, from the camera
centre, in which a pixel is seen. Rays make perspective cameras and
panoramas look the same to the pose solver.

**Equirectangular panorama.** A 360° image where the column is the
longitude (−180° to +180°, left to right) and the row is the latitude
(+90° at the top to −90° at the bottom). The 360 cameras send stitched
panoramas in this format. The Suometry sends two of them stacked (left
eye on top, right eye below): `equirect_stereo_tb` ("top-bottom").

**Virtual view.** The checkerboard detector expects a normal, flat image.
A panorama is curved, so a flat picture is cut out of it in one direction,
as if a normal camera looked that way: front, right, back, left, up, down.
Each view is 120° wide, so neighbouring views overlap. Views are
directions in the panorama, **not** lenses of the camera.

**Pose solving.** Given the board corner positions (known, in metres) and
the rays that see them, find the rotation and translation that best line
them up (`cv2.solvePnP`).

**RMS error.** The root mean square of the distance between where each
corner was detected and where the solved parameters say it should be.
Shown in pixels; below about 1 px is good.

---

## 4. Class diagrams

### Classes, fields and methods

```mermaid
classDiagram
    class PatternSpec {
        int cols
        int rows
        float square_mm
        size()
        corner_count()
        board_points()
        to_dict()
        from_dict(values)
    }
    class View {
        str name
        float yaw_deg
        float pitch_deg
    }
    class ViewGeometry {
        str projection
        str eye
        int view_size_px
        float scale
        ndarray rotation_view_to_panorama
        float focal_px
        float centre_px
        int panorama_width
        int panorama_height
        int eye_first_row
        view_pixels_to_frame_pixels(view_pixels)
    }
    class _RemapTable {
        ndarray map_x
        ndarray map_y
        ndarray rotation_view_to_panorama
        float focal_px
        float centre_px
        int view_size_px
    }
    class ViewRenderer {
        float field_of_view_deg
        dict _table_cache
        render(frame, projection, view, eye, max_side)
        _render_perspective(frame, projection, eye, max_side)
        _build_remap_table(width, height, view, max_side)
    }
    class Detection {
        str eye
        str view
        ndarray corner_pixels
        to_dict()
        from_dict(values)
    }
    class Capture {
        str id
        str mode
        str camera_id
        str camera_name
        str image_path
        tuple image_size_px
        float timestamp
        list detections
        str click_id
        to_dict()
        from_dict(values)
    }
    class ViewDetectionResult {
        bool found
        ndarray corners
        float checked_at
        int render_size
    }
    class CameraEntry {
        object stream
        str camera_id
        str name
        str projection
        float last_check
        bool has_frame
        dict detection_by_view
        is_panorama()
    }
    class CalibrationPlan {
        list cameras_used
        list cameras_skipped
    }
    class ParameterFindingEngine {
        Path data_dir
        Path json_path
        list cameras
        PatternSpec board
        list captures
        dict parameters
        load()
        save()
        can_change_pattern()
        set_pattern(board)
        start()
        stop()
        set_selected(camera_id, view_name)
        camera(camera_id)
        camera_detection_state(camera_id)
        view_detection_states(camera_id)
        render_preview(camera_id, view_name)
        intrinsic_picture_count(camera_id)
        capture_intrinsic(camera_id)
        capture_extrinsic()
        delete_capture(capture_id)
        intrinsic_plan()
        calibrate_intrinsics()
        extrinsic_plan()
        calibrate_extrinsics()
    }
    class WorkerResultSignal {
        pyqtSignal finished
    }
    class CameraItem {
        str camera_id
        str projection
        QComboBox view_dropdown
        pyqtSignal clicked
        pyqtSignal view_changed
        view_name()
        set_selected(selected)
        set_detection_state(state, view_states)
    }
    class CalibrationWindow {
        ParameterFindingEngine engine
        dict _camera_items
        str _selected_camera_id
        bool _busy
        bool _pattern_in_preview
    }
```

Only the methods other classes call are listed (plus a few central
internal ones). `CalibrationWindow` has no method called from outside;
its methods are explained in `calibration_window.py`.

### Which class uses which

```mermaid
classDiagram
    direction LR
    CalibrationWindow *-- ParameterFindingEngine : creates and owns
    CalibrationWindow *-- CameraItem : one per camera
    CalibrationWindow *-- WorkerResultSignal : owns
    CalibrationWindow ..> PatternSpec : builds from the spinboxes
    CalibrationWindow ..> CalibrationPlan : displays
    ParameterFindingEngine *-- CameraEntry : one per stream
    ParameterFindingEngine *-- PatternSpec : board
    ParameterFindingEngine *-- Capture : list of captures
    ParameterFindingEngine *-- ViewRenderer : renders views
    ParameterFindingEngine ..> CalibrationPlan : creates
    CameraEntry *-- ViewDetectionResult : one per view
    Capture *-- Detection : one per eye
    ViewRenderer *-- _RemapTable : cache
    ViewRenderer ..> ViewGeometry : returns with each image
    ViewRenderer ..> View : renders
```

`*--` means "holds / owns", `..>` means "uses or creates temporarily".

---

## 5. The classes

Each class is described the same way: why it exists, what it takes in,
what it creates, why that is useful, and where it is used in the workflow.
The workflow steps are: **live detection** (background check and preview),
**capture**, **calibration**, **saving/loading**.

### `PatternSpec` – `pattern.py`

- **Why it exists:** every part of the module needs the same description
  of the physical checkerboard. Keeping it in one object avoids passing
  three numbers around and keeps them consistent.
- **Takes in:** `cols` and `rows` (inner corners per row and per column,
  default 11 × 7 = a 12 × 8 squares board) and `square_mm` (side of one
  square, default 148 mm).
- **Creates:**
  - `size`: `(cols, rows)` in the form OpenCV's detector wants,
  - `corner_count`: number of corners the detector must find,
  - `board_points()`: the real position of every corner on the board in
    metres (Z = 0, the board is flat), in the same order as the detector
    returns them,
  - `to_dict()` / `from_dict()`: conversion to and from the `"pattern"`
    entry of `calibration.json`.
- **Why that's useful:** the detector needs `size`; both calibrations need
  `board_points()` to pair each detected pixel with a known 3D point.
- **Where:** live detection and capture (detector size), calibration
  (board points), saving/loading. The window builds a new one when the
  board spinboxes change.

### `View` – `views.py`

- **Why it exists:** a panorama cannot be searched directly (see
  "Virtual view"), so it is looked at in several directions. A `View`
  names one direction.
- **Takes in:** a `name`, a `yaw_deg` (turn right, positive) and a
  `pitch_deg` (look up, positive).
- **Creates:** nothing; it is a small frozen (unchangeable) record. Being
  frozen also lets it be used as a dictionary key in the renderer cache.
- **Why that's useful:** the six `PANORAMA_VIEWS` cover the whole sphere;
  perspective cameras use the single `MAIN_VIEW` (the image itself), so
  the rest of the code treats both kinds of camera the same way.
- **Where:** live detection (each view is checked), the window dropdown
  (one entry per view), capture (which view the board was found in).

### `ViewGeometry` – `views.py`

- **Why it exists:** after the board is found in a view image, its corners
  are in *view* pixels. Calibration needs *original frame* pixels. This
  object remembers how the view was made so the conversion is possible.
- **Takes in:** filled by `ViewRenderer.render()`: the projection and eye,
  the view size, and either a `scale` (perspective: the image was only
  resized) or the virtual camera (`rotation_view_to_panorama`, `focal_px`,
  `centre_px`) plus the panorama size and the eye's first row.
- **Creates:** `view_pixels_to_frame_pixels()`, which maps view pixels
  back to frame pixels.
- **Why that's useful:** the pictures are saved as full frames and the
  corners are stored in full-frame pixels, so a capture does not depend on
  which view or resolution was used to find the board.
- **Where:** capture (`_detect_pattern_precisely`).

### `_RemapTable` – `views.py` (internal)

- **Why it exists:** cutting a view out of a panorama means computing, for
  every view pixel, which panorama pixel to read. That is expensive, but
  it only depends on the panorama size, the view and the output size, so
  it can be computed once and reused.
- **Takes in:** the two lookup maps for `cv2.remap` and the virtual camera
  values used to build them.
- **Creates:** nothing; it is stored in the `ViewRenderer` cache.
- **Why that's useful:** rendering a view becomes a single fast
  `cv2.remap` call, which matters because views are rendered many times
  per second.
- **Where:** live detection, preview, capture (through `ViewRenderer`).

### `ViewRenderer` – `views.py`

- **Why it exists:** one place that turns "a frame + a view" into "a flat
  image + its geometry", for every projection.
- **Takes in:** at creation, the view width (`field_of_view_deg`, 120°).
  Per call: the frame, the projection, the view, the eye and an optional
  maximum size.
- **Creates:** the view image and its `ViewGeometry`. Keeps a cache of
  `_RemapTable`s (cleared when it holds more than 64).
- **Why that's useful:** the engine never needs to know whether a camera
  is perspective or panoramic to get an image to search.
- **Where:** live detection, preview, capture. One instance lives in the
  engine.

### `Detection` – `parameter_engine.py`

- **Why it exists:** records where the board was found in one saved
  picture.
- **Takes in:** the `eye` ("mono", or "left"/"right" for the Suometry),
  the `view` it was found in, and `corner_pixels` (N × 2, in pixels of the
  saved frame).
- **Creates:** `to_dict()` / `from_dict()` for the JSON file.
- **Why that's useful:** calibration works from these stored corners, so
  pictures are never re-analysed and results are reproducible.
- **Where:** created at capture, read at calibration, saved/loaded.

### `Capture` – `parameter_engine.py`

- **Why it exists:** one saved picture of one camera, with everything
  needed to use it later.
- **Takes in:** an `id` (time-based), the `mode` (intrinsic or extrinsic),
  the camera id and name, the picture path and size, a timestamp, the
  `detections` (one per eye) and a `click_id` (all cameras saved by the
  same extrinsic click share it).
- **Creates:** `to_dict()` / `from_dict()` for the JSON file.
- **Why that's useful:** the window lists captures, the user can delete
  them, and calibration selects them by mode and camera. `click_id` lets
  the window group one extrinsic click into one line.
- **Where:** created at capture, listed by the window, used at
  calibration, saved/loaded.

### `ViewDetectionResult` – `parameter_engine.py`

- **Why it exists:** the result of the last live check of one view.
- **Takes in:** `found`, the `corners` (in pixels of the image they were
  found in), `checked_at` (time of the check) and `render_size` (longest
  side of that image).
- **Creates:** nothing; it is read by the engine.
- **Why that's useful:** the window outline colour, the "(seen)" marks,
  the preview overlay and the choice of views to search at capture all
  come from these results. `checked_at` lets old results expire;
  `render_size` lets the preview rescale corners found in a smaller image.
- **Where:** written by live detection, read by the preview and by
  extrinsic capture.

### `CameraEntry` – `parameter_engine.py`

- **Why it exists:** the engine's own record of one camera: the stream
  plus calibration-specific state.
- **Takes in:** the stream object, its id and name, and its projection.
- **Creates:** `last_check` and `has_frame` (filled by live detection),
  `detection_by_view` (one `ViewDetectionResult` per view), and the
  `is_panorama` shortcut.
- **Why that's useful:** keeps the stream classes untouched; all
  calibration state lives here instead.
- **Where:** everywhere in the engine.

### `CalibrationPlan` – `parameter_engine.py`

- **Why it exists:** before calibrating, the user must be told which
  cameras will be used and why others are skipped.
- **Takes in:** two lists of `(camera name, text)` pairs.
- **Creates:** nothing; the window turns it into text (`format_plan`).
- **Why that's useful:** the same object enables the Calibrate buttons
  (at least one camera used), fills their tooltips and the confirmation
  dialog.
- **Where:** calibration (before running it).

### `ParameterFindingEngine` – `parameter_engine.py`

- **Why it exists:** the single object that does the calibration work,
  independent of any interface.
- **Takes in:** the app's streams, a dictionary `camera_id -> projection`,
  and optionally the data folder (default `calibration_data/`).
- **Creates:**
  - `cameras` (one `CameraEntry` per stream), `board`, `captures` and
    `parameters` (results per camera, saved in the JSON);
  - background detection threads (`start()` / `stop()`);
  - preview images (`render_preview()`) and detection states;
  - captures (`capture_intrinsic()`, `capture_extrinsic()`), saved as
    JPEG files plus JSON records;
  - calibration results (`calibrate_intrinsics()`,
    `calibrate_extrinsics()`) and plans (`intrinsic_plan()`,
    `extrinsic_plan()`).
- **Why that's useful:** all the logic is in one place with a small set of
  public methods, so the window stays simple and the engine can be tested
  with fake streams.
- **Where:** every step of the workflow. Created by `CalibrationWindow`.

### `WorkerResultSignal` – `calibration_window.py`

- **Why it exists:** captures and calibrations take seconds, so they run
  in a separate thread to keep the window responsive. But Qt widgets may
  only be touched from the Qt (main) thread. The signal is connected to a
  method of the window, which lives in the Qt thread; when the worker
  thread emits it, Qt queues the call and runs that method in the Qt
  thread, so the result comes back safely.
- **Takes in:** nothing; it only declares the `finished(object)` signal.
- **Creates:** the bridge from worker thread to Qt thread.
- **Why that's useful:** without it, showing the result from the worker
  thread would crash or corrupt the window.
- **Where:** capture and calibration (any work started with
  `_run_in_background`).

### `CameraItem` – `calibration_window.py`

- **Why it exists:** one clickable entry of the camera list.
- **Takes in:** the camera id, name and projection.
- **Creates:** a framed widget with the name, the projection and, for
  panoramas, a view dropdown. Emits `clicked` and `view_changed` with the
  camera id.
- **Why that's useful:** shows at a glance which cameras see the board
  (green / red / grey border) and in which view ("(seen)").
- **Where:** live detection (display), selection of the camera and view
  for the preview and intrinsic capture.

### `CalibrationWindow` – `calibration_window.py`

- **Why it exists:** the operator interface asked for: camera list,
  preview, capture button, picture lists and calibrate buttons.
- **Takes in:** the streams, the projections and the parent window.
- **Creates:** the engine, the widgets, two timers (preview every 100 ms,
  camera states every 500 ms) and the background-work machinery.
- **Why that's useful:** turns the engine into something usable during a
  shoot: you see immediately whether a camera sees the board.
- **Where:** the whole workflow, from the user's side. Created by
  `gui.MainWindow._on_calibration()`.

---

## 6. `calibration.json` reference

Top level:

| Key | Meaning |
|---|---|
| `version` | File format version (2). |
| `updated` | Date and time of the last save. |
| `units` | Always `"metres"`. |
| `board_frame`, `camera_frame` | Text reminders of the two conventions (section 3). |
| `pattern` | `cols`, `rows` (inner corners), `square_mm`. |
| `cameras` | One entry per camera id, see below. |
| `captures` | List of all captures, see below. |

`cameras.<camera_id>`: `name`, `projection`, and `intrinsics` and/or
`extrinsics` once calibrated.

`intrinsics` (perspective cameras):

| Key | Meaning |
|---|---|
| `image_size_px` | `[width, height]` of the pictures used. |
| `camera_matrix` | 3 × 3 matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`, pixels. |
| `distortion_coefficients` | `[k1, k2, p1, p2, k3]`. |
| `distortion_order` | The text `"k1, k2, p1, p2, k3"`. |
| `undistorted_camera_matrix` | Camera matrix to use for an image once distortion is removed. |
| `focal_length_px` | `[fx, fy]`. |
| `principal_point_px` | `[cx, cy]`. |
| `rms_error_px` | Overall reprojection error. |
| `rms_error_per_picture_px` | Error per capture id, to spot a bad picture. |
| `picture_count` | Number of pictures used. |
| `calibrated_at` | Date and time. |

`extrinsics` (every calibrated camera):

| Key | Meaning |
|---|---|
| `rotation_board_to_camera` | 3 × 3 rotation, board frame → camera frame. |
| `translation_board_to_camera_m` | Translation of the same transform, metres. |
| `rotation_camera_to_board` | The inverse rotation (camera orientation in the board frame). |
| `camera_position_m` | Camera centre in the board frame, metres. |
| `distance_to_board_m` | Distance from the camera to the board origin. |
| `rms_error_deg` | Error as an angle. |
| `rms_error_px` | Same error converted to pixels. |
| `point_count` | Number of corner observations used. |
| `capture_ids` | Captures used. |
| `eyes_used` | `["mono"]`, or `["left", "right"]` for the Suometry. |
| `camera_position_per_capture_m` | Position solved from each capture alone. |
| `capture_disagreement_m` | Largest distance between one of those positions and their mean. |
| `warning` | Only present if the disagreement is above 5 cm (board probably moved). |
| `calibrated_at` | Date and time. |

`captures[]`: `id`, `mode`, `camera_id`, `camera_name`, `image_path`
(relative to `calibration_data/`), `image_size_px`, `timestamp` (Unix
seconds), `click_id`, and `detections[]` with `eye`, `view` and
`corner_pixels`.

---

## 7. Settings (constants)

| Constant | File | Value | What it controls |
|---|---|---|---|
| `VIEW_FIELD_OF_VIEW_DEG` | `views.py` | 120 | Width of each panorama view. Wider = more overlap between views but more stretched edges. |
| `MIN_INTRINSIC_PICTURES` | `parameter_engine.py` | 10 | Pictures needed before intrinsic calibration is allowed. |
| `PREVIEW_MAX_SIDE` | `parameter_engine.py` | 960 | Size of the preview image and of the selected-view check. |
| `BACKGROUND_MAX_SIDE` | `parameter_engine.py` | 720 | Size of the background check. Smaller = faster but misses small or distant boards. |
| `CAMERA_CHECK_PERIOD_S` | `parameter_engine.py` | 1.0 | Minimum time between two background checks of the same camera. |
| `SELECTED_CHECK_PERIOD_S` | `parameter_engine.py` | 0.3 | Time between two checks of the selected view. |
| `DETECTION_EXPIRY_S` | `parameter_engine.py` | 3.0 | A live result older than this counts as unknown. |
| `DISAGREEMENT_WARNING_M` | `parameter_engine.py` | 0.05 | Above this, the extrinsic result carries a warning. |

---

## 8. Known issues

These were reported during testing and are not fixed yet. Each one is
also marked `KNOWN ISSUE:` in the annotated code.

1. **Blinking / red outline on panoramas.** The background check (720 px)
   and the selected-view check (960 px) write to the same result. The
   smaller one often misses the board, so results alternate.
2. **No taskbar button.** The window is created with the main window as
   parent; Windows does not show such windows in the taskbar.
3. **Closing with X reported as not working properly.** Cause not yet
   reproduced. What the code does on close: it stops the two timers and
   calls `engine.stop()`, which returns within a few milliseconds; a
   detection or a capture already running keeps going in its thread until
   it ends. Where to start looking: `CalibrationWindow.closeEvent` and
   `ParameterFindingEngine.stop`.
4. **No indicator when the board settings are locked** (they are only
   greyed out once captures exist).
5. **Board size entered as inner corners**, while people count squares
   (12 × 8 squares = 11 × 7 inner corners).
6. **Steep angles**: a board seen at more than about 60–70° is not
   detected.
7. **Suometry gets the same six views as the Insta360**, although "up"
   and "down" are probably useless for it.
8. **Suometry eye height**: each eye is assumed to cover the full 180°
   vertically. To be checked on a real frame.
